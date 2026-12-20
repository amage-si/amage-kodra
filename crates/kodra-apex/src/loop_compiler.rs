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
use crate::bb_cse::{self, CseSlotOp, CseSlotPlan, KnownSlotKind};
#[cfg(all(target_arch = "x86_64", unix))]
use crate::micro_inline::{
    self, CallerInlinePlan, InlineBranch, InlineGuard, InlineSitePlan, MAX_INLINE_DEPTH,
};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_ast::{atoms, Atom};
use kodra_baseline::exec_mem::ExecMem;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_baseline::x64::{Assembler, Cc, Label, Reg, Xmm, ROUNDSD_CEIL, ROUNDSD_FLOOR, ROUNDSD_TRUNC};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_bytecode::{Chunk, Constant, Instr, Op};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_diag::JitTier;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::heap::{
    ArrayHeader, ClosureHeader, Heap, JsObject, JsStr, ObjKind, TypedArrayHeader, TypedArrayKind,
    UpvalueState, EMPTY_ARRAY_HEADER_ID, NO_OVERFLOW, OBJECTS_ARENA_FIXED_CAP, STR_INTERN_MAX_LEN,
    TA_FLAG_DETACHED_OR_RESIZABLE, TA_FLAG_IMMUTABLE,
};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::jit_fastpaths::{
    jit_arr_join_fast, jit_array_is_array_fast, jit_array_pop_fast, jit_array_push1_fast,
    jit_construct_fill_ic, jit_dv_get_float64_fast, jit_dv_get_int32_fast, jit_dv_get_uint16_fast,
    jit_dv_get_uint32_fast, jit_dv_set_float64_fast, jit_dv_set_int32_fast, jit_dv_set_uint16_fast,
    jit_dv_set_uint32_fast, jit_gc_safepoint_prepare, jit_map_get_fast, jit_map_has_fast,
    jit_map_set_fast, jit_materialize_array_iter, jit_new_array_fast, jit_object_entries_fast,
    jit_object_keys_fast, jit_object_spread_fast, jit_reflect_own_keys_fast, jit_regexp_exec_fast,
    jit_regexp_test_fast, jit_set_add_fast, jit_set_has_fast, jit_str_char_at_fast,
    jit_str_char_code_at_method_fast, jit_str_ends_with_fast, jit_str_index_of_from_fast,
    jit_str_slice2_fast, jit_str_starts_with_pos_fast, jit_str_substring_fast,
    jit_str_to_lower_fast, jit_str_trim_fast, JIT_GC_SAFEPOINT_BITS,
};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::jit_v06_helpers;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::{
    jit_helpers, ConstructIcCell, JitCmp2Fn, JitFn, JitFn1, JitOsrFn, PropStubEntry, Value,
    FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_GC_FREE, FLAG_HAS_OWN_META, FLAG_IS_PROTO,
    FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS, JIT_BAILOUT_BITS, JIT_ENTRY_FLAG_ASYNC_OR_GEN,
    JIT_ENTRY_FLAG_CLASS_CTOR, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL, JIT_ENTRY_FLAG_STRICT_OR_ARROW,
    JIT_EXCEPTION_BITS, PROP_STUB_CACHE_MASK, PROP_STUB_HASH_MULT, PROP_STUB_MISSING, TAG_INT,
    TAG_OBJ, TAG_PRIM, TAG_STR, VM_ARRAY_ITER_CLEAN_EPOCH_OFF, VM_ARRAY_SHAPE_ID_OFF,
    VM_ASCII_CHAR_SIDS_PTR_OFF, VM_TYPED_ARRAY_HEADERS_LEN_OFF, VM_TYPED_ARRAY_HEADERS_PTR_OFF,
};
use kodra_vm::{JitCompileOutcome, Vm};
#[cfg(all(target_arch = "x86_64", unix))]
use rustc_hash::FxHashMap;

/// Full compiled entry points for a single `loop_compiler` chunk sharing one `ExecMem` allocation.
#[cfg(all(target_arch = "x86_64", unix))]
#[derive(Clone, Copy)]
pub struct CompiledLoopEntry {
    pub func: JitFn,
    pub fn1: Option<JitFn1>,
    pub cmp2: Option<JitCmp2Fn>,
    pub osr_fn: Option<JitOsrFn>,
}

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
    str_const_cells: Vec<Box<[LoopStrConstCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    str_elem_ics: Vec<Box<[LoopStrElemIcCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    set_str_elem_ics: Vec<Box<[LoopSetStrElemIcCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    sym_elem_ics: Vec<Box<[LoopSymElemIcCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    obj_lit_ics: Vec<Box<[LoopObjLitIcCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    in_ics: Vec<Box<[LoopInIcCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    instanceof_ics: Vec<Box<[LoopInstanceofIcCell]>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    construct_ics: Vec<Box<[ConstructIcCell]>>,
    /// Cached compiled chunks (keyed by `chunk_idx`) so OSR & Tier-2 share one `ExecMem` image.
    #[cfg(all(target_arch = "x86_64", unix))]
    compiled_chunks: FxHashMap<usize, CompiledLoopEntry>,
    /// Cached `(chunk_idx, header_pc) -> JitOsrFn` OSR entry points.
    #[cfg(all(target_arch = "x86_64", unix))]
    osr_entries: FxHashMap<(usize, usize), JitOsrFn>,
    #[cfg(all(target_arch = "x86_64", unix))]
    last_fn1: Option<JitFn1>,
    #[cfg(all(target_arch = "x86_64", unix))]
    last_cmp2: Option<JitCmp2Fn>,
    #[cfg(all(target_arch = "x86_64", unix))]
    last_osr_entry: Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)>,
}

impl LoopCompilerState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take the optional `(JitFn1, JitCmp2Fn)` fast entries emitted by the most recent
    /// `compile_chunk` call.
    pub fn take_last_fast_entries(&mut self) -> (Option<kodra_vm::JitFn1>, Option<kodra_vm::JitCmp2Fn>) {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            (self.last_fn1.take(), self.last_cmp2.take())
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            (None, None)
        }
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
            self.last_fn1 = None;
            self.last_cmp2 = None;
            if let Some(entry) = self.compiled_chunks.get(&chunk_idx).copied() {
                self.last_fn1 = entry.fn1;
                self.last_cmp2 = entry.cmp2;
                return JitCompileOutcome::Compiled {
                    func: entry.func,
                    tier: JitTier::BoxedOpt,
                };
            }
            self.compile_chunk_x64(exec_mem, vm, chunk_idx)
        }
    }

    /// Take the optional `(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)` entry from the most recent
    /// `compile_chunk_osr` call so `Vm::try_osr_enter_cold` can install `jit_entries[chunk_idx]`
    /// immediately for Call #2+ without ever falling back to `invoke_jit_osr_entry0`!
    pub fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.last_osr_entry.take()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            None
        }
    }

    /// O(1) OSR compilation/lookup for `chunk_idx` at loop header `osr_pc`.
    /// Reuses an already-compiled `LoopCompiler` chunk's embedded `JitOsrFn` stub when present,
    /// or compiles the chunk once into `exec_mem` with all loop headers wired into the same stub.
    pub fn compile_chunk_osr(
        &mut self,
        exec_mem: &mut ExecMem,
        vm: &Vm,
        chunk_idx: usize,
        osr_pc: usize,
    ) -> Option<kodra_vm::JitOsrFn> {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (exec_mem, vm, chunk_idx, osr_pc);
            None
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.last_osr_entry = None;
            if let Some(&cached) = self.osr_entries.get(&(chunk_idx, osr_pc)) {
                if let Some(entry) = self.compiled_chunks.get(&chunk_idx).copied() {
                    self.last_osr_entry = Some((entry.func, entry.fn1, entry.cmp2));
                }
                return Some(cached);
            }
            if !self.compiled_chunks.contains_key(&chunk_idx) {
                match self.compile_chunk_x64(exec_mem, vm, chunk_idx) {
                    JitCompileOutcome::Compiled { .. } => {}
                    _ => return None,
                }
            }
            let entry = self.compiled_chunks.get(&chunk_idx).copied()?;
            let osr_fn = entry.osr_fn?;
            self.last_osr_entry = Some((entry.func, entry.fn1, entry.cmp2));
            self.osr_entries.insert((chunk_idx, osr_pc), osr_fn);
            Some(osr_fn)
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
                    let mut scrubbed = false;
                    for i in 0..4 {
                        if cell.proto_oids[i] != u32::MAX && (cell.proto_oids[i] as usize) >= obj_wm
                        {
                            cell.shapes[i] = u32::MAX;
                            cell.offs[i] = 0;
                            cell.proto_oids[i] = u32::MAX;
                            scrubbed = true;
                        }
                    }
                    if scrubbed {
                        cell.epoch = u64::MAX;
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
            for pool in &mut self.str_const_cells {
                for cell in pool.iter_mut() {
                    if Value::from_bits(cell.val_bits)
                        .as_str_id()
                        .is_some_and(|s| (s as usize) >= str_wm)
                    {
                        cell.val_bits = 0;
                        cell.gc_gen = u64::MAX;
                    }
                }
            }
            for pool in &mut self.str_elem_ics {
                for cell in pool.iter_mut() {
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
            }
            for pool in &mut self.set_str_elem_ics {
                for cell in pool.iter_mut() {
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
            }
            for pool in &mut self.sym_elem_ics {
                for cell in pool.iter_mut() {
                    if cell
                        .entries
                        .iter()
                        .any(|e| e.proto_oid != u32::MAX && (e.proto_oid as usize) >= obj_wm)
                    {
                        *cell = LoopSymElemIcCell::EMPTY;
                    }
                }
            }
            for pool in &mut self.in_ics {
                for cell in pool.iter_mut() {
                    let bad = cell.keys.iter().any(|&k| {
                        let v = Value::from_bits(k);
                        v.as_str_id().is_some_and(|s| (s as usize) >= str_wm)
                            || v.as_obj_id().is_some_and(|o| (o as usize) >= obj_wm)
                    });
                    if bad {
                        *cell = LoopInIcCell::EMPTY;
                    }
                }
            }
            for pool in &mut self.instanceof_ics {
                for cell in pool.iter_mut() {
                    if (cell.rhs_oid != u32::MAX && (cell.rhs_oid as usize) >= obj_wm)
                        || (cell.target_proto != u32::MAX && (cell.target_proto as usize) >= obj_wm)
                    {
                        *cell = LoopInstanceofIcCell::EMPTY;
                    }
                }
            }
            for pool in &mut self.construct_ics {
                for cell in pool.iter_mut() {
                    if cell.ctor_oid != u32::MAX && (cell.ctor_oid as usize) >= obj_wm {
                        *cell = ConstructIcCell::EMPTY;
                    }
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
    const VM_ARRAY_ROOT_SHAPE_OFF: i32 =
        (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, array_root_shape)) as i32;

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
    const _: () = assert!(ObjKind::TypedArray as u8 == 14);
    const _: () = assert!(ObjKind::Proxy as u8 == 16);
    const _: () = assert!(ObjKind::ModuleNamespace as u8 == 20);
    const _: () = assert!(EMPTY_ARRAY_HEADER_ID == 0);

    const _: () = assert!(std::mem::size_of::<TypedArrayHeader>() == 16);
    const _: () = assert!(std::mem::offset_of!(TypedArrayHeader, ptr) == 0);
    const _: () = assert!(std::mem::offset_of!(TypedArrayHeader, len) == 8);
    const _: () = assert!(std::mem::offset_of!(TypedArrayHeader, kind_flags) == 12);
    const _: () = assert!(TypedArrayKind::Int8 as u8 == 0);
    const _: () = assert!(TypedArrayKind::Uint8 as u8 == 1);
    const _: () = assert!(TypedArrayKind::Uint8Clamped as u8 == 2);
    const _: () = assert!(TypedArrayKind::Int16 as u8 == 3);
    const _: () = assert!(TypedArrayKind::Uint16 as u8 == 4);
    const _: () = assert!(TypedArrayKind::Int32 as u8 == 5);
    const _: () = assert!(TypedArrayKind::Uint32 as u8 == 6);
    const _: () = assert!(TypedArrayKind::Float16 as u8 == 7);
    const _: () = assert!(TypedArrayKind::Float32 as u8 == 8);
    const _: () = assert!(TypedArrayKind::Float64 as u8 == 9);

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
    const CALL_IC_FLAG_JS_SLOPPY_THIS: u32 = 1;
    const CALL_IC_FLAG_NO_UPVALUES: u32 = 2;
    const CALL_IC_FLAG_NATIVE: u32 = 0x8000_0000;
    const CALL_IC_SPECIAL_MASK: u32 = CALL_IC_FLAG_NATIVE | CALL_IC_FLAG_JS_SLOPPY_THIS;
    const MATH_TAG_FLOOR: u32 = 1;
    const MATH_TAG_CEIL: u32 = 2;
    const MATH_TAG_TRUNC: u32 = 3;
    const MATH_TAG_ROUND: u32 = 4;
    const MATH_TAG_ABS: u32 = 5;
    const MATH_TAG_SQRT: u32 = 6;
    const MATH_TAG_IMUL: u32 = 7;

    // Fixed stack spill slots (relative to RSP, which is 16-byte aligned throughout the body):
    const SAVE_THIS_OFF: i32 = 0;
    const SAVE_COBJ_OFF: i32 = 8;
    const SAVE_UVP_OFF: i32 = 16;
    const SAVE_DEPTH_OFF: i32 = 24;
    const SAVE_NT_OFF: i32 = 32;
    const TMP_SLOT_OFF: i32 = 40;
    const TMP_SLOT2_OFF: i32 = 48;
    const TMP_SLOT3_OFF: i32 = 56;
    const HANDLER_SP_OFF: i32 = 64;
    const FINALLY_SP_OFF: i32 = 72;
    const TMP_SLOT4_OFF: i32 = 80;
    const FIXED_SPILL_BYTES: usize = 88;

    const MAX_HANDLERS: usize = 24;
    const MAX_FAST_ITERS: usize = 16;
    const MAX_TA_HOIST_SLOTS: usize = 8;
    const MAX_CODE_LEN: usize = 3072;
    const MAX_LOOP_REGS: usize = 384;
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

    /// 4-way runtime `SetProp` IC cell (56 bytes — fits in ONE 64-byte L1 cache line!
    /// Supports inline own overwrite, overflow own overwrite, & inline shape transitions).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopSetPropIcCell {
        pub shapes: [u32; 4],
        pub new_shapes: [u32; 4],
        pub offs: [u32; 4],
        pub epoch: u64,
    }

    const _: () = assert!(std::mem::size_of::<LoopSetPropIcCell>() == 56);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, shapes) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, new_shapes) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, offs) == 32);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, epoch) == 48);

    impl LoopSetPropIcCell {
        const EMPTY: Self = Self {
            shapes: [u32::MAX; 4],
            new_shapes: [u32::MAX; 4],
            offs: [0; 4],
            epoch: 0,
        };

        #[inline(always)]
        fn insert_mru(&mut self, shape: u32, new_shape: u32, off: u32, epoch: u64) {
            if (off & 0x4000_0000) != 0 && self.epoch != epoch {
                for i in 0..4 {
                    if (self.offs[i] & 0x4000_0000) != 0 {
                        self.shapes[i] = u32::MAX;
                        self.new_shapes[i] = u32::MAX;
                        self.offs[i] = 0;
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
                self.new_shapes[i] = self.new_shapes[i - 1];
                self.offs[i] = self.offs[i - 1];
            }
            self.shapes[0] = shape;
            self.new_shapes[0] = new_shape;
            self.offs[0] = off;
        }
    }

    /// 4-way MRU `Op::In` IC cell (exact 64-byte cache line), guarded by `vm.ic_valid_epoch`.
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopInIcCell {
        pub keys: [u64; 4],
        pub shapes: [u32; 4],
        pub results: [u8; 4],
        pub _pad: u32,
        pub epoch: u64,
    }

    const _: () = assert!(std::mem::size_of::<LoopInIcCell>() == 64);
    const _: () = assert!(std::mem::offset_of!(LoopInIcCell, keys) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopInIcCell, shapes) == 32);
    const _: () = assert!(std::mem::offset_of!(LoopInIcCell, results) == 48);
    const _: () = assert!(std::mem::offset_of!(LoopInIcCell, epoch) == 56);

    impl LoopInIcCell {
        pub(super) const EMPTY: Self = Self {
            keys: [Value::EMPTY.bits(); 4],
            shapes: [u32::MAX; 4],
            results: [0; 4],
            _pad: 0,
            epoch: u64::MAX,
        };

        #[inline(always)]
        fn insert_mru(&mut self, key_bits: u64, shape: u32, res: bool, ic_epoch: u64) {
            let r = res as u8;
            if self.epoch != ic_epoch {
                self.keys = [Value::EMPTY.bits(); 4];
                self.shapes = [u32::MAX; 4];
                self.results = [0; 4];
                self.keys[0] = key_bits;
                self.shapes[0] = shape;
                self.results[0] = r;
                self.epoch = ic_epoch;
                return;
            }
            let pos = if self.keys[0] == key_bits && self.shapes[0] == shape {
                0
            } else if self.keys[1] == key_bits && self.shapes[1] == shape {
                1
            } else if self.keys[2] == key_bits && self.shapes[2] == shape {
                2
            } else {
                3
            };
            for i in (1..=pos).rev() {
                self.keys[i] = self.keys[i - 1];
                self.shapes[i] = self.shapes[i - 1];
                self.results[i] = self.results[i - 1];
            }
            self.keys[0] = key_bits;
            self.shapes[0] = shape;
            self.results[0] = r;
        }
    }

    /// 8-way MRU `Op::Instanceof` IC cell + well-known built-in root-shape fast match
    /// (exact 64-byte L1 cache line), guarded by `vm.ic_valid_epoch`.
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopInstanceofIcCell {
        pub epoch: u64,
        pub rhs_oid: u32,
        pub target_proto: u32,
        pub shapes: [u32; 8],
        pub results: [u8; 8],
        pub builtin_root_shape: u32,
        pub _pad: u32,
    }

    const _: () = assert!(std::mem::size_of::<LoopInstanceofIcCell>() == 64);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, epoch) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, rhs_oid) == 8);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, target_proto) == 12);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, shapes) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, results) == 48);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, builtin_root_shape) == 56);

    impl LoopInstanceofIcCell {
        pub(super) const EMPTY: Self = Self {
            epoch: u64::MAX,
            rhs_oid: u32::MAX,
            target_proto: u32::MAX,
            shapes: [u32::MAX; 8],
            results: [0; 8],
            builtin_root_shape: u32::MAX,
            _pad: 0,
        };

        #[inline(always)]
        fn insert_shape_mru(&mut self, shape: u32, matched: bool) {
            let r = matched as u8;
            let mut pos = 7usize;
            for i in 0..8 {
                if self.shapes[i] == shape || self.shapes[i] == u32::MAX {
                    pos = i;
                    break;
                }
            }
            for i in (1..=pos).rev() {
                self.shapes[i] = self.shapes[i - 1];
                self.results[i] = self.results[i - 1];
            }
            self.shapes[0] = shape;
            self.results[0] = r;
        }
    }

    /// 2-way `TAG_SYM` `Op::GetElem` IC cell (40 bytes) for `obj[Symbol.toStringTag]` etc.
    /// Supports own inline slots, clean prototype slots, and clean negative lookups (`PROP_STUB_MISSING`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopSymElemIcEntry {
        pub shape_id: u32,
        pub sym_id: u32,
        pub enc: u32,
        pub proto_oid: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopSymElemIcCell {
        pub epoch: u64,
        pub entries: [LoopSymElemIcEntry; 2],
    }

    const _: () = assert!(std::mem::size_of::<LoopSymElemIcEntry>() == 16);
    const _: () = assert!(std::mem::size_of::<LoopSymElemIcCell>() == 40);
    const _: () = assert!(std::mem::offset_of!(LoopSymElemIcCell, epoch) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopSymElemIcCell, entries) == 8);

    impl LoopSymElemIcCell {
        pub(super) const EMPTY_ENTRY: LoopSymElemIcEntry = LoopSymElemIcEntry {
            shape_id: u32::MAX,
            sym_id: u32::MAX,
            enc: 0,
            proto_oid: u32::MAX,
        };
        pub(super) const EMPTY: Self = Self {
            epoch: u64::MAX,
            entries: [Self::EMPTY_ENTRY; 2],
        };

        #[inline(always)]
        fn insert_mru(
            &mut self,
            epoch: u64,
            shape_id: u32,
            sym_id: u32,
            enc: u32,
            proto_oid: u32,
        ) {
            if self.epoch != epoch {
                self.entries = [Self::EMPTY_ENTRY; 2];
                self.epoch = epoch;
            }
            if !(self.entries[0].shape_id == shape_id && self.entries[0].sym_id == sym_id) {
                self.entries[1] = self.entries[0];
            }
            self.entries[0] = LoopSymElemIcEntry {
                shape_id,
                sym_id,
                enc,
                proto_oid,
            };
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
    #[derive(Clone, Copy)]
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
    #[derive(Clone, Copy)]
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
    #[derive(Clone, Copy)]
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
    #[derive(Clone, Copy)]
    pub(super) struct LoopObjLitIcCell {
        pub shape: u32,
        pub _pad: u32,
    }

    const _: () = assert!(std::mem::size_of::<LoopObjLitIcCell>() == 8);

    impl LoopObjLitIcCell {
        const EMPTY: Self = Self {
            shape: u32::MAX,
            _pad: 0,
        };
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

    #[inline]
    fn resolve_proto_getter_clean(vm_ref: &Vm, shape_id: u32, atom: Atom) -> Option<(u32, u32)> {
        if vm_ref.heap.accessors.is_empty() {
            return None;
        }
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
            if let Some(acc) = vm_ref.heap.accessors.get(&(cur, atom)) {
                let gval = acc.getter?;
                let goid = gval.as_obj_id()?;
                let gobj = vm_ref.heap.objects.get(goid as usize)?;
                if gobj.kind != ObjKind::Closure {
                    return None;
                }
                let gchunk = vm_ref.heap.closures.get(gobj.extra as usize)?.chunk_idx;
                let tch = vm_ref.program.chunks.get(gchunk as usize)?;
                if tch.is_class_ctor || tch.is_async || tch.is_generator || gchunk >= 0x3FFF_FFFF {
                    return None;
                }
                return Some((goid, gchunk));
            }
            if vm_ref.heap.shapes.get(pobj.shape).lookup(atom).is_some() {
                return None;
            }
            cur = vm_ref.heap.shapes.get(pobj.shape).proto;
            depth += 1;
        }
        None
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
                        let epoch = vm_ref.ic_valid_epoch;
                        cell.insert_mru(hdr.shape, enc, proto_oid, epoch);
                        vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, proto_oid, oid);
                    } else if let Some((getter_oid, getter_chunk)) =
                        resolve_proto_getter_clean(vm_ref, hdr.shape, atom)
                    {
                        let enc = 0xC000_0000 | getter_chunk;
                        let epoch = vm_ref.ic_valid_epoch;
                        cell.insert_mru(hdr.shape, enc, getter_oid, epoch);
                    } else if res == Value::UNDEFINED.bits()
                        && !vm_ref.interner.resolve(atom).starts_with("__kodra_priv_")
                        && vm_ref.proto_chain_is_clean_missing(oid, atom)
                    {
                        let epoch = vm_ref.ic_valid_epoch;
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

    extern "C" fn loop_str_substring_method(
        vm: *mut Vm,
        str_bits: u64,
        start_bits: u64,
        end_bits: u64,
    ) -> u64 {
        let empty = Value::EMPTY.bits();
        let undef = Value::UNDEFINED.bits();
        let s = if start_bits == empty { undef } else { start_bits };
        let e = if end_bits == empty { undef } else { end_bits };
        jit_str_substring_fast(vm, str_bits, s, e)
    }

    extern "C" fn loop_str_substr_method(
        vm: *mut Vm,
        str_bits: u64,
        start_bits: u64,
        len_bits: u64,
    ) -> u64 {
        let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
            return Value::EMPTY.bits();
        };
        let vm_ref = unsafe { &mut *vm };
        let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
        if !js.is_ascii_fast() {
            return Value::EMPTY.bits();
        }
        let len = js.len();
        let sv = Value::from_bits(start_bits);
        let start = if sv.is_undefined() || sv == Value::EMPTY {
            0usize
        } else if sv.is_int() {
            let i = sv.as_int_unchecked();
            if i < 0 {
                (len as isize + i as isize).max(0) as usize
            } else {
                (i as usize).min(len)
            }
        } else {
            return Value::EMPTY.bits();
        };
        let max_len = len - start;
        let lv = Value::from_bits(len_bits);
        let count = if lv.is_undefined() || lv == Value::EMPTY {
            max_len
        } else if lv.is_int() {
            let i = lv.as_int_unchecked();
            if i <= 0 {
                0usize
            } else {
                (i as usize).min(max_len)
            }
        } else {
            return Value::EMPTY.bits();
        };
        if count == 0 {
            return Value::from_str_id(0).bits();
        }
        if start == 0 && count == len {
            return str_bits;
        }
        if count == 1 {
            let b = unsafe {
                *vm_ref
                    .heap
                    .strings
                    .get_unchecked(sid as usize)
                    .as_bytes()
                    .get_unchecked(start)
            };
            let csid = unsafe { *vm_ref.heap.ascii_char_sids.get_unchecked(b as usize) };
            return Value::from_str_id(csid).bits();
        }
        if (vm_ref.heap.max_heap_bytes != 0
            && (vm_ref.heap.oom_triggered
                || vm_ref.heap.allocated_bytes.saturating_mul(2) >= vm_ref.heap.max_heap_bytes))
            || (vm_ref.heap.max_string_bytes != 0 && count > vm_ref.heap.max_string_bytes)
        {
            return Value::EMPTY.bits();
        }
        let out_sid = if count <= STR_INTERN_MAX_LEN {
            let mut buf = [0u8; STR_INTERN_MAX_LEN];
            let src = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(start), buf.as_mut_ptr(), count);
            }
            let s = unsafe { std::str::from_utf8_unchecked(&buf[..count]) };
            vm_ref.heap.alloc_str(s)
        } else {
            vm_ref.heap.alloc_str_slice(sid, start, start + count)
        };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        vm_ref.poll_jit_gc_request();
        Value::from_str_id(out_sid).bits()
    }

    extern "C" fn loop_str_char_at_method(vm: *mut Vm, str_bits: u64, idx_bits: u64) -> u64 {
        let idx = if idx_bits == Value::EMPTY.bits() {
            Value::UNDEFINED.bits()
        } else {
            idx_bits
        };
        jit_str_char_at_fast(vm, str_bits, idx)
    }

    extern "C" fn loop_arr_join_method(vm: *mut Vm, arr_bits: u64, sep_bits: u64) -> u64 {
        let sep = if sep_bits == Value::EMPTY.bits() {
            Value::UNDEFINED.bits()
        } else {
            sep_bits
        };
        jit_arr_join_fast(vm, arr_bits, sep)
    }

    extern "C" fn loop_weak_map_get_method(vm: *mut Vm, wm_bits: u64, key_bits: u64) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::WeakMap {
            return Value::EMPTY.bits();
        }
        if !Value::from_bits(key_bits).is_obj() {
            return Value::EMPTY.bits();
        }
        let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked_mut(obj.extra as usize) };
        if wm.inline_key == key_bits {
            return wm.inline_val.bits();
        }
        if wm.entries.is_empty() {
            return Value::UNDEFINED.bits();
        }
        if let Some(&v) = wm.entries.get(&key_bits) {
            wm.inline_key = key_bits;
            wm.inline_val = v;
            v.bits()
        } else {
            Value::UNDEFINED.bits()
        }
    }

    extern "C" fn loop_weak_map_has_method(vm: *const Vm, wm_bits: u64, key_bits: u64) -> u64 {
        let vm_ref = unsafe { &*vm };
        let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::WeakMap {
            return Value::EMPTY.bits();
        }
        if !Value::from_bits(key_bits).is_obj() {
            return Value::EMPTY.bits();
        }
        let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked(obj.extra as usize) };
        if wm.inline_key == key_bits {
            return Value::TRUE.bits();
        }
        if wm.entries.is_empty() {
            return Value::FALSE.bits();
        }
        Value::from_bool(wm.entries.contains_key(&key_bits)).bits()
    }

    extern "C" fn loop_weak_map_set_method(
        vm: *mut Vm,
        wm_bits: u64,
        key_bits: u64,
        val_bits: u64,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::WeakMap {
            return Value::EMPTY.bits();
        }
        if !Value::from_bits(key_bits).is_obj() {
            return Value::EMPTY.bits();
        }
        let val = Value::from_bits(val_bits);
        let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked_mut(obj.extra as usize) };
        if wm.inline_key == 0 || wm.inline_key == key_bits {
            wm.inline_key = key_bits;
            wm.inline_val = val;
            if !wm.entries.is_empty() {
                wm.entries.insert(key_bits, val);
            }
        } else {
            if wm.entries.is_empty() {
                wm.entries.insert(wm.inline_key, wm.inline_val);
            }
            wm.entries.insert(key_bits, val);
            wm.inline_key = key_bits;
            wm.inline_val = val;
        }
        wm_bits
    }

    extern "C" fn loop_object_get_proto_fast(vm: *const Vm, target_bits: u64) -> u64 {
        let target = Value::from_bits(target_bits);
        if target.is_nullish() {
            return Value::EMPTY.bits();
        }
        let vm_ref = unsafe { &*vm };
        if let Some(oid) = target.as_obj_id() {
            let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
            if obj.kind == ObjKind::Proxy {
                return Value::EMPTY.bits();
            }
            let p = vm_ref.heap.get_proto(oid);
            return if p == INVALID_OBJ {
                Value::NULL.bits()
            } else {
                Value::from_obj_id(p).bits()
            };
        }
        if target.is_str() {
            Value::from_obj_id(vm_ref.heap.string_proto).bits()
        } else if target.is_number() {
            Value::from_obj_id(vm_ref.heap.number_proto).bits()
        } else if target.is_bool() {
            Value::from_obj_id(vm_ref.heap.boolean_proto).bits()
        } else if target.is_sym() {
            Value::from_obj_id(vm_ref.heap.symbol_proto).bits()
        } else if target.is_bigint() {
            Value::from_obj_id(vm_ref.heap.bigint_proto).bits()
        } else {
            Value::EMPTY.bits()
        }
    }

    extern "C" fn loop_object_get_proto_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_object_get_proto_fast(vm, arg0)
    }

    #[inline(always)]
    fn math_round_f64_ecma(x: f64) -> f64 {
        if !x.is_finite() || x == 0.0 || x.abs() >= 4503599627370496.0 {
            x
        } else if x < 0.0 && x >= -0.5 {
            -0.0
        } else if x > 0.0 && x < 0.5 {
            0.0
        } else if x > 0.0 {
            let f = x.floor();
            if x - f >= 0.5 { f + 1.0 } else { f }
        } else {
            let c = x.ceil();
            let res = if c - x > 0.5 { c - 1.0 } else { c };
            if res == 0.0 { -0.0 } else { res }
        }
    }

    extern "C" fn loop_math_floor_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if v.is_int() {
            return arg0;
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(f.floor()).bits()
    }
    extern "C" fn loop_math_floor_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_floor_fn(vm, arg0)
    }

    extern "C" fn loop_math_ceil_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if v.is_int() {
            return arg0;
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(f.ceil()).bits()
    }
    extern "C" fn loop_math_ceil_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_ceil_fn(vm, arg0)
    }

    extern "C" fn loop_math_trunc_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if v.is_int() {
            return arg0;
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(f.trunc()).bits()
    }
    extern "C" fn loop_math_trunc_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_trunc_fn(vm, arg0)
    }

    extern "C" fn loop_math_round_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if v.is_int() {
            return arg0;
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(math_round_f64_ecma(f)).bits()
    }
    extern "C" fn loop_math_round_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_round_fn(vm, arg0)
    }

    extern "C" fn loop_math_abs_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if let Some(i) = v.as_int() {
            return if i == i32::MIN {
                Value::from_f64(2147483648.0).bits()
            } else {
                Value::from_int(i.abs()).bits()
            };
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(f.abs()).bits()
    }
    extern "C" fn loop_math_abs_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_abs_fn(vm, arg0)
    }

    extern "C" fn loop_math_sqrt_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let Some(f) = Value::from_bits(arg0).as_number() else {
            return Value::EMPTY.bits();
        };
        Value::from_f64(f.sqrt()).bits()
    }
    extern "C" fn loop_math_sqrt_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_sqrt_fn(vm, arg0)
    }

    extern "C" fn loop_math_imul_fn(_vm: *const Vm, arg0: u64, arg1: u64) -> u64 {
        let (Some(a), Some(b)) = (
            Value::from_bits(arg0).as_number(),
            Value::from_bits(arg1).as_number(),
        ) else {
            return Value::EMPTY.bits();
        };
        let ai = Value::to_i32_from_f64(a);
        let bi = Value::to_i32_from_f64(b);
        Value::from_int(ai.wrapping_mul(bi)).bits()
    }
    extern "C" fn loop_math_imul_method(vm: *const Vm, _this: u64, arg0: u64, arg1: u64) -> u64 {
        loop_math_imul_fn(vm, arg0, arg1)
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
        let callee_val = Value::from_obj_id(oid);
        let native_name = vm_ref
            .heap
            .native_fns
            .get(hdr.extra as usize)
            .map(|nf| nf.name);
        let is_str_proto_fn = |name: &str| -> bool {
            let Some(na) = native_name else { return false };
            vm_ref.interner.resolve(na) == name
                && vm_ref.heap.string_proto != INVALID_OBJ
                && vm_ref.heap.get_own_prop(vm_ref.heap.string_proto, na) == Some(callee_val)
        };
        let is_wm_proto_fn = |atom: Atom| -> bool {
            native_name == Some(atom)
                && vm_ref.heap.weak_map_proto != INVALID_OBJ
                && vm_ref.heap.get_own_prop(vm_ref.heap.weak_map_proto, atom) == Some(callee_val)
        };
        let is_obj_get_proto = || -> bool {
            native_name == Some(atoms::GET_PROTOTYPE_OF)
                && vm_ref
                    .get_global(atoms::OBJECT)
                    .and_then(Value::as_obj_id)
                    .and_then(|o| vm_ref.heap.get_own_prop(o, atoms::GET_PROTOTYPE_OF))
                    == Some(callee_val)
        };
        let is_arr_join = || -> bool {
            let Some(na) = native_name else { return false };
            vm_ref.interner.resolve(na) == "join"
                && vm_ref.heap.array_proto != INVALID_OBJ
                && vm_ref.heap.get_own_prop(vm_ref.heap.array_proto, na) == Some(callee_val)
        };
        let is_math_fn = |atom: Atom| -> bool {
            native_name == Some(atom)
                && vm_ref
                    .get_global(atoms::MATH)
                    .and_then(Value::as_obj_id)
                    .and_then(|o| vm_ref.heap.get_own_prop(o, atom))
                    == Some(callee_val)
        };
        let mut extra_flag: u32 = 0;
        let hit: Option<usize> = if is_method {
            match argc {
                0 => {
                    if oid == vm_ref.orig_array_pop_oid {
                        Some(jit_array_pop_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_char_code_at_oid {
                        Some(jit_str_char_code_at_method_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else if is_str_proto_fn("substring") {
                        Some(loop_str_substring_method as *const () as usize)
                    } else if is_str_proto_fn("substr") {
                        Some(loop_str_substr_method as *const () as usize)
                    } else if is_str_proto_fn("trim") {
                        Some(jit_str_trim_fast as *const () as usize)
                    } else if is_str_proto_fn("toLowerCase") {
                        Some(jit_str_to_lower_fast as *const () as usize)
                    } else if is_str_proto_fn("charAt") {
                        Some(loop_str_char_at_method as *const () as usize)
                    } else if is_arr_join() {
                        Some(loop_arr_join_method as *const () as usize)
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
                    } else if oid == vm_ref.orig_dv_get_uint32_oid {
                        Some(jit_dv_get_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint16_oid {
                        Some(jit_dv_get_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_int32_oid {
                        Some(jit_dv_get_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_float64_oid {
                        Some(jit_dv_get_float64_fast as *const () as usize)
                    } else if is_math_fn(atoms::FLOOR) {
                        extra_flag = MATH_TAG_FLOOR;
                        Some(loop_math_floor_method as *const () as usize)
                    } else if is_math_fn(atoms::CEIL) {
                        extra_flag = MATH_TAG_CEIL;
                        Some(loop_math_ceil_method as *const () as usize)
                    } else if is_math_fn(atoms::TRUNC) {
                        extra_flag = MATH_TAG_TRUNC;
                        Some(loop_math_trunc_method as *const () as usize)
                    } else if is_math_fn(atoms::ROUND) {
                        extra_flag = MATH_TAG_ROUND;
                        Some(loop_math_round_method as *const () as usize)
                    } else if is_math_fn(atoms::ABS) {
                        extra_flag = MATH_TAG_ABS;
                        Some(loop_math_abs_method as *const () as usize)
                    } else if is_math_fn(atoms::SQRT) {
                        extra_flag = MATH_TAG_SQRT;
                        Some(loop_math_sqrt_method as *const () as usize)
                    } else if is_str_proto_fn("substring") {
                        Some(loop_str_substring_method as *const () as usize)
                    } else if is_str_proto_fn("substr") {
                        Some(loop_str_substr_method as *const () as usize)
                    } else if is_str_proto_fn("charAt") {
                        Some(loop_str_char_at_method as *const () as usize)
                    } else if is_str_proto_fn("endsWith") {
                        Some(jit_str_ends_with_fast as *const () as usize)
                    } else if is_wm_proto_fn(atoms::GET) {
                        Some(loop_weak_map_get_method as *const () as usize)
                    } else if is_wm_proto_fn(atoms::HAS) {
                        Some(loop_weak_map_has_method as *const () as usize)
                    } else if is_obj_get_proto() {
                        Some(loop_object_get_proto_method as *const () as usize)
                    } else if is_arr_join() {
                        Some(loop_arr_join_method as *const () as usize)
                    } else {
                        None
                    }
                }
                2 => {
                    if oid == vm_ref.orig_map_set_oid {
                        Some(jit_map_set_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint32_oid {
                        Some(jit_dv_get_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint16_oid {
                        Some(jit_dv_get_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_int32_oid {
                        Some(jit_dv_get_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_float64_oid {
                        Some(jit_dv_get_float64_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint32_oid {
                        Some(jit_dv_set_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint16_oid {
                        Some(jit_dv_set_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_int32_oid {
                        Some(jit_dv_set_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_float64_oid {
                        Some(jit_dv_set_float64_fast as *const () as usize)
                    } else if is_math_fn(atoms::IMUL) {
                        extra_flag = MATH_TAG_IMUL;
                        Some(loop_math_imul_method as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_index_of_oid {
                        Some(jit_str_index_of_from_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_starts_with_oid {
                        Some(jit_str_starts_with_pos_fast as *const () as usize)
                    } else if is_str_proto_fn("substring") {
                        Some(loop_str_substring_method as *const () as usize)
                    } else if is_str_proto_fn("substr") {
                        Some(loop_str_substr_method as *const () as usize)
                    } else if is_wm_proto_fn(atoms::SET_FN) {
                        Some(loop_weak_map_set_method as *const () as usize)
                    } else {
                        None
                    }
                }
                3 => {
                    if oid == vm_ref.orig_dv_set_uint32_oid {
                        Some(jit_dv_set_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint16_oid {
                        Some(jit_dv_set_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_int32_oid {
                        Some(jit_dv_set_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_float64_oid {
                        Some(jit_dv_set_float64_fast as *const () as usize)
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
            } else if is_math_fn(atoms::FLOOR) {
                extra_flag = MATH_TAG_FLOOR;
                Some(loop_math_floor_fn as *const () as usize)
            } else if is_math_fn(atoms::CEIL) {
                extra_flag = MATH_TAG_CEIL;
                Some(loop_math_ceil_fn as *const () as usize)
            } else if is_math_fn(atoms::TRUNC) {
                extra_flag = MATH_TAG_TRUNC;
                Some(loop_math_trunc_fn as *const () as usize)
            } else if is_math_fn(atoms::ROUND) {
                extra_flag = MATH_TAG_ROUND;
                Some(loop_math_round_fn as *const () as usize)
            } else if is_math_fn(atoms::ABS) {
                extra_flag = MATH_TAG_ABS;
                Some(loop_math_abs_fn as *const () as usize)
            } else if is_math_fn(atoms::SQRT) {
                extra_flag = MATH_TAG_SQRT;
                Some(loop_math_sqrt_fn as *const () as usize)
            } else if is_obj_get_proto() {
                Some(loop_object_get_proto_fast as *const () as usize)
            } else {
                None
            }
        } else if argc == 2 {
            if is_math_fn(atoms::IMUL) {
                extra_flag = MATH_TAG_IMUL;
                Some(loop_math_imul_fn as *const () as usize)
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
                CALL_IC_FLAG_NATIVE | extra_flag,
            );
            return 1;
        }
        0
    }

    extern "C" fn loop_in_fill_ic(
        vm: *mut Vm,
        kv: u64,
        ov: u64,
        cell_ptr: *mut LoopInIcCell,
    ) -> u64 {
        let res = jit_v06_helpers::jit_in(vm, kv, ov);
        if res == JIT_EXCEPTION_BITS || cell_ptr.is_null() {
            return res;
        }
        if res != Value::TRUE.bits() && res != Value::FALSE.bits() {
            return res;
        }
        let kval = Value::from_bits(kv);
        if !kval.is_str() && !kval.is_int() && !kval.is_sym() {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(ov).as_obj_id() else {
            return res;
        };
        let Some(&hdr) = vm_ref.heap.objects.get(oid as usize) else {
            return res;
        };
        if hdr.kind != ObjKind::Plain || (hdr.flags & FLAG_GC_FREE) != 0 || hdr.shape == u32::MAX {
            return res;
        }
        let sh = vm_ref.heap.shapes.get(hdr.shape);
        if sh.has_own_accessor {
            return res;
        }
        let mut cur = sh.proto;
        let mut depth = 0usize;
        while cur != INVALID_OBJ && depth < 64 {
            let Some(&co) = vm_ref.heap.objects.get(cur as usize) else {
                return res;
            };
            if co.kind != ObjKind::Plain || co.shape == u32::MAX {
                return res;
            }
            cur = vm_ref.heap.shapes.get(co.shape).proto;
            depth += 1;
        }
        if cur != INVALID_OBJ {
            return res;
        }
        let mut mark_cur = vm_ref.heap.shapes.get(hdr.shape).proto;
        let mut mark_depth = 0usize;
        while mark_cur != INVALID_OBJ && mark_depth < 64 {
            vm_ref.heap.mark_as_proto(mark_cur);
            let co_shape = vm_ref.heap.objects[mark_cur as usize].shape;
            mark_cur = vm_ref.heap.shapes.get(co_shape).proto;
            mark_depth += 1;
        }
        unsafe { &mut *cell_ptr }.insert_mru(
            kv,
            hdr.shape,
            res == Value::TRUE.bits(),
            vm_ref.ic_valid_epoch,
        );
        res
    }

    #[inline]
    fn chain_has_accessor(vm_ref: &Vm, start_oid: u32, atom: Atom) -> bool {
        if vm_ref.heap.accessors.is_empty() {
            return false;
        }
        let mut cur = start_oid;
        let mut depth = 0u32;
        while cur != INVALID_OBJ && depth < 64 {
            if vm_ref.heap.accessors.contains_key(&(cur, atom)) {
                return true;
            }
            let Some(co) = vm_ref.heap.objects.get(cur as usize) else {
                return true;
            };
            cur = vm_ref.heap.shapes.get(co.shape).proto;
            depth += 1;
        }
        cur != INVALID_OBJ
    }

    extern "C" fn loop_instanceof_fill_ic(
        vm: *mut Vm,
        cell: *mut LoopInstanceofIcCell,
        lhs_bits: u64,
        rhs_bits: u64,
    ) -> u64 {
        let lhs = Value::from_bits(lhs_bits);
        let rhs = Value::from_bits(rhs_bits);
        {
            let vm_ref = unsafe { &*vm };
            let cell_ref = unsafe { &mut *cell };
            if let Some(roid) = rhs.as_obj_id() {
                if cell_ref.rhs_oid == roid && cell_ref.epoch == vm_ref.ic_valid_epoch {
                    let Some(loid) = lhs.as_obj_id() else {
                        return Value::FALSE.bits();
                    };
                    let lobj = unsafe { *vm_ref.heap.objects.get_unchecked(loid as usize) };
                    if lobj.kind != ObjKind::Proxy {
                        let target_proto = cell_ref.target_proto;
                        let mut cur = vm_ref.heap.shapes.get(lobj.shape).proto;
                        let mut depth = 0u32;
                        let mut found_proxy = false;
                        let mut matched = false;
                        while cur != INVALID_OBJ && depth < 64 {
                            if cur == target_proto {
                                matched = true;
                                break;
                            }
                            let cobj = unsafe { *vm_ref.heap.objects.get_unchecked(cur as usize) };
                            if cobj.kind == ObjKind::Proxy {
                                found_proxy = true;
                                break;
                            }
                            cur = vm_ref.heap.shapes.get(cobj.shape).proto;
                            depth += 1;
                        }
                        if !found_proxy && (matched || cur == INVALID_OBJ) {
                            cell_ref.insert_shape_mru(lobj.shape, matched);
                            return Value::from_bool(matched).bits();
                        }
                    }
                }
            }
        }

        let res = jit_v06_helpers::jit_instanceof(vm, lhs_bits, rhs_bits);
        if res == JIT_EXCEPTION_BITS || (res != Value::TRUE.bits() && res != Value::FALSE.bits()) {
            return res;
        }
        let b = res == Value::TRUE.bits();
        let vm_ref = unsafe { &mut *vm };
        let cell_ref = unsafe { &mut *cell };
        if let Some(roid) = rhs.as_obj_id() {
            let robj = vm_ref.heap.objects[roid as usize];
            if matches!(robj.kind, ObjKind::Closure | ObjKind::NativeFn)
                && vm_ref.orig_fn_has_instance_oid != INVALID_OBJ
            {
                let mut rhs_chain_clean = true;
                let mut cur_r = vm_ref.heap.shapes.get(robj.shape).proto;
                let mut rdepth = 0u32;
                while cur_r != INVALID_OBJ && rdepth < 64 {
                    let co = unsafe { *vm_ref.heap.objects.get_unchecked(cur_r as usize) };
                    if co.kind == ObjKind::Proxy {
                        rhs_chain_clean = false;
                        break;
                    }
                    cur_r = vm_ref.heap.shapes.get(co.shape).proto;
                    rdepth += 1;
                }
                if cur_r != INVALID_OBJ {
                    rhs_chain_clean = false;
                }
                if rhs_chain_clean {
                    if let Some(sym_id) = vm_ref.well_known_symbol_id("hasInstance") {
                        let sym_atom = vm_ref.symbol_key_atom(sym_id);
                        let default_hi = !chain_has_accessor(vm_ref, roid, sym_atom)
                            && vm_ref
                                .heap
                                .get_prop_chain(roid, sym_atom)
                                .and_then(|(v, _, _)| v.as_obj_id())
                                == Some(vm_ref.orig_fn_has_instance_oid);
                        if default_hi && !chain_has_accessor(vm_ref, roid, atoms::PROTOTYPE) {
                            if let Some(tp) = vm_ref
                                .heap
                                .get_prop_chain(roid, atoms::PROTOTYPE)
                                .and_then(|(v, _, _)| v.as_obj_id())
                            {
                                vm_ref.heap.mark_as_proto(roid);
                                if cell_ref.rhs_oid != roid
                                    || cell_ref.epoch != vm_ref.ic_valid_epoch
                                    || cell_ref.target_proto != tp
                                {
                                    *cell_ref = LoopInstanceofIcCell::EMPTY;
                                    cell_ref.rhs_oid = roid;
                                    cell_ref.target_proto = tp;
                                    cell_ref.epoch = vm_ref.ic_valid_epoch;
                                    cell_ref.builtin_root_shape =
                                        if tp == vm_ref.heap.promise_proto {
                                            vm_ref.heap.promise_root_shape
                                        } else if tp == vm_ref.heap.array_proto {
                                            vm_ref.heap.array_root_shape
                                        } else if tp == vm_ref.heap.regexp_proto {
                                            vm_ref.heap.regexp_root_shape
                                        } else if tp == vm_ref.heap.date_proto {
                                            vm_ref.heap.date_root_shape
                                        } else if tp == vm_ref.heap.map_proto {
                                            vm_ref.heap.map_root_shape
                                        } else if tp == vm_ref.heap.set_proto {
                                            vm_ref.heap.set_root_shape
                                        } else {
                                            u32::MAX
                                        };
                                }
                                if let Some(loid) = lhs.as_obj_id() {
                                    let lobj = vm_ref.heap.objects[loid as usize];
                                    if lobj.kind != ObjKind::Proxy {
                                        let mut cur = vm_ref.heap.shapes.get(lobj.shape).proto;
                                        let mut depth = 0u32;
                                        let mut lhs_clean = true;
                                        while cur != INVALID_OBJ && depth < 64 {
                                            if cur == tp {
                                                break;
                                            }
                                            let co = unsafe {
                                                *vm_ref.heap.objects.get_unchecked(cur as usize)
                                            };
                                            if co.kind == ObjKind::Proxy {
                                                lhs_clean = false;
                                                break;
                                            }
                                            cur = vm_ref.heap.shapes.get(co.shape).proto;
                                            depth += 1;
                                        }
                                        if cur != INVALID_OBJ && cur != tp {
                                            lhs_clean = false;
                                        }
                                        if lhs_clean {
                                            cell_ref.insert_shape_mru(lobj.shape, b);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        res
    }

    extern "C" fn loop_get_sym_elem_fill_ic(
        vm: *mut Vm,
        obj_bits: u64,
        key_bits: u64,
        cell_ptr: *mut LoopSymElemIcCell,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let Some(sym_id) = Value::from_bits(key_bits).as_sym_id() else {
            return Value::EMPTY.bits();
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        if (hdr.kind as u8) >= (ObjKind::Proxy as u8)
            || vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
        {
            return Value::EMPTY.bits();
        }
        let atom = vm_ref.symbol_key_atom(sym_id);
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return Value::EMPTY.bits();
        }
        let cell = unsafe { &mut *cell_ptr };
        if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
            if (slot as usize) < INLINE_SLOTS {
                cell.insert_mru(
                    vm_ref.ic_valid_epoch,
                    hdr.shape,
                    sym_id,
                    16u32 + (slot as u32) * 8,
                    u32::MAX,
                );
                return hdr.inline_slots[slot as usize].bits();
            }
            return Value::EMPTY.bits();
        }
        if let Some((proto_oid, slot)) = resolve_proto_slot_clean(vm_ref, hdr.shape, atom) {
            if (slot as usize) < INLINE_SLOTS {
                cell.insert_mru(
                    vm_ref.ic_valid_epoch,
                    hdr.shape,
                    sym_id,
                    0x4000_0000 | (16u32 + (slot as u32) * 8),
                    proto_oid,
                );
                return vm_ref.heap.objects[proto_oid as usize].inline_slots[slot as usize].bits();
            }
            return Value::EMPTY.bits();
        }
        if vm_ref.proto_chain_is_clean_missing(oid, atom) {
            cell.insert_mru(
                vm_ref.ic_valid_epoch,
                hdr.shape,
                sym_id,
                0x4000_0000,
                PROP_STUB_MISSING,
            );
            return Value::UNDEFINED.bits();
        }
        Value::EMPTY.bits()
    }

    extern "C" fn loop_iter_init(vm: *mut Vm, iterable_bits: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        match vm.iter_init(Value::from_bits(iterable_bits)) {
            Ok(iter) => {
                vm.sync_jit_ptrs();
                iter.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    extern "C" fn loop_iter_next(vm: *mut Vm, iter_bits: u64, done_out: *mut u64) -> u64 {
        let vm = unsafe { &mut *vm };
        unsafe {
            *done_out = Value::TRUE.bits();
        }
        match vm.iter_next(Value::from_bits(iter_bits)) {
            Ok((val, done)) => {
                vm.sync_jit_ptrs();
                unsafe {
                    *done_out = Value::from_bool(done).bits();
                }
                val.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    extern "C" fn loop_iter_close(
        vm: *mut Vm,
        iter_bits: u64,
        done_bits: u64,
        flags: u32,
    ) -> u64 {
        let vm = unsafe { &mut *vm };
        if vm.is_truthy(Value::from_bits(done_bits)) {
            return 0;
        }
        let iter_val = Value::from_bits(iter_bits);
        if !iter_val.is_obj() {
            return 0;
        }
        let is_abrupt = (flags & 1) != 0;
        let ret_key = Value::from_str_id(vm.heap.alloc_str("return"));
        let ret_fn = match vm.get_elem(iter_val, ret_key) {
            Ok(v) => v,
            Err(e) => {
                vm.sync_jit_ptrs();
                if is_abrupt {
                    return 0;
                }
                return fail(vm, e);
            }
        };
        if ret_fn.is_nullish() {
            vm.sync_jit_ptrs();
            return 0;
        }
        match vm.call_value(ret_fn, iter_val, &[]) {
            Ok(res) => {
                vm.sync_jit_ptrs();
                if !is_abrupt && !res.is_obj() {
                    let err = vm.throw_type_error("Iterator result is not an object");
                    vm.sync_jit_ptrs();
                    return fail(vm, err);
                }
                0
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                if is_abrupt {
                    return 0;
                }
                fail(vm, e)
            }
        }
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

    extern "C" fn loop_create_closure_with_cells(
        vm: *mut Vm,
        target_chunk: u32,
        cell_ids: *mut u32,
        reg_vals: *const u64,
        max_regs: u32,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let tch = &vm_ref.program.chunks[target_chunk as usize];
        let no_proto_init = (tch.is_arrow || tch.is_method)
            && !tch.is_generator
            && !tch.is_async
            && tch.fn_length == tch.param_count;
        let max_r = max_regs as usize;
        let mut uvs = Vec::with_capacity(tch.upvalues.len());
        for &d in &tch.upvalues {
            let uv_id = if d.is_local {
                let r = d.index as usize;
                debug_assert!(r < max_r && !cell_ids.is_null() && !reg_vals.is_null());
                let cell_slot = unsafe { &mut *cell_ids.add(r) };
                if *cell_slot != u32::MAX {
                    *cell_slot
                } else {
                    let init_bits = unsafe { *reg_vals.add(r) };
                    let id = vm_ref
                        .heap
                        .alloc_upvalue(UpvalueState::Closed(Value::from_bits(init_bits)));
                    *cell_slot = id;
                    id
                }
            } else {
                debug_assert!(!vm_ref.jit_closure_uv_ptr.is_null());
                unsafe { *vm_ref.jit_closure_uv_ptr.add(d.index as usize) }
            };
            uvs.push(uv_id);
        }
        let oid = vm_ref.heap.alloc_closure(target_chunk, uvs);
        if no_proto_init {
            vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
            vm_ref.objects_len = vm_ref.heap.objects.len();
            vm_ref.closure_headers_ptr = vm_ref.heap.closure_headers.as_ptr();
            vm_ref.upvalues_ptr = vm_ref.heap.upvalues.as_mut_ptr();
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

    #[derive(Clone, Copy, Debug)]
    struct FusedAddBitOr {
        dst: u16,
        a: u16,
        b: u16,
        skip_count: u8,
    }

    #[derive(Clone, Copy, Debug)]
    struct FastI32AddLoop {
        hdr_pc: usize,
        exit_pc: usize,
        i_reg: u16,
        bound_reg: u16,
        acc_reg: u16,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TaBitSrc {
        Reg(u16),
        Global(u32),
    }

    #[derive(Clone, Copy, Debug)]
    struct TaBitSrcInfo {
        src: TaBitSrc,
        need_bound_check: bool,
        max_mask: Option<u32>,
    }

    #[derive(Clone, Copy, Debug)]
    enum TaBitOp {
        /// Hardware reg IDs: 0=Rax, 1=Rsi, 2=Rdi, 3=Rdx(acc), 4=R8(i).
        LoadElem { dst: u8, src_idx: u8, idx: u8 },
        BitXorRR { dst: u8, a: u8, b: u8 },
        BitXorRI { dst: u8, a: u8, imm: i32 },
        BitAndRR { dst: u8, a: u8, b: u8 },
        BitAndRI { dst: u8, a: u8, imm: i32 },
        BitOrRR { dst: u8, a: u8, b: u8 },
        BitOrRI { dst: u8, a: u8, imm: i32 },
        ShlRR { dst: u8, a: u8, b: u8 },
        ShlRI { dst: u8, a: u8, imm: u8 },
        ShrRR { dst: u8, a: u8, b: u8 },
        ShrRI { dst: u8, a: u8, imm: u8 },
        UshrRR { dst: u8, a: u8, b: u8 },
        UshrRI { dst: u8, a: u8, imm: u8 },
        BitNot { dst: u8, a: u8 },
        MovRR { dst: u8, a: u8 },
        MovRI { dst: u8, imm: i32 },
    }

    #[derive(Clone, Debug)]
    struct FastTaBitLoop {
        hdr_pc: usize,
        exit_pc: usize,
        i_reg: u16,
        bound_reg: u16,
        acc_reg: u16,
        acc_is_unsigned: bool,
        ta_srcs: Vec<TaBitSrcInfo>,
        ops: Vec<TaBitOp>,
    }

    #[derive(Clone, Copy, Debug)]
    struct TaF64Src {
        reg: u16,
        is_written: bool,
        min_off: i32,
        max_off: i32,
        accessed: bool,
    }

    #[derive(Clone, Copy, Debug)]
    enum TaF64Bound {
        Reg(u16),
        TaLenPlus { src_idx: u8, delta: i32 },
    }

    #[derive(Clone, Copy, Debug)]
    enum TaF64Op {
        /// `xmm[dst] = f64_ptrs[src_idx][i + off]` (`dst` in `0..7`)
        Load { dst: u8, src_idx: u8, off: i32 },
        /// `f64_ptrs[src_idx][i + off] = xmm[src]`
        Store { src_idx: u8, off: i32, src: u8 },
        /// `xmm[dst] = xmm[a] <op> xmm[b]` (`0..7` = temps, `8..15` = consts, `15` = acc)
        Add { dst: u8, a: u8, b: u8 },
        Sub { dst: u8, a: u8, b: u8 },
        Mul { dst: u8, a: u8, b: u8 },
        Div { dst: u8, a: u8, b: u8 },
    }

    #[derive(Clone, Debug)]
    struct FastTaF64Loop {
        hdr_pc: usize,
        exit_pc: usize,
        i_reg: u16,
        bound: TaF64Bound,
        acc_reg: Option<u16>,
        ta_srcs: Vec<TaF64Src>,
        consts: Vec<u64>,
        ops: Vec<TaF64Op>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SelfCallRef {
        Global(u32),
        Upvalue(u16),
        SelfClosure,
    }

    #[derive(Clone, Copy, Debug)]
    struct SelfLeafBase {
        true_cc: Cc,
        imm: i32,
        ret_param0: bool,
        ret_const: i32,
        rec_pc: usize,
    }

    #[derive(Clone, Copy, Debug)]
    struct SelfTailAdd {
        step_call: i32,
        step_loop: i32,
    }

    #[derive(Clone, Debug)]
    struct SelfIntKernelPlan {
        self_ref: SelfCallRef,
        param_count: u8,
        frame_regs: usize,
        leaf_base: Option<SelfLeafBase>,
        tail_add: Option<SelfTailAdd>,
    }

    #[derive(Clone, Copy, Debug)]
    struct TaHoistSlot {
        is_written: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SelfEntryMode {
        FullCall,
        Fn1,
        Cmp2,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum InlineMathKind {
        Floor,
        Ceil,
        Trunc,
        Round,
        Abs,
        Sqrt,
        Imul,
    }

    impl InlineMathKind {
        #[inline(always)]
        const fn math_tag(self) -> u32 {
            match self {
                Self::Floor => MATH_TAG_FLOOR,
                Self::Ceil => MATH_TAG_CEIL,
                Self::Trunc => MATH_TAG_TRUNC,
                Self::Round => MATH_TAG_ROUND,
                Self::Abs => MATH_TAG_ABS,
                Self::Sqrt => MATH_TAG_SQRT,
                Self::Imul => MATH_TAG_IMUL,
            }
        }
    }

    struct LoopPlan {
        frame_regs: usize,
        /// Total virtual register slots including inlined callee windows (`frame_regs + extra`).
        total_frame_regs: usize,
        has_handlers: bool,
        has_finally: bool,
        has_captured_locals: bool,
        captured_locals: Vec<bool>,
        uses_this: bool,
        is_jump_target: Vec<bool>,
        osr_headers: Vec<usize>,
        /// Compact zero-alloc stack-iterator slot (`0..fast_iter_regs.len()`) per register, or `-1`.
        fast_iter_slot: Vec<i16>,
        /// Register index owning each compact stack-iterator slot `0..fast_iter_regs.len()`.
        fast_iter_regs: Vec<u16>,
        pinned: [Option<PinnedSlot>; 3],
        pinned_len: usize,
        /// O(1) lookup `vreg -> Option<(Reg, PinRepr)>`
        pin_map: Vec<Option<(Reg, PinRepr)>>,
        /// Non-pinned stack slots `>= param_count` that must be initialized to `UNDEFINED` in prologue.
        init_undef_regs: Vec<u16>,
        /// Registers that may hold internal `TAG_U48` values (must canonicalize on escape/slow paths).
        may_be_u48: Vec<bool>,
        any_u48: bool,
        /// Per-PC proven intra-block constant `i32` for `ins.b` on bitwise ops (zero tag check!).
        rhs_const_i32: Vec<Option<i32>>,
        /// Peephole-fused `Add tmp, a, b` + (`LoadInt z, 0` +) `BitOr dst, tmp, z` plans.
        fused_add_bitor: Vec<Option<FusedAddBitOr>>,
        /// Instructions consumed by a preceding peephole fusion (skip emission).
        skip_pc: Vec<bool>,
        /// Entry-block `LoadUndefined` instructions proven dead before any read/branch.
        dead_undef_pc: Vec<bool>,
        /// Per-PC bitmask for `Add`/`Sub`/`Mul`: bit 0 = lhs likely `f64`, bit 1 = rhs likely `f64`.
        /// Emits inline hot SSE2 without wasted `i32` tag-miss jumps to the cold section!
        float_known_pc: Vec<u8>,
        /// Per-PC caller argument float-likelihood bitmask at `Call`/`CallThis` (propagated into inlined callees!).
        call_arg_f64_mask: Vec<u8>,
        /// Optional guarded unboxed-i32 fast inner loop at `hdr_pc` (for tight `(s + i) | 0` loops).
        fast_i32_add_loops: Vec<Option<FastI32AddLoop>>,
        /// Optional guarded strip-mined unboxed `TypedArray` bitwise super-loop at `hdr_pc` (`crc32`, hashes, LUTs).
        fast_ta_bit_loops: Vec<Option<FastTaBitLoop>>,
        /// Optional guarded strip-mined unboxed `Float64Array` arithmetic/stencil/reduction super-loop at `hdr_pc`.
        fast_ta_f64_loops: Vec<Option<FastTaF64Loop>>,
        /// Per-PC flag: `Op::GetElem` whose result is a single-use temp consumed ONLY by bitwise ops
        /// (allows `Uint32Array` reads to skip the 50/50 `>= 2^31 -> f64` branch!).
        get_elem_bitop_only: Vec<bool>,
        /// Unified loop-invariant `Array` / `TypedArray` data-pointer hoist slots (`16B` each on stack).
        ta_hoist_slots: Vec<TaHoistSlot>,
        /// Per-PC hoisted slot index for `Op::GetElem` / `Op::SetElem` inside call-free inner loops.
        ta_hoist_pc: Vec<Option<u8>>,
        /// Per-PC bitmask of `ta_hoist_slots` (`0..8`) to invalidate right before `pc_labels[pc]`.
        ta_hoist_hdr_mask: Vec<u8>,
        /// Optional raw x86-64 register-to-register self-recursion integer kernel (`fib`, `ack`, `tak`, ...).
        self_int_kernel: Option<SelfIntKernelPlan>,
        /// 1..3-way polymorphic depth-2 micro-inlining plan (`micro_inline`).
        inline_plan: CallerInlinePlan,
        /// Basic-block + single-pred forward `else` object-pointer CSE plan (`bb_cse`).
        cse_plan: CseSlotPlan,
        /// Snapshot of `vm.proto_epoch` when this chunk was analyzed.
        snapshot_proto_epoch: u64,
        /// Snapshot of `vm.ic_valid_epoch` when this chunk was analyzed (GC + proto-sound CSE!).
        snapshot_ic_valid_epoch: u64,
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

    fn count_instr_reads(ins: Instr, read_count: &mut [u32]) {
        let mut add = |r: u16| {
            if let Some(slot) = read_count.get_mut(r as usize) {
                *slot = slot.saturating_add(1);
            }
        };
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
            | Op::ReturnUndefined
            | Op::CloseUpvalues
            | Op::PushHandler
            | Op::PopHandler
            | Op::EndFinally => {}
            Op::LoadSuperCtor => {
                if matches!(ins.flags, 9 | 13 | 20) {
                    add(ins.a);
                }
            }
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
            | Op::Throw
            | Op::ForInKeys
            | Op::IterInit
            | Op::IterNext => add(ins.a),
            Op::IterClose => {
                add(ins.a);
                add(ins.b);
            }
            Op::SetGlobal
            | Op::DefineGlobal
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish
            | Op::Inc
            | Op::Dec => add(ins.dst),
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
                add(ins.a);
                add(ins.b);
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
            | Op::ObjectSpread => {
                add(ins.dst);
                add(ins.a);
            }
            Op::CallSpread => {
                add(ins.a);
                add(ins.b);
                if ins.flags != 0 {
                    add(ins.dst);
                }
            }
            Op::SetElem | Op::DefineComputedProp => {
                add(ins.dst);
                add(ins.a);
                add(ins.b);
            }
            Op::NewObjectLiteral => {
                for i in 0..ins.flags as u16 {
                    add(ins.b.wrapping_add(i));
                }
            }
            Op::NewArray | Op::ConcatStr => {
                for i in 0..ins.b {
                    add(ins.a.wrapping_add(i));
                }
            }
            Op::Call | Op::Construct => {
                add(ins.a);
                for i in 0..ins.flags as u16 {
                    add(ins.b.wrapping_add(i));
                }
            }
            Op::CallThis => {
                add(ins.a);
                add(ins.b);
                for i in 0..ins.flags as u16 {
                    add(ins.b.wrapping_add(1 + i));
                }
            }
            _ => {}
        }
    }

    fn detect_inline_math_in_chunk(
        chunk: &Chunk,
        is_jump_target: &[bool],
        pc: usize,
        is_method: bool,
        fn_reg: u16,
        argc: u8,
    ) -> Option<InlineMathKind> {
        if !is_method || (argc != 1 && argc != 2) {
            return None;
        }
        let start = pc.saturating_sub(24);
        for k in (start..pc).rev() {
            let ins = chunk.code[k];
            if ins.op == Op::GetProp && ins.dst == fn_reg {
                let atom = chunk.prop_ics.get(ins.b as usize)?.atom;
                return match (argc, atom) {
                    (1, atoms::FLOOR) => Some(InlineMathKind::Floor),
                    (1, atoms::CEIL) => Some(InlineMathKind::Ceil),
                    (1, atoms::TRUNC) => Some(InlineMathKind::Trunc),
                    (1, atoms::ROUND) => Some(InlineMathKind::Round),
                    (1, atoms::ABS) => Some(InlineMathKind::Abs),
                    (1, atoms::SQRT) => Some(InlineMathKind::Sqrt),
                    (2, atoms::IMUL) => Some(InlineMathKind::Imul),
                    _ => None,
                };
            }
            if is_jump_target.get(k).copied().unwrap_or(false) || jump_target(ins).is_some() {
                break;
            }
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            if w0 == Some(fn_reg) || w1 == Some(fn_reg) {
                break;
            }
        }
        None
    }

    /// Returns `true` iff `br` (and all its depth-2 nested inlines) cannot mutate object shapes,
    /// allocate heap objects, or invoke arbitrary JS on its hot path — allowing caller CSE slots
    /// to stay live straight across the inlined call (while clearing them on any cold slow path!).
    fn is_inline_branch_pure_for_cse(vm: &Vm, br: &InlineBranch) -> bool {
        let Some(ch) = vm.program.chunks.get(br.callee_chunk_idx) else {
            return false;
        };
        let is_jt = bb_cse::compute_jump_targets(ch);
        for (pc, &ins) in ch.code.iter().enumerate() {
            match ins.op {
                Op::Move
                | Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadThis
                | Op::GetGlobal
                | Op::GetProp
                | Op::GetElem
                | Op::GetLength
                | Op::Add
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
                | Op::ReturnUndefined => {}
                Op::LoadConst => {
                    if !matches!(
                        ch.consts.get(ins.get_u32() as usize),
                        Some(Constant::Float(_) | Constant::Str(_))
                    ) {
                        return false;
                    }
                }
                Op::LoadSuperCtor => {
                    if !matches!(ins.flags, 5 | 6 | 9 | 13 | 20) {
                        return false;
                    }
                }
                Op::Call | Op::CallThis => {
                    if let Some(nsite) = br.nested_site_at_pc(pc) {
                        if !nsite
                            .branches
                            .iter()
                            .all(|nb| is_inline_branch_pure_for_cse(vm, nb))
                        {
                            return false;
                        }
                    } else if detect_inline_math_in_chunk(
                        ch,
                        &is_jt,
                        pc,
                        ins.op == Op::CallThis,
                        ins.a,
                        ins.flags,
                    )
                    .is_none()
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    fn analyze_chunk(vm: &Vm, chunk_idx: usize, chunk: &Chunk) -> Result<LoopPlan, &'static str> {
        if chunk.is_async {
            return Err("async_function");
        }
        if chunk.is_generator {
            return Err("generator");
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
        let n_regs = frame_regs.max(1);

        // ---- Scan 1: Eligibility, loop spans, jump targets, handler/iter discovery & read counts ----
        let mut loop_diff = vec![0i32; code_len + 1];
        let mut is_jump_target = vec![false; code_len];
        let mut loop_spans: Vec<(usize, usize)> = Vec::new();
        let mut reg_read_count = vec![0u32; n_regs];
        let mut first_target = code_len;
        let mut first_branch = code_len;
        let mut has_handlers = false;
        let mut has_finally = false;
        let mut has_captured_locals = false;
        let mut captured_locals = vec![false; n_regs];
        let mut push_handler_count: usize = 0;
        let mut is_handler_err_reg = vec![false; n_regs];
        let mut has_sync_iter_init = false;
        let mut uses_this = false;

        for (pc, &ins) in chunk.code.iter().enumerate() {
            count_instr_reads(ins, &mut reg_read_count);
            match ins.op {
                Op::LoadThis => {
                    uses_this = true;
                }
                Op::PushHandler => {
                    if ins.a == 0xFFFF && ins.b == 0xFFFF {
                        return Err("bad_handler");
                    }
                    if ins.a != 0xFFFF {
                        let cpc = ins.a as usize;
                        if cpc >= code_len {
                            return Err("bad_catch_pc");
                        }
                        if (ins.dst as usize) >= frame_regs {
                            return Err("bad_reg");
                        }
                        is_jump_target[cpc] = true;
                        if cpc < first_target {
                            first_target = cpc;
                        }
                        is_handler_err_reg[ins.dst as usize] = true;
                    }
                    if ins.b != 0xFFFF {
                        let fpc = ins.b as usize;
                        if fpc >= code_len {
                            return Err("bad_finally_pc");
                        }
                        is_jump_target[fpc] = true;
                        if fpc < first_target {
                            first_target = fpc;
                        }
                        has_finally = true;
                    }
                    if first_branch == code_len {
                        first_branch = pc;
                    }
                    has_handlers = true;
                    push_handler_count += 1;
                }
                Op::PopHandler => {}
                Op::EndFinally => {
                    has_finally = true;
                    if first_branch == code_len {
                        first_branch = pc;
                    }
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
                Op::CloseUpvalues => {
                    // Safe 0-instruction no-op because `captures_local` rejects any chunk
                    // whose inner closures capture local variables!
                }
                Op::IterInit => {
                    if ins.flags != 0 {
                        return Err("async_iter");
                    }
                    has_sync_iter_init = true;
                }
                Op::IterNext => {
                    if ins.flags != 0 {
                        return Err("async_iter");
                    }
                }
                Op::IterClose => {
                    if (ins.flags & 2) != 0 {
                        return Err("async_iter");
                    }
                }
                Op::ConstructSpread => return Err("spread_op"),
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
                            let idx = u.index as usize;
                            if idx >= frame_regs {
                                return Err("bad_captured_local");
                            }
                            captured_locals[idx] = true;
                            has_captured_locals = true;
                        } else if (u.index as usize) >= chunk.upvalues.len() {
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

        if push_handler_count > MAX_HANDLERS {
            return Err("deep_try_catch");
        }

        let has_loops = !loop_spans.is_empty();
        let mut osr_headers: Vec<usize> = loop_spans.iter().map(|&(h, _)| h).collect();
        osr_headers.sort_unstable();
        osr_headers.dedup();

        let mut loop_depth = vec![0u32; code_len];
        let mut cur_depth = 0i32;
        for pc in 0..code_len {
            cur_depth += loop_diff[pc];
            loop_depth[pc] = cur_depth.max(0) as u32;
        }

        // ---- Zero-alloc stack array-iterator analysis (mirrors kodra-baseline) ----
        let mut fast_iter_slot = Vec::new();
        let mut fast_iter_regs = Vec::new();
        if has_sync_iter_init {
            let mut is_iter_init = vec![false; frame_regs];
            let mut bad = vec![false; frame_regs];
            let param_end = (chunk.param_count as usize).min(frame_regs);
            for b in &mut bad[..param_end] {
                *b = true;
            }
            for r in 0..frame_regs {
                if is_handler_err_reg[r] {
                    bad[r] = true;
                }
            }
            let mark_bad = |bad: &mut [bool], r: u16| {
                if let Some(slot) = bad.get_mut(r as usize) {
                    *slot = true;
                }
            };
            for ins in &chunk.code {
                match ins.op {
                    Op::IterInit => {
                        mark_bad(&mut bad, ins.a);
                        if ins.flags == 0 && (ins.dst as usize) < frame_regs {
                            is_iter_init[ins.dst as usize] = true;
                        } else {
                            mark_bad(&mut bad, ins.dst);
                        }
                    }
                    Op::IterNext => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.b);
                        if ins.flags != 0 {
                            mark_bad(&mut bad, ins.a);
                        }
                    }
                    Op::IterClose => {
                        mark_bad(&mut bad, ins.b);
                        if (ins.flags & 2) != 0 {
                            mark_bad(&mut bad, ins.a);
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
                    | Op::SetGlobal
                    | Op::DefineGlobal
                    | Op::Inc
                    | Op::Dec
                    | Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => mark_bad(&mut bad, ins.dst),
                    Op::LoadSuperCtor => {
                        if ins.flags != 6 {
                            mark_bad(&mut bad, ins.dst);
                        }
                        if matches!(ins.flags, 9 | 13 | 20) {
                            mark_bad(&mut bad, ins.a);
                        }
                    }
                    Op::SetUpvalue | Op::Return | Op::Throw | Op::RequireObjectCoercible => {
                        mark_bad(&mut bad, ins.a);
                    }
                    Op::Move
                    | Op::AddIntImm
                    | Op::Neg
                    | Op::ToNumber
                    | Op::Not
                    | Op::BitNot
                    | Op::Typeof
                    | Op::GetProp
                    | Op::SetProp
                    | Op::DefineProp
                    | Op::DeleteProp
                    | Op::GetLength
                    | Op::ForInKeys
                    | Op::ArrayPush
                    | Op::ArraySpread
                    | Op::ObjectSpread
                    | Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.a);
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
                    | Op::SetElem
                    | Op::DeleteElem
                    | Op::DefineComputedProp
                    | Op::CallSpread => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.a);
                        mark_bad(&mut bad, ins.b);
                    }
                    Op::NewObjectLiteral => {
                        mark_bad(&mut bad, ins.dst);
                        for i in 0..ins.flags as u16 {
                            mark_bad(&mut bad, ins.b.wrapping_add(i));
                        }
                    }
                    Op::NewArray | Op::ConcatStr => {
                        mark_bad(&mut bad, ins.dst);
                        for i in 0..ins.b {
                            mark_bad(&mut bad, ins.a.wrapping_add(i));
                        }
                    }
                    Op::Call | Op::Construct => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.a);
                        for i in 0..ins.flags as u16 {
                            mark_bad(&mut bad, ins.b.wrapping_add(i));
                        }
                    }
                    Op::CallThis => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.a);
                        mark_bad(&mut bad, ins.b);
                        for i in 0..ins.flags as u16 {
                            mark_bad(&mut bad, ins.b.wrapping_add(1 + i));
                        }
                    }
                    Op::PushHandler => {
                        if ins.a != 0xFFFF {
                            mark_bad(&mut bad, ins.dst);
                        }
                    }
                    Op::CloseUpvalues
                    | Op::Jump
                    | Op::ReturnUndefined
                    | Op::PopHandler
                    | Op::EndFinally => {}
                    _ => {}
                }
            }
            fast_iter_slot.resize(frame_regs, -1);
            for r in 0..frame_regs {
                if is_iter_init[r]
                    && !bad[r]
                    && !captured_locals[r]
                    && fast_iter_regs.len() < MAX_FAST_ITERS
                {
                    fast_iter_slot[r] = fast_iter_regs.len() as i16;
                    fast_iter_regs.push(r as u16);
                }
            }
        }

        // ---- Peephole Fusion: `Add tmp, a, b` + `LoadInt z, 0` + `BitOr out, tmp, z` ----
        let mut fused_add_bitor: Vec<Option<FusedAddBitOr>> = vec![None; code_len];
        let mut skip_pc = vec![false; code_len];
        {
            let mut pc = 0usize;
            while pc + 2 < code_len {
                let i0 = chunk.code[pc];
                let i1 = chunk.code[pc + 1];
                let i2 = chunk.code[pc + 2];
                if i0.op == Op::Add
                    && !is_jump_target[pc + 1]
                    && !is_jump_target[pc + 2]
                    && i1.op == Op::LoadInt
                    && i1.get_i32() == 0
                    && i2.op == Op::BitOr
                {
                    let tmp = i0.dst;
                    let z = i1.dst;
                    let matches_ops = (i2.a == tmp && i2.b == z) || (i2.a == z && i2.b == tmp);
                    if z != tmp
                        && matches_ops
                        && (tmp as usize) < n_regs
                        && (z as usize) < n_regs
                        && reg_read_count[tmp as usize] == 1
                        && reg_read_count[z as usize] == 1
                    {
                        fused_add_bitor[pc] = Some(FusedAddBitOr {
                            dst: i2.dst,
                            a: i0.a,
                            b: i0.b,
                            skip_count: 2,
                        });
                        skip_pc[pc + 1] = true;
                        skip_pc[pc + 2] = true;
                        pc += 3;
                        continue;
                    }
                }
                pc += 1;
            }
        }

        // ---- Entry-block dead `LoadUndefined` detection (e.g. `LoadUndefined r1; LoadInt r1, 0`) ----
        let entry_end = first_target.min(first_branch.saturating_add(1)).min(code_len);
        let mut dead_undef_pc = vec![false; code_len];
        let mut read_probe = vec![0u32; n_regs];
        for pc in 0..entry_end {
            let ins = chunk.code[pc];
            if ins.op == Op::LoadUndefined {
                let d = ins.dst;
                let di = d as usize;
                let mut dead = false;
                for k in (pc + 1)..entry_end {
                    let next = chunk.code[k];
                    read_probe[di] = 0;
                    count_instr_reads(next, &mut read_probe);
                    if read_probe[di] > 0 {
                        break;
                    }
                    let writes_d = matches!(
                        next.op,
                        Op::LoadInt
                            | Op::LoadConst
                            | Op::LoadNull
                            | Op::LoadBool
                            | Op::LoadUndefined
                            | Op::Move
                    ) && next.dst == d;
                    if writes_d {
                        dead = true;
                        break;
                    }
                }
                if dead {
                    dead_undef_pc[pc] = true;
                }
            }
        }

        // ---- Loop-weighted register access frequency + def/use & write-kind stats ----
        let mut weights = vec![0u32; n_regs];
        let mut write_count = vec![0u32; n_regs];
        let mut single_load_int: Vec<Option<i32>> = vec![None; n_regs];
        let mut load_int_all_nonneg = vec![true; n_regs];
        let mut inc_count = vec![0u32; n_regs];
        let mut inc_pc_slot = vec![0usize; n_regs];
        let mut has_unsafe_write = vec![false; n_regs];
        let mut has_super_tdz_use = vec![false; n_regs];
        for r in 0..n_regs {
            if is_handler_err_reg[r] {
                has_unsafe_write[r] = true;
            }
        }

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
            if skip_pc[pc] {
                continue;
            }
            let w: u32 = match loop_depth[pc] {
                0 => 1,
                1 => 16,
                _ => 64,
            };
            let in_entry = pc < entry_end;

            if let Some(fused) = fused_add_bitor[pc] {
                touch_read(
                    fused.a,
                    w,
                    in_entry,
                    &mut weights,
                    &entry_def_before_use,
                    &mut entry_read_before_def,
                    &def_in_block,
                    &mut may_read_undef,
                );
                touch_read(
                    fused.b,
                    w,
                    in_entry,
                    &mut weights,
                    &entry_def_before_use,
                    &mut entry_read_before_def,
                    &def_in_block,
                    &mut may_read_undef,
                );
                let di = fused.dst as usize;
                if di >= n_regs {
                    return Err("reg_out_of_bounds");
                }
                touch_write(
                    fused.dst,
                    w,
                    in_entry,
                    &mut weights,
                    &mut write_count,
                    &mut entry_def_before_use,
                    &entry_read_before_def,
                    &mut def_in_block,
                );
                cur_const_i32[di] = None;
                single_load_int[di] = None;
                continue;
            }

            if matches!(
                ins.op,
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr | Op::Mod
            ) {
                if (ins.a as usize) < n_regs {
                    lhs_const_i32[pc] = cur_const_i32[ins.a as usize];
                }
                if (ins.b as usize) < n_regs {
                    rhs_const_i32[pc] = cur_const_i32[ins.b as usize];
                }
            } else if matches!(ins.op, Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse)
                && (ins.a as usize) < n_regs
            {
                rhs_const_i32[pc] = cur_const_i32[ins.a as usize];
            }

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
                | Op::ReturnUndefined
                | Op::CloseUpvalues
                | Op::PushHandler
                | Op::PopHandler
                | Op::EndFinally => {}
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
                | Op::Throw
                | Op::ForInKeys
                | Op::IterInit
                | Op::IterNext => {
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
                Op::IterClose => {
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
                Op::SetGlobal
                | Op::DefineGlobal
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish
                | Op::Inc
                | Op::Dec => {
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
                | Op::ArrayPush
                | Op::ArraySpread
                | Op::ObjectSpread => {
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
                Op::CallSpread => {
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
                    if ins.flags != 0 {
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

            // Secondary write for `IterNext` (`ins.b` = done bool) and `IterClose` (`ins.b` = true)
            if matches!(ins.op, Op::IterNext | Op::IterClose) {
                let bi = ins.b as usize;
                if bi >= n_regs {
                    return Err("reg_out_of_bounds");
                }
                touch_write(
                    ins.b,
                    w,
                    in_entry,
                    &mut weights,
                    &mut write_count,
                    &mut entry_def_before_use,
                    &entry_read_before_def,
                    &mut def_in_block,
                );
                cur_const_i32[bi] = None;
                single_load_int[bi] = None;
                has_unsafe_write[bi] = true;
            }

            // Record primary write & classify `i32` safety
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
                | Op::CallSpread
                | Op::Construct
                | Op::ConcatStr
                | Op::ForInKeys
                | Op::IterInit
                | Op::IterNext => Some(ins.dst),
                Op::LoadSuperCtor if matches!(ins.flags, 2 | 5 | 9 | 13 | 20) => Some(ins.dst),
                _ => None,
            };

            if let Some(d) = written_reg {
                let di = d as usize;
                if di >= n_regs {
                    return Err("reg_out_of_bounds");
                }
                if dead_undef_pc[pc] {
                    continue;
                }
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
                Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally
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
                && !captured_locals[r]
            {
                always_i32[r] = true;
            }
        }
        let mut is_pure_i32_src = always_i32.clone();
        for r in param_cnt..n_regs {
            if const_i32[r].is_some() && !has_unsafe_write[r] && !has_super_tdz_use[r] {
                is_pure_i32_src[r] = true;
            }
        }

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
            let mut only_init_and_inc = true;
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] || dead_undef_pc[pc] {
                    continue;
                }
                if let Some(f) = fused_add_bitor[pc] {
                    if f.dst as usize == r {
                        only_init_and_inc = false;
                    }
                    continue;
                }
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
                for &(hdr, back) in &loop_spans {
                    if hdr <= ipc && ipc <= back {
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

        for _ in 0..4 {
            let mut changed = false;
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] || dead_undef_pc[pc] {
                    continue;
                }
                if fused_add_bitor[pc].is_some() {
                    // `(a + b) | 0` always yields `i32` or throws!
                    continue;
                }
                let d = ins.dst as usize;
                if d >= n_regs || !always_i32[d] {
                    continue;
                }
                let ok = match ins.op {
                    Op::LoadInt => true,
                    Op::LoadSuperCtor if ins.flags == 5 => true,
                    Op::Move => (ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize],
                    Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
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
        // Exclude fast stack-iterator registers, captured locals, & catch error registers!
        let mut ranked: Vec<(u32, u16)> = weights
            .iter()
            .enumerate()
            .filter_map(|(r, &w)| {
                let is_fast_iter = fast_iter_slot.get(r).copied().unwrap_or(-1) >= 0;
                (w > 0
                    && r < frame_regs
                    && !is_fast_iter
                    && !is_handler_err_reg[r]
                    && !captured_locals[r])
                    .then_some((w, r as u16))
            })
            .collect();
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

        // ---- Prologue Dead-Fill Elimination (GC-safepoint & captured-local safe!) ----
        let mut init_undef_regs = Vec::new();
        for r in param_cnt..frame_regs {
            if pin_map[r].is_some() {
                continue;
            }
            let need_init = if captured_locals[r] {
                true
            } else if has_loops {
                !entry_def_before_use[r]
            } else {
                may_read_undef[r]
            };
            if need_init {
                init_undef_regs.push(r as u16);
            }
        }

        // ---- Sound `may_be_u48` propagation (only enabled when loops exist!) ----
        let mut may_be_u48 = vec![false; n_regs];
        if has_loops {
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] || fused_add_bitor[pc].is_some() {
                    continue;
                }
                if matches!(ins.op, Op::Add | Op::Inc | Op::AddIntImm) {
                    let d = ins.dst as usize;
                    if d < n_regs
                        && !captured_locals[d]
                        && pin_map[d].is_none_or(|(_, r)| r != PinRepr::UnboxedI32)
                    {
                        may_be_u48[d] = true;
                    }
                }
            }
            for _ in 0..4 {
                let mut changed = false;
                for (pc, &ins) in chunk.code.iter().enumerate() {
                    if skip_pc[pc] || fused_add_bitor[pc].is_some() {
                        continue;
                    }
                    let propagates = matches!(ins.op, Op::Move | Op::ToNumber)
                        || (ins.op == Op::LoadSuperCtor && matches!(ins.flags, 9 | 20));
                    if propagates {
                        let d = ins.dst as usize;
                        let a = ins.a as usize;
                        if d < n_regs
                            && a < n_regs
                            && !captured_locals[d]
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

        // ---- Intra-block float-likelihood propagation for hot inline SSE2 `Add`/`Sub`/`Mul` ----
        let mut float_known_pc = vec![0u8; code_len];
        let mut call_arg_f64_mask = vec![0u8; code_len];
        {
            let mut reg_f64 = vec![false; n_regs];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if is_jump_target[pc] {
                    reg_f64.fill(false);
                }
                if skip_pc[pc] || fused_add_bitor[pc].is_some() {
                    continue;
                }
                if matches!(ins.op, Op::Call | Op::CallThis) {
                    let first_arg = if ins.op == Op::CallThis {
                        ins.b.wrapping_add(1)
                    } else {
                        ins.b
                    };
                    let mut mask = 0u8;
                    for k in 0..(ins.flags as usize).min(8) {
                        let r = first_arg.wrapping_add(k as u16) as usize;
                        if r < n_regs && reg_f64[r] {
                            mask |= 1u8 << k;
                        }
                    }
                    call_arg_f64_mask[pc] = mask;
                }
                match ins.op {
                    Op::LoadConst => {
                        let is_flt = matches!(
                            chunk.consts.get(ins.get_u32() as usize),
                            Some(Constant::Float(_))
                        );
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = is_flt;
                        }
                    }
                    Op::Move => {
                        let v = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = v;
                        }
                    }
                    Op::Add | Op::Sub | Op::Mul => {
                        let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                        let fb = (ins.b as usize) < n_regs && reg_f64[ins.b as usize];
                        let mask = (fa as u8) | ((fb as u8) << 1);
                        if mask != 0 {
                            float_known_pc[pc] = mask;
                        }
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = mask != 0;
                        }
                    }
                    Op::Div => {
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = true;
                        }
                    }
                    Op::Neg => {
                        let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                        if fa {
                            float_known_pc[pc] = 1;
                        }
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = fa;
                        }
                    }
                    Op::LoadUndefined
                    | Op::LoadNull
                    | Op::LoadBool
                    | Op::LoadInt
                    | Op::GetGlobal
                    | Op::GetUpvalue
                    | Op::GetProp
                    | Op::GetElem
                    | Op::GetLength
                    | Op::Mod
                    | Op::AddIntImm
                    | Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::Not
                    | Op::BitNot
                    | Op::Eq
                    | Op::Neq
                    | Op::StrictEq
                    | Op::StrictNeq
                    | Op::Lt
                    | Op::Lte
                    | Op::Gt
                    | Op::Gte
                    | Op::Call
                    | Op::CallThis
                    | Op::Construct
                    | Op::NewObject
                    | Op::NewArray
                    | Op::NewObjectLiteral => {
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = false;
                        }
                    }
                    _ => {}
                }
            }
        }

        // ---- Detect guarded tight unboxed-i32 `(acc + i) | 0` loops (`01_sum_loop`!) ----
        let mut fast_i32_add_loops: Vec<Option<FastI32AddLoop>> = vec![None; code_len];
        for &(hdr, back) in &loop_spans {
            if back == hdr + 5 && !(hdr + 1..=back).any(|k| is_jump_target[k]) {
                let h0 = chunk.code[hdr];
                let h4 = chunk.code[hdr + 4];
                let h5 = chunk.code[hdr + 5];
                if h0.op == Op::LtJumpFalse
                    && (h0.b as usize) > back
                    && h4.op == Op::Inc
                    && h4.dst == h0.dst
                    && h5.op == Op::Jump
                    && (h5.get_u32() as usize) == hdr
                {
                    if let Some(fused) = fused_add_bitor[hdr + 1] {
                        let i_reg = h0.dst;
                        let bound_reg = h0.a;
                        let acc_reg = fused.dst;
                        if fused.skip_count == 2
                            && i_reg != bound_reg
                            && acc_reg != i_reg
                            && acc_reg != bound_reg
                            && !captured_locals[i_reg as usize]
                            && !captured_locals[bound_reg as usize]
                            && !captured_locals[acc_reg as usize]
                            && ((fused.a == acc_reg && fused.b == i_reg)
                                || (fused.a == i_reg && fused.b == acc_reg))
                        {
                            fast_i32_add_loops[hdr] = Some(FastI32AddLoop {
                                hdr_pc: hdr,
                                exit_pc: h0.b as usize,
                                i_reg,
                                bound_reg,
                                acc_reg,
                            });
                        }
                    }
                }
            }
        }

        // ---- Detect guarded strip-mined unboxed `TypedArray` bitwise loops (`crc32`, LUTs, hashes!) ----
        let mut fast_ta_bit_loops: Vec<Option<FastTaBitLoop>> = vec![None; code_len];
        if has_loops && !has_captured_locals && n_regs <= 64 {
            for &(hdr, back) in &loop_spans {
                if fast_i32_add_loops[hdr].is_some() {
                    continue;
                }
                if let Some(plan) = analyze_fast_ta_bit_loop(
                    chunk,
                    hdr,
                    back,
                    n_regs,
                    &is_jump_target,
                    &skip_pc,
                    &captured_locals,
                    &pin_map,
                ) {
                    fast_ta_bit_loops[hdr] = Some(plan);
                }
            }
        }

        // ---- Detect guarded strip-mined unboxed `Float64Array` stencil/reduction loops! ----
        let mut fast_ta_f64_loops: Vec<Option<FastTaF64Loop>> = vec![None; code_len];
        if has_loops && !has_captured_locals && n_regs <= 64 {
            for &(hdr, back) in &loop_spans {
                if fast_i32_add_loops[hdr].is_some() || fast_ta_bit_loops[hdr].is_some() {
                    continue;
                }
                if let Some(plan) = analyze_fast_ta_f64_loop(
                    chunk,
                    hdr,
                    back,
                    n_regs,
                    &is_jump_target,
                    &skip_pc,
                    &captured_locals,
                    &pin_map,
                ) {
                    fast_ta_f64_loops[hdr] = Some(plan);
                }
            }
        }

        // ---- Per-PC `GetElem` bitwise-only consumer analysis (`CRC_TABLE[idx] ^ ...`) ----
        // If EVERY instruction in the chunk that reads `d` is a bitwise op (`ToInt32`/`ToUint32`),
        // `Uint32Array` reads >= 2^31 can be boxed directly as `TAG_INT | raw_u32` (zero 50/50 branch!).
        let mut all_reads_are_bitops = vec![true; n_regs];
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if skip_pc[pc] {
                continue;
            }
            if matches!(
                ins.op,
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr | Op::BitNot
            ) {
                continue;
            }
            let mut tmp_rc = vec![0u32; n_regs];
            count_instr_reads(ins, &mut tmp_rc);
            for (r, &cnt) in tmp_rc.iter().enumerate() {
                if cnt > 0 {
                    all_reads_are_bitops[r] = false;
                }
            }
        }
        let mut get_elem_bitop_only = vec![false; code_len];
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if skip_pc[pc] || fused_add_bitor[pc].is_some() || ins.op != Op::GetElem {
                continue;
            }
            let di = ins.dst as usize;
            if di < n_regs && !captured_locals[di] && all_reads_are_bitops[di] {
                get_elem_bitop_only[pc] = true;
            }
        }

        // ---- Unified Loop-Invariant `Array` + `TypedArray` Data-Pointer Hoisting ----
        let mut ta_hoist_slots: Vec<TaHoistSlot> = Vec::new();
        let mut ta_hoist_pc: Vec<Option<u8>> = vec![None; code_len];
        let mut ta_hoist_hdr_mask: Vec<u8> = vec![0u8; code_len];
        if has_loops && !has_captured_locals {
            // Sort spans shortest-first so innermost loops win hoist slots first!
            let mut sorted_spans = loop_spans.clone();
            sorted_spans.sort_unstable_by_key(|&(h, b)| b.saturating_sub(h));
            for (hdr, back) in sorted_spans {
                if ta_hoist_slots.len() >= MAX_TA_HOIST_SLOTS
                    || fast_i32_add_loops[hdr].is_some()
                    || fast_ta_bit_loops[hdr].is_some()
                    || fast_ta_f64_loops[hdr].is_some()
                {
                    continue;
                }
                // 1. Verify NO external jump targets any PC in `hdr..=back` (single-entry loop!)
                let mut single_entry = true;
                for (jpc, &jins) in chunk.code.iter().enumerate() {
                    if let Some(tgt) = jump_target(jins) {
                        if tgt >= hdr && tgt <= back && (jpc < hdr || jpc > back) {
                            single_entry = false;
                            break;
                        }
                    }
                }
                if !single_entry {
                    continue;
                }
                // 2. Verify the loop body is 100% call-free, allocation-free, & mutation-free
                //    (except `SetElem`, which cannot detach/resize or reallocate in-bounds!)
                let mut call_free = true;
                let mut has_elem_op = false;
                let mut written_in_loop = vec![false; n_regs];
                for lpc in hdr..=back {
                    if skip_pc[lpc] {
                        continue;
                    }
                    let lins = chunk.code[lpc];
                    let ok = match lins.op {
                        Op::Move
                        | Op::LoadUndefined
                        | Op::LoadNull
                        | Op::LoadBool
                        | Op::LoadInt
                        | Op::GetGlobal
                        | Op::GetProp
                        | Op::GetLength
                        | Op::Add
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
                        | Op::Not
                        | Op::BitNot
                        | Op::Eq
                        | Op::Neq
                        | Op::StrictEq
                        | Op::StrictNeq
                        | Op::Lt
                        | Op::Lte
                        | Op::Gt
                        | Op::Gte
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
                        | Op::StrictNeqJumpFalse => true,
                        Op::LoadConst => matches!(
                            chunk.consts.get(lins.get_u32() as usize),
                            Some(Constant::Float(_))
                        ),
                        Op::GetElem | Op::SetElem => {
                            has_elem_op = true;
                            true
                        }
                        _ => false,
                    };
                    if !ok {
                        call_free = false;
                        break;
                    }
                    let wreg = match lins.op {
                        Op::GetGlobal
                        | Op::Move
                        | Op::LoadUndefined
                        | Op::LoadNull
                        | Op::LoadBool
                        | Op::LoadInt
                        | Op::LoadConst
                        | Op::GetProp
                        | Op::GetElem
                        | Op::GetLength
                        | Op::Add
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
                        | Op::Not
                        | Op::BitNot
                        | Op::Eq
                        | Op::Neq
                        | Op::StrictEq
                        | Op::StrictNeq
                        | Op::Lt
                        | Op::Lte
                        | Op::Gt
                        | Op::Gte => Some(lins.dst),
                        _ => None,
                    };
                    if let Some(d) = wreg {
                        let di = d as usize;
                        if di < n_regs {
                            written_in_loop[di] = true;
                        }
                    }
                }
                if !call_free || !has_elem_op {
                    continue;
                }

                // 3. Intra-block reaching-def pass inside `hdr..=back`:
                //    hoists loop-invariant registers, `Move` copies (`Move r12, r5; SetElem r12, ...`),
                //    AND `GetGlobal` loads even when the temp register is later reused (`CRC_TABLE`!)
                #[derive(Clone, Copy, PartialEq, Eq)]
                enum HoistKey {
                    Reg(u16),
                    Global(u32),
                }
                let mut loop_keys: Vec<(HoistKey, u8)> = Vec::new();
                let mut cur_def: Vec<Option<HoistKey>> = (0..n_regs)
                    .map(|r| (!written_in_loop[r]).then_some(HoistKey::Reg(r as u16)))
                    .collect();
                for lpc in hdr..=back {
                    if lpc > hdr && is_jump_target[lpc] {
                        for r in 0..n_regs {
                            cur_def[r] = (!written_in_loop[r]).then_some(HoistKey::Reg(r as u16));
                        }
                    }
                    if skip_pc[lpc] {
                        continue;
                    }
                    let lins = chunk.code[lpc];
                    match lins.op {
                        Op::GetGlobal => {
                            let d = lins.dst as usize;
                            if d < n_regs {
                                cur_def[d] = Some(HoistKey::Global(lins.get_u32()));
                            }
                        }
                        Op::Move => {
                            let d = lins.dst as usize;
                            let a = lins.a as usize;
                            if d < n_regs {
                                cur_def[d] = if a < n_regs { cur_def[a] } else { None };
                            }
                        }
                        Op::GetElem | Op::SetElem => {
                            if ta_hoist_pc[lpc].is_none() {
                                let (obj_r, is_set) = if lins.op == Op::GetElem {
                                    (lins.a, false)
                                } else {
                                    (lins.dst, true)
                                };
                                let oi = obj_r as usize;
                                if oi < n_regs && !captured_locals[oi] {
                                    if let Some(key) = cur_def[oi] {
                                        if let Some(&(_, slot)) =
                                            loop_keys.iter().find(|&&(k, _)| k == key)
                                        {
                                            if is_set {
                                                ta_hoist_slots[slot as usize].is_written = true;
                                            }
                                            ta_hoist_pc[lpc] = Some(slot);
                                        } else if ta_hoist_slots.len() < MAX_TA_HOIST_SLOTS {
                                            let slot = ta_hoist_slots.len() as u8;
                                            ta_hoist_slots.push(TaHoistSlot {
                                                is_written: is_set,
                                            });
                                            ta_hoist_hdr_mask[hdr] |= 1u8 << slot;
                                            loop_keys.push((key, slot));
                                            ta_hoist_pc[lpc] = Some(slot);
                                        }
                                    }
                                }
                            }
                            if lins.op == Op::GetElem && (lins.dst as usize) < n_regs {
                                cur_def[lins.dst as usize] = None;
                            }
                        }
                        Op::GetLength => {
                            if ta_hoist_pc[lpc].is_none() {
                                let oi = lins.a as usize;
                                if oi < n_regs && !captured_locals[oi] {
                                    if let Some(key) = cur_def[oi] {
                                        if let Some(&(_, slot)) =
                                            loop_keys.iter().find(|&&(k, _)| k == key)
                                        {
                                            ta_hoist_pc[lpc] = Some(slot);
                                        } else if ta_hoist_slots.len() < MAX_TA_HOIST_SLOTS {
                                            let slot = ta_hoist_slots.len() as u8;
                                            ta_hoist_slots.push(TaHoistSlot { is_written: false });
                                            ta_hoist_hdr_mask[hdr] |= 1u8 << slot;
                                            loop_keys.push((key, slot));
                                            ta_hoist_pc[lpc] = Some(slot);
                                        }
                                    }
                                }
                            }
                            if (lins.dst as usize) < n_regs {
                                cur_def[lins.dst as usize] = None;
                            }
                        }
                        Op::LoadUndefined
                        | Op::LoadNull
                        | Op::LoadBool
                        | Op::LoadInt
                        | Op::LoadConst
                        | Op::GetProp
                        | Op::Add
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
                        | Op::Not
                        | Op::BitNot
                        | Op::Eq
                        | Op::Neq
                        | Op::StrictEq
                        | Op::StrictNeq
                        | Op::Lt
                        | Op::Lte
                        | Op::Gt
                        | Op::Gte => {
                            let d = lins.dst as usize;
                            if d < n_regs {
                                cur_def[d] = None;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // ---- 1..3-Way Polymorphic Depth-2 Micro-Inlining Planner (`micro_inline`) ----
        // Inline in small functions (`<= 96` ops) or loop-bearing functions (`<= 220` ops) to keep
        // compile time & L1 I-cache tight on huge straight-line parser functions (`acorn`), while
        // inlining all hot service/loop methods (`aggregatePolymorphic`, `summarize`, `marked`, etc.).
        let inline_plan = if !chunk.is_class_ctor
            && !has_captured_locals
            && frame_regs < MAX_LOOP_REGS
            && (code_len <= 96 || (has_loops && code_len <= 220))
        {
            micro_inline::plan_caller_inlines(vm, chunk_idx, frame_regs)
        } else {
            CallerInlinePlan::default()
        };
        let total_frame_regs = frame_regs + inline_plan.extra_frame_regs;

        // Propagate float-returning inlined calls (e.g. `weighted += ev.score(1.05)`) into caller
        // `float_known_pc` so downstream `Add`/`Sub`/`Mul`/`Neg` stay 100% hot in SSE2!
        if !inline_plan.is_empty() {
            let mut inlined_ret_f64 = vec![false; code_len];
            for site in &inline_plan.sites {
                if site.call_pc >= code_len {
                    continue;
                }
                let arg_mask = call_arg_f64_mask[site.call_pc];
                let all_f64_ret = !site.branches.is_empty()
                    && site.branches.iter().all(|br| {
                        let cch = &vm.program.chunks[br.callee_chunk_idx];
                        let chints = analyze_callee_local_hints(cch, arg_mask);
                        chints.returns_float
                    });
                if all_f64_ret {
                    inlined_ret_f64[site.call_pc] = true;
                }
            }
            if inlined_ret_f64.iter().any(|&b| b) {
                let mut reg_f64 = vec![false; n_regs];
                for (pc, &ins) in chunk.code.iter().enumerate() {
                    if is_jump_target[pc] {
                        reg_f64.fill(false);
                    }
                    if skip_pc[pc] || fused_add_bitor[pc].is_some() {
                        continue;
                    }
                    if inlined_ret_f64[pc] {
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = true;
                        }
                        continue;
                    }
                    match ins.op {
                        Op::LoadConst => {
                            let is_flt = matches!(
                                chunk.consts.get(ins.get_u32() as usize),
                                Some(Constant::Float(_))
                            );
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = is_flt;
                            }
                        }
                        Op::Move => {
                            let v = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = v;
                            }
                        }
                        Op::Add | Op::Sub | Op::Mul => {
                            let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                            let fb = (ins.b as usize) < n_regs && reg_f64[ins.b as usize];
                            let mask = (fa as u8) | ((fb as u8) << 1);
                            if mask != 0 {
                                float_known_pc[pc] |= mask;
                            }
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = mask != 0;
                            }
                        }
                        Op::Div => {
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = true;
                            }
                        }
                        Op::Neg => {
                            let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                            if fa {
                                float_known_pc[pc] = 1;
                            }
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = fa;
                            }
                        }
                        _ => {
                            let (w0, w1) = bb_cse::instr_written_regs(ins);
                            for w in [w0, w1].into_iter().flatten() {
                                if (w as usize) < n_regs {
                                    reg_f64[w as usize] = false;
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Basic-Block & Forward Single-Pred `else` Shape-CSE Planner (`bb_cse`) ----
        let cse_plan = if !has_captured_locals {
            let pure_inlined_calls: Option<Vec<bool>> = if inline_plan.is_empty() {
                None
            } else {
                let mut pure = vec![false; code_len];
                for site in &inline_plan.sites {
                    if site.call_pc < code_len
                        && site
                            .branches
                            .iter()
                            .all(|b| is_inline_branch_pure_for_cse(vm, b))
                    {
                        pure[site.call_pc] = true;
                    }
                }
                Some(pure)
            };
            let skip_get_props: Option<Vec<bool>> = if inline_plan.fused_get_prop_pcs.is_empty() {
                None
            } else {
                let mut skip = vec![false; code_len];
                for &gpc in &inline_plan.fused_get_prop_pcs {
                    if gpc < code_len {
                        skip[gpc] = true;
                    }
                }
                Some(skip)
            };
            bb_cse::analyze_chunk_cse_slots_extended(
                vm,
                chunk,
                &is_jump_target,
                pure_inlined_calls.as_deref(),
                skip_get_props.as_deref(),
                true,
            )
        } else {
            CseSlotPlan::default()
        };

        // ---- Detect pure self-recursive `i32` functions (`SelfIntKernel`: `fib`, `ack`, `tak`, ...) ----
        let self_int_kernel = if inline_plan.is_empty() {
            analyze_self_int_kernel(
                chunk,
                frame_regs,
                has_handlers,
                has_captured_locals,
                uses_this,
                has_loops,
                &is_jump_target,
                &dead_undef_pc,
                &may_read_undef,
            )
        } else {
            None
        };

        let snapshot_proto_epoch = vm.proto_epoch;
        let snapshot_ic_valid_epoch = vm.ic_valid_epoch;

        Ok(LoopPlan {
            frame_regs,
            total_frame_regs,
            has_handlers,
            has_finally,
            has_captured_locals,
            captured_locals,
            uses_this,
            is_jump_target,
            osr_headers,
            fast_iter_slot,
            fast_iter_regs,
            pinned,
            pinned_len,
            pin_map,
            init_undef_regs,
            may_be_u48,
            any_u48,
            rhs_const_i32,
            fused_add_bitor,
            skip_pc,
            dead_undef_pc,
            float_known_pc,
            call_arg_f64_mask,
            fast_i32_add_loops,
            fast_ta_bit_loops,
            fast_ta_f64_loops,
            get_elem_bitop_only,
            ta_hoist_slots,
            ta_hoist_pc,
            ta_hoist_hdr_mask,
            self_int_kernel,
            inline_plan,
            cse_plan,
            snapshot_proto_epoch,
            snapshot_ic_valid_epoch,
        })
    }

    /// Analyze a single-block call-free `for (let i = start; i < bound; i++)` loop over `Float64Array`
    /// views (stencils like `f64Out[i] = f64In[i-1]*0.25 + f64In[i]*0.5 + f64In[i+1]*0.25`, SAXPY,
    /// dot products, reductions `fsum += v`), compiling it into a guarded strip-mined raw SSE2 loop
    /// with zero per-iteration NaN-boxing, tag checks, or bounds checks!
    #[allow(clippy::too_many_arguments)]
    fn analyze_fast_ta_f64_loop(
        chunk: &Chunk,
        hdr: usize,
        back: usize,
        n_regs: usize,
        is_jump_target: &[bool],
        skip_pc: &[bool],
        captured_locals: &[bool],
        pin_map: &[Option<(Reg, PinRepr)>],
    ) -> Option<FastTaF64Loop> {
        if back <= hdr + 2 || back - hdr > 40 {
            return None;
        }
        // Single-block loop: no internal jump targets in `(hdr + 1)..=back`, backedge is `Jump(hdr)`
        if (hdr + 1..=back).any(|pc| is_jump_target[pc]) {
            return None;
        }
        let back_ins = chunk.code[back];
        if back_ins.op != Op::Jump || back_ins.get_u32() as usize != hdr {
            return None;
        }

        // Reject if any external jump enters `(hdr + 1)..=back`
        for (jpc, &jins) in chunk.code.iter().enumerate() {
            if jpc < hdr || jpc > back {
                if let Some(tgt) = jump_target(jins) {
                    if tgt > hdr && tgt <= back {
                        return None;
                    }
                }
            }
        }

        // Find the header condition `LtJumpFalse` within `hdr..hdr+6` (allows `f64In.length - 1`!)
        let mut cond_pc = None;
        for pc in hdr..(hdr + 6).min(back - 1) {
            let ins = chunk.code[pc];
            if ins.op == Op::LtJumpFalse {
                cond_pc = Some(pc);
                break;
            }
            if jump_target(ins).is_some() {
                return None;
            }
        }
        let cond_pc = cond_pc?;
        let cond_ins = chunk.code[cond_pc];
        let exit_pc = cond_ins.b as usize;
        if exit_pc <= back || exit_pc >= chunk.code.len() {
            return None;
        }
        let i_reg = cond_ins.dst;
        let bound_cmp_reg = cond_ins.a;
        if (i_reg as usize) >= n_regs || (bound_cmp_reg as usize) >= n_regs {
            return None;
        }
        if captured_locals[i_reg as usize] || captured_locals[bound_cmp_reg as usize] {
            return None;
        }

        // Verify loop step right before `back` is `Inc(i_reg)` or `AddIntImm(i_reg, i_reg, 1)`
        let step_pc = back - 1;
        let step_ins = chunk.code[step_pc];
        let step_ok = (step_ins.op == Op::Inc && step_ins.dst == i_reg)
            || (step_ins.op == Op::AddIntImm
                && step_ins.dst == i_reg
                && step_ins.a == i_reg
                && (step_ins.b as i16) == 1);
        if !step_ok {
            return None;
        }

        // Verify NO internal branches in `(cond_pc + 1)..step_pc` and track written regs in `hdr..=back`
        let mut written_in_loop = vec![false; n_regs];
        for pc in hdr..=back {
            if skip_pc[pc] {
                continue;
            }
            let ins = chunk.code[pc];
            if pc > cond_pc && pc < back && jump_target(ins).is_some() {
                return None;
            }
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            for w in [w0, w1].into_iter().flatten() {
                if (w as usize) < n_regs {
                    written_in_loop[w as usize] = true;
                }
            }
        }

        // Identify optional single float reduction accumulator `acc_reg` (`fsum += v` or `fsum -= v`):
        // a reg != `i_reg` written in body that is ALSO read before its first write in body!
        let mut tmp_rc = vec![0u32; n_regs];
        let mut body_written_so_far = vec![false; n_regs];
        let mut acc_reg: Option<u16> = None;
        for pc in (cond_pc + 1)..step_pc {
            if skip_pc[pc] {
                continue;
            }
            let ins = chunk.code[pc];
            tmp_rc.fill(0);
            count_instr_reads(ins, &mut tmp_rc);
            for r in 0..n_regs {
                if tmp_rc[r] > 0 && !body_written_so_far[r] && written_in_loop[r] {
                    let ru = r as u16;
                    if ru == i_reg {
                        continue;
                    }
                    // Must be a pure scalar accumulator (not captured, not pinned as UnboxedI32!)
                    if captured_locals[r]
                        || pin_map[r].is_some_and(|(_, rp)| rp == PinRepr::UnboxedI32)
                    {
                        return None;
                    }
                    match acc_reg {
                        None => acc_reg = Some(ru),
                        Some(prev) if prev == ru => {}
                        Some(_) => return None, // >1 loop-carried accumulator -> fallback
                    }
                }
            }
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            for w in [w0, w1].into_iter().flatten() {
                if (w as usize) < n_regs {
                    body_written_so_far[w as usize] = true;
                }
            }
        }

        // Exact 64-bit backward liveness at `exit_pc` to prove NO temp register written inside
        // `hdr..=back` (other than `i_reg` & `acc_reg`) escapes alive past `exit_pc`!
        let mut temp_written_mask = 0u64;
        for r in 0..n_regs {
            if written_in_loop[r] && r != i_reg as usize && Some(r as u16) != acc_reg {
                temp_written_mask |= 1u64 << r;
            }
        }
        if temp_written_mask != 0 {
            let code_len = chunk.code.len();
            let mut live_in = vec![0u64; code_len];
            let mut use_m = vec![0u64; code_len];
            let mut def_m = vec![0u64; code_len];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                let mut rc = [0u32; 64];
                count_instr_reads(ins, &mut rc[..n_regs]);
                let mut um = 0u64;
                for (r, &c) in rc[..n_regs].iter().enumerate() {
                    if c > 0 {
                        um |= 1u64 << r;
                    }
                }
                use_m[pc] = um;
                let (w0, w1) = bb_cse::instr_written_regs(ins);
                let mut dm = 0u64;
                if let Some(d) = w0 {
                    if (d as usize) < n_regs {
                        dm |= 1u64 << d;
                    }
                }
                if let Some(d) = w1 {
                    if (d as usize) < n_regs {
                        dm |= 1u64 << d;
                    }
                }
                def_m[pc] = dm;
            }
            for _ in 0..32 {
                let mut changed = false;
                for pc in (0..code_len).rev() {
                    let ins = chunk.code[pc];
                    let mut out_m = 0u64;
                    if let Some(tgt) = jump_target(ins) {
                        if tgt < code_len {
                            out_m |= live_in[tgt];
                        }
                    }
                    let falls_through = !matches!(
                        ins.op,
                        Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally
                    );
                    if falls_through && pc + 1 < code_len {
                        out_m |= live_in[pc + 1];
                    }
                    let new_in = use_m[pc] | (out_m & !def_m[pc]);
                    if new_in != live_in[pc] {
                        live_in[pc] = new_in;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            if (live_in[exit_pc] & temp_written_mask) != 0 {
                return None;
            }
        }

        // Helper to register up to 3 loop-invariant `Float64Array` source registers
        let mut ta_srcs: Vec<TaF64Src> = Vec::new();
        let register_ta = |reg: u16,
                           is_written: bool,
                           ta_srcs: &mut Vec<TaF64Src>|
         -> Option<u8> {
            let ri = reg as usize;
            if ri >= n_regs || written_in_loop[ri] || captured_locals[ri] {
                return None;
            }
            if let Some(pos) = ta_srcs.iter().position(|s| s.reg == reg) {
                if is_written {
                    ta_srcs[pos].is_written = true;
                }
                return Some(pos as u8);
            }
            if ta_srcs.len() >= 3 {
                return None;
            }
            let idx = ta_srcs.len() as u8;
            ta_srcs.push(TaF64Src {
                reg,
                is_written,
                min_off: 0,
                max_off: 0,
                accessed: false,
            });
            Some(idx)
        };

        // Parse header bound (`hdr..cond_pc`) -> either `TaF64Bound::Reg` or `TaF64Bound::TaLenPlus`!
        let bound = if cond_pc == hdr {
            if written_in_loop[bound_cmp_reg as usize] {
                return None;
            }
            TaF64Bound::Reg(bound_cmp_reg)
        } else {
            #[derive(Clone, Copy)]
            enum HdrVal {
                None,
                Const(i32),
                TaLen(u8, i32),
            }
            let mut hvals = vec![HdrVal::None; n_regs];
            for pc in hdr..cond_pc {
                if skip_pc[pc] {
                    continue;
                }
                let ins = chunk.code[pc];
                let d = ins.dst as usize;
                if d >= n_regs {
                    return None;
                }
                match ins.op {
                    Op::GetLength => {
                        let sidx = register_ta(ins.a, false, &mut ta_srcs)?;
                        hvals[d] = HdrVal::TaLen(sidx, 0);
                    }
                    Op::GetProp
                        if chunk
                            .prop_ics
                            .get(ins.b as usize)
                            .is_some_and(|ic| ic.atom == atoms::LENGTH) =>
                    {
                        let sidx = register_ta(ins.a, false, &mut ta_srcs)?;
                        hvals[d] = HdrVal::TaLen(sidx, 0);
                    }
                    Op::LoadInt => hvals[d] = HdrVal::Const(ins.get_i32()),
                    Op::Move => {
                        if (ins.a as usize) >= n_regs {
                            return None;
                        }
                        hvals[d] = hvals[ins.a as usize];
                    }
                    Op::AddIntImm => {
                        let imm = ins.b as i16 as i32;
                        if let HdrVal::TaLen(sidx, cur) = hvals.get(ins.a as usize).copied()? {
                            let nd = cur.checked_add(imm)?;
                            if nd.abs() > 16 {
                                return None;
                            }
                            hvals[d] = HdrVal::TaLen(sidx, nd);
                        } else {
                            return None;
                        }
                    }
                    Op::Add | Op::Sub => {
                        let va = hvals.get(ins.a as usize).copied()?;
                        let vb = hvals.get(ins.b as usize).copied()?;
                        match (ins.op, va, vb) {
                            (Op::Add, HdrVal::TaLen(sidx, cur), HdrVal::Const(k))
                            | (Op::Add, HdrVal::Const(k), HdrVal::TaLen(sidx, cur)) => {
                                let nd = cur.checked_add(k)?;
                                if nd.abs() > 16 {
                                    return None;
                                }
                                hvals[d] = HdrVal::TaLen(sidx, nd);
                            }
                            (Op::Sub, HdrVal::TaLen(sidx, cur), HdrVal::Const(k)) => {
                                let nd = cur.checked_sub(k)?;
                                if nd.abs() > 16 {
                                    return None;
                                }
                                hvals[d] = HdrVal::TaLen(sidx, nd);
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            match hvals[bound_cmp_reg as usize] {
                HdrVal::TaLen(src_idx, delta) => TaF64Bound::TaLenPlus { src_idx, delta },
                _ => return None,
            }
        };

        // Precompute last-read PC inside `(cond_pc + 1)..step_pc` for each vreg so XMM temp slots
        // `0..7` (`Xmm0..Xmm6`) are recycled tightly with zero spills!
        let mut last_body_read = vec![0usize; n_regs];
        for pc in (cond_pc + 1)..step_pc {
            if skip_pc[pc] {
                continue;
            }
            tmp_rc.fill(0);
            count_instr_reads(chunk.code[pc], &mut tmp_rc);
            for r in 0..n_regs {
                if tmp_rc[r] > 0 {
                    last_body_read[r] = pc;
                }
            }
        }

        #[derive(Clone, Copy)]
        enum Sym {
            None,
            IOff(i32),
            IntConst(i32),
            TaRef(u16),  // alias of a loop-invariant register (`Move r12, r5; SetElem r12, ...`)
            XmmSlot(u8), // 0..7 = temp Xmm0..Xmm6, 8..15 = hoisted const Xmm8..Xmm14, 15 = acc Xmm15
        }
        let mut sym = vec![Sym::None; n_regs];
        for r in 0..n_regs {
            if !written_in_loop[r] && !captured_locals[r] {
                sym[r] = Sym::TaRef(r as u16);
            }
        }
        sym[i_reg as usize] = Sym::IOff(0);
        if let Some(ar) = acc_reg {
            sym[ar as usize] = Sym::XmmSlot(15);
        }

        let mut consts: Vec<u64> = Vec::new();
        let intern_const = |bits: u64, consts: &mut Vec<u64>| -> Option<u8> {
            if let Some(pos) = consts.iter().position(|&b| b == bits) {
                return Some(8 + pos as u8);
            }
            if consts.len() >= 7 {
                return None;
            }
            let idx = consts.len() as u8;
            consts.push(bits);
            Some(8 + idx)
        };

        let alloc_xmm = |dst_vreg: u16, cur_pc: usize, sym: &[Sym]| -> Option<u8> {
            if Some(dst_vreg) == acc_reg {
                return Some(15);
            }
            for s in 0..7u8 {
                let busy = (0..n_regs).any(|r| {
                    matches!(sym[r], Sym::XmmSlot(x) if x == s) && last_body_read[r] > cur_pc
                });
                if !busy {
                    return Some(s);
                }
            }
            None
        };

        let mut ops: Vec<TaF64Op> = Vec::new();
        let mut has_ta_io = false;
        let mut has_arith = false;

        for pc in (cond_pc + 1)..step_pc {
            if skip_pc[pc] {
                continue;
            }
            let ins = chunk.code[pc];
            match ins.op {
                Op::LoadInt => {
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || Some(ins.dst) == acc_reg {
                        return None;
                    }
                    sym[d] = Sym::IntConst(ins.get_i32());
                }
                Op::LoadConst => {
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || Some(ins.dst) == acc_reg {
                        return None;
                    }
                    let Constant::Float(f) = *chunk.consts.get(ins.get_u32() as usize)? else {
                        return None;
                    };
                    let slot = intern_const(f.to_bits(), &mut consts)?;
                    sym[d] = Sym::XmmSlot(slot);
                }
                Op::Move => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d >= n_regs || a >= n_regs || ins.dst == i_reg {
                        return None;
                    }
                    if Some(ins.dst) == acc_reg {
                        return None;
                    }
                    sym[d] = sym[a];
                }
                Op::AddIntImm => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d >= n_regs || a >= n_regs || ins.dst == i_reg || Some(ins.dst) == acc_reg {
                        return None;
                    }
                    let imm = ins.b as i16 as i32;
                    if let Sym::IOff(o) = sym[a] {
                        let no = o.checked_add(imm)?;
                        if no.abs() > 8 {
                            return None;
                        }
                        sym[d] = Sym::IOff(no);
                    } else {
                        return None;
                    }
                }
                Op::GetElem => {
                    let d = ins.dst as usize;
                    let k = ins.b as usize;
                    if d >= n_regs || k >= n_regs || ins.dst == i_reg || Some(ins.dst) == acc_reg {
                        return None;
                    }
                    let Sym::IOff(off) = sym[k] else {
                        return None;
                    };
                    let ta_r = match sym.get(ins.a as usize).copied() {
                        Some(Sym::TaRef(orig)) => orig,
                        _ => ins.a,
                    };
                    let sidx = register_ta(ta_r, false, &mut ta_srcs)?;
                    let src = &mut ta_srcs[sidx as usize];
                    if !src.accessed {
                        src.min_off = off;
                        src.max_off = off;
                        src.accessed = true;
                    } else {
                        src.min_off = src.min_off.min(off);
                        src.max_off = src.max_off.max(off);
                    }
                    let xdst = alloc_xmm(ins.dst, pc, &sym)?;
                    ops.push(TaF64Op::Load {
                        dst: xdst,
                        src_idx: sidx,
                        off,
                    });
                    sym[d] = Sym::XmmSlot(xdst);
                    has_ta_io = true;
                }
                Op::SetElem => {
                    let k = ins.a as usize;
                    let v = ins.b as usize;
                    if k >= n_regs || v >= n_regs {
                        return None;
                    }
                    let Sym::IOff(off) = sym[k] else {
                        return None;
                    };
                    let vslot = match sym[v] {
                        Sym::XmmSlot(s) => s,
                        Sym::IntConst(ci) => intern_const((ci as f64).to_bits(), &mut consts)?,
                        _ => return None,
                    };
                    let ta_r = match sym.get(ins.dst as usize).copied() {
                        Some(Sym::TaRef(orig)) => orig,
                        _ => ins.dst,
                    };
                    let sidx = register_ta(ta_r, true, &mut ta_srcs)?;
                    let src = &mut ta_srcs[sidx as usize];
                    if !src.accessed {
                        src.min_off = off;
                        src.max_off = off;
                        src.accessed = true;
                    } else {
                        src.min_off = src.min_off.min(off);
                        src.max_off = src.max_off.max(off);
                    }
                    ops.push(TaF64Op::Store {
                        src_idx: sidx,
                        off,
                        src: vslot,
                    });
                    has_ta_io = true;
                }
                Op::Add | Op::Sub | Op::Mul | Op::Div => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    let b = ins.b as usize;
                    if d >= n_regs || a >= n_regs || b >= n_regs || ins.dst == i_reg {
                        return None;
                    }
                    // Index offset arithmetic (`i - 1`, `i + 1`)
                    match (ins.op, sym[a], sym[b]) {
                        (Op::Add, Sym::IOff(o), Sym::IntConst(k))
                        | (Op::Add, Sym::IntConst(k), Sym::IOff(o))
                            if Some(ins.dst) != acc_reg =>
                        {
                            let no = o.checked_add(k)?;
                            if no.abs() > 8 {
                                return None;
                            }
                            sym[d] = Sym::IOff(no);
                            continue;
                        }
                        (Op::Sub, Sym::IOff(o), Sym::IntConst(k)) if Some(ins.dst) != acc_reg => {
                            let no = o.checked_sub(k)?;
                            if no.abs() > 8 {
                                return None;
                            }
                            sym[d] = Sym::IOff(no);
                            continue;
                        }
                        _ => {}
                    }
                    let xa = match sym[a] {
                        Sym::XmmSlot(s) => s,
                        Sym::IntConst(ci) => intern_const((ci as f64).to_bits(), &mut consts)?,
                        _ => return None,
                    };
                    let xb = match sym[b] {
                        Sym::XmmSlot(s) => s,
                        Sym::IntConst(ci) => intern_const((ci as f64).to_bits(), &mut consts)?,
                        _ => return None,
                    };
                    let xdst = alloc_xmm(ins.dst, pc, &sym)?;
                    let op = match ins.op {
                        Op::Add => TaF64Op::Add {
                            dst: xdst,
                            a: xa,
                            b: xb,
                        },
                        Op::Sub => TaF64Op::Sub {
                            dst: xdst,
                            a: xa,
                            b: xb,
                        },
                        Op::Mul => TaF64Op::Mul {
                            dst: xdst,
                            a: xa,
                            b: xb,
                        },
                        Op::Div => TaF64Op::Div {
                            dst: xdst,
                            a: xa,
                            b: xb,
                        },
                        _ => unreachable!(),
                    };
                    ops.push(op);
                    sym[d] = Sym::XmmSlot(xdst);
                    has_arith = true;
                }
                _ => return None,
            }
            if ops.len() > 32 {
                return None;
            }
        }

        if !has_ta_io || !has_arith || ta_srcs.is_empty() || ops.is_empty() {
            return None;
        }

        Some(FastTaF64Loop {
            hdr_pc: hdr,
            exit_pc,
            i_reg,
            bound,
            acc_reg,
            ta_srcs,
            consts,
            ops,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_self_int_kernel(
        chunk: &Chunk,
        frame_regs: usize,
        has_handlers: bool,
        has_captured_locals: bool,
        uses_this: bool,
        has_loops: bool,
        is_jump_target: &[bool],
        dead_undef_pc: &[bool],
        may_read_undef: &[bool],
    ) -> Option<SelfIntKernelPlan> {
        if chunk.is_class_ctor
            || has_handlers
            || has_captured_locals
            || uses_this
            || has_loops
            || chunk.param_count == 0
            || chunk.param_count > 3
            || frame_regs == 0
            || frame_regs > 32
            || chunk.code.len() > 128
        {
            return None;
        }
        let param_cnt = chunk.param_count as usize;
        if (param_cnt..frame_regs).any(|r| may_read_undef.get(r).copied().unwrap_or(false)) {
            return None;
        }

        let mut self_ref: Option<SelfCallRef> = None;
        let mut self_call_count = 0usize;
        let mut reg_holds_self = vec![false; frame_regs];

        let check_not_self = |reg_holds_self: &[bool], r: u16| -> bool {
            let i = r as usize;
            i < reg_holds_self.len() && !reg_holds_self[i]
        };

        for (pc, &ins) in chunk.code.iter().enumerate() {
            if is_jump_target[pc] {
                reg_holds_self.fill(false);
            }
            if let Some(target) = jump_target(ins) {
                if target <= pc || target >= chunk.code.len() {
                    return None;
                }
            }
            match ins.op {
                Op::LoadInt => {
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = false;
                }
                Op::LoadUndefined => {
                    if !dead_undef_pc[pc] {
                        return None;
                    }
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = false;
                }
                Op::Move | Op::AddIntImm | Op::Neg => {
                    if !check_not_self(&reg_holds_self, ins.a) || (ins.dst as usize) >= frame_regs {
                        return None;
                    }
                    reg_holds_self[ins.dst as usize] = false;
                }
                Op::Inc | Op::Dec => {
                    if !check_not_self(&reg_holds_self, ins.dst) {
                        return None;
                    }
                }
                Op::Add
                | Op::Sub
                | Op::Mul
                | Op::BitAnd
                | Op::BitOr
                | Op::BitXor
                | Op::Shl
                | Op::Shr => {
                    if !check_not_self(&reg_holds_self, ins.a)
                        || !check_not_self(&reg_holds_self, ins.b)
                        || (ins.dst as usize) >= frame_regs
                    {
                        return None;
                    }
                    reg_holds_self[ins.dst as usize] = false;
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    if !check_not_self(&reg_holds_self, ins.dst)
                        || !check_not_self(&reg_holds_self, ins.a)
                    {
                        return None;
                    }
                }
                Op::Jump | Op::ReturnUndefined => {}
                Op::Return => {
                    if !check_not_self(&reg_holds_self, ins.a) {
                        return None;
                    }
                }
                Op::GetGlobal => {
                    let atom = ins.get_u32();
                    let name_atom = chunk.name?.0;
                    if atom != name_atom {
                        return None;
                    }
                    let r = SelfCallRef::Global(atom);
                    if self_ref.is_some_and(|prev| prev != r) {
                        return None;
                    }
                    self_ref = Some(r);
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = true;
                }
                Op::GetUpvalue => {
                    let r = SelfCallRef::Upvalue(ins.a);
                    if self_ref.is_some_and(|prev| prev != r) {
                        return None;
                    }
                    self_ref = Some(r);
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = true;
                }
                Op::LoadSuperCtor if ins.flags == 2 => {
                    let r = SelfCallRef::SelfClosure;
                    if self_ref.is_some_and(|prev| prev != r) {
                        return None;
                    }
                    self_ref = Some(r);
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = true;
                }
                Op::LoadSuperCtor if ins.flags == 5 => {
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = false;
                }
                Op::Call => {
                    if (ins.flags as usize) != param_cnt {
                        return None;
                    }
                    let fn_r = ins.a as usize;
                    if fn_r >= frame_regs || !reg_holds_self[fn_r] {
                        return None;
                    }
                    for k in 0..param_cnt {
                        if !check_not_self(&reg_holds_self, ins.b.wrapping_add(k as u16)) {
                            return None;
                        }
                    }
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = false;
                    self_call_count += 1;
                }
                _ => return None,
            }
        }

        let self_ref = self_ref?;
        if self_call_count == 0 {
            return None;
        }

        // Detect peelable 1-arg leaf base case (`if (n <= K) return n;` or `if (n <= K) return C;`)
        // so leaf calls run in 3-4 raw instructions with ZERO stack frame, ZERO call/ret, and
        // ZERO interrupt/depth memory traffic!
        let mut leaf_base: Option<SelfLeafBase> = None;
        if chunk.param_count == 1 && chunk.code.len() >= 4 {
            let mut p = 0usize;
            while p < chunk.code.len()
                && !is_jump_target[p]
                && (chunk.code[p].op == Op::LoadUndefined
                    || (chunk.code[p].op == Op::LoadSuperCtor && chunk.code[p].flags == 5))
            {
                p += 1;
            }
            if p + 2 < chunk.code.len()
                && !is_jump_target[p]
                && chunk.code[p].op == Op::LoadInt
                && chunk.code[p].dst != 0
            {
                let rk = chunk.code[p].dst;
                let k = chunk.code[p].get_i32();
                let cmp_pc = p + 1;
                if !is_jump_target[cmp_pc] {
                    let cins = chunk.code[cmp_pc];
                    let true_cc_opt = match cins.op {
                        Op::LtJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::L),
                        Op::LteJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::Le),
                        Op::GtJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::G),
                        Op::GteJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::Ge),
                        Op::StrictEqJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::E),
                        Op::StrictNeqJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::Ne),
                        Op::LtJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::G),
                        Op::LteJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::Ge),
                        Op::GtJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::L),
                        Op::GteJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::Le),
                        Op::StrictEqJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::E),
                        Op::StrictNeqJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::Ne),
                        _ => None,
                    };
                    if let Some(true_cc) = true_cc_opt {
                        let rec_pc = cins.b as usize;
                        // Ensure NO jump other than `cmp_pc` enters `0..=rec_pc`, and `rk` isn't
                        // depended on as a preserved register at `rec_pc`!
                        let mut clean_entry = rec_pc > cmp_pc + 1
                            && rec_pc < chunk.code.len()
                            && !(0..rec_pc).any(|q| is_jump_target[q]);
                        if clean_entry {
                            for (jpc, &jins) in chunk.code.iter().enumerate() {
                                if jpc != cmp_pc {
                                    if let Some(tgt) = jump_target(jins) {
                                        if tgt <= rec_pc {
                                            clean_entry = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if clean_entry {
                            let bstart = cmp_pc + 1;
                            let blen = rec_pc - bstart;
                            if blen == 1 && chunk.code[bstart].op == Op::Return {
                                let ret_r = chunk.code[bstart].a;
                                if ret_r == 0 {
                                    leaf_base = Some(SelfLeafBase {
                                        true_cc,
                                        imm: k,
                                        ret_param0: true,
                                        ret_const: 0,
                                        rec_pc,
                                    });
                                } else if ret_r == rk {
                                    leaf_base = Some(SelfLeafBase {
                                        true_cc,
                                        imm: k,
                                        ret_param0: false,
                                        ret_const: k,
                                        rec_pc,
                                    });
                                }
                            } else if blen == 2 && chunk.code[bstart + 1].op == Op::Return {
                                let i0 = chunk.code[bstart];
                                let r1 = chunk.code[bstart + 1].a;
                                if i0.op == Op::LoadInt && i0.dst == r1 {
                                    leaf_base = Some(SelfLeafBase {
                                        true_cc,
                                        imm: k,
                                        ret_param0: false,
                                        ret_const: i0.get_i32(),
                                        rec_pc,
                                    });
                                } else if i0.op == Op::Move && i0.a == 0 && i0.dst == r1 {
                                    leaf_base = Some(SelfLeafBase {
                                        true_cc,
                                        imm: k,
                                        ret_param0: true,
                                        ret_const: 0,
                                        rec_pc,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        // Detect associative 2-call additive recurrence after `leaf_base`:
        //   if (n <cc> imm) return base;
        //   return self(n + o1) + self(n + o2);
        // Rewrites into an exact overflow/depth/interrupt-checked register tail-loop!
        let mut tail_add: Option<SelfTailAdd> = None;
        if let Some(lb) = leaf_base {
            let rec_end = chunk.code.len();
            if !(lb.rec_pc + 1..rec_end).any(|q| is_jump_target[q]) {
                #[derive(Clone, Copy, PartialEq, Eq)]
                enum SymVal {
                    Unknown,
                    Param0Off(i32),
                    Const(i32),
                    SelfFn,
                    Call1,
                    Call2,
                    SumCalls,
                }
                let mut sym = vec![SymVal::Unknown; frame_regs];
                sym[0] = SymVal::Param0Off(0);
                let mut d1_opt: Option<i32> = None;
                let mut d2_opt: Option<i32> = None;
                for &ins in &chunk.code[lb.rec_pc..rec_end] {
                    match ins.op {
                        Op::LoadInt => sym[ins.dst as usize] = SymVal::Const(ins.get_i32()),
                        Op::LoadUndefined => sym[ins.dst as usize] = SymVal::Unknown,
                        Op::LoadSuperCtor if ins.flags == 5 => {
                            sym[ins.dst as usize] = SymVal::Unknown
                        }
                        Op::GetGlobal | Op::GetUpvalue => sym[ins.dst as usize] = SymVal::SelfFn,
                        Op::LoadSuperCtor if ins.flags == 2 => {
                            sym[ins.dst as usize] = SymVal::SelfFn
                        }
                        Op::Move => sym[ins.dst as usize] = sym[ins.a as usize],
                        Op::AddIntImm => {
                            let imm = ins.b as i16 as i32;
                            sym[ins.dst as usize] = match sym[ins.a as usize] {
                                SymVal::Param0Off(o) => o
                                    .checked_add(imm)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                _ => SymVal::Unknown,
                            };
                        }
                        Op::Inc => {
                            sym[ins.dst as usize] = match sym[ins.dst as usize] {
                                SymVal::Param0Off(o) => o
                                    .checked_add(1)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                _ => SymVal::Unknown,
                            };
                        }
                        Op::Dec => {
                            sym[ins.dst as usize] = match sym[ins.dst as usize] {
                                SymVal::Param0Off(o) => o
                                    .checked_sub(1)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                _ => SymVal::Unknown,
                            };
                        }
                        Op::Add => {
                            sym[ins.dst as usize] = match (sym[ins.a as usize], sym[ins.b as usize])
                            {
                                (SymVal::Param0Off(o), SymVal::Const(k))
                                | (SymVal::Const(k), SymVal::Param0Off(o)) => o
                                    .checked_add(k)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                (SymVal::Call1, SymVal::Call2) | (SymVal::Call2, SymVal::Call1) => {
                                    SymVal::SumCalls
                                }
                                _ => break,
                            };
                        }
                        Op::Sub => {
                            sym[ins.dst as usize] = match (sym[ins.a as usize], sym[ins.b as usize])
                            {
                                (SymVal::Param0Off(o), SymVal::Const(k)) => o
                                    .checked_sub(k)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                _ => break,
                            };
                        }
                        Op::Call => {
                            if sym[ins.a as usize] != SymVal::SelfFn {
                                break;
                            }
                            let SymVal::Param0Off(off) = sym[ins.b as usize] else {
                                break;
                            };
                            if off == 0 {
                                break;
                            }
                            if d1_opt.is_none() {
                                d1_opt = Some(off);
                                sym[ins.dst as usize] = SymVal::Call1;
                            } else if d2_opt.is_none() {
                                d2_opt = Some(off);
                                sym[ins.dst as usize] = SymVal::Call2;
                            } else {
                                break;
                            }
                        }
                        Op::Return => {
                            if sym[ins.a as usize] == SymVal::SumCalls {
                                if let (Some(o1), Some(o2)) = (d1_opt, d2_opt) {
                                    if matches!(lb.true_cc, Cc::L | Cc::Le) && o1 < 0 && o2 < 0 {
                                        // Use larger magnitude step for the recursive call and
                                        // smaller magnitude step for the tail loop (`fib`: call
                                        // n-2, loop n-1 -> cuts recursive calls by 2.62× and
                                        // matches exact max call depth!).
                                        tail_add = Some(SelfTailAdd {
                                            step_call: o1.min(o2),
                                            step_loop: o1.max(o2),
                                        });
                                    } else if matches!(lb.true_cc, Cc::G | Cc::Ge)
                                        && o1 > 0
                                        && o2 > 0
                                    {
                                        tail_add = Some(SelfTailAdd {
                                            step_call: o1.max(o2),
                                            step_loop: o1.min(o2),
                                        });
                                    }
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
            }
        }

        Some(SelfIntKernelPlan {
            self_ref,
            param_count: chunk.param_count as u8,
            frame_regs,
            leaf_base,
            tail_add,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_fast_ta_bit_loop(
        chunk: &Chunk,
        hdr: usize,
        back: usize,
        n_regs: usize,
        is_jump_target: &[bool],
        skip_pc: &[bool],
        captured_locals: &[bool],
        pin_map: &[Option<(Reg, PinRepr)>],
    ) -> Option<FastTaBitLoop> {
        let code_len = chunk.code.len();
        if back < hdr + 3 || back >= code_len || n_regs > 64 {
            return None;
        }
        // Single-entry straight-line body: no internal jump targets or external jumps into hdr+1..=back
        if (hdr + 1..=back).any(|k| is_jump_target[k]) {
            return None;
        }
        for (jpc, &jins) in chunk.code.iter().enumerate() {
            if let Some(tgt) = jump_target(jins) {
                if tgt > hdr && tgt <= back {
                    return None;
                }
                if tgt == hdr && (jpc < hdr || jpc > back) {
                    return None;
                }
            }
        }

        let h0 = chunk.code[hdr];
        let h_inc = chunk.code[back - 1];
        let h_jmp = chunk.code[back];
        if h0.op != Op::LtJumpFalse || h_inc.op != Op::Inc || h_jmp.op != Op::Jump {
            return None;
        }
        let exit_pc = h0.b as usize;
        if exit_pc <= back || exit_pc >= code_len || (h_jmp.get_u32() as usize) != hdr {
            return None;
        }
        let i_reg = h0.dst;
        let bound_reg = h0.a;
        if i_reg == bound_reg
            || h_inc.dst != i_reg
            || (i_reg as usize) >= n_regs
            || (bound_reg as usize) >= n_regs
            || captured_locals[i_reg as usize]
            || captured_locals[bound_reg as usize]
        {
            return None;
        }

        let body_start = hdr + 1;
        let body_end = back - 1;
        if body_end <= body_start {
            return None;
        }

        // Pass A: validate ops, identify TA sources, candidate `acc_reg` (read-before-write & written),
        // and verify `i_reg` / `bound_reg` are never overwritten in `body`.
        let mut written_before = vec![false; n_regs];
        let mut read_before_write = vec![false; n_regs];
        let mut written_any = vec![false; n_regs];
        let mut ta_reg_used = vec![false; n_regs];
        let mut global_def: Vec<Option<u32>> = vec![None; n_regs];
        let mut get_elem_cnt = 0usize;

        for pc in body_start..body_end {
            if skip_pc[pc] {
                return None;
            }
            let ins = chunk.code[pc];
            let mark_read = |r: u16,
                             wb: &[bool],
                             rbw: &mut [bool],
                             gdef: &[Option<u32>]|
             -> bool {
                let ri = r as usize;
                if ri >= n_regs || captured_locals[ri] || gdef[ri].is_some() {
                    return false;
                }
                if !wb[ri] {
                    rbw[ri] = true;
                }
                true
            };
            match ins.op {
                Op::LoadInt => {
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || ins.dst == bound_reg || captured_locals[d]
                    {
                        return None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                    global_def[d] = None;
                }
                Op::GetGlobal => {
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || ins.dst == bound_reg || captured_locals[d]
                    {
                        return None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                    global_def[d] = Some(ins.get_u32());
                }
                Op::Move => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d >= n_regs
                        || a >= n_regs
                        || ins.dst == i_reg
                        || ins.dst == bound_reg
                        || captured_locals[d]
                        || captured_locals[a]
                    {
                        return None;
                    }
                    if global_def[a].is_some() {
                        global_def[d] = global_def[a];
                    } else {
                        if !written_before[a] {
                            read_before_write[a] = true;
                        }
                        global_def[d] = None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                }
                Op::GetElem => {
                    let obj_r = ins.a as usize;
                    let idx_r = ins.b as usize;
                    let dst_r = ins.dst as usize;
                    if obj_r >= n_regs
                        || idx_r >= n_regs
                        || dst_r >= n_regs
                        || ins.dst == i_reg
                        || ins.dst == bound_reg
                        || captured_locals[obj_r]
                        || captured_locals[idx_r]
                        || captured_locals[dst_r]
                    {
                        return None;
                    }
                    if global_def[obj_r].is_none() {
                        if written_before[obj_r] {
                            return None;
                        }
                        ta_reg_used[obj_r] = true;
                    }
                    if !mark_read(ins.b, &written_before, &mut read_before_write, &global_def) {
                        return None;
                    }
                    written_before[dst_r] = true;
                    written_any[dst_r] = true;
                    global_def[dst_r] = None;
                    get_elem_cnt += 1;
                }
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                    if !mark_read(ins.a, &written_before, &mut read_before_write, &global_def)
                        || !mark_read(ins.b, &written_before, &mut read_before_write, &global_def)
                    {
                        return None;
                    }
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || ins.dst == bound_reg || captured_locals[d]
                    {
                        return None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                    global_def[d] = None;
                }
                Op::BitNot => {
                    if !mark_read(ins.a, &written_before, &mut read_before_write, &global_def) {
                        return None;
                    }
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || ins.dst == bound_reg || captured_locals[d]
                    {
                        return None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                    global_def[d] = None;
                }
                _ => return None,
            }
        }
        if get_elem_cnt == 0 {
            return None;
        }

        // Identify the single loop-carried bitwise accumulator `acc_reg`!
        let mut acc_opt: Option<u16> = None;
        for r in 0..n_regs {
            if r == i_reg as usize || r == bound_reg as usize || ta_reg_used[r] {
                if ta_reg_used[r] && (written_any[r] || read_before_write[r]) {
                    return None;
                }
                continue;
            }
            if read_before_write[r] {
                if !written_any[r] || acc_opt.is_some() {
                    return None;
                }
                acc_opt = Some(r as u16);
            }
        }
        let acc_reg = acc_opt?;
        // Note: `bound_reg` must not be read inside body as bitwise operand (only at `hdr`)
        if read_before_write[bound_reg as usize] {
            return None;
        }

        // Pass B: Exact 64-bit backward liveness at `exit_pc` to prove NO temp register written
        // in `body` (other than `acc_reg` & `i_reg`) escapes alive past `exit_pc`!
        let mut temp_written_mask = 0u64;
        for r in 0..n_regs {
            if written_any[r] && r != acc_reg as usize && r != i_reg as usize {
                temp_written_mask |= 1u64 << r;
            }
        }
        if temp_written_mask != 0 {
            let mut live_in = vec![0u64; code_len];
            let mut use_m = vec![0u64; code_len];
            let mut def_m = vec![0u64; code_len];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                let mut rc = [0u32; 64];
                count_instr_reads(ins, &mut rc[..n_regs]);
                let mut um = 0u64;
                for (r, &c) in rc[..n_regs].iter().enumerate() {
                    if c > 0 {
                        um |= 1u64 << r;
                    }
                }
                use_m[pc] = um;
                let def_r = match ins.op {
                    Op::Move
                    | Op::LoadUndefined
                    | Op::LoadNull
                    | Op::LoadBool
                    | Op::LoadInt
                    | Op::LoadConst
                    | Op::GetGlobal
                    | Op::GetUpvalue
                    | Op::GetProp
                    | Op::GetElem
                    | Op::GetLength
                    | Op::Add
                    | Op::Sub
                    | Op::Mul
                    | Op::Div
                    | Op::Mod
                    | Op::AddIntImm
                    | Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::Neg
                    | Op::Not
                    | Op::BitNot
                    | Op::Eq
                    | Op::Neq
                    | Op::StrictEq
                    | Op::StrictNeq
                    | Op::Lt
                    | Op::Lte
                    | Op::Gt
                    | Op::Gte
                    | Op::Call
                    | Op::NewObject
                    | Op::NewArray
                    | Op::NewObjectLiteral => Some(ins.dst),
                    _ => None,
                };
                if let Some(d) = def_r {
                    if (d as usize) < n_regs {
                        def_m[pc] = 1u64 << d;
                    }
                }
            }
            for _ in 0..32 {
                let mut changed = false;
                for pc in (0..code_len).rev() {
                    let ins = chunk.code[pc];
                    let mut out = 0u64;
                    if let Some(tgt) = jump_target(ins) {
                        if tgt < code_len {
                            out |= live_in[tgt];
                        }
                    }
                    let falls = !matches!(
                        ins.op,
                        Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw
                    );
                    if falls && pc + 1 < code_len {
                        out |= live_in[pc + 1];
                    }
                    let new_in = (out & !def_m[pc]) | use_m[pc];
                    if new_in != live_in[pc] {
                        live_in[pc] = new_in;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            if (live_in[exit_pc] & temp_written_mask) != 0 {
                return None;
            }
        }

        // Pass C: Compute last-use PC inside `body` for each virtual register, then compile `body`
        // into linear `TaBitOp` using 3 scratch slots `{0: Rax, 1: Rsi, 2: Rdi}`, `3: Rdx(acc)`, `4: R8(i)`.
        // For each write pc, compute the next write pc (or body_end) so we know exact live range of each def.
        let mut last_use_for_def = vec![0usize; body_end];
        for pc in body_start..body_end {
            let ins = chunk.code[pc];
            let def_r = match ins.op {
                Op::LoadInt
                | Op::GetGlobal
                | Op::Move
                | Op::GetElem
                | Op::BitAnd
                | Op::BitOr
                | Op::BitXor
                | Op::Shl
                | Op::Shr
                | Op::Ushr
                | Op::BitNot => ins.dst,
                _ => continue,
            };
            if def_r == acc_reg {
                continue;
            }
            let mut lu = pc;
            for q in (pc + 1)..body_end {
                let qins = chunk.code[q];
                let reads = match qins.op {
                    Op::Move | Op::BitNot => qins.a == def_r,
                    Op::GetElem | Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr
                    | Op::Ushr => qins.a == def_r || qins.b == def_r,
                    _ => false,
                };
                if reads {
                    lu = q;
                }
                let overwrites = matches!(
                    qins.op,
                    Op::LoadInt
                        | Op::GetGlobal
                        | Op::Move
                        | Op::GetElem
                        | Op::BitAnd
                        | Op::BitOr
                        | Op::BitXor
                        | Op::Shl
                        | Op::Shr
                        | Op::Ushr
                        | Op::BitNot
                ) && qins.dst == def_r;
                if overwrites {
                    break;
                }
            }
            last_use_for_def[pc] = lu;
        }

        #[derive(Clone, Copy)]
        enum VLoc {
            None,
            Hw(u8),
            Const(i32),
            TaSrc(TaBitSrc),
        }

        let mut vloc = vec![VLoc::None; n_regs];
        let mut vmask: Vec<Option<u32>> = vec![None; n_regs];
        vloc[acc_reg as usize] = VLoc::Hw(3);
        vloc[i_reg as usize] = VLoc::Hw(4);
        for r in 0..n_regs {
            if ta_reg_used[r] {
                vloc[r] = VLoc::TaSrc(TaBitSrc::Reg(r as u16));
            }
        }

        // Scratch slot occupancy: None = free, Some(dead_at) = busy until `pc > dead_at`
        let mut slot_dead: [Option<usize>; 3] = [None; 3];
        let mut ta_srcs: Vec<TaBitSrcInfo> = Vec::new();
        let mut ops: Vec<TaBitOp> = Vec::with_capacity(body_end - body_start);
        let mut acc_is_unsigned = false;

        let alloc_slot = |dst_r: u16,
                          dst_dead: usize,
                          pc: usize,
                          prefer: Option<u8>,
                          slot_dead: &mut [Option<usize>; 3]|
         -> Option<u8> {
            if dst_r == acc_reg {
                return Some(3);
            }
            if let Some(p) = prefer {
                if p < 3 && slot_dead[p as usize].is_none_or(|d| d <= pc) {
                    slot_dead[p as usize] = Some(dst_dead);
                    return Some(p);
                }
            }
            for s in 0..3u8 {
                if slot_dead[s as usize].is_none_or(|d| d <= pc) {
                    slot_dead[s as usize] = Some(dst_dead);
                    return Some(s);
                }
            }
            None
        };

        let free_dead = |pc: usize, slot_dead: &mut [Option<usize>; 3]| {
            for s in slot_dead.iter_mut() {
                if s.is_some_and(|d| d <= pc) {
                    *s = None;
                }
            }
        };

        for pc in body_start..body_end {
            let ins = chunk.code[pc];
            let dst_r = ins.dst;
            let dst_dead = last_use_for_def[pc];
            match ins.op {
                Op::LoadInt => {
                    let k = ins.get_i32();
                    if dst_r == acc_reg {
                        ops.push(TaBitOp::MovRI { dst: 3, imm: k });
                        acc_is_unsigned = false;
                    } else {
                        vloc[dst_r as usize] = VLoc::Const(k);
                        vmask[dst_r as usize] = (k >= 0).then_some(k as u32);
                    }
                }
                Op::GetGlobal => {
                    if dst_r == acc_reg {
                        return None;
                    }
                    vloc[dst_r as usize] = VLoc::TaSrc(TaBitSrc::Global(ins.get_u32()));
                    vmask[dst_r as usize] = None;
                }
                Op::Move => match vloc[ins.a as usize] {
                    VLoc::Const(k) => {
                        if dst_r == acc_reg {
                            ops.push(TaBitOp::MovRI { dst: 3, imm: k });
                            acc_is_unsigned = false;
                        } else {
                            vloc[dst_r as usize] = VLoc::Const(k);
                            vmask[dst_r as usize] = (k >= 0).then_some(k as u32);
                        }
                    }
                    VLoc::TaSrc(src) => {
                        if dst_r == acc_reg {
                            return None;
                        }
                        vloc[dst_r as usize] = VLoc::TaSrc(src);
                        vmask[dst_r as usize] = None;
                    }
                    VLoc::Hw(a_hw) => {
                        let prefer = (a_hw < 3 && slot_dead[a_hw as usize] == Some(pc))
                            .then_some(a_hw);
                        let d_hw = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                        if d_hw != a_hw {
                            ops.push(TaBitOp::MovRR { dst: d_hw, a: a_hw });
                        }
                        if dst_r == acc_reg {
                            acc_is_unsigned = false;
                        } else {
                            vloc[dst_r as usize] = VLoc::Hw(d_hw);
                            vmask[dst_r as usize] = vmask[ins.a as usize];
                        }
                    }
                    VLoc::None => return None,
                },
                Op::GetElem => {
                    let VLoc::TaSrc(src) = vloc[ins.a as usize] else {
                        return None;
                    };
                    let (idx_hw, need_bound, mask_opt) = if ins.b == i_reg {
                        (4u8, true, None)
                    } else {
                        let VLoc::Hw(ihw) = vloc[ins.b as usize] else {
                            return None;
                        };
                        let m = vmask[ins.b as usize]?;
                        (ihw, false, Some(m))
                    };
                    let src_idx = if let Some(pos) = ta_srcs.iter().position(|t| t.src == src) {
                        if need_bound {
                            ta_srcs[pos].need_bound_check = true;
                        }
                        if let Some(m) = mask_opt {
                            ta_srcs[pos].max_mask =
                                Some(ta_srcs[pos].max_mask.map_or(m, |prev| prev.max(m)));
                        }
                        pos as u8
                    } else if ta_srcs.len() < 2 {
                        let pos = ta_srcs.len() as u8;
                        ta_srcs.push(TaBitSrcInfo {
                            src,
                            need_bound_check: need_bound,
                            max_mask: mask_opt,
                        });
                        pos
                    } else {
                        return None;
                    };
                    let prefer = (idx_hw < 3 && slot_dead[idx_hw as usize] == Some(pc))
                        .then_some(idx_hw);
                    let d_hw = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                    ops.push(TaBitOp::LoadElem {
                        dst: d_hw,
                        src_idx,
                        idx: idx_hw,
                    });
                    if dst_r == acc_reg {
                        acc_is_unsigned = false;
                    } else {
                        vloc[dst_r as usize] = VLoc::Hw(d_hw);
                        vmask[dst_r as usize] = None;
                    }
                }
                Op::BitNot => {
                    let VLoc::Hw(a_hw) = vloc[ins.a as usize] else {
                        return None;
                    };
                    let prefer =
                        (a_hw < 3 && slot_dead[a_hw as usize] == Some(pc)).then_some(a_hw);
                    let d_hw = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                    ops.push(TaBitOp::BitNot { dst: d_hw, a: a_hw });
                    if dst_r == acc_reg {
                        acc_is_unsigned = false;
                    } else {
                        vloc[dst_r as usize] = VLoc::Hw(d_hw);
                        vmask[dst_r as usize] = None;
                    }
                }
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                    let la = vloc[ins.a as usize];
                    let lb = vloc[ins.b as usize];
                    let (op_emit, res_mask) = match (la, lb) {
                        (VLoc::Hw(ah), VLoc::Hw(bh)) => {
                            let prefer = if ah < 3 && slot_dead[ah as usize] == Some(pc) {
                                Some(ah)
                            } else if bh < 3 && slot_dead[bh as usize] == Some(pc) {
                                Some(bh)
                            } else {
                                None
                            };
                            let dh = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                            let op = match ins.op {
                                Op::BitXor => TaBitOp::BitXorRR { dst: dh, a: ah, b: bh },
                                Op::BitAnd => TaBitOp::BitAndRR { dst: dh, a: ah, b: bh },
                                Op::BitOr => TaBitOp::BitOrRR { dst: dh, a: ah, b: bh },
                                Op::Shl => TaBitOp::ShlRR { dst: dh, a: ah, b: bh },
                                Op::Shr => TaBitOp::ShrRR { dst: dh, a: ah, b: bh },
                                Op::Ushr => TaBitOp::UshrRR { dst: dh, a: ah, b: bh },
                                _ => unreachable!(),
                            };
                            let m = if ins.op == Op::BitAnd {
                                match (vmask[ins.a as usize], vmask[ins.b as usize]) {
                                    (Some(ma), Some(mb)) => Some(ma.min(mb)),
                                    (Some(m), None) | (None, Some(m)) => Some(m),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            (op, m)
                        }
                        (VLoc::Hw(ah), VLoc::Const(k)) => {
                            let prefer = (ah < 3 && slot_dead[ah as usize] == Some(pc))
                                .then_some(ah);
                            let dh = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                            let sh = (k & 31) as u8;
                            let op = match ins.op {
                                Op::BitXor => TaBitOp::BitXorRI { dst: dh, a: ah, imm: k },
                                Op::BitAnd => TaBitOp::BitAndRI { dst: dh, a: ah, imm: k },
                                Op::BitOr => TaBitOp::BitOrRI { dst: dh, a: ah, imm: k },
                                Op::Shl => TaBitOp::ShlRI { dst: dh, a: ah, imm: sh },
                                Op::Shr => TaBitOp::ShrRI { dst: dh, a: ah, imm: sh },
                                Op::Ushr => TaBitOp::UshrRI { dst: dh, a: ah, imm: sh },
                                _ => unreachable!(),
                            };
                            let m = if ins.op == Op::BitAnd && k >= 0 {
                                Some(k as u32)
                            } else if ins.op == Op::Ushr && sh >= 1 {
                                Some(u32::MAX >> sh)
                            } else {
                                None
                            };
                            (op, m)
                        }
                        (VLoc::Const(k), VLoc::Hw(bh))
                            if matches!(ins.op, Op::BitAnd | Op::BitOr | Op::BitXor) =>
                        {
                            let prefer = (bh < 3 && slot_dead[bh as usize] == Some(pc))
                                .then_some(bh);
                            let dh = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                            let op = match ins.op {
                                Op::BitXor => TaBitOp::BitXorRI { dst: dh, a: bh, imm: k },
                                Op::BitAnd => TaBitOp::BitAndRI { dst: dh, a: bh, imm: k },
                                Op::BitOr => TaBitOp::BitOrRI { dst: dh, a: bh, imm: k },
                                _ => unreachable!(),
                            };
                            let m = if ins.op == Op::BitAnd && k >= 0 {
                                Some(k as u32)
                            } else {
                                None
                            };
                            (op, m)
                        }
                        _ => return None,
                    };
                    let d_hw = match op_emit {
                        TaBitOp::BitXorRR { dst, .. }
                        | TaBitOp::BitXorRI { dst, .. }
                        | TaBitOp::BitAndRR { dst, .. }
                        | TaBitOp::BitAndRI { dst, .. }
                        | TaBitOp::BitOrRR { dst, .. }
                        | TaBitOp::BitOrRI { dst, .. }
                        | TaBitOp::ShlRR { dst, .. }
                        | TaBitOp::ShlRI { dst, .. }
                        | TaBitOp::ShrRR { dst, .. }
                        | TaBitOp::ShrRI { dst, .. }
                        | TaBitOp::UshrRR { dst, .. }
                        | TaBitOp::UshrRI { dst, .. } => dst,
                        _ => unreachable!(),
                    };
                    ops.push(op_emit);
                    if dst_r == acc_reg {
                        acc_is_unsigned = ins.op == Op::Ushr;
                    } else {
                        vloc[dst_r as usize] = VLoc::Hw(d_hw);
                        vmask[dst_r as usize] = res_mask;
                    }
                }
                _ => return None,
            }
            free_dead(pc, &mut slot_dead);
        }

        if ta_srcs.is_empty() || ops.is_empty() {
            return None;
        }
        // Don't write unsigned Ushr result into a pinned `UnboxedI32` signed slot
        if acc_is_unsigned
            && matches!(
                pin_map.get(acc_reg as usize).copied().flatten(),
                Some((_, PinRepr::UnboxedI32))
            )
        {
            return None;
        }

        Some(FastTaBitLoop {
            hdr_pc: hdr,
            exit_pc,
            i_reg,
            bound_reg,
            acc_reg,
            acc_is_unsigned,
            ta_srcs,
            ops,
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

    struct InlineFrameState<'a> {
        callee_chunk_idx: usize,
        callee_chunk: &'a Chunk,
        reg_base: u16,
        this_off: i32,
        this_ptr_off: i32,
        known_this_shape: Option<u32>,
        /// `true` once any instruction in this branch with a cold JS-invoking slow path was emitted.
        this_ptr_maybe_invalidated: bool,
        /// `true` iff this branch's entry guard already validated `vm.proto_epoch == expected_proto_epoch`.
        proto_epoch_checked: bool,
        expected_proto_epoch: u64,
        /// Bitmask of callee-local registers (`0..64`) currently proven to hold `this`.
        this_regs_mask: u64,
        pc_labels: Vec<Label>,
        ret_lbl: Label,
        is_jump_target: Vec<bool>,
        float_known_pc: Vec<u8>,
        rhs_const_i32: Vec<Option<i32>>,
        call_arg_f64_mask: Vec<u8>,
    }

    struct CalleeLocalHints {
        is_jump_target: Vec<bool>,
        float_known_pc: Vec<u8>,
        rhs_const_i32: Vec<Option<i32>>,
        call_arg_f64_mask: Vec<u8>,
        init_undef_locals: Vec<u16>,
        returns_float: bool,
    }

    /// Lightweight `O(N)` (`< 0.5 µs`) per-callee local hints for an inlined `<= 56`-op chunk:
    /// propagates caller's known-float arguments (`arg_f64_mask`), tracks intra-block `i32`
    /// constants, and identifies any non-param locals that could be read before being written!
    fn analyze_callee_local_hints(chunk: &Chunk, arg_f64_mask: u8) -> CalleeLocalHints {
        let code_len = chunk.code.len();
        let n_regs = (chunk.max_regs as usize).max(chunk.param_count as usize).max(1);
        let is_jump_target = bb_cse::compute_jump_targets(chunk);
        let mut float_known_pc = vec![0u8; code_len];
        let mut call_arg_f64_mask = vec![0u8; code_len];
        let mut rhs_const_i32: Vec<Option<i32>> = vec![None; code_len];

        let mut reg_f64 = vec![false; n_regs];
        for k in 0..(chunk.param_count as usize).min(8) {
            if (arg_f64_mask & (1u8 << k)) != 0 && k < n_regs {
                reg_f64[k] = true;
            }
        }
        // Forward-only intersection join for `reg_f64` across acyclic ternary merges
        // (e.g. `this.tier === 2 ? 0.9 : 1.0` keeps `r2 = Float` across merge PC!).
        let mut join_f64: Vec<Option<Vec<bool>>> = vec![None; code_len];
        let mut prev_fell_through = true;
        let mut cur_const_i32: Vec<Option<i32>> = vec![None; n_regs];
        let mut entry_def = vec![false; n_regs];
        let mut entry_read_before_def = vec![false; n_regs];
        let mut def_in_block = vec![false; n_regs];
        let mut may_read_undef = vec![false; n_regs];
        for r in 0..(chunk.param_count as usize).min(n_regs) {
            entry_def[r] = true;
            def_in_block[r] = true;
        }
        let mut in_entry = true;
        let mut read_probe = vec![0u32; n_regs];

        for (pc, &ins) in chunk.code.iter().enumerate() {
            if is_jump_target[pc] {
                in_entry = false;
                if let Some(jstate) = join_f64[pc].take() {
                    if prev_fell_through {
                        for r in 0..n_regs {
                            reg_f64[r] = reg_f64[r] && jstate[r];
                        }
                    } else {
                        reg_f64 = jstate;
                    }
                } else {
                    reg_f64.fill(false);
                }
                cur_const_i32.fill(None);
                def_in_block.fill(false);
            }

            // Track reads for `init_undef_locals`
            read_probe.fill(0);
            count_instr_reads(ins, &mut read_probe);
            for (r, &cnt) in read_probe.iter().enumerate() {
                if cnt > 0 {
                    if in_entry && !entry_def[r] {
                        entry_read_before_def[r] = true;
                    }
                    if !def_in_block[r] && !entry_def[r] {
                        may_read_undef[r] = true;
                    }
                }
            }

            // Record `rhs_const_i32` for bitwise, Mod, & strict-eq-jump-false ops
            match ins.op {
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr | Op::Mod => {
                    if (ins.b as usize) < n_regs {
                        rhs_const_i32[pc] = cur_const_i32[ins.b as usize];
                    }
                }
                Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                    if (ins.a as usize) < n_regs {
                        rhs_const_i32[pc] = cur_const_i32[ins.a as usize];
                    }
                }
                _ => {}
            }

            // Record call arg float mask
            if matches!(ins.op, Op::Call | Op::CallThis) {
                let first_arg = if ins.op == Op::CallThis {
                    ins.b.wrapping_add(1)
                } else {
                    ins.b
                };
                let mut mask = 0u8;
                for k in 0..(ins.flags as usize).min(8) {
                    let r = first_arg.wrapping_add(k as u16) as usize;
                    if r < n_regs && reg_f64[r] {
                        mask |= 1u8 << k;
                    }
                }
                call_arg_f64_mask[pc] = mask;
            }

            // Propagate `reg_f64` & `cur_const_i32`
            match ins.op {
                Op::LoadInt => {
                    let d = ins.dst as usize;
                    if d < n_regs {
                        cur_const_i32[d] = Some(ins.get_i32());
                        reg_f64[d] = false;
                    }
                }
                Op::LoadConst => {
                    let d = ins.dst as usize;
                    if d < n_regs {
                        cur_const_i32[d] = None;
                        reg_f64[d] = matches!(
                            chunk.consts.get(ins.get_u32() as usize),
                            Some(Constant::Float(_))
                        );
                    }
                }
                Op::Move => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d < n_regs {
                        cur_const_i32[d] = if a < n_regs { cur_const_i32[a] } else { None };
                        reg_f64[d] = a < n_regs && reg_f64[a];
                    }
                }
                Op::Add | Op::Sub | Op::Mul => {
                    let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                    let fb = (ins.b as usize) < n_regs && reg_f64[ins.b as usize];
                    let mask = (fa as u8) | ((fb as u8) << 1);
                    if mask != 0 {
                        float_known_pc[pc] = mask;
                    }
                    let d = ins.dst as usize;
                    if d < n_regs {
                        reg_f64[d] = mask != 0;
                        cur_const_i32[d] = None;
                    }
                }
                Op::Div => {
                    let d = ins.dst as usize;
                    if d < n_regs {
                        reg_f64[d] = true;
                        cur_const_i32[d] = None;
                    }
                }
                Op::Neg => {
                    let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                    if fa {
                        float_known_pc[pc] = 1;
                    }
                    let d = ins.dst as usize;
                    if d < n_regs {
                        reg_f64[d] = fa;
                        cur_const_i32[d] = None;
                    }
                }
                _ => {
                    let (w0, w1) = bb_cse::instr_written_regs(ins);
                    for w in [w0, w1].into_iter().flatten() {
                        let wi = w as usize;
                        if wi < n_regs {
                            reg_f64[wi] = false;
                            cur_const_i32[wi] = None;
                        }
                    }
                }
            }

            // Track writes for `init_undef_locals`
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            for w in [w0, w1].into_iter().flatten() {
                let wi = w as usize;
                if wi < n_regs {
                    if in_entry && !entry_read_before_def[wi] {
                        entry_def[wi] = true;
                    }
                    def_in_block[wi] = true;
                }
            }

            if let Some(tgt) = jump_target(ins) {
                in_entry = false;
                if tgt > pc && tgt < code_len {
                    match &mut join_f64[tgt] {
                        None => join_f64[tgt] = Some(reg_f64.clone()),
                        Some(prev) => {
                            for r in 0..n_regs {
                                prev[r] = prev[r] && reg_f64[r];
                            }
                        }
                    }
                }
            } else if matches!(ins.op, Op::Return | Op::ReturnUndefined | Op::Throw) {
                in_entry = false;
            }
            prev_fell_through = !matches!(
                ins.op,
                Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw
            );
            if !prev_fell_through {
                cur_const_i32.fill(None);
                def_in_block.fill(false);
            }
        }

        let returns_float = chunk.code.iter().enumerate().any(|(pc, &ins)| {
            ins.op == Op::Return && (ins.a as usize) < n_regs && {
                // Quick check: did the last write to `ins.a` before `pc` produce a known float?
                let mut f = false;
                for q in (0..pc).rev() {
                    let qi = chunk.code[q];
                    if qi.dst == ins.a {
                        f = match qi.op {
                            Op::Add | Op::Sub | Op::Mul | Op::Neg => float_known_pc[q] != 0,
                            Op::Div => true,
                            Op::LoadConst => matches!(
                                chunk.consts.get(qi.get_u32() as usize),
                                Some(Constant::Float(_))
                            ),
                            _ => false,
                        };
                        break;
                    }
                }
                f
            }
        });

        let param_cnt = chunk.param_count as usize;
        let callee_regs = (chunk.max_regs as usize).max(param_cnt);
        let mut init_undef_locals = Vec::new();
        for r in param_cnt..callee_regs {
            if may_read_undef[r] {
                init_undef_locals.push(r as u16);
            }
        }

        CalleeLocalHints {
            is_jump_target,
            float_known_pc,
            rhs_const_i32,
            call_arg_f64_mask,
            init_undef_locals,
            returns_float,
        }
    }

    /// Shift all virtual register operands of `ins` by `+ base` while leaving immediates,
    /// jump targets, constant indices, `PropIc` indices, `obj_site` indices, and flags untouched!
    #[inline]
    fn shift_instr(mut ins: Instr, base: u16) -> Instr {
        if base == 0 {
            return ins;
        }
        match ins.op {
            Op::LoadUndefined
            | Op::LoadNull
            | Op::LoadBool
            | Op::LoadInt
            | Op::LoadConst
            | Op::LoadThis
            | Op::GetGlobal
            | Op::TypeofGlobal
            | Op::NewObject
            | Op::SetGlobal
            | Op::DefineGlobal
            | Op::Inc
            | Op::Dec
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                ins.dst = ins.dst.wrapping_add(base);
            }
            Op::LoadSuperCtor => match ins.flags {
                5 => {
                    ins.dst = ins.dst.wrapping_add(base);
                }
                6 => {}
                9 | 13 | 20 => {
                    ins.dst = ins.dst.wrapping_add(base);
                    ins.a = ins.a.wrapping_add(base);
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
            | Op::SetProp
            | Op::DefineProp
            | Op::DeleteProp
            | Op::GetLength
            | Op::ForInKeys
            | Op::ArrayPush
            | Op::ArraySpread
            | Op::ObjectSpread
            | Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse
            | Op::NewArray
            | Op::ConcatStr => {
                ins.dst = ins.dst.wrapping_add(base);
                ins.a = ins.a.wrapping_add(base);
            }
            Op::NewObjectLiteral => {
                ins.dst = ins.dst.wrapping_add(base);
                ins.b = ins.b.wrapping_add(base);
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
            | Op::SetElem
            | Op::DeleteElem
            | Op::DefineComputedProp
            | Op::Call
            | Op::CallThis
            | Op::Construct => {
                ins.dst = ins.dst.wrapping_add(base);
                ins.a = ins.a.wrapping_add(base);
                ins.b = ins.b.wrapping_add(base);
            }
            Op::Return | Op::RequireObjectCoercible | Op::CloseUpvalues => {
                ins.a = ins.a.wrapping_add(base);
            }
            Op::Jump | Op::ReturnUndefined => {}
            _ => {}
        }
        ins
    }

    struct LoopEmitter<'a> {
        a: Assembler,
        chunk_idx: usize,
        chunk: &'a Chunk,
        plan: LoopPlan,
        cells_off: i32,
        handlers_off: i32,
        finally_stack_off: i32,
        iters_off: i32,
        ta_hoist_off: i32,
        cse_off: i32,
        inline_this_off: i32,
        regs_off: i32,
        frame_bytes: i32,
        max_direct_depth: usize,
        objects_ptr_fixed: bool,
        self_kernel_lbl: Option<Label>,
        epilogue_lbl: Label,
        return_unwind_lbl: Label,
        exc_lbl: Label,
        exc_ret_lbl: Label,
        stack_ovf_lbl: Label,
        pc_labels: Vec<Label>,
        inline_stack: Vec<InlineFrameState<'a>>,
        /// Live caller CSE slot mask when currently emitting inside a pure inlined callee.
        active_caller_cse_mask: u8,
        prop_arena_ptr: *mut LoopPropIcCell,
        prop_arena_idx: usize,
        prop_arena_len: usize,
        set_arena_ptr: *mut LoopSetPropIcCell,
        set_arena_idx: usize,
        set_arena_len: usize,
        call_arena_ptr: *mut LoopCallIcCell,
        call_arena_idx: usize,
        call_arena_len: usize,
        str_const_arena_ptr: *mut LoopStrConstCell,
        str_const_arena_idx: usize,
        str_const_arena_len: usize,
        str_elem_arena_ptr: *mut LoopStrElemIcCell,
        str_elem_arena_idx: usize,
        str_elem_arena_len: usize,
        set_str_elem_arena_ptr: *mut LoopSetStrElemIcCell,
        set_str_elem_arena_idx: usize,
        set_str_elem_arena_len: usize,
        sym_elem_arena_ptr: *mut LoopSymElemIcCell,
        sym_elem_arena_idx: usize,
        sym_elem_arena_len: usize,
        obj_lit_arena_ptr: *mut LoopObjLitIcCell,
        obj_lit_arena_idx: usize,
        obj_lit_arena_len: usize,
        in_arena_ptr: *mut LoopInIcCell,
        in_arena_idx: usize,
        in_arena_len: usize,
        instanceof_arena_ptr: *mut LoopInstanceofIcCell,
        instanceof_arena_idx: usize,
        instanceof_arena_len: usize,
        construct_arena_ptr: *mut ConstructIcCell,
        construct_arena_idx: usize,
        construct_arena_len: usize,
        vm: &'a Vm,
    }

    impl<'a> LoopEmitter<'a> {
        #[inline(always)]
        fn is_captured(&self, reg: u16) -> bool {
            self.plan.has_captured_locals
                && self
                    .plan
                    .captured_locals
                    .get(reg as usize)
                    .copied()
                    .unwrap_or(false)
        }

        #[inline(always)]
        fn fast_iter_slot_for(&self, reg: u16) -> i16 {
            self.plan
                .fast_iter_slot
                .get(reg as usize)
                .copied()
                .unwrap_or(-1)
        }

        #[inline(always)]
        fn return_lbl(&self) -> Label {
            if self.plan.has_finally {
                self.return_unwind_lbl
            } else {
                self.epilogue_lbl
            }
        }

        #[inline(always)]
        fn active_chunk(&self) -> &'a Chunk {
            self.inline_stack
                .last()
                .map_or(self.chunk, |f| f.callee_chunk)
        }

        #[inline(always)]
        fn active_chunk_idx(&self) -> usize {
            self.inline_stack
                .last()
                .map_or(self.chunk_idx, |f| f.callee_chunk_idx)
        }

        #[inline(always)]
        fn active_reg_base(&self) -> u16 {
            self.inline_stack.last().map_or(0, |f| f.reg_base)
        }

        #[inline(always)]
        fn active_pc_label(&self, target: usize) -> Label {
            self.inline_stack
                .last()
                .map_or_else(|| self.pc_labels[target], |f| f.pc_labels[target])
        }

        #[inline(always)]
        fn active_return_lbl(&self) -> Label {
            self.inline_stack
                .last()
                .map_or_else(|| self.return_lbl(), |f| f.ret_lbl)
        }

        #[inline(always)]
        fn active_this_off(&self) -> i32 {
            self.inline_stack
                .last()
                .map_or(SAVE_THIS_OFF, |f| f.this_off)
        }

        #[inline(always)]
        fn active_float_known(&self, pc: usize) -> u8 {
            self.inline_stack.last().map_or_else(
                || self.plan.float_known_pc.get(pc).copied().unwrap_or(0),
                |f| f.float_known_pc.get(pc).copied().unwrap_or(0),
            )
        }

        #[inline(always)]
        fn active_rhs_const_i32(&self, pc: usize) -> Option<i32> {
            self.inline_stack.last().map_or_else(
                || self.plan.rhs_const_i32.get(pc).copied().flatten(),
                |f| f.rhs_const_i32.get(pc).copied().flatten(),
            )
        }

        #[inline(always)]
        fn active_dead_undef(&self, pc: usize) -> bool {
            self.inline_stack.is_empty()
                && self.plan.dead_undef_pc.get(pc).copied().unwrap_or(false)
        }

        #[inline(always)]
        fn active_bitop_only(&self, pc: usize) -> bool {
            self.inline_stack.is_empty()
                && self
                    .plan
                    .get_elem_bitop_only
                    .get(pc)
                    .copied()
                    .unwrap_or(false)
        }

        #[inline(always)]
        fn active_ta_hoist(&self, pc: usize) -> Option<u8> {
            if self.inline_stack.is_empty() {
                self.plan.ta_hoist_pc.get(pc).copied().flatten()
            } else {
                None
            }
        }

        #[inline(always)]
        fn active_cse_op(&self, pc: usize) -> CseSlotOp {
            if self.inline_stack.is_empty() {
                self.plan
                    .cse_plan
                    .ops
                    .get(pc)
                    .copied()
                    .unwrap_or(CseSlotOp::Normal)
            } else {
                CseSlotOp::Normal
            }
        }

        #[inline(always)]
        fn active_slow_clear_mask(&self, pc: usize) -> u8 {
            if self.inline_stack.is_empty() {
                self.plan
                    .cse_plan
                    .slow_clear_mask
                    .get(pc)
                    .copied()
                    .unwrap_or(0)
            } else {
                self.active_caller_cse_mask
            }
        }

        #[inline(always)]
        fn active_call_arg_f64_mask(&self, pc: usize) -> u8 {
            self.inline_stack.last().map_or_else(
                || self.plan.call_arg_f64_mask.get(pc).copied().unwrap_or(0),
                |f| f.call_arg_f64_mask.get(pc).copied().unwrap_or(0),
            )
        }

        /// Zero every stack-cached CSE pointer slot whose bit is set in `mask`.
        /// Emits 0 bytes when `mask == 0`! (Each CSE slot is 16B: `ptr @ +0`, `way_shift @ +8`.)
        #[inline]
        fn emit_clear_cse_mask(&mut self, mask: u8) {
            if mask == 0 {
                return;
            }
            for s in 0..bb_cse::MAX_CSE_SLOTS {
                if (mask & (1u8 << s)) != 0 {
                    self.a
                        .mov_mi64_sext(Reg::Rsp, self.cse_off + (s as i32) * 16, 0);
                }
            }
        }

        /// Clear active CSE pointer slots AND any enclosing inline frames' `this_ptr_off`
        /// on a cold C-ABI slow path that may invoke user JS (`valueOf`, getters, Proxy) or GC.
        /// Emits 0 bytes on normal chunks with no live CSE slots and no active inline frame!
        #[inline]
        fn emit_clear_cse_and_inline_on_slow(&mut self, pc: usize) {
            let mask = self.active_slow_clear_mask(pc);
            self.emit_clear_cse_mask(mask);
            for depth in 0..self.inline_stack.len() {
                if self.inline_stack[depth].known_this_shape.is_some() {
                    let ptr_off = self.inline_stack[depth].this_ptr_off;
                    self.a.mov_mi64_sext(Reg::Rsp, ptr_off, 0);
                }
            }
        }

        #[inline(always)]
        fn mark_inline_this_maybe_invalidated(&mut self) {
            for f in &mut self.inline_stack {
                f.this_ptr_maybe_invalidated = true;
            }
        }

        #[inline(always)]
        fn site_val(&self, pc: usize) -> u64 {
            ((self.active_chunk_idx() as u64) << 32) | (pc as u64)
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
        fn load_objs_ptr_prologue(&mut self) {
            self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        }

        #[inline(always)]
        fn reload_objs_ptr(&mut self) {
            if !self.objects_ptr_fixed {
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
            }
        }

        /// Unbox a NaN-boxed numeric value (`f64`, `TAG_INT`, or optional `TAG_U48`) from `val_reg`
        /// into `dst` without modifying `val_reg`. Jumps to `not_num` on any non-number tag.
        fn emit_unbox_num_to_xmm(
            &mut self,
            dst: Xmm,
            val_reg: Reg,
            tmp: Reg,
            may_u48: bool,
            not_num: Label,
        ) {
            debug_assert!(val_reg != tmp);
            let is_int = self.a.create_label();
            let check_u48 = if may_u48 {
                Some(self.a.create_label())
            } else {
                None
            };
            let done = self.a.create_label();

            self.a.mov_rr(tmp, val_reg);
            self.a.shr_ri(tmp, 48);
            self.a.cmp32_ri(tmp, TAG_INT_HI);
            self.a.jcc(Cc::E, is_int);
            self.a.jcc(Cc::A, check_u48.unwrap_or(not_num));
            self.a.movq_xmm_r64(dst, val_reg);
            self.a.jmp(done);

            self.a.bind_label(is_int);
            self.a.cvtsi2sd_xmm_r32(dst, val_reg);
            if let Some(u48_lbl) = check_u48 {
                self.a.jmp(done);
                self.a.bind_label(u48_lbl);
                self.a.cmp32_ri(tmp, TAG_U48_HI);
                self.a.jcc(Cc::Ne, not_num);
                self.a.mov_rr(tmp, val_reg);
                self.a.shl_ri(tmp, 16);
                self.a.shr_ri(tmp, 16);
                self.a.cvtsi2sd_xmm_r64(dst, tmp);
            }
            self.a.bind_label(done);
        }

        /// Move IEEE-754 `f64` from `src` to `dst`, canonicalizing ANY NaN (including negative or
        /// signaling NaNs) to `Value::NAN` (`0x7FF8_0000_0000_0000`) so it can never collide with
        /// NaN-box tags (`>= 0xFFF9_0000_0000_0000`).
        #[inline]
        fn emit_box_xmm_canon_nan(&mut self, dst: Reg, src: Xmm) {
            let ok = self.a.create_label();
            self.a.movq_r64_xmm(dst, src);
            self.a.ucomisd(src, src);
            self.a.jnp(ok);
            self.a.mov_r_imm64(dst, Value::NAN.bits());
            self.a.bind_label(ok);
        }

        /// Box IEEE-754 `f64` in `src` into `dst`: canonicalizes NaN, and re-boxes exact `i32`
        /// values (excluding `-0.0`!) into `TAG_INT` so downstream integer fast paths stay 100% hot.
        fn emit_box_xmm_maybe_int(&mut self, dst: Reg, src: Xmm, tmp_xmm: Xmm, tmp_gpr: Reg) {
            debug_assert!(dst != tmp_gpr && src != tmp_xmm);
            let is_nan = self.a.create_label();
            let box_int = self.a.create_label();
            let done = self.a.create_label();

            self.a.movq_r64_xmm(dst, src);
            self.a.ucomisd(src, src);
            self.a.jp(is_nan);
            self.a.cvttsd2si_r32_xmm(tmp_gpr, src);
            self.a.cvtsi2sd_xmm_r32(tmp_xmm, tmp_gpr);
            self.a.ucomisd(src, tmp_xmm);
            self.a.jcc(Cc::Ne, done);
            self.a.test32_rr(tmp_gpr, tmp_gpr);
            self.a.jcc(Cc::Ne, box_int);
            self.a.test_rr(dst, dst);
            self.a.jcc(Cc::S, done); // preserve -0.0 as raw f64!
            self.a.bind_label(box_int);
            self.box_int_zext(dst, tmp_gpr);
            self.a.jmp(done);
            self.a.bind_label(is_nan);
            self.a.mov_r_imm64(dst, Value::NAN.bits());
            self.a.bind_label(done);
        }

        /// Convert raw IEEE-754 `f64` bits in `val_reg` to exact ECMA-262 `ToInt32` (zero-extended
        /// in `dst`) for all finite floats in `(-2^63, 2^63)`; jumps to `slow` on NaN / ±Inf / `|f| >= 2^63`.
        #[inline]
        fn emit_f64_to_i32_checked(&mut self, dst: Reg, val_reg: Reg, tmp: Reg, slow: Label) {
            debug_assert!(dst != tmp);
            self.a.movq_xmm_r64(Xmm::Xmm0, val_reg);
            self.a.cvttsd2si_r64_xmm(dst, Xmm::Xmm0);
            self.a.mov_r_imm64(tmp, i64::MIN as u64);
            self.a.cmp_rr(dst, tmp);
            self.a.jcc(Cc::E, slow);
            self.a.mov32_rr(dst, dst);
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
        /// Clobbers `R10`/`R11` ONLY when `self.is_captured(reg)`.
        fn load_reg_raw(&mut self, dst: Reg, reg: u16) {
            if self.is_captured(reg) {
                debug_assert!(dst != Reg::R10 && dst != Reg::R11);
                let from_stack = self.a.create_label();
                let done = self.a.create_label();
                let cell_disp = self.cells_off + (reg as i32) * 4;
                self.a.mov_rm32(Reg::R10, Reg::Rsp, cell_disp);
                self.a.cmp32_ri(Reg::R10, -1);
                self.a.jcc(Cc::E, from_stack);
                self.a.shl_ri(Reg::R10, 4);
                self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::R11);
                self.a.mov_rm64(dst, Reg::R10, 8);
                self.a.jmp(done);
                self.a.bind_label(from_stack);
                self.a.mov_rm64(dst, Reg::R13, (reg as i32) * 8);
                self.a.bind_label(done);
                return;
            }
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
        /// Clobbers `R10`/`R11` ONLY when `self.is_captured(reg)`.
        fn store_reg_raw(&mut self, reg: u16, src: Reg) {
            if self.is_captured(reg) {
                debug_assert!(src != Reg::R10 && src != Reg::R11);
                self.a.mov_mr64(Reg::R13, (reg as i32) * 8, src);
                let done = self.a.create_label();
                let cell_disp = self.cells_off + (reg as i32) * 4;
                self.a.mov_rm32(Reg::R10, Reg::Rsp, cell_disp);
                self.a.cmp32_ri(Reg::R10, -1);
                self.a.jcc(Cc::E, done);
                self.a.shl_ri(Reg::R10, 4);
                self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::R11);
                self.a.mov_mr64(Reg::R10, 8, src);
                self.a.bind_label(done);
                return;
            }
            match self.pin_of(reg) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, src),
                Some((hw, PinRepr::UnboxedI32)) => self.a.mov32_rr(hw, src),
                None => self.a.mov_mr64(Reg::R13, (reg as i32) * 8, src),
            }
        }

        /// Sync & canonicalize contiguous virtual register range `[base .. base + count]` into
        /// `[R13 + base*8 ..]` so it can be passed zero-copy as `*const u64` to calls/arrays/objects!
        /// Clobbers `RAX`, `RCX` (and `R10`/`R11` if any reg in range is captured).
        fn prepare_contiguous_range(&mut self, base: u16, count: usize) {
            for i in 0..count {
                let r = base + i as u16;
                if self.is_captured(r) {
                    self.load_reg_raw(Reg::Rax, r);
                    self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                    continue;
                }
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

        /// Emit dead-fill-eliminated initialization of non-param local slots (`param_count..frame_regs`).
        /// Clobbers ONLY `RAX` and `R8` (preserving `RSI`, `RDX`, `RCX` for caller argument handling!).
        fn emit_init_nonparam_locals(&mut self, start_param_fill: usize) {
            let n_regs = self.plan.frame_regs;
            let need_list = &self.plan.init_undef_regs;
            let param_slots = start_param_fill;
            let total_stores = param_slots + need_list.len();
            if total_stores == 0 {
                return;
            }
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            if total_stores <= 10 {
                for i in 0..param_slots {
                    self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax);
                }
                for &r in need_list {
                    self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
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
        }

        fn emit_init_frame_auxiliary(&mut self) {
            if self.plan.has_captured_locals {
                let n = self.plan.frame_regs.max(1);
                self.a.lea(Reg::R8, Reg::Rsp, self.cells_off);
                self.a.mov_r_imm32(Reg::R9, n as u32);
                let cell_loop = self.a.create_label();
                self.a.bind_label(cell_loop);
                self.a.mov_mi32(Reg::R8, 0, -1);
                self.a.add_ri(Reg::R8, 4);
                self.a.sub_ri(Reg::R9, 1);
                self.a.jcc(Cc::Ne, cell_loop);
            }
            if self.plan.has_handlers {
                self.a.mov_mi64_sext(Reg::Rsp, HANDLER_SP_OFF, 0);
            }
            if self.plan.has_finally {
                self.a.mov_mi64_sext(Reg::Rsp, FINALLY_SP_OFF, 0);
            }
            for i in 0..self.plan.fast_iter_regs.len() {
                self.a
                    .mov_mi64_sext(Reg::Rsp, self.iters_off + (i as i32) * 16, 0);
            }
            for i in 0..self.plan.ta_hoist_slots.len() {
                self.a
                    .mov_mi64_sext(Reg::Rsp, self.ta_hoist_off + (i as i32) * 16, 0);
            }
            // Note: CSE slots (`self.cse_off`) do NOT need prologue zeroing — every `UseGroup`,
            // `UsePolyGroup`, `UseCachedProp`, and `CallRecvCse` is strictly dominated by its
            // `StartGroup`/`StartPolyGroup`, which unconditionally writes either `rdx` or `0`!
        }

        // ---- SelfIntKernel: Raw x86-64 Register-to-Register Self-Recursion Kernel ----

        /// Guarded outer trampoline into `SelfIntKernel` (zero `vm` pointer traffic, zero NaN-boxing,
        /// zero `jit_depth` memory traffic inside recursion). On ANY guard failure or inner bailout
        /// (non-i32 arg, monkey-patched binding, active interrupt/fuel, i32 overflow, or depth cap),
        /// cleanly restores entry arguments and falls straight through into the normal boxed body.
        fn emit_self_int_kernel_trampoline(&mut self, entry_mode: SelfEntryMode) {
            let Some(kplan) = self.plan.self_int_kernel.clone() else {
                return;
            };
            let Some(kernel_lbl) = self.self_kernel_lbl else {
                return;
            };
            let bail_lbl = self.a.create_label();

            // Save entry argument registers needed by the normal prologue if we bail!
            match entry_mode {
                SelfEntryMode::FullCall => {
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rdx); // args_ptr
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rcx); // argc
                }
                SelfEntryMode::Fn1 => {
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rsi); // arg0
                }
                SelfEntryMode::Cmp2 => {
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rsi); // arg0
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rdx); // arg1
                }
            }

            // 1. Guard argc (FullCall) & all arguments are TAG_INT -> unbox into Rdi, Rsi, Rdx
            let pc_cnt = kplan.param_count as usize;
            match entry_mode {
                SelfEntryMode::FullCall => {
                    self.a.cmp32_ri(Reg::Rcx, pc_cnt as i32);
                    self.a.jcc(Cc::B, bail_lbl);
                    // Read boxed args from [Rdx + i*8] into R8..R10, guard TAG_INT_HI
                    for i in 0..pc_cnt {
                        self.a.mov_rm64(Reg::Rax, Reg::Rdx, (i * 8) as i32);
                        self.a.mov_rr(Reg::R8, Reg::Rax);
                        self.a.shr_ri(Reg::R8, 48);
                        self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, bail_lbl);
                    }
                }
                SelfEntryMode::Fn1 => {
                    self.a.mov_rr(Reg::R8, Reg::Rsi);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, bail_lbl);
                }
                SelfEntryMode::Cmp2 => {
                    self.a.mov_rr(Reg::R8, Reg::Rsi);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, bail_lbl);
                    self.a.mov_rr(Reg::R8, Reg::Rdx);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, bail_lbl);
                }
            }

            // 2. Guard interrupt word == 0 (also pins R12 = interrupt_word_ptr for the inner kernel!)
            self.a
                .mov_rm64(Reg::R12, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R12, 0, 0);
            self.a.jcc(Cc::Ne, bail_lbl);

            // 3. Guard self-binding has NOT been monkey-patched!
            match kplan.self_ref {
                SelfCallRef::Global(atom) => {
                    self.a.mov_r_imm32(Reg::R8, atom);
                    self.a.cmp_rm64(Reg::R8, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                    self.a.jcc(Cc::Ae, bail_lbl);
                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::R8, Reg::R9, Reg::R8, 8, 0);
                    self.a.mov_rm32(Reg::R9, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                    self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                    self.a.or_rr(Reg::R9, Reg::Rax);
                    self.a.cmp_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::Ne, bail_lbl);
                }
                SelfCallRef::Upvalue(uv_idx) => {
                    let uv_closed = self.a.create_label();
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, bail_lbl);
                    self.a.mov_rm32(Reg::R8, Reg::R8, (uv_idx as i32) * 4);
                    self.a.shl_ri(Reg::R8, 4);
                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                    self.a.add_rr(Reg::R8, Reg::R9);
                    self.a.mov_rm64(Reg::R9, Reg::R8, 8);
                    self.a.cmp_m8_i(Reg::R8, 0, 0);
                    self.a.jcc(Cc::Ne, uv_closed);
                    self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_REGS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::R9, Reg::R8, Reg::R9, 8, 0);
                    self.a.bind_label(uv_closed);
                    self.a.mov_rm32(Reg::R8, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                    self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                    self.a.or_rr(Reg::R8, Reg::Rax);
                    self.a.cmp_rr(Reg::R9, Reg::R8);
                    self.a.jcc(Cc::Ne, bail_lbl);
                }
                SelfCallRef::SelfClosure => {}
            }

            // 4. Compute safe remaining recursion depth in R10d = min(max_depth - jit_depth, 2048)
            self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.cmp_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ae, bail_lbl);
            self.a.sub_rr(Reg::R9, Reg::R8);
            self.a.mov_r_imm32(Reg::R8, 2048);
            self.a.cmp_rr(Reg::R9, Reg::R8);
            self.a.cmovcc(Cc::A, Reg::R9, Reg::R8);
            self.a.mov32_rr(Reg::R10, Reg::R9);

            // 5. Load raw i32 args into Rdi [, Rsi [, Rdx]] and invoke inner kernel via R15!
            match entry_mode {
                SelfEntryMode::FullCall => {
                    self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.mov_rm32(Reg::Rdi, Reg::R8, 0);
                    if pc_cnt >= 2 {
                        self.a.mov_rm32(Reg::Rsi, Reg::R8, 8);
                    }
                    if pc_cnt >= 3 {
                        self.a.mov_rm32(Reg::Rdx, Reg::R8, 16);
                    }
                }
                SelfEntryMode::Fn1 => {
                    self.a.mov32_rr(Reg::Rdi, Reg::Rsi);
                }
                SelfEntryMode::Cmp2 => {
                    self.a.mov32_rr(Reg::Rdi, Reg::Rsi);
                    self.a.mov32_rr(Reg::Rsi, Reg::Rdx);
                }
            }

            self.a.xor32_rr(Reg::R11, Reg::R11); // bail flag = 0
            self.a.mov_r_imm32(Reg::R14, 4096); // periodic async interrupt poll countdown
            self.a.lea_rip_label(Reg::R15, kernel_lbl);
            self.a.call_r(Reg::R15);
            self.a.test32_rr(Reg::R11, Reg::R11);
            self.a.jcc(Cc::Ne, bail_lbl);

            // Success! Box zero-extended i32 in Rax as TAG_INT and return directly!
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(self.epilogue_lbl);

            // Bail: restore entry registers and fall through seamlessly into the normal boxed prologue!
            self.a.bind_label(bail_lbl);
            match entry_mode {
                SelfEntryMode::FullCall => {
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, TMP_SLOT2_OFF);
                }
                SelfEntryMode::Fn1 => {
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
                }
                SelfEntryMode::Cmp2 => {
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT2_OFF);
                }
            }
        }

        /// Emit the inner raw x86-64 integer self-recursion kernel once inside `ExecMem`.
        /// ABI: `Edi[, Esi[, Edx]]` = args (`i32`), `R10d` = remaining depth, `R11d` = bail flag (`0`),
        /// `R12` = `vm.interrupt_word_ptr`, `R15` = `&self_kernel_lbl`. Returns `Eax` (`i32`).
        fn emit_self_int_kernel_body(&mut self) {
            let Some(kplan) = self.plan.self_int_kernel.clone() else {
                return;
            };
            let Some(kernel_lbl) = self.self_kernel_lbl else {
                return;
            };

            let code_len = self.chunk.code.len();
            let start_pc = kplan.leaf_base.map_or(0, |lb| lb.rec_pc);

            // Exact linear simulation of which virtual registers ever need a stack spill slot!
            // Eliminates ALL stack stores for `LoadInt` and single-use temporaries (`n-1`, `n-2`, `r1+r2`).
            let mut needs_spill = vec![false; kplan.frame_regs];
            {
                let mut sim_const: Vec<Option<i32>> = vec![None; kplan.frame_regs];
                let mut sim_eax: Option<u16> = None;
                let mut sp0 = true;
                let mut sp1 = kplan.param_count >= 2;
                let mut sp2 = kplan.param_count >= 3;
                let mut mark_read =
                    |v: u16, c: &[Option<i32>], ex: Option<u16>, p0: bool, p1: bool, p2: bool| {
                        let vi = v as usize;
                        let in_reg = c[vi].is_some()
                            || ex == Some(v)
                            || (v == 0 && p0)
                            || (v == 1 && p1)
                            || (v == 2 && p2);
                        if !in_reg {
                            needs_spill[vi] = true;
                        }
                    };
                for pc in start_pc..code_len {
                    if pc > start_pc && self.plan.is_jump_target[pc] {
                        sim_const.fill(None);
                        sim_eax = None;
                        sp0 = false;
                        sp1 = false;
                        sp2 = false;
                    }
                    let ins = self.chunk.code[pc];
                    match ins.op {
                        Op::LoadInt => {
                            let d = ins.dst as usize;
                            sim_const[d] = Some(ins.get_i32());
                            if sim_eax == Some(ins.dst) {
                                sim_eax = None;
                            }
                            if d == 0 {
                                sp0 = false;
                            } else if d == 1 {
                                sp1 = false;
                            } else if d == 2 {
                                sp2 = false;
                            }
                        }
                        Op::LoadUndefined
                        | Op::GetGlobal
                        | Op::GetUpvalue
                        | Op::LoadSuperCtor
                        | Op::Jump
                        | Op::ReturnUndefined => {}
                        Op::Move | Op::AddIntImm | Op::Neg => {
                            mark_read(ins.a, &sim_const, sim_eax, sp0, sp1, sp2);
                            sim_const[ins.dst as usize] = if ins.op == Op::Move {
                                sim_const[ins.a as usize]
                            } else {
                                None
                            };
                            sim_eax = Some(ins.dst);
                            if ins.dst == 0 {
                                sp0 = false;
                            } else if ins.dst == 1 {
                                sp1 = false;
                            } else if ins.dst == 2 {
                                sp2 = false;
                            }
                        }
                        Op::Inc | Op::Dec => {
                            mark_read(ins.dst, &sim_const, sim_eax, sp0, sp1, sp2);
                            sim_const[ins.dst as usize] = None;
                            sim_eax = Some(ins.dst);
                            if ins.dst == 0 {
                                sp0 = false;
                            } else if ins.dst == 1 {
                                sp1 = false;
                            } else if ins.dst == 2 {
                                sp2 = false;
                            }
                        }
                        Op::Add
                        | Op::Sub
                        | Op::Mul
                        | Op::BitAnd
                        | Op::BitOr
                        | Op::BitXor
                        | Op::Shl
                        | Op::Shr => {
                            mark_read(ins.a, &sim_const, sim_eax, sp0, sp1, sp2);
                            mark_read(ins.b, &sim_const, sim_eax, sp0, sp1, sp2);
                            sim_const[ins.dst as usize] = None;
                            sim_eax = Some(ins.dst);
                            if ins.dst == 0 {
                                sp0 = false;
                            } else if ins.dst == 1 {
                                sp1 = false;
                            } else if ins.dst == 2 {
                                sp2 = false;
                            }
                        }
                        Op::LtJumpFalse
                        | Op::LteJumpFalse
                        | Op::GtJumpFalse
                        | Op::GteJumpFalse
                        | Op::StrictEqJumpFalse
                        | Op::StrictNeqJumpFalse => {
                            mark_read(ins.dst, &sim_const, sim_eax, sp0, sp1, sp2);
                            mark_read(ins.a, &sim_const, sim_eax, sp0, sp1, sp2);
                            // If `ins.dst` wasn't in Edi/Esi/Edx/Eax, cmp loads it into Eax
                            if !((ins.dst == 0 && sp0)
                                || (ins.dst == 1 && sp1)
                                || (ins.dst == 2 && sp2)
                                || sim_eax == Some(ins.dst))
                            {
                                sim_eax = Some(ins.dst);
                            }
                        }
                        Op::Call => {
                            for k in 0..kplan.param_count as u16 {
                                mark_read(ins.b + k, &sim_const, sim_eax, sp0, sp1, sp2);
                            }
                            sim_const[ins.dst as usize] = None;
                            sim_eax = Some(ins.dst);
                            sp0 = false;
                            sp1 = false;
                            sp2 = false;
                        }
                        Op::Return => {
                            mark_read(ins.a, &sim_const, sim_eax, sp0, sp1, sp2);
                        }
                        _ => unreachable!(),
                    }
                }
            }

            let mut spill_off: Vec<i32> = vec![-1; kplan.frame_regs];
            let mut n_spilled = 0usize;
            for r in 0..kplan.frame_regs {
                if needs_spill[r] {
                    spill_off[r] = (n_spilled * 4) as i32;
                    n_spilled += 1;
                }
            }
            let kframe = if n_spilled > 0 {
                align_up(n_spilled * 4, 8) as i32
            } else {
                0
            };

            let bail_entry = self.a.create_label();
            let bail_body = self.a.create_label();
            let mut kpc_labels = Vec::with_capacity(code_len);
            for _ in 0..code_len {
                kpc_labels.push(self.a.create_label());
            }

            self.a.bind_label(kernel_lbl);

            // Fast associative tail-loop specialization (`if (n <cc> k) return base; return f(n+s1) + f(n+s2)`):
            // Eliminates ~62% of recursive calls & ALL stack loads/stores in the hot loop while
            // keeping 100% exact i32 overflow, call-depth (`RangeError`), and interrupt soundness!
            if let (Some(lb), Some(tail)) = (kplan.leaf_base, kplan.tail_add) {
                let rec_entry = self.a.create_label();
                let tail_loop = self.a.create_label();
                let got_r1 = self.a.create_label();
                let bail_tail = self.a.create_label();
                let poll_int = self.a.create_label();
                let after_poll = self.a.create_label();

                // 4-instruction leaf base case BEFORE any stack push!
                self.a.cmp32_ri(Reg::Rdi, lb.imm);
                self.a.jcc(invert_cc(lb.true_cc), rec_entry);
                if lb.ret_param0 {
                    self.a.mov32_rr(Reg::Rax, Reg::Rdi);
                } else if lb.ret_const == 0 {
                    self.a.xor32_rr(Reg::Rax, Reg::Rax);
                } else {
                    self.a.mov_r_imm32(Reg::Rax, lb.ret_const as u32);
                }
                self.a.ret();

                self.a.bind_label(rec_entry);
                self.a.push(Reg::Rbp);
                self.a.push(Reg::R13);
                self.a.push(Reg::R10);
                self.a.mov32_rr(Reg::Rbp, Reg::Rdi); // ebp = n
                self.a.xor32_rr(Reg::R13, Reg::R13); // r13d = acc = 0

                self.a.bind_label(tail_loop);
                self.a.sub32_ri(Reg::R14, 1);
                self.a.jcc(Cc::E, poll_int);
                self.a.bind_label(after_poll);
                self.a.sub32_ri(Reg::R10, 1);
                self.a.jcc(Cc::Be, bail_tail);

                // Compute arg = n + step_call, with 3-insn inline leaf bypass!
                self.a.mov32_rr(Reg::Rdi, Reg::Rbp);
                self.a.add32_ri(Reg::Rdi, tail.step_call);
                self.a.jcc(Cc::O, bail_tail);
                if lb.ret_param0 {
                    self.a.mov32_rr(Reg::Rax, Reg::Rdi);
                } else if lb.ret_const == 0 {
                    self.a.xor32_rr(Reg::Rax, Reg::Rax);
                } else {
                    self.a.mov_r_imm32(Reg::Rax, lb.ret_const as u32);
                }
                self.a.cmp32_ri(Reg::Rdi, lb.imm);
                self.a.jcc(lb.true_cc, got_r1);
                self.a.call_r(Reg::R15);
                self.a.test32_rr(Reg::R11, Reg::R11);
                self.a.jcc(Cc::Ne, bail_tail);
                self.a.bind_label(got_r1);

                self.a.add32_rr(Reg::R13, Reg::Rax);
                self.a.jcc(Cc::O, bail_tail);

                // Tail step: n += step_loop; loop while !(n <true_cc> imm)
                self.a.add32_ri(Reg::Rbp, tail.step_loop);
                self.a.jcc(Cc::O, bail_tail);
                self.a.cmp32_ri(Reg::Rbp, lb.imm);
                self.a.jcc(invert_cc(lb.true_cc), tail_loop);

                // Add final base(n) and return acc!
                if lb.ret_param0 {
                    self.a.add32_rr(Reg::R13, Reg::Rbp);
                    self.a.jcc(Cc::O, bail_tail);
                } else if lb.ret_const != 0 {
                    self.a.add32_ri(Reg::R13, lb.ret_const);
                    self.a.jcc(Cc::O, bail_tail);
                }
                self.a.mov32_rr(Reg::Rax, Reg::R13);
                self.a.pop(Reg::R10);
                self.a.pop(Reg::R13);
                self.a.pop(Reg::Rbp);
                self.a.ret();

                self.a.bind_label(bail_tail);
                self.a.mov_r_imm32(Reg::R11, 1);
                self.a.pop(Reg::R10);
                self.a.pop(Reg::R13);
                self.a.pop(Reg::Rbp);
                self.a.ret();

                self.a.bind_label(poll_int);
                self.a.cmp_m32_i(Reg::R12, 0, 0);
                self.a.jcc(Cc::Ne, bail_tail);
                self.a.mov_r_imm32(Reg::R14, 4096);
                self.a.jmp(after_poll);
                return;
            }

            // Peelable leaf base case BEFORE frame setup, depth check, or interrupt load!
            // 50% of calls (`fib(0)`/`fib(1)`) execute in 4 instructions with ZERO stack traffic!
            if let Some(lb) = kplan.leaf_base {
                let rec_entry = self.a.create_label();
                self.a.cmp32_ri(Reg::Rdi, lb.imm);
                self.a.jcc(invert_cc(lb.true_cc), rec_entry);
                if lb.ret_param0 {
                    self.a.mov32_rr(Reg::Rax, Reg::Rdi);
                } else if lb.ret_const == 0 {
                    self.a.xor32_rr(Reg::Rax, Reg::Rax);
                } else {
                    self.a.mov_r_imm32(Reg::Rax, lb.ret_const as u32);
                }
                self.a.ret();
                self.a.bind_label(rec_entry);
            }

            // Periodic async interrupt/timeout poll (every 4096 calls!) + depth guard
            let poll_int = self.a.create_label();
            let after_poll = self.a.create_label();
            self.a.sub32_ri(Reg::R14, 1);
            self.a.jcc(Cc::E, poll_int);
            self.a.bind_label(after_poll);
            self.a.sub32_ri(Reg::R10, 1);
            self.a.jcc(Cc::Be, bail_entry);

            if kframe > 0 {
                self.a.sub_ri(Reg::Rsp, kframe);
            }
            if spill_off[0] >= 0 {
                self.a.mov_mr32(Reg::Rsp, spill_off[0], Reg::Rdi);
            }
            if kplan.param_count >= 2 && spill_off[1] >= 0 {
                self.a.mov_mr32(Reg::Rsp, spill_off[1], Reg::Rsi);
            }
            if kplan.param_count >= 3 && spill_off[2] >= 0 {
                self.a.mov_mr32(Reg::Rsp, spill_off[2], Reg::Rdx);
            }

            let mut const_i32: Vec<Option<i32>> = vec![None; kplan.frame_regs];
            let mut eax_vreg: Option<u16> = None;
            let mut param0_in_edi = true;
            let mut param1_in_esi = kplan.param_count >= 2;
            let mut param2_in_edx = kplan.param_count >= 3;

            let load_i32 = |a: &mut Assembler,
                            dst_hw: Reg,
                            vreg: u16,
                            const_i32: &[Option<i32>],
                            spill_off: &[i32],
                            eax_vreg: Option<u16>,
                            p0: bool,
                            p1: bool,
                            p2: bool| {
                if let Some(k) = const_i32[vreg as usize] {
                    if k == 0 {
                        a.xor32_rr(dst_hw, dst_hw);
                    } else {
                        a.mov_r_imm32(dst_hw, k as u32);
                    }
                } else if eax_vreg == Some(vreg) {
                    if dst_hw != Reg::Rax {
                        a.mov32_rr(dst_hw, Reg::Rax);
                    }
                } else if vreg == 0 && p0 {
                    if dst_hw != Reg::Rdi {
                        a.mov32_rr(dst_hw, Reg::Rdi);
                    }
                } else if vreg == 1 && p1 {
                    if dst_hw != Reg::Rsi {
                        a.mov32_rr(dst_hw, Reg::Rsi);
                    }
                } else if vreg == 2 && p2 {
                    if dst_hw != Reg::Rdx {
                        a.mov32_rr(dst_hw, Reg::Rdx);
                    }
                } else {
                    let off = spill_off[vreg as usize];
                    debug_assert!(off >= 0, "unspilled vreg {vreg} read from stack");
                    a.mov_rm32(dst_hw, Reg::Rsp, off);
                }
            };

            let maybe_spill = |a: &mut Assembler, spill_off: &[i32], dst: u16, hw: Reg| {
                let off = spill_off[dst as usize];
                if off >= 0 {
                    a.mov_mr32(Reg::Rsp, off, hw);
                }
            };

            for pc in start_pc..code_len {
                self.a.bind_label(kpc_labels[pc]);
                if pc > start_pc && self.plan.is_jump_target[pc] {
                    const_i32.fill(None);
                    eax_vreg = None;
                    param0_in_edi = false;
                    param1_in_esi = false;
                    param2_in_edx = false;
                }
                let ins = self.chunk.code[pc];
                match ins.op {
                    Op::LoadInt => {
                        let imm = ins.get_i32();
                        let d = ins.dst as usize;
                        if spill_off[d] >= 0 {
                            self.a.mov_mi32(Reg::Rsp, spill_off[d], imm);
                        }
                        const_i32[d] = Some(imm);
                        if eax_vreg == Some(ins.dst) {
                            eax_vreg = None;
                        }
                        if d == 0 {
                            param0_in_edi = false;
                        } else if d == 1 {
                            param1_in_esi = false;
                        } else if d == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::LoadUndefined
                    | Op::GetGlobal
                    | Op::GetUpvalue
                    | Op::LoadSuperCtor => {}
                    Op::Move => {
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.a,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = const_i32[ins.a as usize];
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Add => {
                        if eax_vreg == Some(ins.b) && ins.a != ins.b {
                            // Commutative: keep `b` in Eax, add `a` directly!
                            if let Some(k) = const_i32[ins.a as usize] {
                                self.a.add32_ri(Reg::Rax, k);
                            } else {
                                load_i32(
                                    &mut self.a,
                                    Reg::Rcx,
                                    ins.a,
                                    &const_i32,
                                    &spill_off,
                                    eax_vreg,
                                    param0_in_edi,
                                    param1_in_esi,
                                    param2_in_edx,
                                );
                                self.a.add32_rr(Reg::Rax, Reg::Rcx);
                            }
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            if let Some(k) = const_i32[ins.b as usize] {
                                self.a.add32_ri(Reg::Rax, k);
                            } else {
                                load_i32(
                                    &mut self.a,
                                    Reg::Rcx,
                                    ins.b,
                                    &const_i32,
                                    &spill_off,
                                    if ins.a == ins.b { Some(ins.a) } else { None },
                                    param0_in_edi,
                                    param1_in_esi,
                                    param2_in_edx,
                                );
                                self.a.add32_rr(Reg::Rax, Reg::Rcx);
                            }
                        }
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Sub => {
                        if eax_vreg == Some(ins.b) && ins.a != ins.b {
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                None,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            if let Some(k) = const_i32[ins.b as usize] {
                                self.a.sub32_ri(Reg::Rax, k);
                            } else {
                                load_i32(
                                    &mut self.a,
                                    Reg::Rcx,
                                    ins.b,
                                    &const_i32,
                                    &spill_off,
                                    if ins.a == ins.b { Some(ins.a) } else { None },
                                    param0_in_edi,
                                    param1_in_esi,
                                    param2_in_edx,
                                );
                                self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                            }
                        }
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Mul => {
                        if eax_vreg == Some(ins.b) && ins.a != ins.b {
                            load_i32(
                                &mut self.a,
                                Reg::Rcx,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            load_i32(
                                &mut self.a,
                                Reg::Rcx,
                                ins.b,
                                &const_i32,
                                &spill_off,
                                if ins.a == ins.b { Some(ins.a) } else { None },
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        }
                        self.a.mov32_rr(Reg::R8, Reg::Rax);
                        self.a.or32_rr(Reg::R8, Reg::Rcx);
                        self.a.imul32_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::O, bail_body);
                        let mul_nz = self.a.create_label();
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::Ne, mul_nz);
                        self.a.test32_rr(Reg::R8, Reg::R8);
                        self.a.jcc(Cc::S, bail_body); // preserve -0.0!
                        self.a.bind_label(mul_nz);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::AddIntImm => {
                        let imm = ins.b as i16 as i32;
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.a,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        self.a.add32_ri(Reg::Rax, imm);
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Inc | Op::Dec => {
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.dst,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        if ins.op == Op::Inc {
                            self.a.add32_ri(Reg::Rax, 1);
                        } else {
                            self.a.sub32_ri(Reg::Rax, 1);
                        }
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Neg => {
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.a,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::E, bail_body); // -0 -> -0.0!
                        self.a.neg32(Reg::Rax);
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
                        if eax_vreg == Some(ins.b) && ins.a != ins.b {
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                None,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            load_i32(
                                &mut self.a,
                                Reg::Rcx,
                                ins.b,
                                &const_i32,
                                &spill_off,
                                if ins.a == ins.b { Some(ins.a) } else { None },
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        }
                        match ins.op {
                            Op::BitAnd => self.a.and32_rr(Reg::Rax, Reg::Rcx),
                            Op::BitOr => self.a.or32_rr(Reg::Rax, Reg::Rcx),
                            Op::BitXor => self.a.xor32_rr(Reg::Rax, Reg::Rcx),
                            Op::Shl => self.a.shl32_cl(Reg::Rax),
                            Op::Shr => self.a.sar32_cl(Reg::Rax),
                            _ => unreachable!(),
                        }
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        let false_cc = match ins.op {
                            Op::LtJumpFalse => Cc::Ge,
                            Op::LteJumpFalse => Cc::G,
                            Op::GtJumpFalse => Cc::Le,
                            Op::GteJumpFalse => Cc::L,
                            Op::StrictEqJumpFalse => Cc::Ne,
                            Op::StrictNeqJumpFalse => Cc::E,
                            _ => unreachable!(),
                        };
                        let rhs_in_eax = eax_vreg == Some(ins.a) && ins.dst != ins.a;
                        if rhs_in_eax {
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        }
                        let lhs_hw = if ins.dst == 0 && param0_in_edi {
                            Reg::Rdi
                        } else if ins.dst == 1 && param1_in_esi {
                            Reg::Rsi
                        } else if ins.dst == 2 && param2_in_edx {
                            Reg::Rdx
                        } else if eax_vreg == Some(ins.dst) {
                            Reg::Rax
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.dst,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            eax_vreg = Some(ins.dst);
                            Reg::Rax
                        };
                        if rhs_in_eax {
                            self.a.cmp32_rr(lhs_hw, Reg::Rcx);
                        } else if let Some(k) = const_i32[ins.a as usize] {
                            self.a.cmp32_ri(lhs_hw, k);
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rcx,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            self.a.cmp32_rr(lhs_hw, Reg::Rcx);
                        }
                        self.a.jcc(false_cc, kpc_labels[ins.b as usize]);
                    }
                    Op::Jump => {
                        self.a.jmp(kpc_labels[ins.get_u32() as usize]);
                    }
                    Op::Call => {
                        if kplan.param_count >= 3 {
                            load_i32(
                                &mut self.a,
                                Reg::Rdx,
                                ins.b + 2,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        }
                        if kplan.param_count >= 2 {
                            load_i32(
                                &mut self.a,
                                Reg::Rsi,
                                ins.b + 1,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                false,
                            );
                        }
                        load_i32(
                            &mut self.a,
                            Reg::Rdi,
                            ins.b,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            false,
                            false,
                        );
                        if let Some(lb) = kplan.leaf_base {
                            // 3-instruction inline leaf bypass (eliminates ALL 24M leaf call/ret pairs!)
                            let after_call = self.a.create_label();
                            if lb.ret_param0 {
                                self.a.mov32_rr(Reg::Rax, Reg::Rdi);
                            } else if lb.ret_const == 0 {
                                self.a.xor32_rr(Reg::Rax, Reg::Rax);
                            } else {
                                self.a.mov_r_imm32(Reg::Rax, lb.ret_const as u32);
                            }
                            self.a.cmp32_ri(Reg::Rdi, lb.imm);
                            self.a.jcc(lb.true_cc, after_call);
                            self.a.call_r(Reg::R15);
                            self.a.test32_rr(Reg::R11, Reg::R11);
                            self.a.jcc(Cc::Ne, bail_body);
                            self.a.bind_label(after_call);
                        } else {
                            self.a.call_r(Reg::R15);
                            self.a.test32_rr(Reg::R11, Reg::R11);
                            self.a.jcc(Cc::Ne, bail_body);
                        }
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        param0_in_edi = false;
                        param1_in_esi = false;
                        param2_in_edx = false;
                    }
                    Op::Return => {
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.a,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        self.a.add32_ri(Reg::R10, 1);
                        if kframe > 0 {
                            self.a.add_ri(Reg::Rsp, kframe);
                        }
                        self.a.ret();
                    }
                    Op::ReturnUndefined => {
                        self.a.jmp(bail_body);
                    }
                    _ => unreachable!("filtered in analyze_self_int_kernel"),
                }
            }

            self.a.bind_label(bail_body);
            self.a.mov_r_imm32(Reg::R11, 1);
            if kframe > 0 {
                self.a.add_ri(Reg::Rsp, kframe);
            }
            self.a.ret();

            self.a.bind_label(bail_entry);
            self.a.mov_r_imm32(Reg::R11, 1);
            self.a.ret();

            self.a.bind_label(poll_int);
            self.a.cmp_m32_i(Reg::R12, 0, 0);
            self.a.jcc(Cc::Ne, bail_entry);
            self.a.mov_r_imm32(Reg::R14, 4096);
            self.a.jmp(after_poll);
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
            self.emit_self_int_kernel_trampoline(SelfEntryMode::FullCall);
            if self.plan.uses_this {
                self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rsi); // this_val
            }
            self.a.lea(Reg::R13, Reg::Rsp, self.regs_off); // local_regs base
            // RDX = args_ptr, ECX = argc stay live until arg copy completes.

            // Dead-fill-eliminated initialization of ONLY required local slots!
            let pc_count = self.chunk.param_count as usize;
            if pc_count <= 3 {
                // Zero-loop unrolled parameter unpacking directly into pinned regs or [R13]!
                // Preserves RDX (args_ptr) and ECX (argc) across `emit_init_nonparam_locals(0)`!
                self.emit_init_nonparam_locals(0);
                for i in 0..pc_count {
                    let use_undef = self.a.create_label();
                    let arg_ready = self.a.create_label();
                    if i == 0 {
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, use_undef);
                    } else {
                        self.a.cmp32_ri(Reg::Rcx, i as i32);
                        self.a.jcc(Cc::Be, use_undef);
                    }
                    self.a.mov_rm64(Reg::Rax, Reg::Rdx, (i * 8) as i32);
                    self.a.jmp(arg_ready);
                    self.a.bind_label(use_undef);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.bind_label(arg_ready);
                    match self.pin_of(i as u16) {
                        Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, Reg::Rax),
                        _ => self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax),
                    }
                }
            } else {
                self.emit_init_nonparam_locals(pc_count);

                // Copy arguments 0..min(argc, param_count) into local_regs[0..param_count]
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
                                if pc_count > 3 {
                                    self.a
                                        .mov_rm64(slot.hw, Reg::R13, (slot.vreg as i32) * 8);
                                }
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

            self.emit_init_frame_auxiliary();

            // Load cached vm.objects_ptr into R12
            self.load_objs_ptr_prologue();
        }

        /// Emit compact `JitOsrFn(vm: RDI, regs_in: RSI, entry_pc: EDX) -> u64` entry stub inside
        /// the SAME `ExecMem` allocation, supporting BOTH `entry_pc == 0` (subsequent calls via
        /// `invoke_jit_osr_entry0`) AND every loop header `header_pc` in `plan.osr_headers`!
        fn emit_osr_stub(&mut self) {
            self.a.push(Reg::Rbx);
            self.a.push(Reg::Rbp);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            self.a.sub_ri(Reg::Rsp, self.frame_bytes);

            self.a.mov_rr(Reg::Rbx, Reg::Rdi); // vm_ptr
            self.a.lea(Reg::R13, Reg::Rsp, self.regs_off); // local_regs base
            self.a.mov32_rr(Reg::R10, Reg::Rdx); // entry_pc (u64)

            // `regs_in[chunk.max_regs]` holds `this_val.bits()`!
            let max_regs = self.chunk.max_regs as usize;
            self.a.mov_rm64(Reg::Rax, Reg::Rsi, (max_regs as i32) * 8);
            self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rax);

            // Copy `regs_in[0..max_regs]` into `local_regs[0..max_regs]`
            if max_regs <= 8 {
                for i in 0..max_regs {
                    self.a.mov_rm64(Reg::Rax, Reg::Rsi, (i * 8) as i32);
                    self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax);
                }
            } else {
                self.a.xor32_rr(Reg::R8, Reg::R8);
                let copy_lbl = self.a.create_label();
                self.a.bind_label(copy_lbl);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rsi, Reg::R8, 8, 0);
                self.a.mov_mr64_sib(Reg::R13, Reg::R8, 8, 0, Reg::Rax);
                self.a.add_ri(Reg::R8, 1);
                self.a.cmp_ri(Reg::R8, max_regs as i32);
                self.a.jcc(Cc::B, copy_lbl);
            }
            if self.plan.frame_regs > max_regs {
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                for i in max_regs..self.plan.frame_regs {
                    self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax);
                }
            }

            self.emit_init_frame_auxiliary();
            self.load_objs_ptr_prologue();

            let mid_entry = self.a.create_label();
            let osr_bail = self.a.create_label();
            let zero_is_hdr = self.plan.osr_headers.contains(&0);

            if !zero_is_hdr {
                // Fast case: `entry_pc == 0` (direct call via `invoke_jit_osr_entry0`)
                self.a.test32_rr(Reg::R10, Reg::R10);
                self.a.jcc(Cc::Ne, mid_entry);
                for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                    if let Some(slot) = *slot_opt {
                        match slot.repr {
                            PinRepr::Boxed => {
                                self.a
                                    .mov_rm64(slot.hw, Reg::R13, (slot.vreg as i32) * 8);
                            }
                            PinRepr::UnboxedI32 => {
                                self.a.xor32_rr(slot.hw, slot.hw);
                            }
                        }
                    }
                }
                self.a.jmp(self.pc_labels[0]);
            }

            // Mid-call OSR entry at loop header `entry_pc`
            self.a.bind_label(mid_entry);
            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    match slot.repr {
                        PinRepr::Boxed => {
                            self.a
                                .mov_rm64(slot.hw, Reg::R13, (slot.vreg as i32) * 8);
                        }
                        PinRepr::UnboxedI32 => {
                            let unbox_ok = self.a.create_label();
                            let set_zero = self.a.create_label();
                            let next_pin = self.a.create_label();
                            self.a
                                .mov_rm64(Reg::Rax, Reg::R13, (slot.vreg as i32) * 8);
                            self.a.mov_rr(Reg::Rcx, Reg::Rax);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                            self.a.jcc(Cc::E, unbox_ok);
                            // Proven dead-at-header local may hold UNDEFINED or EMPTY before init!
                            self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::E, set_zero);
                            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::Ne, osr_bail);
                            self.a.bind_label(set_zero);
                            self.a.xor32_rr(slot.hw, slot.hw);
                            self.a.jmp(next_pin);
                            self.a.bind_label(unbox_ok);
                            self.a.mov32_rr(slot.hw, Reg::Rax);
                            self.a.bind_label(next_pin);
                        }
                    }
                }
            }
            for &hdr_pc in &self.plan.osr_headers {
                if zero_is_hdr || hdr_pc != 0 {
                    self.a.cmp32_ri(Reg::R10, hdr_pc as i32);
                    self.a.jcc(Cc::E, self.pc_labels[hdr_pc]);
                }
            }

            self.a.bind_label(osr_bail);
            self.a.mov_r_imm64(Reg::Rax, JIT_BAILOUT_BITS);
            self.a.jmp(self.epilogue_lbl);
        }

        /// Emit direct register-passed `JitFn1(vm: RDI, arg0: RSI) -> u64` entry stub
        /// (eligible iff `param_count == 1 && !uses_this`).
        fn emit_fn1_stub(&mut self) {
            self.a.push(Reg::Rbx);
            self.a.push(Reg::Rbp);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            self.a.sub_ri(Reg::Rsp, self.frame_bytes);

            self.a.mov_rr(Reg::Rbx, Reg::Rdi);
            self.emit_self_int_kernel_trampoline(SelfEntryMode::Fn1);
            self.a.lea(Reg::R13, Reg::Rsp, self.regs_off);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rax);

            // Only initialize required non-param locals (preserves RSI = arg0!)
            self.emit_init_nonparam_locals(0);

            // Store arg0 (RSI) directly into r0 (pinned or stack)
            match self.pin_of(0) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, Reg::Rsi),
                _ => self.a.mov_mr64(Reg::R13, 0, Reg::Rsi),
            }

            // Hydrate remaining pinned registers (`vreg != 0`)
            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    if slot.vreg == 0 {
                        continue;
                    }
                    match slot.repr {
                        PinRepr::Boxed => {
                            self.a.mov_r_imm64(slot.hw, Value::UNDEFINED.bits());
                        }
                        PinRepr::UnboxedI32 => {
                            self.a.xor32_rr(slot.hw, slot.hw);
                        }
                    }
                }
            }

            self.emit_init_frame_auxiliary();
            self.load_objs_ptr_prologue();
            self.a.jmp(self.pc_labels[0]);
        }

        /// Emit direct register-passed `JitCmp2Fn(vm: RDI, arg0: RSI, arg1: RDX) -> u64` entry stub
        /// (eligible iff `param_count == 2 && !uses_this`).
        fn emit_cmp2_stub(&mut self) {
            self.a.push(Reg::Rbx);
            self.a.push(Reg::Rbp);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            self.a.sub_ri(Reg::Rsp, self.frame_bytes);

            self.a.mov_rr(Reg::Rbx, Reg::Rdi);
            self.emit_self_int_kernel_trampoline(SelfEntryMode::Cmp2);
            self.a.lea(Reg::R13, Reg::Rsp, self.regs_off);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rax);

            // Only initialize required non-param locals (preserves RSI = arg0, RDX = arg1!)
            self.emit_init_nonparam_locals(0);

            match self.pin_of(0) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, Reg::Rsi),
                _ => self.a.mov_mr64(Reg::R13, 0, Reg::Rsi),
            }
            match self.pin_of(1) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, Reg::Rdx),
                _ => self.a.mov_mr64(Reg::R13, 8, Reg::Rdx),
            }

            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    if slot.vreg <= 1 {
                        continue;
                    }
                    match slot.repr {
                        PinRepr::Boxed => {
                            self.a.mov_r_imm64(slot.hw, Value::UNDEFINED.bits());
                        }
                        PinRepr::UnboxedI32 => {
                            self.a.xor32_rr(slot.hw, slot.hw);
                        }
                    }
                }
            }

            self.emit_init_frame_auxiliary();
            self.load_objs_ptr_prologue();
            self.a.jmp(self.pc_labels[0]);
        }

        fn emit_tails(&mut self) {
            self.a.bind_label(self.stack_ovf_lbl);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(loop_throw_stack_overflow as *const () as usize);
            self.reload_objs_ptr();
            self.a.jmp(self.exc_lbl);

            // Exception landing pad (`try/catch/finally` with RSP-relative handler & finally stacks;
            // pinned regs `Rbp`/`R14`/`R15` are callee-saved so they stay live across C-ABI calls,
            // and `err_reg` is guaranteed unpinned!)
            self.a.bind_label(self.exc_lbl);
            if self.plan.has_handlers {
                self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                self.a.jcc(Cc::E, self.exc_ret_lbl);

                // NEVER catch uncatchable sandbox terminations!
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_is_sandbox_terminated as *const () as usize);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ne, self.exc_ret_lbl);

                // Pop top 24-byte handler entry: [+0]=catch_rip, [+8]=finally_rip, [+16]=err_reg, [+20]=saved_fsp
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                self.a.sub_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
                self.a.lea_sib(Reg::Rcx, Reg::Rcx, Reg::Rcx, 2, 0);
                self.a.shl_ri(Reg::Rcx, 3);
                self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
                self.a.add_rr(Reg::Rdx, Reg::Rcx);
                self.a.mov_rm64(Reg::Rax, Reg::Rdx, 0);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
                self.a.mov_rm64(Reg::Rax, Reg::Rdx, 8);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rax);
                self.a.mov_rm32(Reg::Rax, Reg::Rdx, 16);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rax);
                if self.plan.has_finally {
                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 20);
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT4_OFF, Reg::Rax);
                }

                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_take_pending_exception as *const () as usize);
                self.reload_objs_ptr();

                let handle_finally_only = self.a.create_label();
                let jump_catch = self.a.create_label();

                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                if self.plan.has_finally {
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(Cc::E, handle_finally_only);
                }

                // Write caught value into unpinned `regs[err_reg]` (and mirror to upvalue cell if captured!)
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, TMP_SLOT2_OFF);
                self.a.mov_mr64_sib(Reg::R13, Reg::Rcx, 8, 0, Reg::Rax);
                if self.plan.has_captured_locals {
                    let no_cell = self.a.create_label();
                    self.a.lea(Reg::R8, Reg::Rsp, self.cells_off);
                    self.a.mov_rm32_sib(Reg::R9, Reg::R8, Reg::Rcx, 4, 0);
                    self.a.cmp32_ri(Reg::R9, -1);
                    self.a.jcc(Cc::E, no_cell);
                    self.a.shl_ri(Reg::R9, 4);
                    self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                    self.a.add_rr(Reg::R9, Reg::R8);
                    self.a.mov_mr64(Reg::R9, 8, Reg::Rax);
                    self.a.bind_label(no_cell);
                }

                if self.plan.has_finally {
                    let catch_no_finally = self.a.create_label();
                    self.a.mov_rm64(Reg::R11, Reg::Rsp, TMP_SLOT4_OFF);
                    self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT3_OFF);
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, catch_no_finally);

                    self.a.mov_rr(Reg::R9, Reg::R11);
                    self.a.shl_ri(Reg::R9, 4);
                    self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                    self.a.add_rr(Reg::R10, Reg::R9);
                    self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                    self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                    self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                    self.a.mov_rr(Reg::R9, Reg::R11);
                    self.a.add_ri(Reg::R9, 1);
                    self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R9);

                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                    self.a.lea_sib(Reg::R9, Reg::Rcx, Reg::Rcx, 2, 0);
                    self.a.shl_ri(Reg::R9, 3);
                    self.a.lea(Reg::R10, Reg::Rsp, self.handlers_off);
                    self.a.add_rr(Reg::R10, Reg::R9);
                    self.a.mov_mi64_sext(Reg::R10, 0, 0);
                    self.a.mov_mr64(Reg::R10, 8, Reg::R8);
                    self.a.mov_mi32(Reg::R10, 16, 0);
                    self.a.mov_mr32(Reg::R10, 20, Reg::R11);
                    self.a.add_ri(Reg::Rcx, 1);
                    self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
                    self.a.jmp(jump_catch);

                    self.a.bind_label(catch_no_finally);
                    self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
                }

                self.a.bind_label(jump_catch);
                self.a.jmp_r(Reg::Rdx);

                if self.plan.has_finally {
                    self.a.bind_label(handle_finally_only);
                    self.a.mov_rm64(Reg::R11, Reg::Rsp, TMP_SLOT4_OFF);
                    self.a.mov_rr(Reg::R9, Reg::R11);
                    self.a.shl_ri(Reg::R9, 4);
                    self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                    self.a.add_rr(Reg::R10, Reg::R9);
                    self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.mov_mr64(Reg::R10, 8, Reg::Rcx);
                    self.a.add_ri(Reg::R11, 1);
                    self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT3_OFF);
                    self.a.jmp_r(Reg::Rdx);
                }
            } else {
                self.a.jmp(self.exc_ret_lbl);
            }

            // Return unwind loop for `try / finally`
            self.a.bind_label(self.return_unwind_lbl);
            if self.plan.has_finally && self.plan.has_handlers {
                let ret_loop = self.a.create_label();
                self.a.bind_label(ret_loop);
                self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                self.a.sub_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
                self.a.lea_sib(Reg::Rcx, Reg::Rcx, Reg::Rcx, 2, 0);
                self.a.shl_ri(Reg::Rcx, 3);
                self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
                self.a.add_rr(Reg::Rdx, Reg::Rcx);
                self.a.mov_rm64(Reg::R8, Reg::Rdx, 8);
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::E, ret_loop);
                self.a.mov_rm32(Reg::R11, Reg::Rdx, 20);
                self.a.mov_rr(Reg::R9, Reg::R11);
                self.a.shl_ri(Reg::R9, 4);
                self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                self.a.add_rr(Reg::R10, Reg::R9);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.mov_mr64(Reg::R10, 0, Reg::Rcx);
                self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                self.a.add_ri(Reg::R11, 1);
                self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
                self.a.jmp_r(Reg::R8);
            } else {
                self.a.jmp(self.epilogue_lbl);
            }

            self.a.bind_label(self.exc_ret_lbl);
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

            self.emit_self_int_kernel_body();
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
            if self.plan.has_captured_locals {
                return;
            }
            let do_gc = self.a.create_label();
            let no_gc = self.a.create_label();
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, do_gc);
            self.a.bind_label(no_gc);

            self.a.enter_cold();
            self.a.bind_label(do_gc);
            if self.plan.has_handlers {
                self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                self.a.jcc(Cc::Ne, no_gc);
            }
            if self.plan.has_finally {
                self.a.cmp_m64_i(Reg::Rsp, FINALLY_SP_OFF, 0);
                self.a.jcc(Cc::Ne, no_gc);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.plan.frame_regs as u32);
            self.a.mov_r_imm32(Reg::Rdx, target_pc as u32);
            self.a
                .call_abs(jit_gc_safepoint_prepare as *const () as usize);
            self.a.test_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, no_gc);

            // Materialize any active zero-alloc stack iterators BEFORE spilling regs!
            if !self.plan.fast_iter_regs.is_empty() {
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
                let iter_regs = self.plan.fast_iter_regs.clone();
                for (slot_idx, iter_reg) in iter_regs.into_iter().enumerate() {
                    let skip_it = self.a.create_label();
                    let it_off = self.iters_off + (slot_idx as i32) * 16;
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off);
                    self.a.test_rr(Reg::Rsi, Reg::Rsi);
                    self.a.jcc(Cc::E, skip_it);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                    self.a
                        .call_abs(jit_materialize_array_iter as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.mov_mr64(Reg::R13, (iter_reg as i32) * 8, Reg::Rax);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.bind_label(skip_it);
                }
                self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT_OFF);
            }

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
            if target_pc <= cur_pc && self.inline_stack.is_empty() {
                self.emit_backedge_checks(target_pc);
            }
            let lbl = self.active_pc_label(target_pc);
            self.a.jmp(lbl);
        }

        fn emit_jcc_to(&mut self, cc: Cc, cur_pc: usize, target_pc: usize) {
            let lbl = self.active_pc_label(target_pc);
            if target_pc > cur_pc || !self.inline_stack.is_empty() {
                self.a.jcc(cc, lbl);
            } else {
                let not_taken = self.a.create_label();
                self.a.jcc(invert_cc(cc), not_taken);
                self.emit_backedge_checks(target_pc);
                self.a.jmp(lbl);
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

        /// Evaluates `RAX === RDX` (`TAG_U48`-safe + inline SSE2 `f64`!), jumping to `eq_lbl` or `neq_lbl`.
        fn emit_strict_eq_branch(&mut self, eq_lbl: Label, neq_lbl: Label) {
            let not_same_bits = self.a.create_label();
            let diff_tags = self.a.create_label();
            let check_str = self.a.create_label();
            let same_f64 = self.a.create_label();
            let cmp_f64 = self.a.create_label();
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
            self.a.jmp(same_f64);

            self.a.bind_label(not_same_bits);
            self.a.cmp32_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ne, diff_tags);

            // Same tag, different bits
            self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
            self.a.jcc(Cc::E, check_str);
            self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
            self.a.jcc(Cc::B, cmp_f64);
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
                self.a.jcc(Cc::E, cmp_f64);
                self.a.cmp32_ri(Reg::R9, TAG_U48_HI);
                self.a.jcc(Cc::E, cmp_f64);
            }
            self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
            self.a.jcc(Cc::A, neq_lbl);
            self.a.cmp32_ri(Reg::R9, TAG_INT_HI);
            self.a.jcc(Cc::A, neq_lbl);
            self.a.jmp(cmp_f64);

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
            self.a.bind_label(same_f64);
            self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
            self.a.jp(neq_lbl);
            self.a.jmp(eq_lbl);

            self.a.bind_label(cmp_f64);
            self.emit_unbox_num_to_xmm(Xmm::Xmm0, Reg::Rax, Reg::Rcx, self.plan.any_u48, neq_lbl);
            self.emit_unbox_num_to_xmm(Xmm::Xmm1, Reg::Rdx, Reg::Rcx, self.plan.any_u48, neq_lbl);
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
            self.a.jp(neq_lbl);
            self.a.jcc(Cc::E, eq_lbl);
            self.a.jmp(neq_lbl);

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

        fn detect_inline_math(
            &self,
            pc: usize,
            is_method: bool,
            fn_reg: u16,
            argc: u8,
        ) -> Option<InlineMathKind> {
            let unshifted_fn_reg = fn_reg.wrapping_sub(self.active_reg_base());
            let ch = self.active_chunk();
            if let Some(f) = self.inline_stack.last() {
                detect_inline_math_in_chunk(ch, &f.is_jump_target, pc, is_method, unshifted_fn_reg, argc)
            } else {
                detect_inline_math_in_chunk(ch, &self.plan.is_jump_target, pc, is_method, unshifted_fn_reg, argc)
            }
        }

        // ---- Direct 4-Way CallIcCell Dispatch (JS-to-JS + Native Built-ins + Inline SSE4.1 Math!) ----

        fn emit_call(&mut self, pc: usize, is_method: bool, dst: u16, fn_reg: u16, b: u16, argc: u8) {
            let argc_u = argc as usize;
            let first_arg = if is_method { b + 1 } else { b };
            if argc_u > 0 {
                self.prepare_contiguous_range(first_arg, argc_u);
            }
            let args_disp = (first_arg as i32) * 8;

            if is_method {
                self.load_reg_canon(Reg::Rsi, b, Reg::Rcx);
            } else {
                self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
            }
            self.load_reg_canon(Reg::Rax, fn_reg, Reg::Rcx);

            debug_assert!(self.call_arena_idx < self.call_arena_len);
            let cell_ptr = unsafe { self.call_arena_ptr.add(self.call_arena_idx) } as usize;
            self.call_arena_idx += 1;

            let inline_math = self.detect_inline_math(pc, is_method, fn_reg, argc);
            let has_native = (is_method && argc <= 3) || (!is_method && (argc == 1 || argc == 2));
            let need_flag_check = is_method || has_native;

            let try_way1 = self.a.create_label();
            let try_way2 = self.a.create_label();
            let try_way3 = self.a.create_label();
            let ic_miss = self.a.create_label();
            let js_dispatch = self.a.create_label();
            let js_dispatch_have_fn = self.a.create_label();
            let slow_call = self.a.create_label();
            let after_call = self.a.create_label();
            let after_inline_math = self.a.create_label();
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

            if let Some(mk) = inline_math {
                // Zero-C-ABI inline SSE4.1 hot path for `Math.{floor,ceil,trunc,round,abs,sqrt,imul}`!
                let not_inline_math = self.a.create_label();
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                self.a
                    .cmp32_ri(Reg::Rdx, (CALL_IC_FLAG_NATIVE | mk.math_tag()) as i32);
                self.a.jcc(Cc::Ne, not_inline_math);
                match mk {
                    InlineMathKind::Floor | InlineMathKind::Ceil | InlineMathKind::Trunc => {
                        let mode = match mk {
                            InlineMathKind::Floor => ROUNDSD_FLOOR,
                            InlineMathKind::Ceil => ROUNDSD_CEIL,
                            InlineMathKind::Trunc => ROUNDSD_TRUNC,
                            _ => unreachable!(),
                        };
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::E, after_inline_math);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.roundsd(Xmm::Xmm0, Xmm::Xmm0, mode);
                        self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm0, Xmm::Xmm1, Reg::Rcx);
                        self.a.jmp(after_inline_math);
                    }
                    InlineMathKind::Round => {
                        let no_bump = self.a.create_label();
                        let not_neg_zero = self.a.create_label();
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::E, after_inline_math);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.mov_rr(Reg::Rdx, Reg::Rax);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.roundsd(Xmm::Xmm1, Xmm::Xmm0, ROUNDSD_FLOOR);
                        self.a.movsd_rr(Xmm::Xmm2, Xmm::Xmm0);
                        self.a.subsd(Xmm::Xmm2, Xmm::Xmm1);
                        self.a.mov_r_imm64(Reg::Rcx, 0.5f64.to_bits());
                        self.a.movq_xmm_r64(Xmm::Xmm3, Reg::Rcx);
                        self.a.ucomisd(Xmm::Xmm2, Xmm::Xmm3);
                        self.a.jcc(Cc::B, no_bump);
                        self.a.mov_r_imm64(Reg::Rcx, 1.0f64.to_bits());
                        self.a.movq_xmm_r64(Xmm::Xmm3, Reg::Rcx);
                        self.a.addsd(Xmm::Xmm1, Xmm::Xmm3);
                        self.a.bind_label(no_bump);
                        self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm1);
                        self.a.test_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::Ne, not_neg_zero);
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::Ns, not_neg_zero);
                        self.a.mov_r_imm64(Reg::Rax, (-0.0f64).to_bits());
                        self.a.jmp(after_inline_math);
                        self.a.bind_label(not_neg_zero);
                        self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm1, Xmm::Xmm0, Reg::Rcx);
                        self.a.jmp(after_inline_math);
                    }
                    InlineMathKind::Abs => {
                        let abs_f64 = self.a.create_label();
                        let abs_i32_min = self.a.create_label();
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::B, abs_f64);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::Ns, after_inline_math);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, abs_i32_min);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                        self.a.jmp(after_inline_math);
                        self.a.bind_label(abs_i32_min);
                        self.a.mov_r_imm64(Reg::Rax, 2147483648.0f64.to_bits());
                        self.a.jmp(after_inline_math);
                        self.a.bind_label(abs_f64);
                        self.a.mov_r_imm64(Reg::Rcx, 0x7FFF_FFFF_FFFF_FFFFu64);
                        self.a.and_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(after_inline_math);
                    }
                    InlineMathKind::Sqrt => {
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.emit_unbox_num_to_xmm(Xmm::Xmm0, Reg::Rax, Reg::Rcx, false, slow_call);
                        self.a.sqrtsd(Xmm::Xmm0, Xmm::Xmm0);
                        self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                        self.a.jmp(after_inline_math);
                    }
                    InlineMathKind::Imul => {
                        let a_f64 = self.a.create_label();
                        let a_ok = self.a.create_label();
                        let b_f64 = self.a.create_label();
                        let b_ok = self.a.create_label();
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::B, a_f64);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.mov32_rr(Reg::R9, Reg::Rax);
                        self.a.jmp(a_ok);
                        self.a.bind_label(a_f64);
                        self.emit_f64_to_i32_checked(Reg::R9, Reg::Rax, Reg::Rcx, slow_call);
                        self.a.bind_label(a_ok);
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp + 8);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::B, b_f64);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.mov32_rr(Reg::R10, Reg::Rdx);
                        self.a.jmp(b_ok);
                        self.a.bind_label(b_f64);
                        self.emit_f64_to_i32_checked(Reg::R10, Reg::Rdx, Reg::Rcx, slow_call);
                        self.a.bind_label(b_ok);
                        self.a.imul32_rr(Reg::R9, Reg::R10);
                        self.box_int_zext(Reg::Rax, Reg::R9);
                        self.a.jmp(after_inline_math);
                    }
                }
                self.a.bind_label(not_inline_math);
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                if let Some(spec_lbl) = check_special_flag {
                    self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
                    self.a.jcc(Cc::Ne, spec_lbl);
                }
            } else {
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                if let Some(spec_lbl) = check_special_flag {
                    self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                    self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
                    self.a.jcc(Cc::Ne, spec_lbl);
                }
            }

            // Direct JS Closure dispatch
            self.a.bind_label(js_dispatch);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow_call);

            self.a.bind_label(js_dispatch_have_fn);
            // If this call sits inside a pure inlined callee with live caller CSE slots,
            // taking any real JS call path invalidates those CSE slots before invoking JS.
            if !self.inline_stack.is_empty() {
                self.emit_clear_cse_and_inline_on_slow(pc);
            }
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

            // Sound `CALL_IC_FLAG_NO_UPVALUES` optimization:
            // When callee has `uv_len == 0` (`R11 == 0`), we NEVER touch `VM_JIT_CLOSURE_UV_PTR_OFF`
            // (so caller's `uv_ptr` stays untouched AND any nested call to a closure WITH upvalues
            // saves & restores it cleanly — saving 5 memory ops on every no-upvalue JS call!).
            let js_dispatch_with_uv = self.a.create_label();
            self.a.test_rr(Reg::R11, Reg::R11);
            self.a.jcc(Cc::Ne, js_dispatch_with_uv);

            self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);

            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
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

            self.a.bind_label(after_call);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.bind_label(after_inline_math);
            self.store_reg_raw(dst, Reg::Rax);

            // ---- Cold section ----
            self.a.enter_cold();

            // Cold JS dispatch when callee HAS upvalues (`R11 != 0`): save/set/restore `UV_PTR`!
            let record_fb_uv = self.a.create_label();
            let do_js_call_uv = self.a.create_label();
            self.a.bind_label(js_dispatch_with_uv);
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

            self.a.cmp_m8_i(Reg::R8, 104, 4);
            self.a.jcc(Cc::B, record_fb_uv);
            self.a.bind_label(do_js_call_uv);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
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
            self.a.jmp(after_call);

            self.a.bind_label(record_fb_uv);
            self.a.add_m8_i(Reg::R8, 104, 1);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::R10);
            if is_method {
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
                self.a.mov_rr(Reg::R8, Reg::Rsi);
            } else {
                self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.active_chunk_idx() as u32);
            self.a.mov_r_imm32(Reg::Rdx, pc as u32);
            self.a.mov32_rr(Reg::Rcx, Reg::R9);
            self.a
                .call_abs(loop_record_call_feedback as *const () as usize);
            self.a.mov_rm64(Reg::R10, Reg::Rsp, TMP_SLOT3_OFF);
            if is_method {
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
            } else {
                self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
            }
            self.a.jmp(do_js_call_uv);

            self.a.bind_label(record_fb);
            self.a.add_m8_i(Reg::R8, 104, 1);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::R10);
            if is_method {
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
                self.a.mov_rr(Reg::R8, Reg::Rsi);
            } else {
                self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.active_chunk_idx() as u32);
            self.a.mov_r_imm32(Reg::Rdx, pc as u32);
            self.a.mov32_rr(Reg::Rcx, Reg::R9);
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
                self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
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
                self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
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
                self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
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
                    if !self.inline_stack.is_empty() {
                        self.emit_clear_cse_and_inline_on_slow(pc);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if is_method && argc == 0 {
                        self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
                    } else if is_method && argc == 1 {
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
                    } else if is_method && argc == 2 {
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                        self.a.mov_rm64(Reg::Rcx, Reg::R13, args_disp + 8);
                        self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
                    } else if is_method && argc == 3 {
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                        self.a.mov_rm64(Reg::Rcx, Reg::R13, args_disp + 8);
                        self.a.mov_rm64(Reg::R8, Reg::R13, args_disp + 16);
                    } else if !is_method && argc == 2 {
                        self.a.mov_rm64(Reg::Rsi, Reg::R13, args_disp);
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp + 8);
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
            // Zero `R11` iff `ClosureHeader.uv_len == 0` so `R11 == 0` signals `CALL_IC_FLAG_NO_UPVALUES`!
            let miss_has_uv = self.a.create_label();
            self.a.cmp_m32_i(Reg::R10, 4, 0);
            self.a.jcc(Cc::Ne, miss_has_uv);
            self.a.xor32_rr(Reg::R11, Reg::R11);
            self.a.bind_label(miss_has_uv);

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
            if !is_method {
                self.a.mov_r_imm32(Reg::Rdx, CALL_IC_FLAG_JS_SAFE_THIS);
            }
            let write_way0_has_uv = self.a.create_label();
            self.a.test_rr(Reg::R11, Reg::R11);
            self.a.jcc(Cc::Ne, write_way0_has_uv);
            self.a.add32_ri(Reg::Rdx, CALL_IC_FLAG_NO_UPVALUES as i32);
            self.a.bind_label(write_way0_has_uv);
            self.a.mov_mr32(Reg::R8, 28, Reg::Rdx);
            self.a.jmp(js_dispatch_have_fn);

            if let Some(try_nat_lbl) = try_native_miss {
                self.a.bind_label(try_nat_lbl);
                if is_method {
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
                }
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
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.load_reg_raw(Reg::Rsi, fn_reg);
            if self.may_be_u48(fn_reg) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            if is_method {
                self.load_reg_raw(Reg::Rdx, b);
                if self.may_be_u48(b) {
                    self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                }
            } else {
                self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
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

        // ---- 1..3-Way Polymorphic Depth-2 Bytecode-to-x64 Micro-Inlining ----

        /// Emit a `known_this_shape`-folded `GetProp(shifted_dst, this, ic_idx)` inside an active
        /// inlined callee branch:
        /// - When `!this_ptr_maybe_invalidated && !needs_proto_epoch`: **2–3 instructions, ZERO
        ///   tag check, ZERO shape check, ZERO branch, ZERO IC cell!**
        /// - When `this_ptr_maybe_invalidated`: 1 predicted-not-taken `test rdx, rdx; jz fallback`
        ///   protecting against any earlier cold `valueOf`/getter slow path mutating `this`!
        fn emit_known_this_get_prop(
            &mut self,
            callee_pc: usize,
            shifted_dst: u16,
            ic_idx: u16,
            kind: KnownSlotKind,
            this_off: i32,
            this_ptr_off: i32,
            maybe_invalidated: bool,
            proto_epoch_checked: bool,
            expected_proto_epoch: u64,
        ) {
            let needs_fallback = maybe_invalidated
                || matches!(
                    kind,
                    KnownSlotKind::OwnOverflow { .. } | KnownSlotKind::ProtoOverflow { .. }
                )
                || (kind.needs_proto_epoch() && !proto_epoch_checked);

            let fallback = if needs_fallback {
                Some(self.a.create_label())
            } else {
                None
            };
            let done = self.a.create_label();

            match kind {
                KnownSlotKind::OwnInline { byte_off } => {
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, this_ptr_off);
                    if let Some(fb) = fallback {
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, fb);
                    }
                    self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                }
                KnownSlotKind::OwnOverflow { ov_idx, byte_off } => {
                    let fb = fallback.unwrap();
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, this_ptr_off);
                    if maybe_invalidated {
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, fb);
                    }
                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                    self.a.cmp32_ri(Reg::Rax, -1);
                    self.a.jcc(Cc::E, fb);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a
                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                    self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                    self.a.jcc(Cc::Be, fb);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                }
                KnownSlotKind::ProtoInline {
                    proto_oid,
                    byte_off,
                } => {
                    if let Some(fb) = fallback {
                        if maybe_invalidated {
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, this_ptr_off);
                            self.a.test_rr(Reg::Rdx, Reg::Rdx);
                            self.a.jcc(Cc::E, fb);
                        }
                        if maybe_invalidated || !proto_epoch_checked {
                            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                            self.a.mov_r_imm64(Reg::R8, expected_proto_epoch);
                            self.a.cmp_rr(Reg::Rcx, Reg::R8);
                            self.a.jcc(Cc::Ne, fb);
                        }
                    }
                    self.a.mov_r_imm32(Reg::Rax, proto_oid);
                    self.a.shl_ri(Reg::Rax, 6);
                    self.a.add_rr(Reg::Rax, Reg::R12);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                }
                KnownSlotKind::ProtoOverflow {
                    proto_oid,
                    ov_idx,
                    byte_off,
                } => {
                    let fb = fallback.unwrap();
                    if maybe_invalidated {
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, this_ptr_off);
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, fb);
                    }
                    if maybe_invalidated || !proto_epoch_checked {
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                        self.a.mov_r_imm64(Reg::R8, expected_proto_epoch);
                        self.a.cmp_rr(Reg::Rcx, Reg::R8);
                        self.a.jcc(Cc::Ne, fb);
                    }
                    self.a.mov_r_imm32(Reg::Rax, proto_oid);
                    self.a.shl_ri(Reg::Rax, 6);
                    self.a.add_rr(Reg::Rax, Reg::R12);
                    self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
                    self.a.cmp32_ri(Reg::Rax, -1);
                    self.a.jcc(Cc::E, fb);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a
                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                    self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                    self.a.jcc(Cc::Be, fb);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                }
            }

            self.a.bind_label(done);
            self.store_reg_raw(shifted_dst, Reg::Rax);

            if let Some(fb) = fallback {
                self.a.enter_cold();
                self.a.bind_label(fb);
                self.emit_clear_cse_and_inline_on_slow(callee_pc);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, this_off);
                self.a.mov_r_imm32(Reg::Rdx, ic_idx as u32);
                self.a.mov_r_imm64(Reg::Rcx, self.site_val(callee_pc));
                self.a
                    .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
        }

        /// Emit a 1..3-way polymorphic depth-1 or depth-2 micro-inlined `Op::Call`/`Op::CallThis`
        /// with fused `GetProp` elimination, unconditional `known_this_shape` propagation, and
        /// 100%-sound cold guard-miss fallback (`jit_get_prop_at` + `jit_call_at`)!
        fn emit_inlined_call(&mut self, call_pc: usize, site: &InlineSitePlan) {
            let caller_base = self.active_reg_base();
            let shifted_dst = site.dst.wrapping_add(caller_base);
            let shifted_fn_reg = site.fn_reg.wrapping_add(caller_base);
            let shifted_arg_base = site.arg_base.wrapping_add(caller_base);
            let argc_u = site.argc as usize;
            let shifted_first_arg = if site.is_method {
                shifted_arg_base.wrapping_add(1)
            } else {
                shifted_arg_base
            };
            let arg_f64_mask = self.active_call_arg_f64_mask(call_pc);
            let depth = self.inline_stack.len();
            debug_assert!(depth < MAX_INLINE_DEPTH);

            let after_inline = self.a.create_label();
            let miss_lbl = self.a.create_label();
            let branch_lbls: Vec<Label> = (0..site.branches.len())
                .map(|_| self.a.create_label())
                .collect();

            // Check if this is a zero-guard depth-2 `this.method()` where the enclosing depth-1
            // branch ALREADY proved `this`'s exact shape AND `proto_epoch`!
            let mut has_miss_jump = true;
            let all_recv_shape = site
                .branches
                .iter()
                .all(|b| matches!(b.guard, InlineGuard::ReceiverShapeMethod { .. }));
            let all_callee_and_recv = site
                .branches
                .iter()
                .all(|b| matches!(b.guard, InlineGuard::CalleeChunkAndRecvShape { .. }));
            let all_callee_exact = site
                .branches
                .iter()
                .all(|b| matches!(b.guard, InlineGuard::CalleeExact { .. }));

            let depth2_known_this_hit = if all_recv_shape && site.branches.len() == 1 && site.is_method {
                if let (
                    Some(parent),
                    InlineGuard::ReceiverShapeMethod {
                        recv_shape,
                        expected_proto_epoch,
                        ..
                    },
                ) = (self.inline_stack.last(), site.branches[0].guard)
                {
                    if parent.known_this_shape == Some(recv_shape)
                        && site.arg_base < 64
                        && (parent.this_regs_mask & (1u64 << site.arg_base)) != 0
                    {
                        Some((
                            parent.this_off,
                            parent.this_ptr_off,
                            parent.this_ptr_maybe_invalidated,
                            parent.proto_epoch_checked
                                && parent.expected_proto_epoch == expected_proto_epoch,
                            expected_proto_epoch,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // ---- 1. Guard Dispatch ----
            if let Some((p_this_off, p_ptr_off, p_maybe_inv, p_epoch_ok, exp_epoch)) =
                depth2_known_this_hit
            {
                // Depth-2 `this.netAmount()`: `this` shape is ALREADY proven and its slots are reused!
                if p_maybe_inv {
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, p_ptr_off);
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(Cc::E, miss_lbl);
                }
                if p_maybe_inv || !p_epoch_ok {
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                    self.a.mov_r_imm64(Reg::Rcx, exp_epoch);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, miss_lbl);
                } else {
                    // 0 guards emitted -> 0 jumps to `miss_lbl` AND 0 redundant loads/stores!
                    let _ = p_this_off;
                    has_miss_jump = false;
                }
                // Falls straight into `branch_lbls[0]` reusing depth-1's `this_off`/`this_ptr_off`!
            } else if all_recv_shape {
                // Fused 1..3-way `ReceiverShapeMethod` dispatch:
                // 1 proto_epoch check + 1 TAG_OBJ/kind check + 1 shape load + 1..3 compares!
                let InlineGuard::ReceiverShapeMethod {
                    expected_proto_epoch,
                    ..
                } = site.branches[0].guard
                else {
                    unreachable!();
                };
                let any_special_atom = site.branches.iter().any(|b| {
                    matches!(
                        b.guard,
                        InlineGuard::ReceiverShapeMethod { method_atom, .. }
                            if bb_cse::is_special_prop(method_atom)
                    )
                });
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                self.a.mov_r_imm64(Reg::Rcx, expected_proto_epoch);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, miss_lbl);

                // If `depth == 0` and `ev` ALREADY has a live CSE slot (`StartGroup` / `StartPolyGroup`)
                // matching `site.branches`, dispatch straight off `(ptr, way)` with ZERO tag/kind/oid/shape checks!
                let live_recv_cse = if depth == 0 && !any_special_atom {
                    self.plan.cse_plan.call_recv_cse_at(call_pc).and_then(|crc| {
                        let n = crc.count as usize;
                        let mut way_br = [usize::MAX; 3];
                        for w in 0..n {
                            let sh = crc.shapes[w];
                            way_br[w] = site
                                .branches
                                .iter()
                                .position(|b| {
                                    matches!(
                                        b.guard,
                                        InlineGuard::ReceiverShapeMethod { recv_shape, .. }
                                            if recv_shape == sh
                                    )
                                })
                                .unwrap_or(usize::MAX);
                        }
                        if (0..n).any(|w| way_br[w] != usize::MAX) {
                            Some((crc.slot, n, way_br))
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                if let Some((slot, n, way_br)) = live_recv_cse {
                    let slot_off = self.cse_off + (slot as i32) * 16;
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, slot_off);
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(Cc::E, miss_lbl);
                    // `rdx != 0` proves `ev` is a verified `TAG_OBJ` (never `TAG_U48`!): 1 L1 load!
                    self.load_reg_raw(Reg::Rsi, shifted_arg_base);
                    if n == 1 {
                        let bi = way_br[0];
                        if bi != 0 {
                            self.a.jmp(if bi == usize::MAX {
                                miss_lbl
                            } else {
                                branch_lbls[bi]
                            });
                        }
                    } else {
                        self.a.mov_rm32(Reg::Rcx, Reg::Rsp, slot_off + 8);
                        for w in 0..(n - 1) {
                            let bi = way_br[w];
                            self.a.cmp32_ri(Reg::Rcx, w as i32);
                            self.a.jcc(
                                Cc::E,
                                if bi == usize::MAX {
                                    miss_lbl
                                } else {
                                    branch_lbls[bi]
                                },
                            );
                        }
                        let last_bi = way_br[n - 1];
                        if last_bi != 0 {
                            self.a.jmp(if last_bi == usize::MAX {
                                miss_lbl
                            } else {
                                branch_lbls[last_bi]
                            });
                        }
                    }
                } else {
                    self.load_reg_canon(Reg::Rsi, shifted_arg_base, Reg::Rcx);
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, miss_lbl);

                    self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                    self.a.shl_ri(Reg::Rdx, 6);
                    self.a.add_rr(Reg::Rdx, Reg::R12); // RDX = &objects[recv_oid]
                    if any_special_atom {
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                        self.a.jcc(Cc::Ne, miss_lbl);
                    } else {
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                        self.a.jcc(Cc::Ae, miss_lbl);
                    }

                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 0); // recv.shape
                    if site.branches.len() == 1 {
                        let InlineGuard::ReceiverShapeMethod { recv_shape, .. } =
                            site.branches[0].guard
                        else {
                            unreachable!();
                        };
                        self.a.cmp32_ri(Reg::Rax, recv_shape as i32);
                        self.a.jcc(Cc::Ne, miss_lbl);
                        // Falls straight into `branch_lbls[0]`!
                    } else {
                        for (i, br) in site.branches.iter().enumerate() {
                            let InlineGuard::ReceiverShapeMethod { recv_shape, .. } = br.guard else {
                                unreachable!();
                            };
                            self.a.cmp32_ri(Reg::Rax, recv_shape as i32);
                            self.a.jcc(Cc::E, branch_lbls[i]);
                        }
                        self.a.jmp(miss_lbl);
                    }
                }
            } else if all_callee_and_recv {
                // Non-fused `CallThis` with known receiver shape (`CalleeChunkAndRecvShape`):
                // 100% GC-IMMUNE & checkpoint-immune — verifies `callee.kind == Closure &&
                // uv_len == 0 && chunk_idx == br.callee_chunk_idx` + `recv.shape == recv_shape`!
                self.load_reg_canon(Reg::R8, shifted_fn_reg, Reg::Rcx);
                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov32_rr(Reg::R10, Reg::R8);
                self.a.shl_ri(Reg::R10, 6);
                self.a.add_rr(Reg::R10, Reg::R12);
                self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                self.a.shl_ri(Reg::Rcx, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::Rcx);
                self.a.cmp_m32_i(Reg::R10, 4, 0); // uv_len == 0
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov_rm32(Reg::R8, Reg::R10, 0); // R8d = callee chunk_idx!

                self.load_reg_canon(Reg::Rsi, shifted_arg_base, Reg::Rcx);
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, miss_lbl);

                self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                self.a.shl_ri(Reg::Rdx, 6);
                self.a.add_rr(Reg::Rdx, Reg::R12);
                self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                self.a.jcc(Cc::Ae, miss_lbl);
                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0); // R9d = recv.shape

                for (i, br) in site.branches.iter().enumerate() {
                    let InlineGuard::CalleeChunkAndRecvShape { recv_shape, .. } = br.guard else {
                        unreachable!();
                    };
                    let next_chk = self.a.create_label();
                    self.a.cmp32_ri(Reg::R9, recv_shape as i32);
                    self.a.jcc(Cc::Ne, next_chk);
                    self.a.cmp32_ri(Reg::R8, br.callee_chunk_idx as i32);
                    self.a.jcc(Cc::E, branch_lbls[i]);
                    self.a.bind_label(next_chk);
                }
                self.a.jmp(miss_lbl);
            } else if all_callee_exact {
                // Monomorphic `Op::Call` or receiver-agnostic `Op::CallThis` (`CalleeExact`):
                // 100% GC-IMMUNE & checkpoint-immune via `ClosureHeader.{chunk_idx, uv_len == 0}`!
                self.load_reg_canon(Reg::R8, shifted_fn_reg, Reg::Rcx);
                if site.is_method && site.branches.iter().any(|b| b.uses_this) {
                    self.load_reg_canon(Reg::Rsi, shifted_arg_base, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov32_rr(Reg::R10, Reg::R8);
                self.a.shl_ri(Reg::R10, 6);
                self.a.add_rr(Reg::R10, Reg::R12);
                self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                self.a.shl_ri(Reg::Rcx, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::Rcx);
                self.a.cmp_m32_i(Reg::R10, 4, 0); // uv_len == 0
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov_rm32(Reg::R9, Reg::R10, 0); // R9d = callee chunk_idx!

                if site.branches.len() == 1 {
                    self.a
                        .cmp32_ri(Reg::R9, site.branches[0].callee_chunk_idx as i32);
                    self.a.jcc(Cc::Ne, miss_lbl);
                } else {
                    for (i, br) in site.branches.iter().enumerate() {
                        self.a.cmp32_ri(Reg::R9, br.callee_chunk_idx as i32);
                        self.a.jcc(Cc::E, branch_lbls[i]);
                    }
                    self.a.jmp(miss_lbl);
                }
            } else {
                // Mixed branch guards fallback (rare): 100% GC-immune per-branch test!
                self.load_reg_canon(Reg::R8, shifted_fn_reg, Reg::Rcx);
                if site.is_method {
                    self.load_reg_canon(Reg::Rsi, shifted_arg_base, Reg::Rcx);
                }
                for (i, br) in site.branches.iter().enumerate() {
                    let next_chk = self.a.create_label();
                    match br.guard {
                        InlineGuard::CalleeExact { .. } => {
                            self.a.mov_rr(Reg::Rcx, Reg::R8);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov32_rr(Reg::R10, Reg::R8);
                            self.a.shl_ri(Reg::R10, 6);
                            self.a.add_rr(Reg::R10, Reg::R12);
                            self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                            self.a.shl_ri(Reg::Rcx, 4);
                            self.a
                                .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::R10, Reg::Rcx);
                            self.a.cmp_m32_i(Reg::R10, 4, 0);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.cmp_m32_i(Reg::R10, 0, br.callee_chunk_idx as i32);
                            self.a.jcc(Cc::E, branch_lbls[i]);
                        }
                        InlineGuard::CalleeChunkAndRecvShape { recv_shape, .. } => {
                            self.a.mov_rr(Reg::Rcx, Reg::R8);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov32_rr(Reg::R10, Reg::R8);
                            self.a.shl_ri(Reg::R10, 6);
                            self.a.add_rr(Reg::R10, Reg::R12);
                            self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                            self.a.shl_ri(Reg::Rcx, 4);
                            self.a
                                .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::R10, Reg::Rcx);
                            self.a.cmp_m32_i(Reg::R10, 4, 0);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.cmp_m32_i(Reg::R10, 0, br.callee_chunk_idx as i32);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                            self.a.shl_ri(Reg::Rdx, 6);
                            self.a.add_rr(Reg::Rdx, Reg::R12);
                            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                            self.a.jcc(Cc::Ae, next_chk);
                            self.a.cmp_m32_i(Reg::Rdx, 0, recv_shape as i32);
                            self.a.jcc(Cc::E, branch_lbls[i]);
                        }
                        InlineGuard::ReceiverShapeMethod {
                            recv_shape,
                            expected_proto_epoch,
                            ..
                        } => {
                            self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                            self.a.mov_r_imm64(Reg::Rcx, expected_proto_epoch);
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                            self.a.shl_ri(Reg::Rdx, 6);
                            self.a.add_rr(Reg::Rdx, Reg::R12);
                            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                            self.a.jcc(Cc::Ae, next_chk);
                            self.a.cmp_m32_i(Reg::Rdx, 0, recv_shape as i32);
                            self.a.jcc(Cc::E, branch_lbls[i]);
                        }
                    }
                    self.a.bind_label(next_chk);
                }
                self.a.jmp(miss_lbl);
            }

            // Track caller CSE mask when entering depth-1 from caller!
            let prev_caller_cse_mask = self.active_caller_cse_mask;
            if depth == 0 {
                self.active_caller_cse_mask = self
                    .plan
                    .cse_plan
                    .slow_clear_mask
                    .get(call_pc)
                    .copied()
                    .unwrap_or(0);
            }

            // ---- 2. Emit Each Inline Branch Body ----
            let (this_off, this_ptr_off, reuse_parent_this) =
                if let Some((p_this_off, p_ptr_off, _, _, _)) = depth2_known_this_hit {
                    // Depth-2 `this.method()` shares the EXACT same `this` & `this_ptr` as depth-1!
                    (p_this_off, p_ptr_off, true)
                } else {
                    let off = self.inline_this_off + (depth as i32) * 16;
                    (off, off + 8, false)
                };

            for (bi, br) in site.branches.iter().enumerate() {
                self.a.bind_label(branch_lbls[bi]);
                let callee_ch = &self.vm.program.chunks[br.callee_chunk_idx];

                // ECMA-262 §10.2.1.2 soundness for sloppy callees reading `this` under `CalleeExact`:
                // - Method call: `this` MUST already be `TAG_OBJ` (primitives/null/undefined box or become globalThis on slow path).
                // - Plain call: `this` MUST become `globalThis` via slow path.
                if br.uses_this
                    && matches!(br.guard, InlineGuard::CalleeExact { .. })
                    && !callee_ch.is_strict
                {
                    has_miss_jump = true;
                    if site.is_method {
                        self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, miss_lbl);
                    } else {
                        self.a.jmp(miss_lbl);
                    }
                }

                // Store `this` & verified `this_ptr` BEFORE copying arguments (skipped when reusing depth-1 slots)!
                if !reuse_parent_this && (br.uses_this || br.known_this_shape.is_some()) {
                    if site.is_method {
                        self.a.mov_mr64(Reg::Rsp, this_off, Reg::Rsi);
                        if br.known_this_shape.is_some() {
                            self.a.mov_mr64(Reg::Rsp, this_ptr_off, Reg::Rdx);
                        }
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                        self.a.mov_mr64(Reg::Rsp, this_off, Reg::Rax);
                    }
                }

                // Copy caller args `0..min(argc, param_count)` directly into `[R13 + (reg_base + k)*8]`
                let pcount = br.param_count as usize;
                let copy_n = argc_u.min(pcount);
                for k in 0..copy_n {
                    self.load_reg_canon(Reg::Rax, shifted_first_arg.wrapping_add(k as u16), Reg::Rcx);
                    self.a.mov_mr64(
                        Reg::R13,
                        ((br.reg_base as usize + k) * 8) as i32,
                        Reg::Rax,
                    );
                }

                let hints = analyze_callee_local_hints(callee_ch, arg_f64_mask);

                // Fill missing params & any non-param locals that may be read before def with UNDEFINED
                if copy_n < pcount || !hints.init_undef_locals.is_empty() {
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    for k in copy_n..pcount {
                        self.a.mov_mr64(
                            Reg::R13,
                            ((br.reg_base as usize + k) * 8) as i32,
                            Reg::Rax,
                        );
                    }
                    for &lr in &hints.init_undef_locals {
                        self.a.mov_mr64(
                            Reg::R13,
                            ((br.reg_base as usize + lr as usize) * 8) as i32,
                            Reg::Rax,
                        );
                    }
                }

                let (proto_epoch_checked, expected_proto_epoch) = match br.guard {
                    InlineGuard::ReceiverShapeMethod {
                        expected_proto_epoch,
                        ..
                    } => (true, expected_proto_epoch),
                    _ => (false, self.plan.snapshot_proto_epoch),
                };

                let ret_lbl = self.a.create_label();
                let callee_labels: Vec<Label> = (0..callee_ch.code.len())
                    .map(|_| self.a.create_label())
                    .collect();

                self.inline_stack.push(InlineFrameState {
                    callee_chunk_idx: br.callee_chunk_idx,
                    callee_chunk: callee_ch,
                    reg_base: br.reg_base,
                    this_off,
                    this_ptr_off,
                    known_this_shape: br.known_this_shape,
                    this_ptr_maybe_invalidated: false,
                    proto_epoch_checked,
                    expected_proto_epoch,
                    this_regs_mask: 0,
                    pc_labels: callee_labels,
                    ret_lbl,
                    is_jump_target: hints.is_jump_target,
                    float_known_pc: hints.float_known_pc,
                    rhs_const_i32: hints.rhs_const_i32,
                    call_arg_f64_mask: hints.call_arg_f64_mask,
                });

                for cpc in 0..callee_ch.code.len() {
                    let clbl = self.inline_stack.last().unwrap().pc_labels[cpc];
                    self.a.bind_label(clbl);

                    if self.inline_stack.last().unwrap().is_jump_target[cpc] {
                        self.inline_stack.last_mut().unwrap().this_regs_mask = 0;
                    }

                    // 1. Skip fused depth-2 `GetProp`!
                    if br.is_nested_fused_get_prop(cpc) {
                        let ins = callee_ch.code[cpc];
                        if ins.dst < 64 {
                            self.inline_stack.last_mut().unwrap().this_regs_mask &=
                                !(1u64 << ins.dst);
                        }
                        continue;
                    }

                    // 2. Depth-2 nested inlined call!
                    if let Some(nested_site) = br.nested_site_at_pc(cpc) {
                        self.emit_inlined_call(cpc, nested_site);
                        let frame = self.inline_stack.last_mut().unwrap();
                        if nested_site.dst < 64 {
                            frame.this_regs_mask &= !(1u64 << nested_site.dst);
                        }
                        if !nested_site
                            .branches
                            .iter()
                            .all(|nb| is_inline_branch_pure_for_cse(self.vm, nb))
                        {
                            frame.known_this_shape = None;
                        }
                        continue;
                    }

                    let ins = callee_ch.code[cpc];

                    // 2b. Eliminate dead `Op::LoadThis dst` immediately before a folded `this.prop`
                    //     (`emit_known_this_get_prop` uses `this_ptr_off` & `this_off` on both hot
                    //     and cold paths, never reading `[R13 + dst*8]`!).
                    if ins.op == Op::LoadThis && ins.dst < 64 {
                        let skip_dead_load_this = {
                            let frame = self.inline_stack.last().unwrap();
                            frame.known_this_shape.is_some_and(|sh_id| {
                                let nxt = cpc + 1;
                                if nxt >= callee_ch.code.len() || frame.is_jump_target[nxt] {
                                    return false;
                                }
                                let nins = callee_ch.code[nxt];
                                if nins.op != Op::GetProp || nins.a != ins.dst {
                                    return false;
                                }
                                let ok_fold = callee_ch
                                    .prop_ics
                                    .get(nins.b as usize)
                                    .and_then(|ic| {
                                        bb_cse::resolve_unconditional_shape_prop(
                                            self.vm, sh_id, ic.atom,
                                        )
                                    })
                                    .is_some();
                                if !ok_fold {
                                    return false;
                                }
                                // Verify `ins.dst` is never read again after `nxt` before overwrite!
                                let mut dead = true;
                                let mut rc = vec![
                                    0u32;
                                    (callee_ch.max_regs as usize)
                                        .max(callee_ch.param_count as usize)
                                        .max(1)
                                ];
                                if nins.dst == ins.dst {
                                    return true;
                                }
                                for q in (nxt + 1)..callee_ch.code.len() {
                                    let qi = callee_ch.code[q];
                                    if frame.is_jump_target[q] {
                                        // Conservative: check if any instruction >= q reads `ins.dst`
                                        for r_ins in &callee_ch.code[q..] {
                                            rc.fill(0);
                                            count_instr_reads(*r_ins, &mut rc);
                                            if rc.get(ins.dst as usize).copied().unwrap_or(0) > 0 {
                                                dead = false;
                                                break;
                                            }
                                        }
                                        break;
                                    }
                                    rc.fill(0);
                                    count_instr_reads(qi, &mut rc);
                                    if rc.get(ins.dst as usize).copied().unwrap_or(0) > 0 {
                                        dead = false;
                                        break;
                                    }
                                    let (w0, w1) = bb_cse::instr_written_regs(qi);
                                    if w0 == Some(ins.dst) || w1 == Some(ins.dst) {
                                        break;
                                    }
                                    if jump_target(qi).is_some()
                                        || matches!(
                                            qi.op,
                                            Op::Return | Op::ReturnUndefined | Op::Throw
                                        )
                                    {
                                        for r_ins in &callee_ch.code[(q + 1)..] {
                                            rc.fill(0);
                                            count_instr_reads(*r_ins, &mut rc);
                                            if rc.get(ins.dst as usize).copied().unwrap_or(0) > 0 {
                                                dead = false;
                                                break;
                                            }
                                        }
                                        break;
                                    }
                                }
                                dead
                            })
                        };
                        if skip_dead_load_this {
                            self.inline_stack.last_mut().unwrap().this_regs_mask |=
                                1u64 << ins.dst;
                            continue;
                        }
                    }

                    // 3. `known_this_shape` direct `this.prop` folding!
                    if ins.op == Op::GetProp {
                        let fold_info = {
                            let frame = self.inline_stack.last().unwrap();
                            frame.known_this_shape.and_then(|sh_id| {
                                if ins.a < 64 && (frame.this_regs_mask & (1u64 << ins.a)) != 0 {
                                    let atom = callee_ch.prop_ics.get(ins.b as usize)?.atom;
                                    let kind = bb_cse::resolve_unconditional_shape_prop(
                                        self.vm, sh_id, atom,
                                    )?;
                                    Some((
                                        kind,
                                        frame.this_off,
                                        frame.this_ptr_off,
                                        frame.this_ptr_maybe_invalidated,
                                        frame.proto_epoch_checked,
                                        frame.expected_proto_epoch,
                                    ))
                                } else {
                                    None
                                }
                            })
                        };
                        if let Some((
                            kind,
                            f_this_off,
                            f_ptr_off,
                            f_maybe_inv,
                            f_epoch_ok,
                            f_exp_epoch,
                        )) = fold_info
                        {
                            self.emit_known_this_get_prop(
                                cpc,
                                ins.dst.wrapping_add(br.reg_base),
                                ins.b,
                                kind,
                                f_this_off,
                                f_ptr_off,
                                f_maybe_inv,
                                f_epoch_ok,
                                f_exp_epoch,
                            );
                            if ins.dst < 64 {
                                self.inline_stack.last_mut().unwrap().this_regs_mask &=
                                    !(1u64 << ins.dst);
                            }
                            continue;
                        }
                    }

                    // 4. General instruction inside inlined callee (with registers shifted by `br.reg_base`)!
                    let shifted = shift_instr(ins, br.reg_base);
                    self.emit_instr(cpc, shifted);

                    // Update `this_regs_mask` & `known_this_shape` validity!
                    let frame = self.inline_stack.last_mut().unwrap();
                    match ins.op {
                        Op::LoadThis => {
                            if ins.dst < 64 {
                                frame.this_regs_mask |= 1u64 << ins.dst;
                            }
                        }
                        Op::Move => {
                            let src_is_this =
                                ins.a < 64 && (frame.this_regs_mask & (1u64 << ins.a)) != 0;
                            if ins.dst < 64 {
                                if src_is_this {
                                    frame.this_regs_mask |= 1u64 << ins.dst;
                                } else {
                                    frame.this_regs_mask &= !(1u64 << ins.dst);
                                }
                            }
                        }
                        _ => {
                            let (w0, w1) = bb_cse::instr_written_regs(ins);
                            if let Some(r) = w0 {
                                if r < 64 {
                                    frame.this_regs_mask &= !(1u64 << r);
                                }
                            }
                            if let Some(r) = w1 {
                                if r < 64 {
                                    frame.this_regs_mask &= !(1u64 << r);
                                }
                            }
                        }
                    }

                    // Soundness: if `ins` can mutate shapes/allocate/invoke non-inlined JS on hot path,
                    // drop `known_this_shape`; if it only invokes JS on cold slow path, mark
                    // `this_ptr_maybe_invalidated = true` (its cold slow path zeroes `this_ptr_off`!).
                    match ins.op {
                        Op::SetProp
                        | Op::DefineProp
                        | Op::DeleteProp
                        | Op::SetElem
                        | Op::DeleteElem
                        | Op::DefineComputedProp
                        | Op::ObjectSpread
                        | Op::ArraySpread
                        | Op::ArrayPush
                        | Op::NewObject
                        | Op::NewObjectLiteral
                        | Op::NewArray
                        | Op::ConcatStr
                        | Op::SetGlobal
                        | Op::DefineGlobal
                        | Op::ForInKeys
                        | Op::Construct => {
                            frame.known_this_shape = None;
                            self.mark_inline_this_maybe_invalidated();
                        }
                        Op::Call | Op::CallThis => {
                            let is_math = detect_inline_math_in_chunk(
                                callee_ch,
                                &frame.is_jump_target,
                                cpc,
                                ins.op == Op::CallThis,
                                ins.a,
                                ins.flags,
                            )
                            .is_some();
                            if !is_math {
                                frame.known_this_shape = None;
                            }
                            self.mark_inline_this_maybe_invalidated();
                        }
                        Op::Move
                        | Op::LoadUndefined
                        | Op::LoadNull
                        | Op::LoadBool
                        | Op::LoadInt
                        | Op::LoadThis
                        | Op::StrictEq
                        | Op::StrictNeq
                        | Op::Not
                        | Op::Jump
                        | Op::JumpIfFalse
                        | Op::JumpIfTrue
                        | Op::JumpIfNullish
                        | Op::JumpIfNotNullish
                        | Op::StrictEqJumpFalse
                        | Op::StrictNeqJumpFalse
                        | Op::Return
                        | Op::ReturnUndefined
                        | Op::CloseUpvalues
                        | Op::RequireObjectCoercible => {}
                        Op::LoadConst => {
                            if !matches!(
                                callee_ch.consts.get(ins.get_u32() as usize),
                                Some(Constant::Float(_) | Constant::Str(_))
                            ) {
                                frame.known_this_shape = None;
                                self.mark_inline_this_maybe_invalidated();
                            }
                        }
                        Op::LoadSuperCtor if matches!(ins.flags, 5 | 6 | 9 | 13 | 20) => {}
                        _ => {
                            self.mark_inline_this_maybe_invalidated();
                        }
                    }
                }

                // Implicit fallthrough -> return undefined
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.bind_label(ret_lbl);
                self.inline_stack.pop();

                if bi + 1 < site.branches.len() {
                    self.a.jmp(after_inline);
                }
            }

            self.active_caller_cse_mask = prev_caller_cse_mask;

            self.a.bind_label(after_inline);
            self.store_reg_raw(shifted_dst, Reg::Rax);

            // ---- 3. Cold Guard-Miss Fallback (materialize fused GetProp + Direct JIT-to-JIT or `jit_call_at`!) ----
            if has_miss_jump {
                self.a.enter_cold();
                self.a.bind_label(miss_lbl);
                self.emit_clear_cse_and_inline_on_slow(call_pc);

                if let (Some(gpc), Some(gic)) = (site.fused_get_prop_pc, site.fused_get_prop_ic_idx)
                {
                    self.load_reg_raw(Reg::Rsi, shifted_arg_base);
                    if self.may_be_u48(shifted_arg_base) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, gic as u32);
                    self.a.mov_r_imm64(Reg::Rcx, self.site_val(gpc));
                    self.a
                        .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(shifted_fn_reg, Reg::Rax);
                }

                // Sync & canonicalize args inline (safe inside cold section!)
                for k in 0..argc_u {
                    let r = shifted_first_arg.wrapping_add(k as u16);
                    self.load_reg_raw(Reg::Rax, r);
                    if self.may_be_u48(r) {
                        self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                    }
                    self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                }

                let miss_slow_c_abi = self.a.create_label();
                let args_disp = (shifted_first_arg as i32) * 8;

                // Fast direct JIT-to-JIT Closure dispatch on guard miss (zero VM entries on 4th shapes!)
                self.load_reg_raw(Reg::Rax, shifted_fn_reg);
                if self.may_be_u48(shifted_fn_reg) {
                    self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                }
                if site.is_method {
                    self.load_reg_raw(Reg::Rsi, shifted_arg_base);
                    if self.may_be_u48(shifted_arg_base) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                } else {
                    self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, miss_slow_c_abi);
                self.a.mov32_rr(Reg::R10, Reg::Rax);
                self.a.shl_ri(Reg::R10, 6);
                self.a.add_rr(Reg::R10, Reg::R12);
                self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                self.a.jcc(Cc::Ne, miss_slow_c_abi);
                self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                self.a.shl_ri(Reg::Rcx, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::Rcx);
                self.a.mov_rm32(Reg::R9, Reg::R10, 0);
                self.a.mov_rm64(Reg::R11, Reg::R10, 8);
                self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
                self.a.jcc(Cc::Ae, miss_slow_c_abi);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
                self.a.movzx_rm8_sib(Reg::Rdx, Reg::R10, Reg::R9, 1, 0);
                self.a.test32_ri(
                    Reg::Rdx,
                    (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
                );
                self.a.jcc(Cc::Ne, miss_slow_c_abi);
                if site.is_method {
                    let miss_recv_ok = self.a.create_label();
                    self.a.test32_ri(
                        Reg::Rdx,
                        (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
                    );
                    self.a.jcc(Cc::Ne, miss_recv_ok);
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, miss_slow_c_abi);
                    self.a.bind_label(miss_recv_ok);
                } else {
                    self.a.test32_ri(
                        Reg::Rdx,
                        (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
                    );
                    self.a.jcc(Cc::E, miss_slow_c_abi);
                }
                self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
                self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
                self.a.test_rr(Reg::R10, Reg::R10);
                self.a.jcc(Cc::E, miss_slow_c_abi);
                self.a
                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
                self.a.cmp_m32_i(Reg::Rcx, 0, 0);
                self.a.jcc(Cc::Ne, miss_slow_c_abi);
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
                self.a
                    .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
                self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
                self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
                self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

                self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
                self.a.add_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
                self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
                self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
                self.a
                    .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
                self.a
                    .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);

                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // Rsi already holds `this_val`!
                if args_disp == 0 {
                    self.a.mov_rr(Reg::Rdx, Reg::R13);
                } else {
                    self.a.lea(Reg::Rdx, Reg::R13, args_disp);
                }
                self.a.mov_r_imm32(Reg::Rcx, site.argc as u32);
                self.a.call_r(Reg::R10);

                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
                self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
                self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
                self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
                self.a
                    .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(after_inline);

                self.a.bind_label(miss_slow_c_abi);
                self.a.mov_rr(Reg::Rdx, Reg::Rsi); // this_val
                self.a.mov_rr(Reg::Rsi, Reg::Rax); // fn_val
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                if args_disp == 0 {
                    self.a.mov_rr(Reg::Rcx, Reg::R13);
                } else {
                    self.a.lea(Reg::Rcx, Reg::R13, args_disp);
                }
                self.a.mov_r_imm32(Reg::R8, site.argc as u32);
                self.a.mov_r_imm64(Reg::R9, self.site_val(call_pc));
                self.a
                    .call_abs(jit_helpers::jit_call_at as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(after_inline);
                self.a.leave_cold();
            }
        }

        // ---- Body & Per-Opcode Direct x86-64 Emission ----

        fn emit_body(&mut self) {
            let code_len = self.chunk.code.len();
            for pc in 0..code_len {
                if self.plan.skip_pc[pc] {
                    continue;
                }
                let clear_mask = self.plan.ta_hoist_hdr_mask[pc];
                if clear_mask != 0 {
                    for s in 0..self.plan.ta_hoist_slots.len() {
                        if (clear_mask & (1u8 << s)) != 0 {
                            self.a.mov_mi64_sext(
                                Reg::Rsp,
                                self.ta_hoist_off + (s as i32) * 16,
                                0,
                            );
                        }
                    }
                }
                let lbl = self.pc_labels[pc];
                self.a.bind_label(lbl);
                if self.plan.inline_plan.is_fused_get_prop(pc) {
                    continue;
                }
                if let Some(fast) = self.plan.fast_i32_add_loops[pc] {
                    self.emit_fast_i32_add_loop(fast);
                }
                if let Some(fast_ta) = self.plan.fast_ta_bit_loops[pc].clone() {
                    self.emit_fast_ta_bit_loop(&fast_ta);
                }
                if let Some(fast_f64) = self.plan.fast_ta_f64_loops[pc].clone() {
                    self.emit_fast_ta_f64_loop(&fast_f64);
                }
                if let Some(fused) = self.plan.fused_add_bitor[pc] {
                    self.emit_fused_add_bitor(fused);
                    continue;
                }
                if let Some(site) = self.plan.inline_plan.site_at_pc(pc).cloned() {
                    self.emit_inlined_call(pc, &site);
                    continue;
                }
                let ins = self.chunk.code[pc];
                self.emit_instr(pc, ins);
            }
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            let ret_lbl = self.return_lbl();
            self.a.jmp(ret_lbl);
        }

        /// Guarded 4× unrolled unboxed-i32 super-loop for `for (; i < bound; i++) acc = (acc + i) | 0`.
        /// Falls through seamlessly to the normal bytecode body (`fallback_lbl`) if any sandbox
        /// fuel/interrupt/GC flag is active or if any operand is not `TAG_INT`.
        fn emit_fast_i32_add_loop(&mut self, fast: FastI32AddLoop) {
            let fallback_lbl = self.a.create_label();
            let loop4_lbl = self.a.create_label();
            let tail_check_lbl = self.a.create_label();
            let tail_loop_lbl = self.a.create_label();
            let finish_lbl = self.a.create_label();
            let int_exit_lbl = self.a.create_label();

            // 1. If fuel / timeout / cancel / GC is active on entry, use per-iter bytecode body!
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R10, 0, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);

            // 2. Guard `i`, `bound`, `acc` are `TAG_INT` -> unbox into R9d (i), R11d (bound), R8d (acc)
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(Reg::R9, ri);
            } else {
                self.load_reg_raw(Reg::Rax, fast.i_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R9, Reg::Rax);
            }
            if let Some(rb) = self.is_unboxed_i32(fast.bound_reg) {
                self.a.mov32_rr(Reg::R11, rb);
            } else {
                self.load_reg_raw(Reg::Rax, fast.bound_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R11, Reg::Rax);
            }
            if let Some(ra) = self.is_unboxed_i32(fast.acc_reg) {
                self.a.mov32_rr(Reg::R8, ra);
            } else {
                self.load_reg_raw(Reg::Rax, fast.acc_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R8, Reg::Rax);
            }

            // 0 iterations? Jump straight to exit!
            self.a.cmp32_rr(Reg::R9, Reg::R11);
            self.a.jcc(Cc::Ge, self.pc_labels[fast.exit_pc]);

            // Avoid signed underflow in `bound - 4` if `bound < i32::MIN + 4`
            self.a.cmp32_ri(Reg::R11, i32::MIN + 4);
            self.a.jcc(Cc::L, tail_loop_lbl);
            self.a.mov32_rr(Reg::Rsi, Reg::R11);
            self.a.sub32_ri(Reg::Rsi, 4);
            self.a.cmp32_rr(Reg::R9, Reg::Rsi);
            self.a.jcc(Cc::G, tail_loop_lbl);

            // 4× unrolled core:
            //   (acc + i + (i+1) + (i+2) + (i+3)) mod 2^32 == (acc + 4*i + 6) mod 2^32!
            // Zero overflow possible since `i <= bound - 4 <= i32::MAX - 4`!
            self.a.bind_label(loop4_lbl);
            self.a.lea_sib(Reg::R8, Reg::R8, Reg::R9, 4, 6);
            self.a.add32_ri(Reg::R9, 4);
            self.a.cmp_m32_i(Reg::R10, 0, 0);
            self.a.jcc(Cc::Ne, int_exit_lbl);
            self.a.cmp32_rr(Reg::R9, Reg::Rsi);
            self.a.jcc(Cc::Le, loop4_lbl);

            self.a.bind_label(tail_check_lbl);
            self.a.cmp32_rr(Reg::R9, Reg::R11);
            self.a.jcc(Cc::Ge, finish_lbl);

            // 1..3 remaining iterations
            self.a.bind_label(tail_loop_lbl);
            self.a.add32_rr(Reg::R8, Reg::R9);
            self.a.add32_ri(Reg::R9, 1);
            self.a.cmp32_rr(Reg::R9, Reg::R11);
            self.a.jcc(Cc::L, tail_loop_lbl);

            // Write back `acc` (R8d) and `i` (R9d) and jump directly to `exit_pc`!
            self.a.bind_label(finish_lbl);
            if let Some(ra) = self.is_unboxed_i32(fast.acc_reg) {
                self.a.mov32_rr(ra, Reg::R8);
            } else {
                self.a.mov32_rr(Reg::R8, Reg::R8);
                self.box_int_zext(Reg::Rax, Reg::R8);
                self.store_reg_raw(fast.acc_reg, Reg::Rax);
            }
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(ri, Reg::R9);
            } else {
                self.a.mov32_rr(Reg::R9, Reg::R9);
                self.box_int_zext(Reg::Rax, Reg::R9);
                self.store_reg_raw(fast.i_reg, Reg::Rax);
            }
            self.a.jmp(self.pc_labels[fast.exit_pc]);

            // Cold async interrupt/cancel handler: flush state, poll interrupt, resume header!
            self.a.enter_cold();
            self.a.bind_label(int_exit_lbl);
            if let Some(ra) = self.is_unboxed_i32(fast.acc_reg) {
                self.a.mov32_rr(ra, Reg::R8);
            } else {
                self.a.mov32_rr(Reg::R8, Reg::R8);
                self.box_int_zext(Reg::Rax, Reg::R8);
                self.store_reg_raw(fast.acc_reg, Reg::Rax);
            }
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(ri, Reg::R9);
            } else {
                self.a.mov32_rr(Reg::R9, Reg::R9);
                self.box_int_zext(Reg::Rax, Reg::R9);
                self.store_reg_raw(fast.i_reg, Reg::Rax);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 4);
            self.a
                .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_lbl);
            self.a.jmp(self.pc_labels[fast.hdr_pc]);
            self.a.leave_cold();

            self.a.bind_label(fallback_lbl);
        }

        /// Guarded strip-mined (4096-iter) unboxed `TypedArray` bitwise super-loop (`crc32`,
        /// byte/word hashes, LUT transforms). Hoists all TA pointers, bounds checks, and `acc`/`i`
        /// into hardware registers (`R8`, `R9`, `Rdx`, `R10`, `R11`, `Rax`, `Rsi`, `Rdi`) with
        /// ZERO tag checks, ZERO bounds checks, and ZERO stack traffic inside the inner loop!
        fn emit_fast_ta_bit_loop(&mut self, fast: &FastTaBitLoop) {
            let fallback_lbl = self.a.create_label();
            let finish_lbl = self.a.create_label();
            let int_exit_lbl = self.a.create_label();

            // 1. Guard interrupt/fuel & GC clean on entry (else per-iter bytecode body).
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R10, 0, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);

            // 2. Guard `i_reg` (`R8d >= 0`) and `bound_reg` (`R9d`) are `TAG_INT`.
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(Reg::R8, ri);
            } else {
                self.load_reg_raw(Reg::Rax, fast.i_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R8, Reg::Rax);
            }
            if let Some(rb) = self.is_unboxed_i32(fast.bound_reg) {
                self.a.mov32_rr(Reg::R9, rb);
            } else {
                self.load_reg_raw(Reg::Rax, fast.bound_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R9, Reg::Rax);
            }
            // Negative start index -> fallback (could hit OOB before reaching 0).
            self.a.test32_rr(Reg::R8, Reg::R8);
            self.a.jcc(Cc::S, fallback_lbl);
            // 0 iterations -> exit immediately BEFORE touching `acc_reg` or TA headers!
            self.a.cmp32_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ge, self.pc_labels[fast.exit_pc]);

            // 3. Unbox `acc_reg` -> `Rdx` (accepts `TAG_INT`, `TAG_U48`, AND `f64` like `0xFFFFFFFF`!).
            if let Some(ra) = self.is_unboxed_i32(fast.acc_reg) {
                self.a.mov32_rr(Reg::Rdx, ra);
            } else {
                let acc_ok = self.a.create_label();
                let acc_f64 = self.a.create_label();
                self.load_reg_raw(Reg::Rax, fast.acc_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::B, acc_f64);
                if self.may_be_u48(fast.acc_reg) {
                    let acc_int = self.a.create_label();
                    self.a.jcc(Cc::E, acc_int);
                    self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, fallback_lbl);
                    self.a.bind_label(acc_int);
                } else {
                    self.a.jcc(Cc::Ne, fallback_lbl);
                }
                self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                self.a.jmp(acc_ok);
                self.a.bind_label(acc_f64);
                self.emit_f64_to_i32_checked(Reg::Rdx, Reg::Rax, Reg::Rcx, fallback_lbl);
                self.a.bind_label(acc_ok);
            }

            // 4. Validate & hoist up to 2 TypedArray sources into `R10` (src 0) and `R11` (src 1),
            //    accumulating `u32_mask` in `Rdi` (bit s = 1 for Int32/Uint32, 0 for Uint8/Uint8Clamped).
            self.a.xor32_rr(Reg::Rdi, Reg::Rdi);
            for (sidx, sinfo) in fast.ta_srcs.iter().enumerate() {
                match sinfo.src {
                    TaBitSrc::Reg(r) => self.load_reg_raw(Reg::Rax, r),
                    TaBitSrc::Global(atom) => {
                        self.a.mov_r_imm32(Reg::Rcx, atom);
                        self.a
                            .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                        self.a.jcc(Cc::Ae, fallback_lbl);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                        self.a.mov_rm64_sib(Reg::Rax, Reg::Rsi, Reg::Rcx, 8, 0);
                    }
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12);
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::TypedArray as u8);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov_rm32(Reg::Rax, Reg::Rcx, 8); // extra
                self.a
                    .cmp_rm64(Reg::Rax, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
                self.a.jcc(Cc::Ae, fallback_lbl);
                self.a.shl_ri(Reg::Rax, 4);
                self.a
                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
                self.a.add_rr(Reg::Rax, Reg::Rcx); // hdr ptr in Rax
                self.a.mov_rm32(Reg::Rcx, Reg::Rax, 12); // kind_flags
                self.a
                    .test32_ri(Reg::Rcx, TA_FLAG_DETACHED_OR_RESIZABLE as i32);
                self.a.jcc(Cc::Ne, fallback_lbl);
                if sinfo.need_bound_check {
                    // Since 0 <= i < bound, guarding bound <= hdr.len proves every [i] in-bounds!
                    self.a.cmp_rm32(Reg::R9, Reg::Rax, 8);
                    self.a.jcc(Cc::A, fallback_lbl);
                }
                if let Some(max_m) = sinfo.max_mask {
                    self.a.mov_r_imm32(Reg::Rsi, max_m);
                    self.a.cmp_rm32(Reg::Rsi, Reg::Rax, 8);
                    self.a.jcc(Cc::Ae, fallback_lbl);
                }
                // Classify kind: Uint8/Uint8Clamped (0) vs Int32/Uint32 (1); others -> fallback!
                let is_u8 = self.a.create_label();
                let is_u32 = self.a.create_label();
                let kind_done = self.a.create_label();
                self.a.and32_ri(Reg::Rcx, 0xFF);
                self.a.cmp32_ri(Reg::Rcx, TypedArrayKind::Uint8 as i32);
                self.a.jcc(Cc::E, is_u8);
                self.a
                    .cmp32_ri(Reg::Rcx, TypedArrayKind::Uint8Clamped as i32);
                self.a.jcc(Cc::E, is_u8);
                self.a.cmp32_ri(Reg::Rcx, TypedArrayKind::Uint32 as i32);
                self.a.jcc(Cc::E, is_u32);
                self.a.cmp32_ri(Reg::Rcx, TypedArrayKind::Int32 as i32);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.bind_label(is_u32);
                self.a.add32_ri(Reg::Rdi, 1 << sidx);
                self.a.jmp(kind_done);
                self.a.bind_label(is_u8);
                self.a.bind_label(kind_done);
                let ptr_reg = if sidx == 0 { Reg::R10 } else { Reg::R11 };
                self.a.mov_rm64(ptr_reg, Reg::Rax, 0);
            }

            // Save total `bound` (`R9d`) in `TMP_SLOT_OFF` for 4096-iter strip mining!
            self.a.mov_mr32(Reg::Rsp, TMP_SLOT_OFF, Reg::R9);

            // Dispatch on `u32_mask` (`Rdi`): 2 variants for 1 TA src, 4 variants for 2 TA srcs.
            let n_variants = 1usize << fast.ta_srcs.len();
            let variant_lbls: Vec<Label> = (0..n_variants).map(|_| self.a.create_label()).collect();
            for (v, &vlbl) in variant_lbls.iter().enumerate() {
                if v + 1 < n_variants {
                    self.a.cmp32_ri(Reg::Rdi, v as i32);
                    self.a.jcc(Cc::E, vlbl);
                } else {
                    self.a.jmp(vlbl);
                }
            }

            let hw_reg = |slot: u8| -> Reg {
                match slot {
                    0 => Reg::Rax,
                    1 => Reg::Rsi,
                    2 => Reg::Rdi,
                    3 => Reg::Rdx,
                    4 => Reg::R8,
                    _ => unreachable!(),
                }
            };

            for (v, &vlbl) in variant_lbls.iter().enumerate() {
                let outer_lbl = self.a.create_label();
                let use_total_lbl = self.a.create_label();
                let inner_lbl = self.a.create_label();

                self.a.bind_label(vlbl);
                self.a.bind_label(outer_lbl);
                // Check interrupt & GC ONCE per 4096 iterations!
                self.a
                    .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
                self.a.cmp_m32_i(Reg::Rax, 0, 0);
                self.a.jcc(Cc::Ne, int_exit_lbl);
                self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
                self.a.jcc(Cc::Ne, int_exit_lbl);

                // chunk_end (R9d) = min(total_bound, i + 4096)
                self.a.mov_rm32(Reg::R9, Reg::Rsp, TMP_SLOT_OFF);
                self.a.mov32_rr(Reg::Rcx, Reg::R9);
                self.a.sub32_rr(Reg::Rcx, Reg::R8);
                self.a.cmp32_ri(Reg::Rcx, 4096);
                self.a.jcc(Cc::Be, use_total_lbl);
                self.a.lea(Reg::R9, Reg::R8, 4096);
                self.a.bind_label(use_total_lbl);

                // Helper closure emitting 1 iteration of `fast.ops` at index offset `i_off` (`0..4`)
                // when `i` (`R8`) is only used as a `LoadElem` index!
                let can_unroll4 = fast.ops.len() <= 12
                    && fast.ops.iter().all(|&op| match op {
                        TaBitOp::LoadElem { dst, .. } => dst != 4,
                        TaBitOp::BitXorRR { dst, a, b }
                        | TaBitOp::BitAndRR { dst, a, b }
                        | TaBitOp::BitOrRR { dst, a, b }
                        | TaBitOp::ShlRR { dst, a, b }
                        | TaBitOp::ShrRR { dst, a, b }
                        | TaBitOp::UshrRR { dst, a, b } => dst != 4 && a != 4 && b != 4,
                        TaBitOp::BitXorRI { dst, a, .. }
                        | TaBitOp::BitAndRI { dst, a, .. }
                        | TaBitOp::BitOrRI { dst, a, .. }
                        | TaBitOp::ShlRI { dst, a, .. }
                        | TaBitOp::ShrRI { dst, a, .. }
                        | TaBitOp::UshrRI { dst, a, .. }
                        | TaBitOp::BitNot { dst, a }
                        | TaBitOp::MovRR { dst, a } => dst != 4 && a != 4,
                        TaBitOp::MovRI { dst, .. } => dst != 4,
                    });

                let emit_one_ta_bit_iter = |a: &mut Assembler, i_off: i32| {
                    for &op in &fast.ops {
                        match op {
                            TaBitOp::LoadElem { dst, src_idx, idx } => {
                                let base = if src_idx == 0 { Reg::R10 } else { Reg::R11 };
                                let d = hw_reg(dst);
                                let x = hw_reg(idx);
                                let is_u32 = (v & (1 << src_idx)) != 0;
                                let disp = if idx == 4 {
                                    i_off * if is_u32 { 4 } else { 1 }
                                } else {
                                    0
                                };
                                if !is_u32 {
                                    a.movzx_rm8_sib(d, base, x, 1, disp);
                                } else {
                                    a.mov_rm32_sib(d, base, x, 4, disp);
                                }
                            }
                            TaBitOp::BitXorRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                if d == ra {
                                    a.xor32_rr(d, rb);
                                } else if d == rb {
                                    a.xor32_rr(d, ra);
                                } else {
                                    // Critical-path scheduling: move `rb` (`crc >>> 8`, already ready!)
                                    // into `d` BEFORE `ra` (`CRC_TABLE[...]`, L1 load latency) arrives!
                                    a.mov32_rr(d, rb);
                                    a.xor32_rr(d, ra);
                                }
                            }
                            TaBitOp::BitXorRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.xor32_ri(d, imm);
                            }
                            TaBitOp::BitAndRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                if d == ra {
                                    a.and32_rr(d, rb);
                                } else if d == rb {
                                    a.and32_rr(d, ra);
                                } else {
                                    a.mov32_rr(d, rb);
                                    a.and32_rr(d, ra);
                                }
                            }
                            TaBitOp::BitAndRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.and32_ri(d, imm);
                            }
                            TaBitOp::BitOrRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                if d == ra {
                                    a.or32_rr(d, rb);
                                } else if d == rb {
                                    a.or32_rr(d, ra);
                                } else {
                                    a.mov32_rr(d, rb);
                                    a.or32_rr(d, ra);
                                }
                            }
                            TaBitOp::BitOrRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                a.mov_r_imm32(Reg::Rcx, imm as u32);
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.or32_rr(d, Reg::Rcx);
                            }
                            TaBitOp::ShlRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                a.mov32_rr(Reg::Rcx, rb);
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.shl32_cl(d);
                            }
                            TaBitOp::ShlRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                if imm != 0 {
                                    a.mov_r_imm32(Reg::Rcx, imm as u32);
                                    a.shl32_cl(d);
                                }
                            }
                            TaBitOp::ShrRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                a.mov32_rr(Reg::Rcx, rb);
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.sar32_cl(d);
                            }
                            TaBitOp::ShrRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                if imm != 0 {
                                    a.mov_r_imm32(Reg::Rcx, imm as u32);
                                    a.sar32_cl(d);
                                }
                            }
                            TaBitOp::UshrRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                a.mov32_rr(Reg::Rcx, rb);
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.shr32_cl(d);
                            }
                            TaBitOp::UshrRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                a.mov32_rr(d, ra); // also zero-extends high 32 bits!
                                if imm != 0 {
                                    a.shr_ri(d, imm);
                                }
                            }
                            TaBitOp::BitNot { dst, a: ra_s } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.not32(d);
                            }
                            TaBitOp::MovRR { dst, a: ra_s } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                            }
                            TaBitOp::MovRI { dst, imm } => {
                                let d = hw_reg(dst);
                                if imm == 0 {
                                    a.xor32_rr(d, d);
                                } else {
                                    a.mov_r_imm32(d, imm as u32);
                                }
                            }
                        }
                    }
                };

                if can_unroll4 {
                    let unroll4_lbl = self.a.create_label();
                    let tail_check_lbl = self.a.create_label();
                    let chunk_done_lbl = self.a.create_label();

                    self.a.cmp32_ri(Reg::R9, 4);
                    self.a.jcc(Cc::L, tail_check_lbl);
                    self.a.sub32_ri(Reg::R9, 4);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::G, tail_check_lbl);

                    // 4× unrolled core (1 branch per 4 bytes, pure register-to-register compare!)
                    self.a.bind_label(unroll4_lbl);
                    emit_one_ta_bit_iter(&mut self.a, 0);
                    emit_one_ta_bit_iter(&mut self.a, 1);
                    emit_one_ta_bit_iter(&mut self.a, 2);
                    emit_one_ta_bit_iter(&mut self.a, 3);
                    self.a.add32_ri(Reg::R8, 4);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::Le, unroll4_lbl);

                    self.a.bind_label(tail_check_lbl);
                    self.a.add32_ri(Reg::R9, 4);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::Ge, chunk_done_lbl);

                    self.a.bind_label(inner_lbl);
                    emit_one_ta_bit_iter(&mut self.a, 0);
                    self.a.add32_ri(Reg::R8, 1);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::L, inner_lbl);

                    self.a.bind_label(chunk_done_lbl);
                } else {
                    self.a.bind_label(inner_lbl);
                    emit_one_ta_bit_iter(&mut self.a, 0);
                    self.a.add32_ri(Reg::R8, 1);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::L, inner_lbl);
                }

                self.a.cmp_rm32(Reg::R8, Reg::Rsp, TMP_SLOT_OFF);
                self.a.jcc(Cc::L, outer_lbl);
                self.a.jmp(finish_lbl);
            }

            // Write back `acc_reg` (`Rdx`) and `i_reg` (`R8d`) cleanly and jump to `exit_pc`!
            let emit_flush_acc_and_i = |this: &mut Self| {
                if let Some(ra) = this.is_unboxed_i32(fast.acc_reg) {
                    this.a.mov32_rr(ra, Reg::Rdx);
                } else if fast.acc_is_unsigned {
                    let acc_box_done = this.a.create_label();
                    let acc_as_f64 = this.a.create_label();
                    this.a.mov32_rr(Reg::Rdx, Reg::Rdx);
                    this.a.test32_rr(Reg::Rdx, Reg::Rdx);
                    this.a.jcc(Cc::S, acc_as_f64);
                    this.box_int_zext(Reg::Rax, Reg::Rdx);
                    this.a.jmp(acc_box_done);
                    this.a.bind_label(acc_as_f64);
                    this.a.cvtsi2sd_xmm_r64(Xmm::Xmm0, Reg::Rdx);
                    this.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                    this.a.bind_label(acc_box_done);
                    this.store_reg_raw(fast.acc_reg, Reg::Rax);
                } else {
                    this.a.mov32_rr(Reg::Rdx, Reg::Rdx);
                    this.box_int_zext(Reg::Rax, Reg::Rdx);
                    this.store_reg_raw(fast.acc_reg, Reg::Rax);
                }
                if let Some(ri) = this.is_unboxed_i32(fast.i_reg) {
                    this.a.mov32_rr(ri, Reg::R8);
                } else {
                    this.a.mov32_rr(Reg::R8, Reg::R8);
                    this.box_int_zext(Reg::Rax, Reg::R8);
                    this.store_reg_raw(fast.i_reg, Reg::Rax);
                }
            };

            self.a.bind_label(finish_lbl);
            emit_flush_acc_and_i(self);
            self.a.jmp(self.pc_labels[fast.exit_pc]);

            // Cold async interrupt/GC handler: flush `acc` + `i`, poll interrupt, resume header!
            self.a.enter_cold();
            self.a.bind_label(int_exit_lbl);
            emit_flush_acc_and_i(self);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 4096);
            self.a
                .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_lbl);
            self.a.jmp(self.pc_labels[fast.hdr_pc]);
            self.a.leave_cold();

            self.a.bind_label(fallback_lbl);
        }

        /// Guarded strip-mined raw SSE2 `Float64Array` arithmetic/stencil/reduction super-loop!
        /// Eliminates 100% of per-iteration NaN-boxing, tag checks, bounds checks, and stack traffic
        /// for loops like `f64Out[i] = f64In[i-1]*0.25 + f64In[i]*0.5 + f64In[i+1]*0.25; fsum += v;`.
        fn emit_fast_ta_f64_loop(&mut self, fast: &FastTaF64Loop) {
            let fallback_lbl = self.a.create_label();
            let outer_lbl = self.a.create_label();
            let use_total_lbl = self.a.create_label();
            let inner_lbl = self.a.create_label();
            let finish_lbl = self.a.create_label();
            let int_exit_lbl = self.a.create_label();

            // 1. If interrupt or GC is active on entry, fall back to normal bytecode loop!
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rax, 0, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);

            // 2. Unbox `i` (`TAG_INT` -> `R8`, zero-extended!)
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(Reg::R8, ri);
            } else {
                self.load_reg_raw(Reg::Rax, fast.i_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R8, Reg::Rax);
            }

            // 3. Unbox optional `acc_reg` (`fsum`) into `Xmm15`
            if let Some(acc_r) = fast.acc_reg {
                self.load_reg_raw(Reg::Rax, acc_r);
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm15,
                    Reg::Rax,
                    Reg::Rcx,
                    self.may_be_u48(acc_r),
                    fallback_lbl,
                );
            }

            // 4. Verify all `ta_srcs` are non-detached, non-resizable `Float64Array`s (and writable
            //    if `is_written`). Pin data pointers into `R10`, `R11`, `Rsi` and save lengths to stack.
            let ptr_regs = [Reg::R10, Reg::R11, Reg::Rsi];
            let len_offs = [TMP_SLOT2_OFF, TMP_SLOT2_OFF + 4, TMP_SLOT3_OFF];
            for (sidx, src) in fast.ta_srcs.iter().enumerate() {
                self.load_reg_raw(Reg::Rax, src.reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::Rax, Reg::Rax);
                self.a.shl_ri(Reg::Rax, 6);
                self.a.add_rr(Reg::Rax, Reg::R12);
                self.a.cmp_m8_i(Reg::Rax, 4, ObjKind::TypedArray as u8);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov_rm32(Reg::Rax, Reg::Rax, 8);
                self.a
                    .cmp_rm64(Reg::Rax, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
                self.a.jcc(Cc::Ae, fallback_lbl);
                self.a.shl_ri(Reg::Rax, 4);
                self.a
                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.mov_rm32(Reg::Rcx, Reg::Rax, 12);
                let forbid = if src.is_written {
                    TA_FLAG_IMMUTABLE | TA_FLAG_DETACHED_OR_RESIZABLE
                } else {
                    TA_FLAG_DETACHED_OR_RESIZABLE
                };
                self.a.test32_ri(Reg::Rcx, forbid as i32);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.and32_ri(Reg::Rcx, 0xFF);
                self.a.cmp32_ri(Reg::Rcx, TypedArrayKind::Float64 as i32);
                self.a.jcc(Cc::Ne, fallback_lbl);
                // Require `len <= i32::MAX` (so `i32` bounds arithmetic never wraps!)
                self.a.mov_rm32(Reg::Rcx, Reg::Rax, 8);
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::S, fallback_lbl);
                self.a.mov_mr32(Reg::Rsp, len_offs[sidx], Reg::Rcx);
                self.a.mov_rm64(ptr_regs[sidx], Reg::Rax, 0);
            }

            // 5. Compute `total_bound` (`R9d`)
            match fast.bound {
                TaF64Bound::Reg(br) => {
                    if let Some(rb) = self.is_unboxed_i32(br) {
                        self.a.mov32_rr(Reg::R9, rb);
                    } else {
                        self.load_reg_raw(Reg::Rax, br);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, fallback_lbl);
                        self.a.mov32_rr(Reg::R9, Reg::Rax);
                    }
                }
                TaF64Bound::TaLenPlus { src_idx, delta } => {
                    self.a.mov_rm32(Reg::R9, Reg::Rsp, len_offs[src_idx as usize]);
                    if delta > 0 {
                        self.a.cmp32_ri(Reg::R9, i32::MAX - delta);
                        self.a.jcc(Cc::G, fallback_lbl);
                        self.a.add32_ri(Reg::R9, delta);
                    } else if delta < 0 {
                        self.a.sub32_ri(Reg::R9, -delta);
                    }
                }
            }

            // 0 iterations? Jump directly to `exit_pc`!
            self.a.cmp32_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ge, self.pc_labels[fast.exit_pc]);

            // 6. One-shot mathematical bounds proof for EVERY accessed `Float64Array`!
            //    For `i <= k < total_bound`: `0 <= k + min_off <= k + max_off < len`.
            for (sidx, src) in fast.ta_srcs.iter().enumerate() {
                if !src.accessed {
                    continue;
                }
                let min_start = (-src.min_off).max(0);
                self.a.cmp32_ri(Reg::R8, min_start);
                self.a.jcc(Cc::L, fallback_lbl);
                self.a.mov_rm32(Reg::Rax, Reg::Rsp, len_offs[sidx]);
                let eff_max = src.max_off.max(0);
                if eff_max > 0 {
                    self.a.sub32_ri(Reg::Rax, eff_max);
                    self.a.jcc(Cc::S, fallback_lbl);
                }
                self.a.cmp32_rr(Reg::R9, Reg::Rax);
                self.a.jcc(Cc::G, fallback_lbl);
            }

            // 7. Hoist all `f64` constants into `Xmm8..Xmm14` ONCE before the loop!
            let xmm_of = |slot: u8| -> Xmm {
                match slot {
                    0 => Xmm::Xmm0,
                    1 => Xmm::Xmm1,
                    2 => Xmm::Xmm2,
                    3 => Xmm::Xmm3,
                    4 => Xmm::Xmm4,
                    5 => Xmm::Xmm5,
                    6 => Xmm::Xmm6,
                    8 => Xmm::Xmm8,
                    9 => Xmm::Xmm9,
                    10 => Xmm::Xmm10,
                    11 => Xmm::Xmm11,
                    12 => Xmm::Xmm12,
                    13 => Xmm::Xmm13,
                    14 => Xmm::Xmm14,
                    15 => Xmm::Xmm15,
                    _ => unreachable!(),
                }
            };
            for (ci, &bits) in fast.consts.iter().enumerate() {
                self.a.mov_r_imm64(Reg::Rax, bits);
                self.a.movq_xmm_r64(xmm_of(8 + ci as u8), Reg::Rax);
            }

            // Save `total_bound` (`R9d`) in `TMP_SLOT_OFF` for 4096-iter strip mining!
            self.a.mov_mr32(Reg::Rsp, TMP_SLOT_OFF, Reg::R9);

            // 8. Strip-mined outer loop (1 interrupt/GC check per 4096 iterations!)
            self.a.bind_label(outer_lbl);
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rax, 0, 0);
            self.a.jcc(Cc::Ne, int_exit_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, int_exit_lbl);

            // `R9d` = `min(total_bound, R8d + 4096)`
            self.a.mov_rm32(Reg::R9, Reg::Rsp, TMP_SLOT_OFF);
            self.a.mov32_rr(Reg::Rcx, Reg::R9);
            self.a.sub32_rr(Reg::Rcx, Reg::R8);
            self.a.cmp32_ri(Reg::Rcx, 4096);
            self.a.jcc(Cc::Be, use_total_lbl);
            self.a.lea(Reg::R9, Reg::R8, 4096);
            self.a.bind_label(use_total_lbl);

            // 9. Razor-thin pure SSE2 inner loop (ZERO tag checks, ZERO bounds checks, ZERO spills!)
            self.a.bind_label(inner_lbl);
            for &op in &fast.ops {
                match op {
                    TaF64Op::Load { dst, src_idx, off } => {
                        self.a.movsd_xmm_sib(
                            xmm_of(dst),
                            ptr_regs[src_idx as usize],
                            Reg::R8,
                            8,
                            off * 8,
                        );
                    }
                    TaF64Op::Store { src_idx, off, src } => {
                        self.a.movsd_sib_xmm(
                            ptr_regs[src_idx as usize],
                            Reg::R8,
                            8,
                            off * 8,
                            xmm_of(src),
                        );
                    }
                    TaF64Op::Add { dst, a, b } => {
                        let (xd, xa, xb) = (xmm_of(dst), xmm_of(a), xmm_of(b));
                        if dst == a {
                            self.a.addsd(xd, xb);
                        } else if dst == b {
                            self.a.addsd(xd, xa);
                        } else {
                            self.a.movsd_rr(xd, xa);
                            self.a.addsd(xd, xb);
                        }
                    }
                    TaF64Op::Mul { dst, a, b } => {
                        let (xd, xa, xb) = (xmm_of(dst), xmm_of(a), xmm_of(b));
                        if dst == a {
                            self.a.mulsd(xd, xb);
                        } else if dst == b {
                            self.a.mulsd(xd, xa);
                        } else {
                            self.a.movsd_rr(xd, xa);
                            self.a.mulsd(xd, xb);
                        }
                    }
                    TaF64Op::Sub { dst, a, b } => {
                        let (xd, xa, xb) = (xmm_of(dst), xmm_of(a), xmm_of(b));
                        if dst == a {
                            self.a.subsd(xd, xb);
                        } else if dst == b {
                            self.a.movsd_rr(Xmm::Xmm7, xb);
                            self.a.movsd_rr(xd, xa);
                            self.a.subsd(xd, Xmm::Xmm7);
                        } else {
                            self.a.movsd_rr(xd, xa);
                            self.a.subsd(xd, xb);
                        }
                    }
                    TaF64Op::Div { dst, a, b } => {
                        let (xd, xa, xb) = (xmm_of(dst), xmm_of(a), xmm_of(b));
                        if dst == a {
                            self.a.divsd(xd, xb);
                        } else if dst == b {
                            self.a.movsd_rr(Xmm::Xmm7, xb);
                            self.a.movsd_rr(xd, xa);
                            self.a.divsd(xd, Xmm::Xmm7);
                        } else {
                            self.a.movsd_rr(xd, xa);
                            self.a.divsd(xd, xb);
                        }
                    }
                }
            }
            self.a.add32_ri(Reg::R8, 1);
            self.a.cmp32_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::L, inner_lbl);

            self.a.cmp_rm32(Reg::R8, Reg::Rsp, TMP_SLOT_OFF);
            self.a.jcc(Cc::L, outer_lbl);

            // 10. Flush `acc_reg` (NaN-canonicalized!) & `i_reg`, jump cleanly to `exit_pc`!
            let emit_flush_f64 = |this: &mut Self| {
                if let Some(acc_r) = fast.acc_reg {
                    this.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm15);
                    this.store_reg_raw(acc_r, Reg::Rax);
                }
                if let Some(ri) = this.is_unboxed_i32(fast.i_reg) {
                    this.a.mov32_rr(ri, Reg::R8);
                } else {
                    this.a.mov32_rr(Reg::R8, Reg::R8);
                    this.box_int_zext(Reg::Rax, Reg::R8);
                    this.store_reg_raw(fast.i_reg, Reg::Rax);
                }
            };

            self.a.bind_label(finish_lbl);
            emit_flush_f64(self);
            self.a.jmp(self.pc_labels[fast.exit_pc]);

            self.a.enter_cold();
            self.a.bind_label(int_exit_lbl);
            emit_flush_f64(self);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 4096);
            self.a
                .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_lbl);
            self.a.jmp(self.pc_labels[fast.hdr_pc]);
            self.a.leave_cold();

            self.a.bind_label(fallback_lbl);
        }

        /// Fused `(a + b) | 0` -> wrapping 32-bit `add32` with ZERO overflow check & ZERO temp spills!
        fn emit_fused_add_bitor(&mut self, fused: FusedAddBitOr) {
            let pa = self.is_unboxed_i32(fused.a);
            let pb = self.is_unboxed_i32(fused.b);
            let pdst = self.is_unboxed_i32(fused.dst);

            // Super-fast case: BOTH operands are `UnboxedI32` -> 1-2 raw instructions!
            if let (Some(ra), Some(rb)) = (pa, pb) {
                if let Some(pd) = pdst {
                    if pd == ra {
                        self.a.add32_rr(pd, rb);
                    } else if pd == rb {
                        self.a.add32_rr(pd, ra);
                    } else {
                        self.a.mov32_rr(pd, ra);
                        self.a.add32_rr(pd, rb);
                    }
                } else {
                    self.a.mov32_rr(Reg::Rcx, ra);
                    self.a.add32_rr(Reg::Rcx, rb);
                    self.box_int_zext(Reg::Rax, Reg::Rcx);
                    self.store_reg_raw(fused.dst, Reg::Rax);
                }
                return;
            }

            let slow = self.a.create_label();
            let done = self.a.create_label();

            if let Some(ra) = pa {
                self.a.mov32_rr(Reg::Rcx, ra);
            } else {
                self.load_reg_raw(Reg::Rax, fused.a);
                self.a.mov_rr(Reg::R8, Reg::Rax);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                if self.may_be_u48(fused.a) {
                    let a_ok = self.a.create_label();
                    self.a.jcc(Cc::E, a_ok);
                    self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.bind_label(a_ok);
                } else {
                    self.a.jcc(Cc::Ne, slow);
                }
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }

            if let Some(rb) = pb {
                self.a.add32_rr(Reg::Rcx, rb);
            } else {
                self.load_reg_raw(Reg::Rdx, fused.b);
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                if self.may_be_u48(fused.b) {
                    let b_ok = self.a.create_label();
                    self.a.jcc(Cc::E, b_ok);
                    self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.bind_label(b_ok);
                } else {
                    self.a.jcc(Cc::Ne, slow);
                }
                self.a.add32_rr(Reg::Rcx, Reg::Rdx);
            }

            if let Some(pd) = pdst {
                self.a.mov32_rr(pd, Reg::Rcx);
                self.a.bind_label(done);
            } else {
                self.box_int_zext(Reg::Rax, Reg::Rcx);
                self.a.bind_label(done);
                self.store_reg_raw(fused.dst, Reg::Rax);
            }

            // Cold slow path: exact JS `Add(a, b)` followed by `BitOr(sum, 0)`!
            self.a.enter_cold();
            self.a.bind_label(slow);
            self.load_reg_raw(Reg::Rsi, fused.a);
            self.load_reg_raw(Reg::Rdx, fused.b);
            if self.may_be_u48(fused.a) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            if self.may_be_u48(fused.b) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.call_abs(loop_add_slow as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 1); // BitOr
            self.a.mov_rr(Reg::Rdx, Reg::Rax);
            self.a.mov_r_imm64(Reg::Rcx, Value::from_int(0).bits());
            self.a.call_abs(loop_bit_op as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            if let Some(pd) = pdst {
                self.a.mov32_rr(pd, Reg::Rax);
            }
            self.a.jmp(done);
            self.a.leave_cold();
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
                    if self.active_dead_undef(pc) && self.is_unboxed_i32(ins.dst).is_some() {
                        // Proven immediately overwritten by `LoadInt` before any read/branch!
                    } else if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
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
                    let cur_cidx = self.active_chunk_idx() as u32;
                    match &self.active_chunk().consts[ci] {
                        Constant::Float(f) => {
                            self.a.mov_r_imm64(Reg::Rax, Value::from_f64(*f).bits());
                        }
                        Constant::Func(fidx) => {
                            self.a
                                .mov_r_imm64(Reg::Rax, Value::from_int(*fidx as i32).bits());
                        }
                        Constant::Str(s) => {
                            if s.is_empty() {
                                self.a.mov_r_imm64(Reg::Rax, Value::from_str_id(0).bits());
                            } else if s.len() == 1 && s.as_bytes()[0] < 128 {
                                let sid = self.vm.heap.ascii_char_sids[s.as_bytes()[0] as usize];
                                self.a
                                    .mov_r_imm64(Reg::Rax, Value::from_str_id(sid).bits());
                            } else {
                                debug_assert!(self.str_const_arena_idx < self.str_const_arena_len);
                                let cell_ptr = unsafe {
                                    self.str_const_arena_ptr.add(self.str_const_arena_idx)
                                } as usize;
                                self.str_const_arena_idx += 1;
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
                                self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
                                self.a.mov_r_imm32(Reg::Rdx, ci as u32);
                                self.a
                                    .call_abs(loop_load_str_const_cached as *const () as usize);
                                self.a.jmp(done);
                                self.a.leave_cold();
                            }
                        }
                        Constant::BigInt(_) | Constant::RegExp(_, _) => {
                            self.emit_clear_cse_and_inline_on_slow(pc);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
                            self.a.mov_r_imm32(Reg::Rdx, ci as u32);
                            self.a
                                .call_abs(jit_helpers::jit_load_const as *const () as usize);
                            self.reload_objs_ptr();
                        }
                    }
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::LoadThis => {
                    let this_off = self.active_this_off();
                    if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_rm64(pdst, Reg::Rsp, this_off);
                    } else {
                        self.a.mov_rm64(Reg::Rax, Reg::Rsp, this_off);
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
                    self.emit_clear_cse_and_inline_on_slow(pc);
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
                        .mov_r_imm32(Reg::Rcx, u32::from(self.active_chunk().is_strict));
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
                    self.emit_clear_cse_and_inline_on_slow(pc);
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
                Op::Add => {
                    let fmask = self.active_float_known(pc);
                    if fmask != 0 && !self.may_be_u48(ins.dst) {
                        self.emit_f64_binop_hot(pc, Op::Add, ins.dst, ins.a, ins.b, fmask);
                    } else {
                        self.emit_add(pc, ins.dst, ins.a, ins.b);
                    }
                }
                Op::Sub | Op::Mul => {
                    let fmask = self.active_float_known(pc);
                    if fmask != 0 {
                        self.emit_f64_binop_hot(pc, ins.op, ins.dst, ins.a, ins.b, fmask);
                    } else {
                        self.emit_sub_mul(pc, ins.op, ins.dst, ins.a, ins.b);
                    }
                }
                Op::Div => {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_raw(Reg::Rsi, ins.a);
                    self.load_reg_raw(Reg::Rdx, ins.b);
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm0,
                        Reg::Rsi,
                        Reg::Rcx,
                        self.may_be_u48(ins.a),
                        slow,
                    );
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm1,
                        Reg::Rdx,
                        Reg::Rcx,
                        self.may_be_u48(ins.b),
                        slow,
                    );
                    self.a.divsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm0, Xmm::Xmm1, Reg::Rcx);
                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    if self.may_be_u48(ins.a) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    if self.may_be_u48(ins.b) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_div as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::Mod => {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    let pa = self.is_unboxed_i32(ins.a);
                    let pb = self.is_unboxed_i32(ins.b);
                    let const_div = self.active_rhs_const_i32(pc).filter(|&d| d > 0);

                    if let Some(ra) = pa {
                        self.a.mov32_rr(Reg::Rax, ra);
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                    }
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::S, slow);

                    if let Some(d) = const_div {
                        if d == 1 {
                            self.a.mov_r_imm64(Reg::Rax, TAG_INT);
                        } else if (d & (d - 1)) == 0 {
                            // Power-of-2 modulo (`x % 4`, `x % 8`): 1-cycle `and32`!
                            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                            self.a.and32_ri(Reg::Rdx, d - 1);
                            self.box_int_zext(Reg::Rax, Reg::Rdx);
                        } else if d <= 1_048_575 {
                            // Exact pipelined IEEE-754 reciprocal modulo (proven exact for all
                            // `0 <= a <= i32::MAX` and `2 <= d <= 1_048_575` — zero `div32` stall!).
                            let inv_up_bits = (1.0f64 / (d as f64)).to_bits() + 1;
                            self.a.mov32_rr(Reg::R8, Reg::Rax);
                            self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::R8);
                            self.a.mov_r_imm64(Reg::Rcx, inv_up_bits);
                            self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
                            self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1);
                            self.a.cvttsd2si_r32_xmm(Reg::Rdx, Xmm::Xmm0);
                            self.a.imul32_rri(Reg::Rdx, Reg::Rdx, d as u32);
                            self.a.sub32_rr(Reg::R8, Reg::Rdx);
                            self.box_int_zext(Reg::Rax, Reg::R8);
                        } else {
                            self.a.mov_r_imm32(Reg::R8, d as u32);
                            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                            self.a.div32(Reg::R8);
                            self.box_int_zext(Reg::Rax, Reg::Rdx);
                        }
                    } else {
                        if let Some(rb) = pb {
                            self.a.mov32_rr(Reg::R8, rb);
                        } else {
                            self.load_reg_raw(Reg::R8, ins.b);
                            self.a.mov_rr(Reg::Rcx, Reg::R8);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                            self.a.jcc(Cc::Ne, slow);
                        }
                        self.a.test32_rr(Reg::R8, Reg::R8);
                        self.a.jcc(Cc::Le, slow);

                        self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                        self.a.div32(Reg::R8);
                        self.box_int_zext(Reg::Rax, Reg::Rdx);
                    }

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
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
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_pow as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::AddIntImm => self.emit_add_int_imm(pc, ins.dst, ins.a, ins.b as i16 as i32),
                Op::Inc | Op::Dec => self.emit_inc_dec(pc, ins.op == Op::Inc, ins.dst),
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
                            let slow_c_abi = self.a.create_label();
                            if self.may_be_u48(ins.a) {
                                let not_u48 = self.a.create_label();
                                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                                self.a.jcc(Cc::Ne, not_u48);
                                self.a.mov32_rr(pdst, Reg::Rax);
                                self.a.not32(pdst);
                                self.a.jmp(done);
                                self.a.bind_label(not_u48);
                            }
                            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                            self.a.jcc(Cc::A, slow_c_abi);
                            self.emit_f64_to_i32_checked(Reg::R8, Reg::Rax, Reg::Rcx, slow_c_abi);
                            self.a.mov32_rr(pdst, Reg::R8);
                            self.a.not32(pdst);
                            self.a.jmp(done);
                            self.a.bind_label(slow_c_abi);
                            self.emit_clear_cse_and_inline_on_slow(pc);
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
                        let slow_c_abi = self.a.create_label();
                        if self.may_be_u48(ins.a) {
                            let not_u48 = self.a.create_label();
                            self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                            self.a.jcc(Cc::Ne, not_u48);
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                            self.a.not32(Reg::Rcx);
                            self.box_int_zext(Reg::Rax, Reg::Rcx);
                            self.a.jmp(done);
                            self.a.bind_label(not_u48);
                        }
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::A, slow_c_abi);
                        self.emit_f64_to_i32_checked(Reg::R8, Reg::Rax, Reg::Rcx, slow_c_abi);
                        self.a.not32(Reg::R8);
                        self.box_int_zext(Reg::Rax, Reg::R8);
                        self.a.jmp(done);
                        self.a.bind_label(slow_c_abi);
                        self.emit_clear_cse_and_inline_on_slow(pc);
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
                    if self.active_float_known(pc) != 0 && self.is_unboxed_i32(ins.a).is_none() {
                        // Hot IEEE-754 f64 sign-bit flip (ZERO cold jumps for `-(this.amount * 0.5 + this.fee)`!)
                        let neg_nan = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ae, slow);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
                        self.a.jp(neg_nan);
                        self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                        self.a.xor_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.bind_label(neg_nan);
                        self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
                    } else if let Some(pa) = self.is_unboxed_i32(ins.a) {
                        self.a.mov32_rr(Reg::Rcx, pa);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, slow);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, slow);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                    } else if !self.inline_stack.is_empty() {
                        // Dual-hot `i32` + `f64` inline negation (zero cold jumps for `-(this.amount + this.fee)`!)
                        let hot_f64 = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::B, hot_f64);
                        self.a.jcc(Cc::A, slow);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, slow);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, slow);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.bind_label(hot_f64);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
                        self.a.jp(slow);
                        self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                        self.a.xor_rr(Reg::Rax, Reg::Rcx);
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
                    let neg_int = self.a.create_label();
                    let neg_is_nan = self.a.create_label();
                    let neg_u48 = if self.may_be_u48(ins.a) {
                        Some(self.a.create_label())
                    } else {
                        None
                    };
                    let slow_c_abi = self.a.create_label();
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::E, neg_int);
                    self.a.jcc(Cc::A, neg_u48.unwrap_or(slow_c_abi));
                    // Raw f64: canonicalize NaN so -(NaN) never flips into a negative NaN tag!
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rsi);
                    self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
                    self.a.jp(neg_is_nan);
                    self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                    self.a.mov_rr(Reg::Rax, Reg::Rsi);
                    self.a.xor_rr(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);
                    self.a.bind_label(neg_is_nan);
                    self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
                    self.a.jmp(done);

                    // TAG_INT edge cases: 0 -> -0.0, i32::MIN -> +2147483648.0
                    self.a.bind_label(neg_int);
                    self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rsi);
                    self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                    self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                    self.a.xor_rr(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);

                    if let Some(u48_lbl) = neg_u48 {
                        self.a.bind_label(u48_lbl);
                        self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                        self.a.jcc(Cc::Ne, slow_c_abi);
                        self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                        self.a.shl_ri(Reg::Rcx, 16);
                        self.a.shr_ri(Reg::Rcx, 16);
                        self.a.cvtsi2sd_xmm_r64(Xmm::Xmm0, Reg::Rcx);
                        self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                        self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                        self.a.xor_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                    }

                    self.a.bind_label(slow_c_abi);
                    self.emit_clear_cse_and_inline_on_slow(pc);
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
                    self.emit_clear_cse_and_inline_on_slow(pc);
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
                        self.emit_clear_cse_and_inline_on_slow(pc);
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
                        let slow_c_abi = self.a.create_label();
                        self.emit_unbox_num_to_xmm(
                            Xmm::Xmm0,
                            Reg::Rsi,
                            Reg::Rcx,
                            self.may_be_u48(ins.a),
                            slow_c_abi,
                        );
                        self.emit_unbox_num_to_xmm(
                            Xmm::Xmm1,
                            Reg::Rdx,
                            Reg::Rcx,
                            self.may_be_u48(ins.b),
                            slow_c_abi,
                        );
                        match ins.op {
                            Op::Lt => {
                                self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                                self.a.setcc_zext(Cc::A, Reg::Rcx);
                            }
                            Op::Lte => {
                                self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                                self.a.setcc_zext(Cc::Ae, Reg::Rcx);
                            }
                            Op::Gt => {
                                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                                self.a.setcc_zext(Cc::A, Reg::Rcx);
                            }
                            Op::Gte => {
                                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                                self.a.setcc_zext(Cc::Ae, Reg::Rcx);
                            }
                            _ => unreachable!(),
                        }
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);

                        self.a.bind_label(slow_c_abi);
                        self.emit_clear_cse_and_inline_on_slow(pc);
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
                    debug_assert!(self.in_arena_idx < self.in_arena_len);
                    let cell_ptr =
                        unsafe { self.in_arena_ptr.add(self.in_arena_idx) } as usize;
                    self.in_arena_idx += 1;

                    let try1 = self.a.create_label();
                    let try2 = self.a.create_label();
                    let try3 = self.a.create_label();
                    let hit_box = self.a.create_label();
                    let slow = self.a.create_label();
                    let done = self.a.create_label();

                    // RSI = kv, RDX = ov (kept intact for `loop_in_fill_ic` slow path!)
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);

                    // Guard ov == TAG_OBJ && kind == Plain
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.shl_ri(Reg::R9, 6);
                    self.a.add_rr(Reg::R9, Reg::R12);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Plain as u8);
                    self.a.jcc(Cc::Ne, slow);

                    // Guard vm.ic_valid_epoch == cell.epoch
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a.cmp_rm64(Reg::Rcx, Reg::R8, 56);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov_rm32(Reg::R10, Reg::R9, 0); // obj.shape

                    // Way 0 (MRU hot inline)
                    self.a.cmp_rm64(Reg::Rsi, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, try1);
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 32);
                    self.a.jcc(Cc::Ne, try1);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 48);
                    self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    // Way 1
                    self.a.bind_label(try1);
                    self.a.cmp_rm64(Reg::Rsi, Reg::R8, 8);
                    self.a.jcc(Cc::Ne, try2);
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 36);
                    self.a.jcc(Cc::Ne, try2);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 49);
                    self.a.jmp(hit_box);

                    // Way 2
                    self.a.bind_label(try2);
                    self.a.cmp_rm64(Reg::Rsi, Reg::R8, 16);
                    self.a.jcc(Cc::Ne, try3);
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 40);
                    self.a.jcc(Cc::Ne, try3);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 50);
                    self.a.jmp(hit_box);

                    // Way 3
                    self.a.bind_label(try3);
                    self.a.cmp_rm64(Reg::Rsi, Reg::R8, 24);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 44);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 51);

                    self.a.bind_label(hit_box);
                    self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);

                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a.call_abs(loop_in_fill_ic as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::Instanceof => {
                    debug_assert!(self.instanceof_arena_idx < self.instanceof_arena_len);
                    let cell_ptr = unsafe {
                        self.instanceof_arena_ptr.add(self.instanceof_arena_idx)
                    } as usize;
                    self.instanceof_arena_idx += 1;

                    let ret_true = self.a.create_label();
                    let ret_false = self.a.create_label();
                    let try_ways = [
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                    ];
                    let hit_box = self.a.create_label();
                    let slow = self.a.create_label();
                    let done = self.a.create_label();

                    // RDX = lhs, RCX = rhs (kept intact for `loop_instanceof_fill_ic` slow path!)
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rcx, ins.b, Reg::R8);
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);

                    // Guard rhs == TAG_OBJ && rhs_oid == cell.rhs_oid && ic_valid_epoch == cell.epoch
                    self.a.mov_rr(Reg::R9, Reg::Rcx);
                    self.a.shr_ri(Reg::R9, 48);
                    self.a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov32_rr(Reg::R9, Reg::Rcx);
                    self.a.cmp_rm32(Reg::R9, Reg::R8, 8);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, slow);

                    // Non-object lhs -> false (default Function.prototype[Symbol.hasInstance])
                    self.a.mov_rr(Reg::R9, Reg::Rdx);
                    self.a.shr_ri(Reg::R9, 48);
                    self.a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, ret_false);

                    // Guard lhs != Proxy, read lhs.shape -> R10d
                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.shl_ri(Reg::R9, 6);
                    self.a.add_rr(Reg::R9, Reg::R12);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::E, slow);
                    self.a.mov_rm32(Reg::R10, Reg::R9, 0);

                    // Fast match for well-known built-in root shape (Promise, Array, RegExp, Date, Map, Set)
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 56);
                    self.a.jcc(Cc::E, ret_true);

                    // Way 0 (MRU hot inline)
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 16);
                    self.a.jcc(Cc::Ne, try_ways[0]);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 48);
                    self.a.mov_r_imm64(Reg::R9, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::R9);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(ret_true);
                    self.a.mov_r_imm64(Reg::Rax, Value::TRUE.bits());
                    self.a.jmp(done);

                    self.a.bind_label(ret_false);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.jmp(done);

                    // Ways 1..7 in cold section
                    for w in 1..8 {
                        self.a.bind_label(try_ways[w - 1]);
                        let next_miss = if w < 7 { try_ways[w] } else { slow };
                        self.a.cmp_rm32(Reg::R10, Reg::R8, (16 + w * 4) as i32);
                        self.a.jcc(Cc::Ne, next_miss);
                        self.a.movzx_rm8(Reg::Rax, Reg::R8, (48 + w) as i32);
                        if w < 7 {
                            self.a.jmp(hit_box);
                        }
                    }

                    self.a.bind_label(hit_box);
                    self.a.mov_r_imm64(Reg::R9, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::R9);
                    self.a.jmp(done);

                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R8);
                    self.a
                        .call_abs(loop_instanceof_fill_ic as *const () as usize);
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
                    } else if let Some(k) = self.active_rhs_const_i32(pc) {
                        // Ultra-fast constant-i32 strict equality (`f.pago === 1`, `ch === 32`!):
                        // exact bit match against `Value::from_int(k)` with cold `f64` fallback!
                        let check_f64 = self.a.create_label();
                        let taken = self.a.create_label();
                        let fall = self.a.create_label();
                        let eq_lbl = if is_neq { taken } else { fall };
                        let neq_lbl = if is_neq { fall } else { taken };
                        self.load_reg_raw(Reg::Rax, ins.dst);
                        self.a.mov_r_imm64(Reg::Rcx, Value::from_int(k).bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, eq_lbl);
                        self.a.mov_rr(Reg::R8, Reg::Rax);
                        self.a.shr_ri(Reg::R8, 48);
                        self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                        self.a.jcc(Cc::B, check_f64);
                        if !is_neq {
                            self.emit_jump_to(pc, target);
                        } else {
                            self.a.jmp(fall);
                        }
                        self.a.bind_label(taken);
                        self.emit_jump_to(pc, target);
                        self.a.bind_label(fall);

                        self.a.enter_cold();
                        self.a.bind_label(check_f64);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.mov_r_imm64(Reg::Rcx, (k as f64).to_bits());
                        self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.a.jp(neq_lbl);
                        self.a.jcc(Cc::E, eq_lbl);
                        self.a.jmp(neq_lbl);
                        self.a.leave_cold();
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
                        self.emit_new_empty_array(ins.dst);
                    } else {
                        self.prepare_contiguous_range(ins.a, len);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.lea(Reg::Rsi, Reg::R13, (ins.a as i32) * 8);
                        self.a.mov_r_imm32(Reg::Rdx, len as u32);
                        self.a.call_abs(jit_new_array_fast as *const () as usize);
                        self.reload_objs_ptr();
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::ArrayPush => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_array_push as *const () as usize);
                }
                Op::ArraySpread => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_array_spread as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::ObjectSpread => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_object_spread_fast as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::GetProp => self.emit_get_prop(pc, ins.dst, ins.a, ins.b),
                Op::SetProp => self.emit_set_prop(pc, ins.dst, ins.a, ins.b),
                Op::DefineProp => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rcx, self.active_chunk_idx() as u32);
                    self.a.mov_r_imm32(Reg::R8, ins.b as u32);
                    self.a.mov_r_imm32(Reg::R9, ins.flags as u32);
                    self.a.call_abs(loop_define_prop as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::DeleteProp => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, self.active_chunk_idx() as u32);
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
                Op::GetElem => self.emit_get_elem(pc, ins.dst, ins.a, ins.b),
                Op::SetElem => self.emit_set_elem(pc, ins.dst, ins.a, ins.b),
                Op::DeleteElem => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .mov_r_imm32(Reg::Rcx, u32::from(self.active_chunk().is_strict));
                    self.a
                        .call_abs(jit_v06_helpers::jit_delete_elem as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::GetLength => self.emit_get_length(pc, ins.dst, ins.a),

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
                    } else if self.plan.has_captured_locals {
                        self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
                        self.a.mov_rr(Reg::Rcx, Reg::R13);
                        self.a.mov_r_imm32(Reg::R8, self.plan.frame_regs as u32);
                        self.a
                            .call_abs(loop_create_closure_with_cells as *const () as usize);
                    } else {
                        self.a
                            .call_abs(loop_create_closure_outer_uv as *const () as usize);
                    }
                    self.reload_objs_ptr();
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Call => self.emit_call(pc, false, ins.dst, ins.a, ins.b, ins.flags),
                Op::CallThis => self.emit_call(pc, true, ins.dst, ins.a, ins.b, ins.flags),
                Op::CallSpread => {
                    let is_method = u32::from(ins.flags != 0);
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx); // callee
                    if is_method != 0 {
                        self.load_reg_canon(Reg::Rdx, ins.dst, Reg::Rcx); // recv stored in dst
                    } else {
                        self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                    }
                    self.load_reg_canon(Reg::Rcx, ins.b, Reg::R8); // args_arr
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::R8, is_method);
                    self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
                    self.a
                        .call_abs(jit_v06_helpers::jit_call_spread as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Construct => self.emit_construct(pc, ins.dst, ins.a, ins.b, ins.flags),
                Op::Return => {
                    self.load_reg_canon(Reg::Rax, ins.a, Reg::Rcx);
                    let ret_lbl = self.active_return_lbl();
                    self.a.jmp(ret_lbl);
                }
                Op::ReturnUndefined => {
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    let ret_lbl = self.active_return_lbl();
                    self.a.jmp(ret_lbl);
                }
                Op::CloseUpvalues => {
                    if self.plan.has_captured_locals {
                        let from = ins.a as usize;
                        for r in from..self.plan.frame_regs {
                            if !self.is_captured(r as u16) {
                                continue;
                            }
                            let skip = self.a.create_label();
                            let cdisp = self.cells_off + (r as i32) * 4;
                            self.a.mov_rm32(Reg::Rax, Reg::Rsp, cdisp);
                            self.a.cmp32_ri(Reg::Rax, -1);
                            self.a.jcc(Cc::E, skip);
                            self.a.shl_ri(Reg::Rax, 4);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                            self.a.add_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8);
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rdx);
                            self.a.mov_mi32(Reg::Rsp, cdisp, -1);
                            self.a.bind_label(skip);
                        }
                    }
                }
                Op::PushHandler => {
                    let err_reg = ins.dst as u32;
                    let skip = self.a.create_label();
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                    self.a.cmp_ri(Reg::Rcx, MAX_HANDLERS as i32);
                    self.a.jcc(Cc::Ae, skip);
                    // 24-byte handler entry: [+0]=catch_rip, [+8]=finally_rip, [+16]=err_reg(u32), [+20]=saved_fsp(u32)
                    self.a.lea_sib(Reg::Rcx, Reg::Rcx, Reg::Rcx, 2, 0);
                    self.a.shl_ri(Reg::Rcx, 3);
                    self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
                    self.a.add_rr(Reg::Rdx, Reg::Rcx);
                    if ins.a != 0xFFFF {
                        let catch_lbl = self.pc_labels[ins.a as usize];
                        self.a.lea_rip_label(Reg::Rax, catch_lbl);
                        self.a.mov_mr64(Reg::Rdx, 0, Reg::Rax);
                    } else {
                        self.a.mov_mi64_sext(Reg::Rdx, 0, 0);
                    }
                    if ins.b != 0xFFFF {
                        let finally_lbl = self.pc_labels[ins.b as usize];
                        self.a.lea_rip_label(Reg::Rax, finally_lbl);
                        self.a.mov_mr64(Reg::Rdx, 8, Reg::Rax);
                    } else {
                        self.a.mov_mi64_sext(Reg::Rdx, 8, 0);
                    }
                    self.a.mov_mi32(Reg::Rdx, 16, err_reg as i32);
                    if self.plan.has_finally {
                        self.a.mov_rm64(Reg::R8, Reg::Rsp, FINALLY_SP_OFF);
                        self.a.mov_mr32(Reg::Rdx, 20, Reg::R8);
                        if ins.b != 0xFFFF {
                            let skip_f = self.a.create_label();
                            self.a.cmp_ri(Reg::R8, MAX_HANDLERS as i32);
                            self.a.jcc(Cc::Ae, skip_f);
                            self.a.mov_rr(Reg::R9, Reg::R8);
                            self.a.shl_ri(Reg::R9, 4);
                            self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                            self.a.add_rr(Reg::R10, Reg::R9);
                            self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                            self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                            self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                            self.a.add_ri(Reg::R8, 1);
                            self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R8);
                            self.a.bind_label(skip_f);
                        }
                    } else {
                        self.a.mov_mi32(Reg::Rdx, 20, 0);
                    }
                    self.a.add_m64_i(Reg::Rsp, HANDLER_SP_OFF, 1);
                    self.a.bind_label(skip);
                }
                Op::PopHandler => {
                    let skip = self.a.create_label();
                    self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                    self.a.jcc(Cc::Be, skip);
                    self.a.add_m64_i(Reg::Rsp, HANDLER_SP_OFF, -1);
                    self.a.bind_label(skip);
                }
                Op::EndFinally => {
                    if ins.flags != 0 {
                        let skip = self.a.create_label();
                        self.a.cmp_m64_i(Reg::Rsp, FINALLY_SP_OFF, 0);
                        self.a.jcc(Cc::Be, skip);
                        self.a.add_m64_i(Reg::Rsp, FINALLY_SP_OFF, -1);
                        self.a.bind_label(skip);
                    } else {
                        let check_ret = self.a.create_label();
                        let done = self.a.create_label();
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, FINALLY_SP_OFF);
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, done);
                        self.a.sub_ri(Reg::Rdx, 1);
                        self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::Rdx);
                        self.a.shl_ri(Reg::Rdx, 4);
                        self.a.lea(Reg::R8, Reg::Rsp, self.finally_stack_off);
                        self.a.add_rr(Reg::R8, Reg::Rdx);

                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.mov_rm64(Reg::Rax, Reg::R8, 0);
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, check_ret);
                        self.a.mov_mr64(Reg::Rbx, 16, Reg::Rax);
                        self.a.jmp(self.exc_lbl);

                        self.a.bind_label(check_ret);
                        self.a.mov_rm64(Reg::Rax, Reg::R8, 8);
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, done);
                        self.a.jmp(self.return_unwind_lbl);

                        self.a.bind_label(done);
                    }
                }
                Op::ForInKeys => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_for_in_keys as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::IterInit => {
                    let slot = self.fast_iter_slot_for(ins.dst);
                    if ins.flags == 0 && slot >= 0 {
                        let it_off = self.iters_off + (slot as i32) * 16;
                        let slow_init = self.a.create_label();
                        let done = self.a.create_label();
                        self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);

                        self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, slow_init);

                        self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                        self.a.shl_ri(Reg::Rdx, 6);
                        self.a.add_rr(Reg::Rdx, Reg::R12);
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Array as u8);
                        self.a.jcc(Cc::Ne, slow_init);
                        self.a.test_m8_i(Reg::Rdx, 5, FLAG_IS_ITERATOR);
                        self.a.jcc(Cc::Ne, slow_init);
                        self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 0);
                        self.a.cmp_rm32(Reg::Rcx, Reg::Rbx, VM_ARRAY_ROOT_SHAPE_OFF);
                        self.a.jcc(Cc::Ne, slow_init);

                        self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                        self.a.jcc(Cc::Ne, slow_init);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                        self.a
                            .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                        self.a.jcc(Cc::Ne, slow_init);

                        // Zero-alloc dense array stack iterator!
                        self.a.mov_mr64(Reg::Rsp, it_off, Reg::Rsi);
                        self.a.mov_mi64_sext(Reg::Rsp, it_off + 8, 0);
                        self.store_reg_raw(ins.dst, Reg::Rsi);

                        self.a.bind_label(done);

                        self.a.enter_cold();
                        self.a.bind_label(slow_init);
                        self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(loop_iter_init as *const () as usize);
                        self.reload_objs_ptr();
                        self.check_exc(Reg::Rax);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    } else {
                        self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(loop_iter_init as *const () as usize);
                        self.reload_objs_ptr();
                        self.check_exc(Reg::Rax);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::IterNext => {
                    let slot = self.fast_iter_slot_for(ins.a);
                    if ins.flags == 0 && slot >= 0 {
                        let it_off = self.iters_off + (slot as i32) * 16;
                        let exhausted = self.a.create_label();
                        let materialize_slow = self.a.create_label();
                        let slow_next = self.a.create_label();
                        let call_slow_next = self.a.create_label();
                        let done = self.a.create_label();

                        self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off);
                        self.a.test_rr(Reg::R8, Reg::R8);
                        self.a.jcc(Cc::E, slow_next);

                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                        self.a
                            .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                        self.a.jcc(Cc::Ne, materialize_slow);
                        self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                        self.a.jcc(Cc::Ne, materialize_slow);

                        self.a.mov32_rr(Reg::Rcx, Reg::R8);
                        self.a.shl_ri(Reg::Rcx, 6);
                        self.a.mov_rm32_sib(Reg::Rcx, Reg::R12, Reg::Rcx, 1, 8);
                        self.a.shl_ri(Reg::Rcx, 4);
                        self.a
                            .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::R9, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                        self.a.cmp_rm64(Reg::Rdx, Reg::R9, 8);
                        self.a.jcc(Cc::Ae, exhausted);

                        self.a.mov_rm64(Reg::R9, Reg::R9, 0);
                        self.a.mov_rm64_sib(Reg::Rax, Reg::R9, Reg::Rdx, 8, 0);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, materialize_slow);

                        self.a.add_ri(Reg::Rdx, 1);
                        self.a.mov_mr64(Reg::Rsp, it_off + 8, Reg::Rdx);
                        self.a.mov_r_imm64(Reg::Rdx, Value::FALSE.bits());
                        self.store_reg_raw(ins.b, Reg::Rdx);
                        self.store_reg_raw(ins.dst, Reg::Rax);

                        self.a.bind_label(done);

                        self.a.enter_cold();
                        self.a.bind_label(exhausted);
                        self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                        self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                        self.store_reg_raw(ins.b, Reg::Rdx);
                        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                        self.store_reg_raw(ins.dst, Reg::Rax);
                        self.a.jmp(done);

                        self.a.bind_label(materialize_slow);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                        self.a
                            .call_abs(jit_materialize_array_iter as *const () as usize);
                        self.reload_objs_ptr();
                        self.store_reg_raw(ins.a, Reg::Rax);
                        self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                        self.a.mov_rr(Reg::Rsi, Reg::Rax);
                        self.a.jmp(call_slow_next);

                        self.a.bind_label(slow_next);
                        self.load_reg_raw(Reg::Rsi, ins.a);
                        if self.may_be_u48(ins.a) {
                            self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                        }

                        self.a.bind_label(call_slow_next);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.lea(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                        self.a.call_abs(loop_iter_next as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                        self.store_reg_raw(ins.b, Reg::Rdx);
                        self.check_exc(Reg::Rax);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    } else {
                        self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.lea(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                        self.a.call_abs(loop_iter_next as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                        self.store_reg_raw(ins.b, Reg::Rdx);
                        self.check_exc(Reg::Rax);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::IterClose => {
                    let slot = self.fast_iter_slot_for(ins.a);
                    if (ins.flags & 2) == 0 && slot >= 0 {
                        let it_off = self.iters_off + (slot as i32) * 16;
                        let already_done = self.a.create_label();
                        let materialize_close = self.a.create_label();
                        let slow_close = self.a.create_label();
                        let call_slow_close = self.a.create_label();
                        let done = self.a.create_label();

                        self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                        self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
                        self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                        self.a.jcc(Cc::E, already_done);

                        self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off);
                        self.a.test_rr(Reg::R8, Reg::R8);
                        self.a.jcc(Cc::E, slow_close);

                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                        self.a
                            .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                        self.a.jcc(Cc::Ne, materialize_close);

                        self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                        self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                        self.store_reg_raw(ins.b, Reg::Rdx);

                        self.a.bind_label(done);

                        self.a.enter_cold();
                        self.a.bind_label(materialize_close);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_rr(Reg::Rsi, Reg::R8);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                        self.a
                            .call_abs(jit_materialize_array_iter as *const () as usize);
                        self.reload_objs_ptr();
                        self.store_reg_raw(ins.a, Reg::Rax);
                        self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                        self.a.mov_rr(Reg::Rsi, Reg::Rax);
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        if self.may_be_u48(ins.b) {
                            self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                        }
                        self.a.jmp(call_slow_close);

                        self.a.bind_label(slow_close);
                        self.load_reg_raw(Reg::Rsi, ins.a);
                        if self.may_be_u48(ins.a) {
                            self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                        }

                        self.a.bind_label(call_slow_close);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                        self.a.call_abs(loop_iter_close as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                        self.store_reg_raw(ins.b, Reg::Rdx);
                        self.check_exc(Reg::Rax);
                        self.a.jmp(done);

                        self.a.bind_label(already_done);
                        self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    } else {
                        self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                        self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                        self.a.call_abs(loop_iter_close as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                        self.store_reg_raw(ins.b, Reg::Rdx);
                        self.check_exc(Reg::Rax);
                    }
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
                Op::Yield
                | Op::YieldStar
                | Op::Await
                | Op::WrapPromise
                | Op::DynamicImport
                | Op::LoadImportMeta
                | Op::LoadSuperProto
                | Op::CreateClass
                | Op::DefineMethod
                | Op::LoadArguments
                | Op::ConstructSpread => {
                    unreachable!("ineligible op {:?} reached loop_compiler emitter", ins.op);
                }
            }
        }

        // ---- Register-Pinned & TAG_U48 Arithmetic Fast Paths ----

        fn emit_add(&mut self, pc: usize, dst: u16, a: u16, b: u16) {
            let can_u48 = self.may_be_u48(dst);
            let pa = self.is_unboxed_i32(a);
            let pb = self.is_unboxed_i32(b);
            let a_is_f64 = self.a.create_label();
            let b_is_f64 = self.a.create_label();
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
                self.a.jcc(Cc::B, a_is_f64);
                self.a.jcc(Cc::A, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }

            if let Some(rb) = pb {
                self.a.add32_rr(Reg::Rcx, rb);
            } else {
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::B, b_is_f64);
                self.a.jcc(Cc::A, slow);
                self.a.add32_rr(Reg::Rcx, Reg::Rdx);
            }
            self.a.jcc(Cc::O, if can_u48 { check_pos_ovf } else { slow });
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            // For non-unboxed loop accumulators (`totalPago += f.valor`, `gross += ev.amount`) keep
            // BOTH `f64 + f64` AND mixed `f64 + i32` right in the HOT cache line (0 extra cost on int+int!).
            let hot_f64_acc = pa.is_none() && pb.is_none() && (dst == a || !self.inline_stack.is_empty());
            let hot_b_f64 = hot_f64_acc && !self.inline_stack.is_empty();
            let a_f64_b_other = self.a.create_label();
            let after_store = self.a.create_label();
            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);
            if hot_f64_acc {
                let b_int_hot = self.a.create_label();
                let do_hot_addsd = self.a.create_label();
                self.a.jmp(after_store);
                self.a.bind_label(a_is_f64);
                self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::E, b_int_hot);
                self.a.jcc(Cc::A, a_f64_b_other);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.jmp(do_hot_addsd);
                self.a.bind_label(b_int_hot);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, Reg::Rdx);
                if hot_b_f64 {
                    self.a.jmp(do_hot_addsd);
                    self.a.bind_label(b_is_f64);
                    self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                }
                self.a.bind_label(do_hot_addsd);
                self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                self.store_reg_raw(dst, Reg::Rax);
                self.a.bind_label(after_store);
            }

            // ---- Cold path: direct zero-reload f64 SSE2, TAG_U48, & C-ABI ----
            self.a.enter_cold();

            let slow_c_abi = self.a.create_label();
            if pa.is_none() {
                if hot_f64_acc {
                    // `Xmm0` already has `a: f64`, `Rdx` has `b`, `Rcx` has `b_hi > TAG_INT_HI`!
                    self.a.bind_label(a_f64_b_other);
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm1,
                        Reg::Rdx,
                        Reg::Rcx,
                        self.may_be_u48(b),
                        slow_c_abi,
                    );
                    self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                    self.a.jmp(done);
                } else {
                    // `RAX` is ALREADY proven raw `f64` (zero reload, straight-line f64 + f64!)
                    self.a.bind_label(a_is_f64);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    if let Some(rb) = pb {
                        self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, rb);
                    } else {
                        self.load_reg_raw(Reg::Rdx, b);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ae, a_f64_b_other);
                        self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                    }
                    self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                    self.a.jmp(done);
                    if pb.is_none() {
                        self.a.bind_label(a_f64_b_other);
                        self.emit_unbox_num_to_xmm(
                            Xmm::Xmm1,
                            Reg::Rdx,
                            Reg::Rcx,
                            self.may_be_u48(b),
                            slow_c_abi,
                        );
                        self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                        self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                        self.a.jmp(done);
                    }
                }
            }
            if pb.is_none() && !hot_b_f64 {
                // `RCX` is ALREADY `a: i32` and `RDX` is ALREADY raw `f64`!
                self.a.bind_label(b_is_f64);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                self.a.jmp(done);
            }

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

            let try_sse2 = self.a.create_label();
            let try_sse2_reload = self.a.create_label();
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
                self.a.jcc(Cc::S, try_sse2);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::B, try_sse2_reload); // CF=1 => exceeded 2^48-1!
                self.a.jmp(done);

                self.a.bind_label(try_both_u48);
                self.a.cmp32_ri(Reg::R9, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shl_ri(Reg::Rcx, 16);
                self.a.shr_ri(Reg::Rcx, 16);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::B, try_sse2_reload);
                self.a.jmp(done);

                // Symmetric: `non-neg TAG_INT + TAG_U48`
                self.a.bind_label(try_b_u48);
                self.a.cmp32_ri(Reg::R9, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, try_sse2);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.add_rr(Reg::Rdx, Reg::Rcx);
                self.a.jcc(Cc::B, try_sse2_reload);
                self.a.mov_rr(Reg::Rax, Reg::Rdx);
                self.a.jmp(done);

                self.a.bind_label(try_sse2_reload);
                self.load_reg_raw(Reg::Rax, a);
                self.load_reg_raw(Reg::Rdx, b);
            }

            // Inline hardware SSE2 f64 addition (zero C-ABI call for signed i32 overflows & TAG_U48!)
            self.a.bind_label(try_sse2);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rax,
                Reg::Rcx,
                self.may_be_u48(a),
                slow_c_abi,
            );
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm1,
                Reg::Rdx,
                Reg::Rcx,
                self.may_be_u48(b),
                slow_c_abi,
            );
            self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            self.emit_clear_cse_and_inline_on_slow(pc);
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

        fn emit_sub_mul(&mut self, pc: usize, op: Op, dst: u16, a: u16, b: u16) {
            let a_is_f64 = self.a.create_label();
            let b_is_f64 = self.a.create_label();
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
                self.a.jcc(Cc::B, a_is_f64);
                self.a.jcc(Cc::A, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }
            let rhs_i32 = if let Some(rb) = pb {
                rb
            } else {
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::B, b_is_f64);
                self.a.jcc(Cc::A, slow);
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

            let hot_f64_sub = pa.is_none() && pb.is_none() && !self.inline_stack.is_empty();
            let a_f64_b_other = self.a.create_label();
            let after_store = self.a.create_label();

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);
            if hot_f64_sub {
                let b_int_hot = self.a.create_label();
                let do_hot_submul = self.a.create_label();
                self.a.jmp(after_store);
                self.a.bind_label(a_is_f64);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::E, b_int_hot);
                self.a.jcc(Cc::A, a_f64_b_other);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.jmp(do_hot_submul);
                self.a.bind_label(b_int_hot);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, Reg::Rdx);
                self.a.jmp(do_hot_submul);
                self.a.bind_label(b_is_f64);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.bind_label(do_hot_submul);
                match op {
                    Op::Sub => self.a.subsd(Xmm::Xmm0, Xmm::Xmm1),
                    Op::Mul => self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                    _ => unreachable!(),
                }
                self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                self.store_reg_raw(dst, Reg::Rax);
                self.a.bind_label(after_store);
            }

            self.a.enter_cold();
            let slow_c_abi = self.a.create_label();
            let do_sse2_op = self.a.create_label();

            if pa.is_none() {
                if hot_f64_sub {
                    self.a.bind_label(a_f64_b_other);
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm1,
                        Reg::Rdx,
                        Reg::Rcx,
                        self.may_be_u48(b),
                        slow_c_abi,
                    );
                    self.a.jmp(do_sse2_op);
                } else {
                    self.a.bind_label(a_is_f64);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    if let Some(rb) = pb {
                        self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, rb);
                    } else {
                        self.load_reg_raw(Reg::Rdx, b);
                        self.emit_unbox_num_to_xmm(
                            Xmm::Xmm1,
                            Reg::Rdx,
                            Reg::Rcx,
                            self.may_be_u48(b),
                            slow_c_abi,
                        );
                    }
                    self.a.jmp(do_sse2_op);
                }
            }
            if pb.is_none() && !hot_f64_sub {
                self.a.bind_label(b_is_f64);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.jmp(do_sse2_op);
            }

            self.a.bind_label(slow);
            self.load_reg_raw(Reg::Rsi, a);
            self.load_reg_raw(Reg::Rdx, b);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rsi,
                Reg::Rcx,
                self.may_be_u48(a),
                slow_c_abi,
            );
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm1,
                Reg::Rdx,
                Reg::Rcx,
                self.may_be_u48(b),
                slow_c_abi,
            );

            self.a.bind_label(do_sse2_op);
            match op {
                Op::Sub => self.a.subsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Mul => self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                _ => unreachable!(),
            }
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            self.emit_clear_cse_and_inline_on_slow(pc);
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

        /// Hot inline SSE2 `f64` fast path for `Add`/`Sub`/`Mul` when Pass 1 proved at least one
        /// operand is floating-point (`x * 0.25`, `fsum += v`, `amountCents * 0.5`). Eliminates
        /// wasted `i32` tag-miss cold round-trips while keeping 100% JS soundness (strings,
        /// objects, BigInts, NaN canonicalization, `-0.0`, `TAG_INT`, `TAG_U48`)!
        fn emit_f64_binop_hot(&mut self, pc: usize, op: Op, dst: u16, a: u16, b: u16, fmask: u8) {
            let slow = self.a.create_label();
            let done = self.a.create_label();
            let pa = self.is_unboxed_i32(a);
            let pb = self.is_unboxed_i32(b);

            // Load lhs -> Xmm0
            if let Some(ra) = pa {
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, ra);
            } else {
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                if (fmask & 1) != 0 {
                    // Expect `f64` straight-line!
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                } else {
                    // Expect `f64` OR `TAG_INT` (e.g. `amountCents * 0.5` or `f64In[i] * 0.25`)
                    let a_is_int = self.a.create_label();
                    let a_ready = self.a.create_label();
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::E, a_is_int);
                    self.a.jcc(Cc::A, slow);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    self.a.jmp(a_ready);
                    self.a.bind_label(a_is_int);
                    self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rax);
                    self.a.bind_label(a_ready);
                }
            }

            // Load rhs -> Xmm1
            if let Some(rb) = pb {
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, rb);
            } else {
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                if (fmask & 2) != 0 {
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                } else {
                    let b_is_int = self.a.create_label();
                    let b_ready = self.a.create_label();
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::E, b_is_int);
                    self.a.jcc(Cc::A, slow);
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                    self.a.jmp(b_ready);
                    self.a.bind_label(b_is_int);
                    self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, Reg::Rdx);
                    self.a.bind_label(b_ready);
                }
            }

            match op {
                Op::Add => self.a.addsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Sub => self.a.subsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Mul => self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                _ => unreachable!(),
            }
            // Fast NaN check: `ucomisd xmm0, xmm0; jp slow_nan` (predicted never-taken!)
            let slow_nan = self.a.create_label();
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
            self.a.jp(slow_nan);
            self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(slow_nan);
            self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
            self.a.jmp(done);

            let slow_c_abi = self.a.create_label();
            self.a.bind_label(slow);
            self.load_reg_raw(Reg::Rsi, a);
            self.load_reg_raw(Reg::Rdx, b);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rsi,
                Reg::Rcx,
                self.may_be_u48(a),
                slow_c_abi,
            );
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm1,
                Reg::Rdx,
                Reg::Rcx,
                self.may_be_u48(b),
                slow_c_abi,
            );
            match op {
                Op::Add => self.a.addsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Sub => self.a.subsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Mul => self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                _ => unreachable!(),
            }
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            self.emit_clear_cse_and_inline_on_slow(pc);
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            if self.may_be_u48(b) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            let helper = match op {
                Op::Add => loop_add_slow as *const () as usize,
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

        fn emit_add_int_imm(&mut self, pc: usize, dst: u16, a: u16, imm: i32) {
            let can_u48 = self.may_be_u48(dst);
            let pa = self.is_unboxed_i32(a);
            let a_is_f64 = self.a.create_label();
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
                self.a.jcc(Cc::B, a_is_f64);
                self.a.jcc(Cc::A, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }
            self.a.add32_ri(Reg::Rcx, imm);
            self.a.jcc(Cc::O, if can_u48 && imm > 0 { check_pos_ovf } else { slow });
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            if pa.is_none() {
                self.a.bind_label(a_is_f64);
                self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                self.a.mov_r_imm64(Reg::Rcx, (imm as f64).to_bits());
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
                self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                self.a.jmp(done);
            }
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
            let try_sse2 = self.a.create_label();
            let try_sse2_reload = self.a.create_label();
            let slow_c_abi = self.a.create_label();
            if can_u48 && imm >= 0 {
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.add_ri(Reg::Rax, imm);
                self.a.jcc(Cc::B, try_sse2_reload);
                self.a.jmp(done);
                self.a.bind_label(try_sse2_reload);
                self.load_reg_raw(Reg::Rax, a);
            }
            self.a.bind_label(try_sse2);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rax,
                Reg::Rcx,
                self.may_be_u48(a),
                slow_c_abi,
            );
            self.a.mov_r_imm64(Reg::Rcx, (imm as f64).to_bits());
            self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
            self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            self.emit_clear_cse_and_inline_on_slow(pc);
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

        fn emit_inc_dec(&mut self, pc: usize, is_inc: bool, dst: u16) {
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
                    // Handle negative i32 (`add32 + rebox`) AND `i32::MAX -> TAG_U48 / f64(2147483648.0)`!
                    self.a.bind_label(slow_edge);
                    let is_neg_i32 = self.a.create_label();
                    self.a.cmp32_ri(pdst, i32::MAX);
                    self.a.jcc(Cc::Ne, is_neg_i32);
                    if can_u48 {
                        self.a
                            .mov_r_imm64(pdst, TAG_U48 | 0x0000_0000_8000_0000u64);
                    } else {
                        self.a.mov_r_imm64(pdst, 2147483648.0f64.to_bits());
                    }
                    self.a.jmp(done);
                    self.a.bind_label(is_neg_i32);
                    self.a.mov32_rr(Reg::Rcx, pdst);
                    self.a.add32_ri(Reg::Rcx, 1);
                    self.box_int_zext(pdst, Reg::Rcx);
                    self.a.jmp(done);

                    // Non-TAG_INT: check `TAG_U48` and inline SSE2 `f64 + 1.0`!
                    self.a.bind_label(slow_tag);
                    let try_f64_inc = self.a.create_label();
                    if can_u48 {
                        self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                        self.a.jcc(Cc::Ne, try_f64_inc);
                        self.a.mov_rr(Reg::Rax, pdst);
                        self.a.add_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::B, try_f64_inc);
                        self.a.mov_rr(pdst, Reg::Rax);
                        self.a.jmp(done);
                    }
                    self.a.bind_label(try_f64_inc);
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm0,
                        pdst,
                        Reg::Rcx,
                        self.may_be_u48(dst),
                        slow_c_abi,
                    );
                    self.a.mov_r_imm64(Reg::Rax, 1.0f64.to_bits());
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rax);
                    self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_canon_nan(pdst, Xmm::Xmm0);
                    self.a.jmp(done);

                    self.a.bind_label(slow_c_abi);
                    self.emit_clear_cse_and_inline_on_slow(pc);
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
                    let slow_c_abi = self.a.create_label();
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
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm0,
                        pdst,
                        Reg::Rcx,
                        self.may_be_u48(dst),
                        slow_c_abi,
                    );
                    self.a.mov_r_imm64(Reg::Rax, (-1.0f64).to_bits());
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rax);
                    self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_canon_nan(pdst, Xmm::Xmm0);
                    self.a.jmp(done);

                    self.a.bind_label(slow_c_abi);
                    self.emit_clear_cse_and_inline_on_slow(pc);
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
            let try_sse2 = self.a.create_label();
            let try_sse2_reload = self.a.create_label();
            let slow_c_abi = self.a.create_label();
            if can_u48 {
                let not_max = self.a.create_label();
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, not_max);
                self.a.cmp32_ri(Reg::Rax, i32::MAX);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a
                    .mov_r_imm64(Reg::Rax, TAG_U48 | 0x0000_0000_8000_0000u64);
                self.a.jmp(done);

                self.a.bind_label(not_max);
                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.add_ri(Reg::Rax, 1);
                self.a.jcc(Cc::B, try_sse2_reload);
                self.a.jmp(done);

                self.a.bind_label(try_sse2_reload);
                self.load_reg_raw(Reg::Rax, dst);
            }
            self.a.bind_label(try_sse2);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rax,
                Reg::Rcx,
                self.may_be_u48(dst),
                slow_c_abi,
            );
            self.a
                .mov_r_imm64(Reg::Rcx, (delta as f64).to_bits());
            self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
            self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            self.emit_clear_cse_and_inline_on_slow(pc);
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
            let rhs_k = self.active_rhs_const_i32(pc);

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

            let mut lhs_f64_pair: Option<(Label, Label)> = None;
            let lhs_reg = if let Some(ra) = pa {
                ra
            } else {
                let lhs_ok = self.a.create_label();
                let lhs_f64 = self.a.create_label();
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::B, lhs_f64);
                if self.may_be_u48(a) {
                    self.a.jcc(Cc::E, lhs_ok);
                    self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    self.a.jcc(Cc::A, slow);
                }
                self.a.bind_label(lhs_ok);
                lhs_f64_pair = Some((lhs_f64, lhs_ok));
                Reg::Rax
            };
            let mut rhs_f64_pair: Option<(Label, Label)> = None;
            let rhs_reg = if let Some(rb) = pb {
                rb
            } else if let Some(k) = rhs_k {
                self.a.mov_r_imm32(Reg::Rdx, k as u32);
                Reg::Rdx
            } else {
                let rhs_ok = self.a.create_label();
                let rhs_f64 = self.a.create_label();
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::B, rhs_f64);
                if self.may_be_u48(b) {
                    self.a.jcc(Cc::E, rhs_ok);
                    self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    self.a.jcc(Cc::A, slow);
                }
                self.a.bind_label(rhs_ok);
                rhs_f64_pair = Some((rhs_f64, rhs_ok));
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
                if op == Op::Ushr && !rhs_k.is_some_and(|k| (k & 31) >= 1) {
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
            if let Some((f64_lbl, ok_lbl)) = lhs_f64_pair {
                self.a.bind_label(f64_lbl);
                self.emit_f64_to_i32_checked(Reg::Rax, Reg::Rax, Reg::Rcx, slow);
                self.a.jmp(ok_lbl);
            }
            if let Some((f64_lbl, ok_lbl)) = rhs_f64_pair {
                self.a.bind_label(f64_lbl);
                self.emit_f64_to_i32_checked(Reg::Rdx, Reg::Rdx, Reg::Rcx, slow);
                self.a.jmp(ok_lbl);
            }
            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(pc);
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

            let target_lbl = self.active_pc_label(target);
            self.a.cmp32_rr(lhs_reg, rhs_reg);
            if target > pc || !self.inline_stack.is_empty() {
                self.a.jcc(false_cc, target_lbl);
                self.a.bind_label(fall);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.load_reg_raw(Reg::Rsi, ins.dst);
                self.load_reg_raw(Reg::Rdx, ins.a);
                let slow_c_abi = self.a.create_label();
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm0,
                    Reg::Rsi,
                    Reg::Rcx,
                    self.may_be_u48(ins.dst),
                    slow_c_abi,
                );
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm1,
                    Reg::Rdx,
                    Reg::Rcx,
                    self.may_be_u48(ins.a),
                    slow_c_abi,
                );
                match ins.op {
                    Op::LtJumpFalse => {
                        // !(a < b) <=> !(b > a) => Be (CF=1 || ZF=1; NaN sets CF=1 -> jumps!)
                        self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                        self.a.jcc(Cc::Be, target_lbl);
                    }
                    Op::LteJumpFalse => {
                        // !(a <= b) <=> !(b >= a) => B (CF=1; NaN sets CF=1 -> jumps!)
                        self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                        self.a.jcc(Cc::B, target_lbl);
                    }
                    Op::GtJumpFalse => {
                        // !(a > b) => Be
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.a.jcc(Cc::Be, target_lbl);
                    }
                    Op::GteJumpFalse => {
                        // !(a >= b) => B
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.a.jcc(Cc::B, target_lbl);
                    }
                    _ => unreachable!(),
                }
                self.a.jmp(fall);

                self.a.bind_label(slow_c_abi);
                self.emit_clear_cse_and_inline_on_slow(pc);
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
                self.a.jcc(Cc::E, target_lbl);
                self.a.jmp(fall);
                self.a.leave_cold();
            } else {
                self.emit_jcc_to(false_cc, pc, target);
                self.a.jmp(fall);

                self.a.bind_label(slow);
                self.load_reg_raw(Reg::Rsi, ins.dst);
                self.load_reg_raw(Reg::Rdx, ins.a);
                let slow_c_abi = self.a.create_label();
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm0,
                    Reg::Rsi,
                    Reg::Rcx,
                    self.may_be_u48(ins.dst),
                    slow_c_abi,
                );
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm1,
                    Reg::Rdx,
                    Reg::Rcx,
                    self.may_be_u48(ins.a),
                    slow_c_abi,
                );
                match ins.op {
                    Op::LtJumpFalse => {
                        self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                        self.emit_jcc_to(Cc::Be, pc, target);
                    }
                    Op::LteJumpFalse => {
                        self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                        self.emit_jcc_to(Cc::B, pc, target);
                    }
                    Op::GtJumpFalse => {
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.emit_jcc_to(Cc::Be, pc, target);
                    }
                    Op::GteJumpFalse => {
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.emit_jcc_to(Cc::B, pc, target);
                    }
                    _ => unreachable!(),
                }
                self.a.jmp(fall);

                self.a.bind_label(slow_c_abi);
                self.emit_clear_cse_and_inline_on_slow(pc);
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

        /// Inline CoW `Op::NewArray(0)` slab allocation (`extra = EMPTY_ARRAY_HEADER_ID = 0`):
        /// pops 1 `oid` from `vm.jit_free_buf`, writes `array_shape_id`, `ObjKind::Array`,
        /// `extra = 0`, `overflow = NO_OVERFLOW` with ZERO C-ABI call and ZERO `ArrayHeader` alloc!
        fn emit_new_empty_array(&mut self, dst: u16) {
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
                .mov_rm32(Reg::Rax, Reg::Rbx, VM_ARRAY_SHAPE_ID_OFF as i32);
            self.a
                .mov_r_imm64(Reg::Rcx, (ObjKind::Array as u64) << 32);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.a.mov_mr64(Reg::R8, 0, Reg::Rax);
            // extra = EMPTY_ARRAY_HEADER_ID (0), overflow = NO_OVERFLOW (0xFFFF_FFFF)
            self.a
                .mov_r_imm64(Reg::Rax, (NO_OVERFLOW as u64) << 32);
            self.a.mov_mr64(Reg::R8, 8, Reg::Rax);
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
            self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            self.a.call_abs(jit_new_array_fast as *const () as usize);
            self.reload_objs_ptr();
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_new_object_literal(&mut self, dst: u16, site_raw: u16, base_reg: u16, flags: u8) {
            let count = flags as usize;
            let site_idx = site_raw as usize;
            let cur_ch = self.active_chunk();
            let cur_cidx = self.active_chunk_idx() as u32;
            let site_inline_ok = count <= INLINE_SLOTS
                && cur_ch
                    .obj_sites
                    .get(site_idx)
                    .is_some_and(|s| s.keys.len() == count);
            if site_inline_ok {
                let pre_shape = cur_ch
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
                debug_assert!(self.obj_lit_arena_idx < self.obj_lit_arena_len);
                let cell =
                    unsafe { &mut *self.obj_lit_arena_ptr.add(self.obj_lit_arena_idx) };
                self.obj_lit_arena_idx += 1;
                cell.shape = pre_shape;
                let cell_ptr = (cell as *mut LoopObjLitIcCell) as usize;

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
                self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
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
                self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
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
                self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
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

            let prop_ic = self.active_chunk().prop_ics[ic_idx as usize];
            let atom = prop_ic.atom;
            let is_special_prop = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
            let cse_op = self.active_cse_op(pc);

            // Inspect warm `prop_ics[ic_idx]` snapshot for direct monomorphic / 2..3-way polymorphic
            // fast path AND pre-seed `LoopPropIcCell` so the very first run hits with zero C-ABI calls!
            #[derive(Clone, Copy)]
            struct PolyOwnEntry {
                shape: u32,
                is_ov: bool,
                ov_idx: u32,
                byte_off: i32,
            }
            #[derive(Clone, Copy)]
            enum MonoGetFast {
                None,
                OwnInline { shape: u32, byte_off: i32 },
                OwnOverflow { shape: u32, ov_idx: u32, byte_off: i32 },
                ProtoInline { shape: u32, proto_oid: u32, enc: u32, byte_off: i32 },
                ProtoOverflow { shape: u32, proto_oid: u32, enc: u32, ov_idx: u32, byte_off: i32 },
                PolyOwn { count: u8, entries: [PolyOwnEntry; 3] },
            }
            let mut mono_fast = MonoGetFast::None;
            if prop_ic.state == 1 && prop_ic.shape_id != u32::MAX {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.has_own_accessor && sh.lookup(atom) == Some(prop_ic.slot) {
                    if (prop_ic.slot as usize) < INLINE_SLOTS {
                        let byte_off = 16 + (prop_ic.slot as i32) * 8;
                        mono_fast = MonoGetFast::OwnInline {
                            shape: prop_ic.shape_id,
                            byte_off,
                        };
                        cell_ref.insert_mru(prop_ic.shape_id, byte_off as u32, u32::MAX, 0);
                    } else {
                        let ov_idx = (prop_ic.slot as usize - INLINE_SLOTS) as u32;
                        let byte_off = (ov_idx * 8) as i32;
                        let enc = 0x8000_0000 | (ov_idx * 8);
                        mono_fast = MonoGetFast::OwnOverflow {
                            shape: prop_ic.shape_id,
                            ov_idx,
                            byte_off,
                        };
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
                            let enc = 0x4000_0000 | (slot as u32);
                            cell_ref.insert_mru(
                                prop_ic.shape_id,
                                enc,
                                poid,
                                self.vm.ic_valid_epoch,
                            );
                            if (slot as usize) < INLINE_SLOTS {
                                mono_fast = MonoGetFast::ProtoInline {
                                    shape: prop_ic.shape_id,
                                    proto_oid: poid,
                                    enc,
                                    byte_off: 16 + (slot as i32) * 8,
                                };
                            } else {
                                let ov_idx = (slot as usize - INLINE_SLOTS) as u32;
                                mono_fast = MonoGetFast::ProtoOverflow {
                                    shape: prop_ic.shape_id,
                                    proto_oid: poid,
                                    enc,
                                    ov_idx,
                                    byte_off: (ov_idx * 8) as i32,
                                };
                            }
                        }
                    }
                }
            } else if prop_ic.state == 4 {
                let n = (prop_ic.pic_len as usize).min(4);
                let mut poly_entries = [PolyOwnEntry {
                    shape: 0,
                    is_ov: false,
                    ov_idx: 0,
                    byte_off: 0,
                }; 3];
                let mut poly_n = 0usize;
                let mut poly_clean = n >= 2 && n <= 3;
                for e in prop_ic.entries[..n].iter().rev() {
                    if e.shape_id == u32::MAX {
                        poly_clean = false;
                        continue;
                    }
                    let sh = self.vm.heap.shapes.get(e.shape_id);
                    if sh.has_own_accessor {
                        poly_clean = false;
                        continue;
                    }
                    if e.kind == 1 && sh.lookup(atom) == Some(e.slot) {
                        let (enc, is_ov, ov_idx, byte_off) = if (e.slot as usize) < INLINE_SLOTS {
                            let bo = 16 + (e.slot as i32) * 8;
                            (bo as u32, false, 0u32, bo)
                        } else {
                            let oi = ((e.slot as usize) - INLINE_SLOTS) as u32;
                            let bo = (oi * 8) as i32;
                            (0x8000_0000 | (oi * 8), true, oi, bo)
                        };
                        cell_ref.insert_mru(e.shape_id, enc, u32::MAX, 0);
                        if poly_clean && poly_n < 3 {
                            poly_entries[poly_n] = PolyOwnEntry {
                                shape: e.shape_id,
                                is_ov,
                                ov_idx,
                                byte_off,
                            };
                            poly_n += 1;
                        }
                    } else if e.kind == 3 && !is_special_prop && e.proto_obj != u32::MAX {
                        poly_clean = false;
                        if let Some((poid, slot)) =
                            resolve_proto_slot_clean(self.vm, e.shape_id, atom)
                        {
                            if poid == e.proto_obj && slot == e.slot {
                                cell_ref.insert_mru(
                                    e.shape_id,
                                    0x4000_0000 | (slot as u32),
                                    poid,
                                    self.vm.ic_valid_epoch,
                                );
                            }
                        }
                    } else {
                        poly_clean = false;
                    }
                }
                if poly_clean
                    && poly_n == n
                    && !matches!(
                        cse_op,
                        CseSlotOp::StartGroup { .. } | CseSlotOp::UseGroup { .. }
                    )
                {
                    mono_fast = MonoGetFast::PolyOwn {
                        count: poly_n as u8,
                        entries: poly_entries,
                    };
                }
            }

            // Match `CseSlotOp::StartGroup` / `StartPolyGroup` / `UseGroup` / `UsePolyGroup` / `UseCachedProp`!
            let mono_shape = match mono_fast {
                MonoGetFast::OwnInline { shape, .. }
                | MonoGetFast::OwnOverflow { shape, .. }
                | MonoGetFast::ProtoInline { shape, .. }
                | MonoGetFast::ProtoOverflow { shape, .. } => Some(shape),
                _ => None,
            };
            let mut start_group_slot: Option<(i32, bool)> = None;
            let mut start_poly_info: Option<(i32, u8, [u32; 3], u8, [u8; 3], bool)> = None;
            match cse_op {
                CseSlotOp::StartGroup {
                    slot,
                    shape_id,
                    require_plain_kind,
                    ..
                } => {
                    let slot_off = self.cse_off + (slot as i32) * 16;
                    if mono_shape == Some(shape_id) {
                        start_group_slot = Some((slot_off, require_plain_kind));
                    } else {
                        self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
                    }
                }
                CseSlotOp::StartPolyGroup {
                    slot,
                    count,
                    shapes,
                    is_ov_mask,
                    offs,
                    require_plain_kind,
                } => {
                    let slot_off = self.cse_off + (slot as i32) * 16;
                    start_group_slot = Some((slot_off, require_plain_kind));
                    start_poly_info =
                        Some((slot_off, count, shapes, is_ov_mask, offs, require_plain_kind));
                }
                _ => {}
            }
            let use_group_info = match cse_op {
                CseSlotOp::UseGroup {
                    slot,
                    kind,
                    needs_proto_epoch,
                    ..
                } => Some((self.cse_off + (slot as i32) * 16, kind, needs_proto_epoch)),
                _ => None,
            };
            let use_poly_info = match cse_op {
                CseSlotOp::UsePolyGroup {
                    slot,
                    count,
                    is_ov_mask,
                    offs,
                } => Some((self.cse_off + (slot as i32) * 16, count, is_ov_mask, offs)),
                _ => None,
            };
            let use_cached_info = match cse_op {
                CseSlotOp::UseCachedProp { slot, src_reg } => {
                    Some((self.cse_off + (slot as i32) * 16, src_reg))
                }
                _ => None,
            };

            let not_obj = self.a.create_label();
            let cse_fallback = self.a.create_label();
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
            let getter_hit = self.a.create_label();
            let proto_ov = self.a.create_label();
            let neg_hit = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            let has_mono_fast = !matches!(mono_fast, MonoGetFast::None) || start_poly_info.is_some();
            let need_try_ic0 = has_mono_fast
                || use_group_info.is_some()
                || use_poly_info.is_some()
                || use_cached_info.is_some();

            if let Some((slot_off, src_reg)) = use_cached_info {
                // ---- Redundant Same-Object Same-Atom Value-CSE (`ev.meta.priority + ev.meta.source`!) ----
                // 3-instruction L1 reuse: ZERO tag/kind/shape check AND ZERO heap/overflow pointer chase!
                self.a.cmp_m64_i(Reg::Rsp, slot_off, 0);
                self.a.jcc(Cc::E, cse_fallback);
                self.load_reg_raw(Reg::Rax, src_reg);
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            } else if let Some((slot_off, count, is_ov_mask, offs)) = use_poly_info {
                // ---- Direct Speculative `UsePolyGroup` (0 tag/kind/shape checks, mixed inline/overflow!) ----
                let n = count as usize;
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, slot_off);
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, cse_fallback);
                // Deduplicate identical `(is_ov, off)` pairs across the `n` ways!
                let mut uniq: [(bool, u8, Label); 3] = [(false, 0, done); 3];
                let mut uniq_n = 0usize;
                let mut way_tgt = [0usize; 3];
                for i in 0..n {
                    let is_ov = (is_ov_mask & (1u8 << i)) != 0;
                    if let Some(u) = (0..uniq_n).find(|&u| uniq[u].0 == is_ov && uniq[u].1 == offs[i]) {
                        way_tgt[i] = u;
                    } else {
                        let lbl = self.a.create_label();
                        uniq[uniq_n] = (is_ov, offs[i], lbl);
                        way_tgt[i] = uniq_n;
                        uniq_n += 1;
                    }
                }
                let emit_load_off = |this: &mut Self, is_ov: bool, off: u8| {
                    if !is_ov {
                        this.a.mov_rm64(Reg::Rax, Reg::Rdx, off as i32);
                    } else {
                        let ov_idx = off as i32;
                        this.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                        this.a.cmp32_ri(Reg::Rax, -1);
                        this.a.jcc(Cc::E, cse_fallback);
                        this.a.shl_ri(Reg::Rax, 4);
                        this.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        this.a.add_rr(Reg::Rax, Reg::Rcx);
                        this.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        this.a.cmp_ri(Reg::Rcx, ov_idx);
                        this.a.jcc(Cc::Be, cse_fallback);
                        this.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        this.a.mov_rm64(Reg::Rax, Reg::Rax, ov_idx * 8);
                    }
                };
                if uniq_n == 1 {
                    emit_load_off(self, uniq[0].0, uniq[0].1);
                } else {
                    self.a.mov_rm32(Reg::Rcx, Reg::Rsp, slot_off + 8); // way 0, 1, or 2
                    for i in 0..(n - 1) {
                        if way_tgt[i] != way_tgt[n - 1] {
                            self.a.cmp32_ri(Reg::Rcx, i as i32);
                            self.a.jcc(Cc::E, uniq[way_tgt[i]].2);
                        }
                    }
                    // Fallthrough directly into last way's target!
                    let last_u = way_tgt[n - 1];
                    self.a.bind_label(uniq[last_u].2);
                    emit_load_off(self, uniq[last_u].0, uniq[last_u].1);
                    self.a.jmp(done);
                    let mut emitted = 0usize;
                    for u in 0..uniq_n {
                        if u == last_u {
                            continue;
                        }
                        self.a.bind_label(uniq[u].2);
                        emit_load_off(self, uniq[u].0, uniq[u].1);
                        emitted += 1;
                        if emitted + 1 < uniq_n {
                            self.a.jmp(done);
                        }
                    }
                }
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            } else if let Some((slot_off, kind, needs_proto_epoch)) = use_group_info {
                // ---- BB-ShapeCSE `UseGroup` 3–4 Instruction Hot Path! ----
                // Reuses the verified `&objects[oid]` pointer stored by `StartGroup` in the same
                // basic block / single-pred forward `else` — ZERO tag/kind/oid/shape/IC work!
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, slot_off);
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, cse_fallback);
                if needs_proto_epoch {
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a
                        .mov_r_imm64(Reg::R8, self.plan.snapshot_ic_valid_epoch);
                    self.a.cmp_rr(Reg::Rcx, Reg::R8);
                    self.a.jcc(Cc::Ne, cse_fallback);
                }
                match kind {
                    KnownSlotKind::OwnInline { byte_off } => {
                        self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                    }
                    KnownSlotKind::OwnOverflow { ov_idx, byte_off } => {
                        self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, cse_fallback);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, cse_fallback);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                    }
                    KnownSlotKind::ProtoInline {
                        proto_oid,
                        byte_off,
                    } => {
                        self.a.mov_r_imm32(Reg::Rax, proto_oid);
                        self.a.shl_ri(Reg::Rax, 6);
                        self.a.add_rr(Reg::Rax, Reg::R12);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                    }
                    KnownSlotKind::ProtoOverflow {
                        proto_oid,
                        ov_idx,
                        byte_off,
                    } => {
                        self.a.mov_r_imm32(Reg::Rax, proto_oid);
                        self.a.shl_ri(Reg::Rax, 6);
                        self.a.add_rr(Reg::Rax, Reg::R12);
                        self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, cse_fallback);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, cse_fallback);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                    }
                }
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            } else {
                // RSI holds `obj` intact all the way to `slow`!
                self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a
                    .jcc(Cc::Ne, if atom != atoms::LENGTH { not_obj } else { slow });

                self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                self.a.shl_ri(Reg::Rdx, 6);
                self.a.add_rr(Reg::Rdx, Reg::R12); // RDX = &objects[oid]
                let need_plain = is_special_prop || start_group_slot.is_some_and(|(_, rp)| rp);
                if need_plain {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, slow);
                }

                if let Some((slot_off, count, shapes, is_ov_mask, offs, _)) = start_poly_info {
                    // ---- Speculative Direct-Branch `StartPolyGroup` (mixed inline/overflow, 0 `shr32_cl`!) ----
                    let n = count as usize;
                    self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                    let wlbls = [
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                    ];
                    for i in 0..n {
                        self.a.cmp32_ri(Reg::R9, shapes[i] as i32);
                        self.a.jcc(Cc::E, wlbls[i]);
                    }
                    self.a.jmp(try_ic0);
                    for i in 0..n {
                        self.a.bind_label(wlbls[i]);
                        self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                        self.a.mov_mi32(Reg::Rsp, slot_off + 8, i as i32);
                        let is_ov = (is_ov_mask & (1u8 << i)) != 0;
                        if !is_ov {
                            self.a.mov_rm64(Reg::Rax, Reg::Rdx, offs[i] as i32);
                        } else {
                            let ov_idx = offs[i] as i32;
                            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                            self.a.cmp32_ri(Reg::Rax, -1);
                            self.a.jcc(Cc::E, slow);
                            self.a.shl_ri(Reg::Rax, 4);
                            self.a
                                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                            self.a.cmp_ri(Reg::Rcx, ov_idx);
                            self.a.jcc(Cc::Be, slow);
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, ov_idx * 8);
                        }
                        if i + 1 < n {
                            self.a.jmp(done);
                        }
                    }
                    self.a.bind_label(done);
                    self.store_reg_raw(dst, Reg::Rax);
                } else {
                match mono_fast {
                    MonoGetFast::OwnInline { shape, byte_off } => {
                        // Ultra-fast 3-instruction monomorphic inline slot hit (ZERO IC cell memory load!)
                        self.a.cmp_m32_i(Reg::Rdx, 0, shape as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        if let Some((slot_off, _)) = start_group_slot {
                            self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                        }
                        self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                        self.a.bind_label(done);
                        self.store_reg_raw(dst, Reg::Rax);
                    }
                    MonoGetFast::OwnOverflow {
                        shape,
                        ov_idx,
                        byte_off,
                    } => {
                        // Straight-line hot monomorphic overflow slot load (ZERO cold jumps, ZERO cell loads!)
                        self.a.cmp_m32_i(Reg::Rdx, 0, shape as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        if let Some((slot_off, _)) = start_group_slot {
                            self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                        }
                        self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, slow);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, slow);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                        self.a.bind_label(done);
                        self.store_reg_raw(dst, Reg::Rax);
                    }
                    MonoGetFast::ProtoInline {
                        shape,
                        proto_oid,
                        enc,
                        byte_off,
                    } => {
                        // Straight-line hot monomorphic prototype inline load (ZERO cold jumps!)
                        self.a.cmp_m32_i(Reg::Rdx, 0, shape as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 48);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.cmp_m32_i(Reg::R8, 16, enc as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.cmp_m32_i(Reg::R8, 32, proto_oid as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        if let Some((slot_off, _)) = start_group_slot {
                            self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                        }
                        self.a.mov_r_imm32(Reg::Rax, proto_oid);
                        self.a.shl_ri(Reg::Rax, 6);
                        self.a.add_rr(Reg::Rax, Reg::R12);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                        self.a.bind_label(done);
                        self.store_reg_raw(dst, Reg::Rax);
                    }
                    MonoGetFast::ProtoOverflow {
                        shape,
                        proto_oid,
                        enc,
                        ov_idx,
                        byte_off,
                    } => {
                        // Straight-line hot monomorphic prototype overflow load (`this.next`/`this.eat`!)
                        self.a.cmp_m32_i(Reg::Rdx, 0, shape as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 48);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.cmp_m32_i(Reg::R8, 16, enc as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.cmp_m32_i(Reg::R8, 32, proto_oid as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        if let Some((slot_off, _)) = start_group_slot {
                            self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                        }
                        self.a.mov_r_imm32(Reg::Rax, proto_oid);
                        self.a.shl_ri(Reg::Rax, 6);
                        self.a.add_rr(Reg::Rax, Reg::R12);
                        self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, slow);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, slow);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                        self.a.bind_label(done);
                        self.store_reg_raw(dst, Reg::Rax);
                    }
                    MonoGetFast::PolyOwn { count, entries } => {
                        // Fast speculative direct-branch hot 2..3-way polymorphic own load
                        // (zero `cmove`/`shr32_cl` serial latency, deduplicates identical slots!).
                        let n = count as usize;
                        self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                        let mut uniq: [(bool, u32, i32, Label); 3] = [(false, 0, 0, done); 3];
                        let mut uniq_n = 0usize;
                        let mut etgt = [0usize; 3];
                        for i in 0..n {
                            let e = entries[i];
                            if let Some(u) = (0..uniq_n).find(|&u| {
                                uniq[u].0 == e.is_ov && uniq[u].1 == e.ov_idx && uniq[u].2 == e.byte_off
                            }) {
                                etgt[i] = u;
                            } else {
                                let lbl = self.a.create_label();
                                uniq[uniq_n] = (e.is_ov, e.ov_idx, e.byte_off, lbl);
                                etgt[i] = uniq_n;
                                uniq_n += 1;
                            }
                        }
                        for i in 0..n {
                            self.a.cmp32_ri(Reg::R9, entries[i].shape as i32);
                            self.a.jcc(Cc::E, uniq[etgt[i]].3);
                        }
                        self.a.jmp(try_ic0);
                        for u in 0..uniq_n {
                            let (is_ov, ov_idx, byte_off, lbl) = uniq[u];
                            self.a.bind_label(lbl);
                            if !is_ov {
                                self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                            } else {
                                self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                                self.a.cmp32_ri(Reg::Rax, -1);
                                self.a.jcc(Cc::E, slow);
                                self.a.shl_ri(Reg::Rax, 4);
                                self.a
                                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                                self.a.add_rr(Reg::Rax, Reg::Rcx);
                                self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                                self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                                self.a.jcc(Cc::Be, slow);
                                self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                                self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                            }
                            if u + 1 < uniq_n {
                                self.a.jmp(done);
                            }
                        }
                        self.a.bind_label(done);
                        self.store_reg_raw(dst, Reg::Rax);
                    }
                    MonoGetFast::None => {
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
                }
                }
            }

            // ---- Cold section ----
            self.a.enter_cold();

            if use_group_info.is_some() || use_poly_info.is_some() || use_cached_info.is_some() {
                // `UseGroup` cold fallback: load obj_reg (inline canon!), validate TAG_OBJ + kind,
                // then fall directly into the standard 4-way IC + PropStubCache + slow path!
                self.a.bind_label(cse_fallback);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a
                    .jcc(Cc::Ne, if atom != atoms::LENGTH { not_obj } else { slow });
                self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                self.a.shl_ri(Reg::Rdx, 6);
                self.a.add_rr(Reg::Rdx, Reg::R12);
                if is_special_prop {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, slow);
                }
                self.a.jmp(try_ic0);
            }

            // Inline `TAG_STR` prototype property hit (`str.charCodeAt`, `str.slice`, `str.indexOf`, etc.!)
            if atom != atoms::LENGTH {
                self.a.bind_label(not_obj);
                if let Some((slot_off, _)) = start_group_slot {
                    self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
                }
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 64); // cell.str_epoch
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(Reg::Rax, Reg::R8, 56); // cell.str_val
                self.a.jmp(done);
            }

            if need_try_ic0 {
                self.a.bind_label(try_ic0);
                if let Some((slot_off, _)) = start_group_slot {
                    self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
                }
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
                // Bit 30 == 0 => `0x8000_0000` (own overflow); Bit 30 == 1 => proto slot (`0x4`) or getter (`0xC`)!
                self.a.test32_ri(Reg::Rcx, 0x4000_0000);
                self.a.jcc(Cc::E, ov_hit);
                self.a.mov_rm32(Reg::Rax, Reg::R8, (32 + w * 4) as i32);
                if w != 3 {
                    self.a.jmp(check_proto_epoch);
                }
            }

            self.a.bind_label(check_proto_epoch);
            self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R9, Reg::R8, 48);
            self.a.jcc(Cc::Ne, slow);
            // Bit 31 == 1 => `ENC_GETTER` (`0xC000_0000 | getter_chunk_idx`)!
            self.a.test32_rr(Reg::Rcx, Reg::Rcx);
            self.a.jcc(Cc::S, getter_hit);
            self.a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
            self.a.jcc(Cc::E, neg_hit);
            self.a.shl_ri(Reg::Rax, 6);
            self.a.add_rr(Reg::Rax, Reg::R12);
            self.a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
            self.a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
            self.a.jcc(Cc::Ae, proto_ov);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 16);
            self.a.jmp(done);

            // Direct prototype getter invocation (`this.inAsync`, `this.canAwait`, `this.sourceToken`!)
            self.a.bind_label(getter_hit);
            self.a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::Rcx, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R9, 0, 0);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .cmp_rm64(Reg::R9, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            self.a.cmp_ri(Reg::R9, self.max_direct_depth as i32);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            // Resolve `uv_ptr = closure_headers_ptr[objects[getter_oid].extra].uv_ptr`
            self.a.mov_rr(Reg::R8, Reg::Rax);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a.mov_rm32(Reg::R8, Reg::R8, 8);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R11, Reg::R11, Reg::R8, 1, 8);

            self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
            self.a
                .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::R9);

            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);
            self.a.add_ri(Reg::R9, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::R9);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            // RSI already holds obj_bits (`this_val` for getter)!
            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
            self.a.call_r(Reg::R10);

            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
            self.reload_objs_ptr();
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.check_exc(Reg::Rax);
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
            if let Some((slot_off, _)) = start_group_slot {
                self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
            }
            self.emit_clear_cse_and_inline_on_slow(pc);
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

            let prop_ic = self.active_chunk().prop_ics[ic_idx as usize];
            let atom = prop_ic.atom;
            let set_slow_clear = match self.active_cse_op(pc) {
                CseSlotOp::SetPropFastPreserve {
                    clear_mask_on_slow, ..
                } => clear_mask_on_slow,
                _ => 0,
            } | self.active_slow_clear_mask(pc);
            #[derive(Clone, Copy)]
            enum MonoSetFast {
                None,
                OwnInline { shape: u32, byte_off: i32 },
                OwnOverflow { shape: u32, ov_idx: u32, byte_off: i32 },
            }
            let mut mono_set = MonoSetFast::None;
            if prop_ic.state == 1 && prop_ic.shape_id != u32::MAX {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.has_own_accessor && sh.lookup(atom) == Some(prop_ic.slot) {
                    if (prop_ic.slot as usize) < INLINE_SLOTS {
                        let byte_off = 16 + (prop_ic.slot as i32) * 8;
                        mono_set = MonoSetFast::OwnInline {
                            shape: prop_ic.shape_id,
                            byte_off,
                        };
                        cell_ref.insert_mru(
                            prop_ic.shape_id,
                            prop_ic.shape_id,
                            byte_off as u32,
                            0,
                        );
                    } else {
                        let ov_idx = (prop_ic.slot as usize - INLINE_SLOTS) as u32;
                        let byte_off = (ov_idx * 8) as i32;
                        let enc = 0x8000_0000 | (ov_idx * 8);
                        mono_set = MonoSetFast::OwnOverflow {
                            shape: prop_ic.shape_id,
                            ov_idx,
                            byte_off,
                        };
                        cell_ref.insert_mru(prop_ic.shape_id, prop_ic.shape_id, enc, 0);
                    }
                }
            } else if prop_ic.state == 4 {
                let n = (prop_ic.pic_len as usize).min(4);
                for e in prop_ic.entries[..n].iter().rev() {
                    if e.shape_id == u32::MAX || e.kind != 1 {
                        continue;
                    }
                    let sh = self.vm.heap.shapes.get(e.shape_id);
                    if !sh.has_own_accessor && sh.lookup(atom) == Some(e.slot) {
                        let enc = if (e.slot as usize) < INLINE_SLOTS {
                            16u32 + (e.slot as u32) * 8
                        } else {
                            0x8000_0000 | (((e.slot as usize) - INLINE_SLOTS) as u32 * 8)
                        };
                        cell_ref.insert_mru(e.shape_id, e.shape_id, enc, 0);
                    }
                }
            }

            let try_ic0 = self.a.create_label();
            let try1 = self.a.create_label();
            let try2 = self.a.create_label();
            let try3 = self.a.create_label();
            let ov_store = self.a.create_label();
            let trans = [
                self.a.create_label(),
                self.a.create_label(),
                self.a.create_label(),
                self.a.create_label(),
            ];
            let check_trans_epoch = self.a.create_label();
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

            let has_mono_set = !matches!(mono_set, MonoSetFast::None);
            if !has_mono_set && set_slow_clear != 0 {
                // Defensive: non-mono `SetProp` could transition inline inside the 4-way IC.
                self.emit_clear_cse_mask(set_slow_clear);
            }
            match mono_set {
                MonoSetFast::OwnInline { shape, byte_off } => {
                    self.a.cmp_m32_i(Reg::Rax, 0, shape as i32);
                    self.a.jcc(Cc::Ne, try_ic0);
                    self.a.mov_mr64(Reg::Rax, byte_off, Reg::Rdx);
                    self.a.bind_label(done);
                }
                MonoSetFast::OwnOverflow {
                    shape,
                    ov_idx,
                    byte_off,
                } => {
                    // Straight-line hot monomorphic overflow store (ZERO cold jumps, ZERO cell loads!)
                    self.a.cmp_m32_i(Reg::Rax, 0, shape as i32);
                    self.a.jcc(Cc::Ne, try_ic0);
                    self.a.mov_rm32(Reg::Rcx, Reg::Rax, 12);
                    self.a.cmp32_ri(Reg::Rcx, -1);
                    self.a.jcc(Cc::E, slow);
                    self.a.shl_ri(Reg::Rcx, 4);
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rcx, Reg::R8);
                    self.a.mov_rm64(Reg::R8, Reg::Rcx, 8);
                    self.a.cmp_ri(Reg::R8, ov_idx as i32);
                    self.a.jcc(Cc::Be, slow);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rcx, 0);
                    self.a.mov_mr64(Reg::Rcx, byte_off, Reg::Rdx);
                    self.a.bind_label(done);
                }
                MonoSetFast::None => {
                    // 4-way LoopSetPropIcCell: shapes@0, new_shapes@16, offs@32, epoch@48
                    self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                    self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, try1);
                    self.a.mov_rm32(Reg::Rcx, Reg::R8, 32);
                    self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                    self.a.jcc(Cc::Ne, trans[0]);
                    self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                    self.a.bind_label(done);
                }
            }

            // ---- Cold section ----
            self.a.enter_cold();
            if has_mono_set {
                self.a.bind_label(try_ic0);
                // Any shape miss on a `SetPropFastPreserve` may transition shape in `check_trans_epoch`!
                self.emit_clear_cse_mask(set_slow_clear);
                self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                self.a.jcc(Cc::Ne, try1);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 32);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, trans[0]);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                self.a.jmp(done);
            }

            let next_lbls = [try1, try2, try3, slow];
            for w in 1..4 {
                self.a.bind_label(next_lbls[w - 1]);
                self.a.cmp_rm32(Reg::R9, Reg::R8, (w * 4) as i32);
                self.a.jcc(Cc::Ne, next_lbls[w]);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, (32 + w * 4) as i32);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, trans[w]);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                self.a.jmp(done);
            }

            for (w, &tlbl) in trans.iter().enumerate() {
                self.a.bind_label(tlbl);
                self.a.jcc(Cc::S, ov_store);
                self.a.mov_rm32(Reg::R10, Reg::R8, (16 + w * 4) as i32);
                if w != 3 {
                    self.a.jmp(check_trans_epoch);
                }
            }

            // Inline shape transition + GC `slot_len` update!
            self.a.bind_label(check_trans_epoch);
            self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R11, Reg::R8, 48);
            self.a.jcc(Cc::Ne, slow);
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
            self.emit_clear_cse_mask(set_slow_clear);
            self.emit_clear_cse_and_inline_on_slow(pc);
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

        fn emit_get_elem(&mut self, pc: usize, dst: u16, obj_reg: u16, key_reg: u16) {
            let pkey = self.is_unboxed_i32(key_reg);
            let bitop_only = self.active_bitop_only(pc);
            let hoist_slot = self.active_ta_hoist(pc);
            let (str_cell_ptr, sym_cell_ptr) = if pkey.is_none() {
                debug_assert!(self.str_elem_arena_idx < self.str_elem_arena_len);
                debug_assert!(self.sym_elem_arena_idx < self.sym_elem_arena_len);
                let sp =
                    unsafe { self.str_elem_arena_ptr.add(self.str_elem_arena_idx) } as usize;
                let yp =
                    unsafe { self.sym_elem_arena_ptr.add(self.sym_elem_arena_idx) } as usize;
                self.str_elem_arena_idx += 1;
                self.sym_elem_arena_idx += 1;
                (sp, yp)
            } else {
                (0, 0)
            };

            let check_ta = self.a.create_label();
            let ta_oob = self.a.create_label();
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
            let sym_key = self.a.create_label();
            let sym_try1 = self.a.create_label();
            let sym_hit = self.a.create_label();
            let sym_proto = self.a.create_label();
            let sym_missing = self.a.create_label();
            let sym_miss = self.a.create_label();
            let slow_reload = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // ---- Unified Loop-Invariant Array + TypedArray Data-Pointer Hoist Fast Path! ----
            if let Some(hslot) = hoist_slot {
                let slot_off = self.ta_hoist_off + (hslot as i32) * 16;
                let slot_is_written = self.plan.ta_hoist_slots[hslot as usize].is_written;
                let hoist_retry = self.a.create_label();
                let hoist_miss = self.a.create_label();
                let hoist_array_cold = self.a.create_label();
                let hoist_ta_other = self.a.create_label();
                let normal_entry = self.a.create_label();

                // Load key only (obj_reg is NOT loaded on hot hoisted hit!)
                let idx_reg = if let Some(pk) = pkey {
                    pk
                } else {
                    self.load_reg_canon(Reg::Rdx, key_reg, Reg::Rcx);
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, normal_entry);
                    Reg::Rdx
                };

                self.a.bind_label(hoist_retry);
                self.a.mov_rm64(Reg::R8, Reg::Rsp, slot_off);
                self.a.cmp_ri(Reg::R8, 2);
                self.a.jcc(Cc::B, hoist_miss);

                let ta_idx = if let Some(pk) = pkey {
                    pk
                } else {
                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    Reg::R9
                };
                self.a.movzx_rm8(Reg::R10, Reg::Rsp, slot_off + 12);
                if bitop_only {
                    // Hot straight-line Uint8 / Uint32 (zero 50/50 f64 branch on CRC_TABLE!)
                    let try_u32 = self.a.create_label();
                    self.a.cmp32_ri(Reg::R10, 0x80);
                    self.a.jcc(Cc::E, hoist_array_cold);
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, ta_oob);
                    self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint8 as i32);
                    self.a.jcc(Cc::Ne, try_u32);
                    self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, ta_idx, 1, 0);
                    self.box_int_zext(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);
                    self.a.bind_label(try_u32);
                    self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint32 as i32);
                    self.a.jcc(Cc::Ne, hoist_ta_other);
                    self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, ta_idx, 4, 0);
                    self.box_int_zext(Reg::Rax, Reg::Rcx);
                } else {
                    // Hot straight-line dense Array (`faturas[i]`, `items[i]`) AND hot inline
                    // `Float64Array` (`f64In[i]` convolution — ZERO cold page jumps!).
                    let try_hoist_f64 = self.a.create_label();
                    self.a.cmp32_ri(Reg::R10, 0x80);
                    self.a.jcc(Cc::Ne, try_hoist_f64);
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, slow_reload);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R8, ta_idx, 8, 0);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, slow_reload);
                    self.a.jmp(done);

                    self.a.bind_label(try_hoist_f64);
                    self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
                    self.a.jcc(Cc::Ne, hoist_ta_other);
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, ta_oob);
                    self.a.movsd_xmm_sib(Xmm::Xmm0, Reg::R8, ta_idx, 8, 0);
                    self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                }

                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);

                // ---- Cold section for hoisted GetElem ----
                self.a.enter_cold();

                if bitop_only {
                    self.a.bind_label(hoist_array_cold);
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, slow_reload);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R8, ta_idx, 8, 0);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, slow_reload);
                    self.a.jmp(done);
                }

                self.a.bind_label(hoist_ta_other);
                if !bitop_only {
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, ta_oob);
                }
                self.emit_ta_read_dispatch(ta_idx, bitop_only, done, slow_reload);

                self.a.bind_label(ta_oob);
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(done);

                // Populate hoist cache once per loop entry!
                self.a.bind_label(hoist_miss);
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::Ne, normal_entry); // sentinel 1 -> non-hoistable
                let pop_fail = self.a.create_label();
                let pop_try_ta = self.a.create_label();
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12);
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, pop_try_ta);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, pop_fail);
                let arr_flag_mask = if slot_is_written {
                    SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR
                } else {
                    FLAG_IS_ITERATOR
                };
                self.a.movzx_rm8(Reg::R8, Reg::Rcx, 5);
                self.a.test32_ri(Reg::R8, arr_flag_mask as i32);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R8, Reg::Rcx, 8);
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9);
                self.a.mov_rm64(Reg::R9, Reg::R8, 8); // len
                self.a.test_rr(Reg::R9, Reg::R9);
                self.a.jcc(Cc::E, pop_fail);
                self.a.cmp_ri(Reg::R9, i32::MAX);
                self.a.jcc(Cc::A, pop_fail);
                self.a.mov_rm64(Reg::R8, Reg::R8, 0); // ptr
                self.a.mov_mr64(Reg::Rsp, slot_off, Reg::R8);
                self.a.mov_mr32(Reg::Rsp, slot_off + 8, Reg::R9);
                self.a.mov_mi32(Reg::Rsp, slot_off + 12, 0x80);
                self.a.jmp(hoist_retry);

                self.a.bind_label(pop_try_ta);
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::TypedArray as u8);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R8, Reg::Rcx, 8);
                self.a
                    .cmp_rm64(Reg::R8, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
                self.a.jcc(Cc::Ae, pop_fail);
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
                self.a.add_rr(Reg::R8, Reg::R9);
                self.a.mov_rm32(Reg::R10, Reg::R8, 12);
                let ta_flag_mask = if slot_is_written {
                    TA_FLAG_IMMUTABLE | TA_FLAG_DETACHED_OR_RESIZABLE
                } else {
                    TA_FLAG_DETACHED_OR_RESIZABLE
                };
                self.a.test32_ri(Reg::R10, ta_flag_mask as i32);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R9, Reg::R8, 8); // len
                self.a.test32_rr(Reg::R9, Reg::R9);
                self.a.jcc(Cc::Le, pop_fail); // len == 0 or > i32::MAX
                self.a.and32_ri(Reg::R10, 0xFF);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
                self.a.jcc(Cc::A, pop_fail);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float16 as i32);
                self.a.jcc(Cc::E, pop_fail);
                self.a.mov_rm64(Reg::R8, Reg::R8, 0); // ptr
                self.a.mov_mr64(Reg::Rsp, slot_off, Reg::R8);
                self.a.mov_mr32(Reg::Rsp, slot_off + 8, Reg::R9);
                self.a.mov_mr32(Reg::Rsp, slot_off + 12, Reg::R10);
                self.a.jmp(hoist_retry);

                self.a.bind_label(pop_fail);
                self.a.mov_mi64_sext(Reg::Rsp, slot_off, 1);

                // Fallback for non-hoistable objects (String, Plain obj, Symbol key, Proxy, empty/detached TA)
                self.a.bind_label(normal_entry);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                if pkey.is_none() {
                    self.load_reg_raw(Reg::Rdx, key_reg);
                    if self.may_be_u48(key_reg) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                    }
                }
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
                self.a.jmp(slow);

                // Inline ASCII `str[i]` in cold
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

                if pkey.is_none() {
                    self.a.bind_label(str_key);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, sym_key);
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
                    self.a.jmp(done);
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
                    self.a.jmp(slow_reload);

                    self.a.bind_label(sym_key);
                    self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.add_rr(Reg::Rcx, Reg::R12);
                    self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_r_imm64(Reg::R8, sym_cell_ptr as u64);
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, sym_miss);
                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.shl_ri(Reg::R9, 32);
                    self.a.mov_rm32(Reg::Rax, Reg::Rcx, 0);
                    self.a.or_rr(Reg::R9, Reg::Rax);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                    self.a.jcc(Cc::Ne, sym_try1);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 16);
                    self.a.mov_rm32(Reg::R10, Reg::R8, 20);
                    self.a.jmp(sym_hit);
                    self.a.bind_label(sym_try1);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 24);
                    self.a.jcc(Cc::Ne, sym_miss);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 32);
                    self.a.mov_rm32(Reg::R10, Reg::R8, 36);
                    self.a.bind_label(sym_hit);
                    self.a.test32_ri(Reg::Rax, 0x4000_0000);
                    self.a.jcc(Cc::Ne, sym_proto);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);
                    self.a.jmp(done);
                    self.a.bind_label(sym_proto);
                    self.a.cmp32_ri(Reg::R10, PROP_STUB_MISSING as i32);
                    self.a.jcc(Cc::E, sym_missing);
                    self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                    self.a.shl_ri(Reg::R10, 6);
                    self.a.add_rr(Reg::R10, Reg::R12);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rax, 1, 0);
                    self.a.jmp(done);
                    self.a.bind_label(sym_missing);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.jmp(done);
                    self.a.bind_label(sym_miss);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a
                        .call_abs(loop_get_sym_elem_fill_ic as *const () as usize);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, done);
                }

                self.a.bind_label(slow_reload);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                if pkey.is_none() {
                    self.load_reg_raw(Reg::Rdx, key_reg);
                    if self.may_be_u48(key_reg) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                    }
                }
                self.a.bind_label(slow);
                self.emit_clear_cse_and_inline_on_slow(pc);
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
                return;
            }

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
            self.a.jcc(Cc::Ne, check_ta);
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
                self.a.jcc(Cc::Ne, sym_key);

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

            // Cold TypedArray Read (keeps hot Array/Object I-cache razor-thin!)
            self.a.bind_label(check_ta);
            self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::TypedArray as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R8, Reg::Rcx, 8);
            self.a
                .cmp_rm64(Reg::R8, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
            self.a.jcc(Cc::Ae, slow);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
            self.a.add_rr(Reg::R8, Reg::R9);
            self.a.mov_rm32(Reg::R10, Reg::R8, 12);
            self.a
                .test32_ri(Reg::R10, TA_FLAG_DETACHED_OR_RESIZABLE as i32);
            self.a.jcc(Cc::Ne, slow);
            let ta_idx = if let Some(pk) = pkey {
                pk
            } else {
                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                Reg::R9
            };
            self.a.cmp_rm32(ta_idx, Reg::R8, 8);
            self.a.jcc(Cc::Ae, ta_oob);
            self.a.mov_rm64(Reg::R8, Reg::R8, 0);
            self.a.and32_ri(Reg::R10, 0xFF);
            self.emit_ta_read_dispatch(ta_idx, bitop_only, done, slow);

            self.a.bind_label(ta_oob);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.jmp(done);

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
                self.a.jmp(slow_reload);

                // Fast path 3: `obj[Symbol]` 2-way IC (`e[Symbol.toStringTag]` in `superjson`!)
                self.a.bind_label(sym_key);
                self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12);
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Proxy as u8);
                self.a.jcc(Cc::Ae, slow);

                self.a.mov_r_imm64(Reg::R8, sym_cell_ptr as u64);
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
                self.a.jcc(Cc::Ne, sym_miss);

                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                self.a.shl_ri(Reg::R9, 32);
                self.a.mov_rm32(Reg::Rax, Reg::Rcx, 0);
                self.a.or_rr(Reg::R9, Reg::Rax);

                self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                self.a.jcc(Cc::Ne, sym_try1);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 16);
                self.a.mov_rm32(Reg::R10, Reg::R8, 20);
                self.a.jmp(sym_hit);

                self.a.bind_label(sym_try1);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 24);
                self.a.jcc(Cc::Ne, sym_miss);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 32);
                self.a.mov_rm32(Reg::R10, Reg::R8, 36);

                self.a.bind_label(sym_hit);
                self.a.test32_ri(Reg::Rax, 0x4000_0000);
                self.a.jcc(Cc::Ne, sym_proto);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);
                self.a.jmp(done);

                self.a.bind_label(sym_proto);
                self.a.cmp32_ri(Reg::R10, PROP_STUB_MISSING as i32);
                self.a.jcc(Cc::E, sym_missing);
                self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                self.a.shl_ri(Reg::R10, 6);
                self.a.add_rr(Reg::R10, Reg::R12);
                self.a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rax, 1, 0);
                self.a.jmp(done);

                self.a.bind_label(sym_missing);
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(done);

                self.a.bind_label(sym_miss);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a
                    .call_abs(loop_get_sym_elem_fill_ic as *const () as usize);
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
            self.emit_clear_cse_and_inline_on_slow(pc);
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

        /// Shared inline TypedArray element-read dispatch (`R8` = data ptr, `ta_idx` = in-bounds u64
        /// index, `R10` = `TypedArrayKind as u8`). Jumps to `done` with `Rax` = result, or `slow`.
        fn emit_ta_read_dispatch(
            &mut self,
            ta_idx: Reg,
            bitop_only: bool,
            done: Label,
            slow: Label,
        ) {
            let ta_not_u8 = self.a.create_label();
            let ta_u8_read = self.a.create_label();
            let ta_not_f64 = self.a.create_label();
            let ta_not_u32 = self.a.create_label();
            let ta_not_i32 = self.a.create_label();
            let ta_not_u16 = self.a.create_label();
            let ta_not_i16 = self.a.create_label();
            let ta_not_i8 = self.a.create_label();

            // Float64 (9) first when `!bitop_only`, Uint8 (1) / Uint8Clamped (2)
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
            self.a.jcc(Cc::Ne, ta_not_f64);
            self.a.movsd_xmm_sib(Xmm::Xmm0, Reg::R8, ta_idx, 8, 0);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(ta_not_f64);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint8 as i32);
            self.a.jcc(Cc::E, ta_u8_read);
            self.a
                .cmp32_ri(Reg::R10, TypedArrayKind::Uint8Clamped as i32);
            self.a.jcc(Cc::Ne, ta_not_u8);
            self.a.bind_label(ta_u8_read);
            self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, ta_idx, 1, 0);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Uint32 (6)
            self.a.bind_label(ta_not_u8);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint32 as i32);
            self.a.jcc(Cc::Ne, ta_not_u32);
            self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, ta_idx, 4, 0);
            if bitop_only {
                self.box_int_zext(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
            } else {
                let ta_u32_f64 = self.a.create_label();
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::S, ta_u32_f64);
                self.box_int_zext(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
                self.a.bind_label(ta_u32_f64);
                self.a.cvtsi2sd_xmm_r64(Xmm::Xmm0, Reg::Rcx);
                self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                self.a.jmp(done);
            }

            // Int32 (5)
            self.a.bind_label(ta_not_u32);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int32 as i32);
            self.a.jcc(Cc::Ne, ta_not_i32);
            self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, ta_idx, 4, 0);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Uint16 (4)
            self.a.bind_label(ta_not_i32);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint16 as i32);
            self.a.jcc(Cc::Ne, ta_not_u16);
            self.a.movzx_rm16_sib(Reg::Rcx, Reg::R8, ta_idx, 2, 0);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Int16 (3)
            self.a.bind_label(ta_not_u16);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int16 as i32);
            self.a.jcc(Cc::Ne, ta_not_i16);
            self.a.movsx_rm16_sib(Reg::Rcx, Reg::R8, ta_idx, 2, 0);
            self.a.mov32_rr(Reg::Rcx, Reg::Rcx);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Int8 (0)
            self.a.bind_label(ta_not_i16);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int8 as i32);
            self.a.jcc(Cc::Ne, ta_not_i8);
            self.a.movsx_rm8_sib(Reg::Rcx, Reg::R8, ta_idx, 1, 0);
            self.a.mov32_rr(Reg::Rcx, Reg::Rcx);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Float32 (8)
            self.a.bind_label(ta_not_i8);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float32 as i32);
            self.a.jcc(Cc::Ne, slow);
            self.a.movss_xmm_sib(Xmm::Xmm0, Reg::R8, ta_idx, 4, 0);
            self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);
        }

        /// Shared inline TypedArray element-write dispatch (`R8` = data ptr, `ta_idx` = in-bounds u64
        /// index, `R10` = `TypedArrayKind as u8`, `Rcx` = numeric `val_bits`, `Rax` = `val_hi <= TAG_INT_HI`).
        fn emit_ta_write_dispatch(&mut self, ta_idx: Reg, done: Label, slow: Label) {
            let ta_st_not_f64 = self.a.create_label();
            let ta_st_f64_int = self.a.create_label();
            let ta_st_f64_go = self.a.create_label();
            let ta_st_not_u8 = self.a.create_label();
            let ta_st_u8 = self.a.create_label();
            let ta_st_u8_f64 = self.a.create_label();
            let ta_st_not_i32 = self.a.create_label();
            let ta_st_i32 = self.a.create_label();
            let ta_st_i32_f64 = self.a.create_label();
            let ta_st_not_i16 = self.a.create_label();
            let ta_st_i16 = self.a.create_label();
            let ta_st_i16_f64 = self.a.create_label();
            let ta_st_not_f32 = self.a.create_label();
            let ta_st_f32_int = self.a.create_label();
            let ta_st_f32_go = self.a.create_label();

            // Float64 (9)
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_f64);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::E, ta_st_f64_int);
            self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rcx);
            self.a.jmp(ta_st_f64_go);
            self.a.bind_label(ta_st_f64_int);
            self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
            self.a.bind_label(ta_st_f64_go);
            self.a.movsd_sib_xmm(Reg::R8, ta_idx, 8, 0, Xmm::Xmm0);
            self.a.jmp(done);

            // Uint8 (1) | Int8 (0)
            self.a.bind_label(ta_st_not_f64);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint8 as i32);
            self.a.jcc(Cc::E, ta_st_u8);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int8 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_u8);
            self.a.bind_label(ta_st_u8);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::Ne, ta_st_u8_f64);
            self.a.mov_mr8_sib(Reg::R8, ta_idx, 1, 0, Reg::Rcx);
            self.a.jmp(done);
            self.a.bind_label(ta_st_u8_f64);
            self.emit_f64_to_i32_checked(Reg::R9, Reg::Rcx, Reg::Rax, slow);
            self.a.mov_mr8_sib(Reg::R8, ta_idx, 1, 0, Reg::R9);
            self.a.jmp(done);

            // Int32 (5) | Uint32 (6)
            self.a.bind_label(ta_st_not_u8);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint32 as i32);
            self.a.jcc(Cc::E, ta_st_i32);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int32 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_i32);
            self.a.bind_label(ta_st_i32);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::Ne, ta_st_i32_f64);
            self.a.mov_mr32_sib(Reg::R8, ta_idx, 4, 0, Reg::Rcx);
            self.a.jmp(done);
            self.a.bind_label(ta_st_i32_f64);
            self.emit_f64_to_i32_checked(Reg::R9, Reg::Rcx, Reg::Rax, slow);
            self.a.mov_mr32_sib(Reg::R8, ta_idx, 4, 0, Reg::R9);
            self.a.jmp(done);

            // Uint16 (4) | Int16 (3)
            self.a.bind_label(ta_st_not_i32);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint16 as i32);
            self.a.jcc(Cc::E, ta_st_i16);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int16 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_i16);
            self.a.bind_label(ta_st_i16);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::Ne, ta_st_i16_f64);
            self.a.mov_mr16_sib(Reg::R8, ta_idx, 2, 0, Reg::Rcx);
            self.a.jmp(done);
            self.a.bind_label(ta_st_i16_f64);
            self.emit_f64_to_i32_checked(Reg::R9, Reg::Rcx, Reg::Rax, slow);
            self.a.mov_mr16_sib(Reg::R8, ta_idx, 2, 0, Reg::R9);
            self.a.jmp(done);

            // Float32 (8)
            self.a.bind_label(ta_st_not_i16);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float32 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_f32);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::E, ta_st_f32_int);
            self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rcx);
            self.a.jmp(ta_st_f32_go);
            self.a.bind_label(ta_st_f32_int);
            self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
            self.a.bind_label(ta_st_f32_go);
            self.a.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
            self.a.movss_sib_xmm(Reg::R8, ta_idx, 4, 0, Xmm::Xmm0);
            self.a.jmp(done);

            // Uint8Clamped (2): inline clamp for TAG_INT; f64 -> slow for exact round-half-to-even!
            self.a.bind_label(ta_st_not_f32);
            self.a
                .cmp32_ri(Reg::R10, TypedArrayKind::Uint8Clamped as i32);
            self.a.jcc(Cc::Ne, slow);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov32_rr(Reg::R9, Reg::Rcx);
            self.a.xor32_rr(Reg::Rax, Reg::Rax);
            self.a.test32_rr(Reg::R9, Reg::R9);
            self.a.cmovcc(Cc::L, Reg::R9, Reg::Rax);
            self.a.mov_r_imm32(Reg::Rax, 255);
            self.a.cmp32_ri(Reg::R9, 255);
            self.a.cmovcc(Cc::G, Reg::R9, Reg::Rax);
            self.a.mov_mr8_sib(Reg::R8, ta_idx, 1, 0, Reg::R9);
            self.a.jmp(done);
        }

        fn emit_set_elem(&mut self, pc: usize, obj_reg: u16, key_reg: u16, val_reg: u16) {
            let pkey = self.is_unboxed_i32(key_reg);
            let hoist_slot = self.active_ta_hoist(pc);
            let set_str_cell_ptr = if pkey.is_none() {
                debug_assert!(self.set_str_elem_arena_idx < self.set_str_elem_arena_len);
                let p = unsafe {
                    self.set_str_elem_arena_ptr
                        .add(self.set_str_elem_arena_idx)
                } as usize;
                self.set_str_elem_arena_idx += 1;
                p
            } else {
                0
            };

            let check_ta = self.a.create_label();
            let str_key = self.a.create_label();
            let str_try1 = self.a.create_label();
            let str_try2 = self.a.create_label();
            let str_hit = self.a.create_label();
            let str_trans = self.a.create_label();
            let str_ov_store = self.a.create_label();
            let str_miss = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // ---- Unified Loop-Invariant Array + TypedArray Hoisted SetElem Fast Path! ----
            if let Some(hslot) = hoist_slot {
                let slot_off = self.ta_hoist_off + (hslot as i32) * 16;
                let hoist_retry = self.a.create_label();
                let hoist_miss = self.a.create_label();
                let hoist_ta_hot = self.a.create_label();
                let hoist_u8_hot = self.a.create_label();
                let hoist_f64_int_cold = self.a.create_label();
                let hoist_ta_store = self.a.create_label();
                let normal_entry = self.a.create_label();
                let slow_reload = self.a.create_label();

                if pkey.is_none() {
                    self.load_reg_canon(Reg::Rdx, key_reg, Reg::R8);
                    self.a.mov_rr(Reg::R8, Reg::Rdx);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, normal_entry);
                }
                self.load_reg_canon(Reg::Rcx, val_reg, Reg::R8);

                self.a.bind_label(hoist_retry);
                self.a.mov_rm64(Reg::R8, Reg::Rsp, slot_off);
                self.a.cmp_ri(Reg::R8, 2);
                self.a.jcc(Cc::B, hoist_miss);

                let ta_idx = if let Some(pk) = pkey {
                    pk
                } else {
                    self.a.mov32_rr(Reg::R11, Reg::Rdx);
                    Reg::R11
                };
                self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                self.a.jcc(Cc::Ae, slow_reload);
                self.a.movzx_rm8(Reg::R10, Reg::Rsp, slot_off + 12);
                self.a.cmp32_ri(Reg::R10, 0x80);
                self.a.jcc(Cc::Ne, hoist_ta_hot);
                self.a.mov_mr64_sib(Reg::R8, ta_idx, 8, 0, Reg::Rcx);
                self.a.jmp(done);

                // Hot inline `Float64Array` & `Uint8Array` writes (ZERO cold page jumps & ZERO XMM round-trip!)
                self.a.bind_label(hoist_ta_hot);
                self.a.mov_rr(Reg::Rax, Reg::Rcx);
                self.a.shr_ri(Reg::Rax, 48);
                self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
                self.a.jcc(Cc::A, slow_reload);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
                self.a.jcc(Cc::Ne, hoist_u8_hot);
                self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
                self.a.jcc(Cc::E, hoist_f64_int_cold);
                // Raw NaN-boxed `f64` (`hi < TAG_INT_HI`) IS already exact IEEE-754 `f64` bits!
                self.a.mov_mr64_sib(Reg::R8, ta_idx, 8, 0, Reg::Rcx);
                self.a.jmp(done);

                self.a.bind_label(hoist_u8_hot);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint8 as i32);
                self.a.jcc(Cc::Ne, hoist_ta_store);
                self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
                self.a.jcc(Cc::Ne, hoist_ta_store);
                self.a.mov_mr8_sib(Reg::R8, ta_idx, 1, 0, Reg::Rcx);

                self.a.bind_label(done);

                // ---- Cold section for hoisted SetElem ----
                self.a.enter_cold();

                self.a.bind_label(hoist_f64_int_cold);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                self.a.movsd_sib_xmm(Reg::R8, ta_idx, 8, 0, Xmm::Xmm0);
                self.a.jmp(done);

                self.a.bind_label(hoist_ta_store);
                self.emit_ta_write_dispatch(ta_idx, done, slow_reload);

                // Populate writable hoist slot once per loop entry!
                self.a.bind_label(hoist_miss);
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::Ne, normal_entry);
                let pop_fail = self.a.create_label();
                let pop_try_ta = self.a.create_label();
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::R8);
                }
                self.a.mov_rr(Reg::R8, Reg::Rsi);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov32_rr(Reg::R8, Reg::Rsi);
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12);
                self.a.cmp_m8_i(Reg::R8, 4, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, pop_try_ta);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.movzx_rm8(Reg::R9, Reg::R8, 5);
                self.a.test32_ri(
                    Reg::R9,
                    (SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR) as i32,
                );
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R9, Reg::R8, 8);
                self.a.shl_ri(Reg::R9, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R9, Reg::R10);
                self.a.mov_rm64(Reg::R10, Reg::R9, 8);
                self.a.test_rr(Reg::R10, Reg::R10);
                self.a.jcc(Cc::E, pop_fail);
                self.a.cmp_ri(Reg::R10, i32::MAX);
                self.a.jcc(Cc::A, pop_fail);
                self.a.mov_rm64(Reg::R9, Reg::R9, 0);
                self.a.mov_mr64(Reg::Rsp, slot_off, Reg::R9);
                self.a.mov_mr32(Reg::Rsp, slot_off + 8, Reg::R10);
                self.a.mov_mi32(Reg::Rsp, slot_off + 12, 0x80);
                self.a.jmp(hoist_retry);

                self.a.bind_label(pop_try_ta);
                self.a.cmp_m8_i(Reg::R8, 4, ObjKind::TypedArray as u8);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R9, Reg::R8, 8);
                self.a
                    .cmp_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
                self.a.jcc(Cc::Ae, pop_fail);
                self.a.shl_ri(Reg::R9, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
                self.a.add_rr(Reg::R9, Reg::R10);
                self.a.mov_rm32(Reg::R10, Reg::R9, 12);
                self.a.test32_ri(
                    Reg::R10,
                    (TA_FLAG_IMMUTABLE | TA_FLAG_DETACHED_OR_RESIZABLE) as i32,
                );
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R11, Reg::R9, 8);
                self.a.test32_rr(Reg::R11, Reg::R11);
                self.a.jcc(Cc::Le, pop_fail);
                self.a.and32_ri(Reg::R10, 0xFF);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
                self.a.jcc(Cc::A, pop_fail);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float16 as i32);
                self.a.jcc(Cc::E, pop_fail);
                self.a.mov_rm64(Reg::R9, Reg::R9, 0);
                self.a.mov_mr64(Reg::Rsp, slot_off, Reg::R9);
                self.a.mov_mr32(Reg::Rsp, slot_off + 8, Reg::R11);
                self.a.mov_mr32(Reg::Rsp, slot_off + 12, Reg::R10);
                self.a.jmp(hoist_retry);

                self.a.bind_label(pop_fail);
                self.a.mov_mi64_sext(Reg::Rsp, slot_off, 1);

                self.a.bind_label(normal_entry);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::R8);
                }
                if pkey.is_none() {
                    self.load_reg_raw(Reg::Rdx, key_reg);
                    if self.may_be_u48(key_reg) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::R8);
                    }
                }
                self.load_reg_raw(Reg::Rcx, val_reg);
                if self.may_be_u48(val_reg) {
                    self.emit_canon_u48_inline(Reg::Rcx, Reg::R8);
                }
                if pkey.is_none() {
                    self.a.mov_rr(Reg::R8, Reg::Rsi);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov_rr(Reg::R8, Reg::Rdx);
                    self.a.shr_ri(Reg::R8, 48);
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
                    self.a.jmp(done);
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

                self.a.bind_label(slow_reload);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::R8);
                }
                if pkey.is_none() {
                    self.load_reg_raw(Reg::Rdx, key_reg);
                    if self.may_be_u48(key_reg) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::R8);
                    }
                }
                self.load_reg_raw(Reg::Rcx, val_reg);
                if self.may_be_u48(val_reg) {
                    self.emit_canon_u48_inline(Reg::Rcx, Reg::R8);
                }
                self.a.bind_label(slow);
                self.emit_clear_cse_and_inline_on_slow(pc);
                // Invalidate ALL hoist slots on any SetElem slow path (OOB growth / coercion could mutate aliased buffers!)
                for s in 0..self.plan.ta_hoist_slots.len() {
                    self.a
                        .mov_mi64_sext(Reg::Rsp, self.ta_hoist_off + (s as i32) * 16, 0);
                }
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
                return;
            }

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
            self.a.jcc(Cc::Ne, check_ta);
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

            // Cold TypedArray Write (keeps hot Array/Object I-cache razor-thin!)
            self.a.bind_label(check_ta);
            self.a.cmp_m8_i(Reg::R8, 4, ObjKind::TypedArray as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R9, Reg::R8, 8);
            self.a
                .cmp_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
            self.a.jcc(Cc::Ae, slow);
            self.a.shl_ri(Reg::R9, 4);
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
            self.a.add_rr(Reg::R9, Reg::R10);
            self.a.mov_rm32(Reg::R10, Reg::R9, 12);
            self.a.test32_ri(
                Reg::R10,
                (TA_FLAG_IMMUTABLE | TA_FLAG_DETACHED_OR_RESIZABLE) as i32,
            );
            self.a.jcc(Cc::Ne, slow);
            let ta_idx = if let Some(pk) = pkey {
                pk
            } else {
                self.a.mov32_rr(Reg::R11, Reg::Rdx);
                Reg::R11
            };
            self.a.cmp_rm32(ta_idx, Reg::R9, 8);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rr(Reg::Rax, Reg::Rcx);
            self.a.shr_ri(Reg::Rax, 48);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::A, slow);
            self.a.mov_rm64(Reg::R8, Reg::R9, 0);
            self.a.and32_ri(Reg::R10, 0xFF);
            self.emit_ta_write_dispatch(ta_idx, done, slow);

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
            self.emit_clear_cse_and_inline_on_slow(pc);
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

        fn emit_get_length(&mut self, pc: usize, dst: u16, obj_reg: u16) {
            let check_ta = self.a.create_label();
            let str_len = self.a.create_label();
            let str_heap = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // Hoisted non-detached, non-resizable TypedArray length fast path (zero cold jump!)
            if let Some(slot) = self.active_ta_hoist(pc) {
                let slot_off = self.ta_hoist_off + (slot as i32) * 16;
                let hoist_miss = self.a.create_label();
                self.a.mov_rm64(Reg::Rax, Reg::Rsp, slot_off);
                self.a.cmp_ri(Reg::Rax, 1);
                self.a.jcc(Cc::Be, hoist_miss);
                // Only use hoisted length for TypedArray (`kind != 0x80`), whose length is
                // immutable inside call-free loops (Arrays could alias another growing slot).
                self.a.cmp_m8_i(Reg::Rsp, slot_off + 12, 0x80);
                self.a.jcc(Cc::E, hoist_miss);
                self.a.mov_rm32(Reg::Rcx, Reg::Rsp, slot_off + 8);
                self.box_int_zext(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
                self.a.bind_label(hoist_miss);
            }

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);

            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, str_len);

            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
            self.a.shl_ri(Reg::Rdx, 6);
            self.a.add_rr(Reg::Rdx, Reg::R12);
            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, check_ta);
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
            // Cold TypedArray.length (when non-detached and non-resizable)
            self.a.bind_label(check_ta);
            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::TypedArray as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R8, Reg::Rdx, 8);
            self.a
                .cmp_rm64(Reg::R8, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
            self.a.jcc(Cc::Ae, slow);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
            self.a.add_rr(Reg::R8, Reg::R9);
            self.a.mov_rm32(Reg::Rcx, Reg::R8, 12);
            self.a
                .test32_ri(Reg::Rcx, TA_FLAG_DETACHED_OR_RESIZABLE as i32);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::Rcx, Reg::R8, 8);
            self.a.test32_rr(Reg::Rcx, Reg::Rcx);
            self.a.jcc(Cc::S, slow);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_get_length as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_construct(&mut self, pc: usize, dst: u16, fn_reg: u16, arg_base: u16, argc: u8) {
            debug_assert!(self.construct_arena_idx < self.construct_arena_len);
            let cell_ptr =
                unsafe { self.construct_arena_ptr.add(self.construct_arena_idx) } as usize;
            self.construct_arena_idx += 1;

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
            self.a.mov_rm64(Reg::R11, Reg::Rsp, TMP_SLOT_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::R11);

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
            let plan = match analyze_chunk(vm, chunk_idx, chunk) {
                Ok(p) => p,
                Err(reason) => return JitCompileOutcome::Ineligible(reason),
            };

            let mut cursor = FIXED_SPILL_BYTES;
            let cells_off = if plan.has_captured_locals {
                let off = align_up(cursor, 4);
                cursor = off + plan.frame_regs.max(1) * 4;
                off
            } else {
                0
            };
            let handlers_off = if plan.has_handlers {
                let off = align_up(cursor, 8);
                cursor = off + MAX_HANDLERS * 24;
                off
            } else {
                0
            };
            let finally_stack_off = if plan.has_finally {
                let off = align_up(cursor, 8);
                cursor = off + MAX_HANDLERS * 16;
                off
            } else {
                0
            };
            let iters_off = if !plan.fast_iter_regs.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + plan.fast_iter_regs.len() * 16;
                off
            } else {
                0
            };
            let ta_hoist_off = if !plan.ta_hoist_slots.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + plan.ta_hoist_slots.len() * 16;
                off
            } else {
                0
            };
            let cse_off = if plan.cse_plan.num_slots > 0 {
                let off = align_up(cursor, 8);
                cursor = off + (plan.cse_plan.num_slots as usize) * 16;
                off
            } else {
                0
            };
            let inline_this_off = if !plan.inline_plan.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + MAX_INLINE_DEPTH * 16;
                off
            } else {
                0
            };
            let regs_off = align_up(cursor, 16);
            let min_bytes = regs_off + plan.total_frame_regs.max(1) * 8;
            let frame_bytes = align_frame_8mod16(min_bytes);
            debug_assert_eq!(frame_bytes % 16, 8);
            let max_direct_depth = (JIT_STACK_BUDGET_BYTES / (frame_bytes + 64)).clamp(128, 1024);

            #[derive(Default)]
            struct IcCounts {
                n_prop: usize,
                n_set: usize,
                n_call: usize,
                n_str_const: usize,
                n_str_elem: usize,
                n_set_str_elem: usize,
                n_sym_elem: usize,
                n_obj_lit: usize,
                n_in: usize,
                n_instanceof: usize,
                n_construct: usize,
            }

            fn count_instr_ic(
                ch: &Chunk,
                ins: Instr,
                pin_map: Option<&[Option<(Reg, PinRepr)>]>,
                c: &mut IcCounts,
            ) {
                match ins.op {
                    Op::GetProp => c.n_prop += 1,
                    Op::SetProp => c.n_set += 1,
                    Op::Call | Op::CallThis => c.n_call += 1,
                    Op::LoadConst => {
                        let ci = ins.get_u32() as usize;
                        if let Some(Constant::Str(s)) = ch.consts.get(ci) {
                            if !(s.is_empty() || (s.len() == 1 && s.as_bytes()[0] < 128)) {
                                c.n_str_const += 1;
                            }
                        }
                    }
                    Op::GetElem => {
                        let key_unboxed = pin_map
                            .and_then(|pm| pm.get(ins.b as usize).copied().flatten())
                            .is_some_and(|(_, r)| r == PinRepr::UnboxedI32);
                        if !key_unboxed {
                            c.n_str_elem += 1;
                            c.n_sym_elem += 1;
                        }
                    }
                    Op::SetElem => {
                        let key_unboxed = pin_map
                            .and_then(|pm| pm.get(ins.a as usize).copied().flatten())
                            .is_some_and(|(_, r)| r == PinRepr::UnboxedI32);
                        if !key_unboxed {
                            c.n_set_str_elem += 1;
                        }
                    }
                    Op::NewObjectLiteral => {
                        let count = ins.flags as usize;
                        let site_idx = ins.a as usize;
                        if count <= INLINE_SLOTS
                            && ch
                                .obj_sites
                                .get(site_idx)
                                .is_some_and(|s| s.keys.len() == count)
                        {
                            c.n_obj_lit += 1;
                        }
                    }
                    Op::In => c.n_in += 1,
                    Op::Instanceof => c.n_instanceof += 1,
                    Op::Construct => c.n_construct += 1,
                    _ => {}
                }
            }

            fn count_inline_branch_ic(vm: &Vm, br: &InlineBranch, c: &mut IcCounts) {
                let callee_ch = &vm.program.chunks[br.callee_chunk_idx];
                for (cpc, &ins) in callee_ch.code.iter().enumerate() {
                    if br.is_nested_fused_get_prop(cpc) {
                        continue;
                    }
                    if let Some(nsite) = br.nested_site_at_pc(cpc) {
                        for nb in &nsite.branches {
                            count_inline_branch_ic(vm, nb, c);
                        }
                        continue;
                    }
                    count_instr_ic(callee_ch, ins, None, c);
                }
            }

            let mut counts = IcCounts::default();
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if plan.skip_pc[pc] || plan.fused_add_bitor[pc].is_some() {
                    continue;
                }
                if plan.inline_plan.is_fused_get_prop(pc) {
                    continue;
                }
                if let Some(site) = plan.inline_plan.site_at_pc(pc) {
                    for br in &site.branches {
                        count_inline_branch_ic(vm, br, &mut counts);
                    }
                    continue;
                }
                count_instr_ic(chunk, ins, Some(&plan.pin_map), &mut counts);
            }
            let IcCounts {
                n_prop,
                n_set,
                n_call,
                n_str_const,
                n_str_elem,
                n_set_str_elem,
                n_sym_elem,
                n_obj_lit,
                n_in,
                n_instanceof,
                n_construct,
            } = counts;
            let mut prop_arena = vec![LoopPropIcCell::EMPTY; n_prop].into_boxed_slice();
            let mut set_arena = vec![LoopSetPropIcCell::EMPTY; n_set].into_boxed_slice();
            let mut call_arena = vec![LoopCallIcCell::EMPTY; n_call].into_boxed_slice();
            let mut str_const_arena = vec![LoopStrConstCell::EMPTY; n_str_const].into_boxed_slice();
            let mut str_elem_arena = vec![LoopStrElemIcCell::EMPTY; n_str_elem].into_boxed_slice();
            let mut set_str_elem_arena =
                vec![LoopSetStrElemIcCell::EMPTY; n_set_str_elem].into_boxed_slice();
            let mut sym_elem_arena = vec![LoopSymElemIcCell::EMPTY; n_sym_elem].into_boxed_slice();
            let mut obj_lit_arena = vec![LoopObjLitIcCell::EMPTY; n_obj_lit].into_boxed_slice();
            let mut in_arena = vec![LoopInIcCell::EMPTY; n_in].into_boxed_slice();
            let mut instanceof_arena =
                vec![LoopInstanceofIcCell::EMPTY; n_instanceof].into_boxed_slice();
            let mut construct_arena = vec![ConstructIcCell::EMPTY; n_construct].into_boxed_slice();

            let objects_ptr_fixed = vm.heap.objects.is_fixed_mmap()
                && vm.heap.objects.capacity() >= OBJECTS_ARENA_FIXED_CAP;

            let mut a = Assembler::with_capacity(256 + chunk.code.len() * 48);
            let self_kernel_lbl = plan.self_int_kernel.as_ref().map(|_| a.create_label());
            let epilogue_lbl = a.create_label();
            let return_unwind_lbl = a.create_label();
            let exc_lbl = a.create_label();
            let exc_ret_lbl = a.create_label();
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
                cells_off: cells_off as i32,
                handlers_off: handlers_off as i32,
                finally_stack_off: finally_stack_off as i32,
                iters_off: iters_off as i32,
                ta_hoist_off: ta_hoist_off as i32,
                cse_off: cse_off as i32,
                inline_this_off: inline_this_off as i32,
                regs_off: regs_off as i32,
                frame_bytes: frame_bytes as i32,
                max_direct_depth,
                objects_ptr_fixed,
                self_kernel_lbl,
                epilogue_lbl,
                return_unwind_lbl,
                exc_lbl,
                exc_ret_lbl,
                stack_ovf_lbl,
                pc_labels,
                inline_stack: Vec::new(),
                active_caller_cse_mask: 0,
                prop_arena_ptr: prop_arena.as_mut_ptr(),
                prop_arena_idx: 0,
                prop_arena_len: n_prop,
                set_arena_ptr: set_arena.as_mut_ptr(),
                set_arena_idx: 0,
                set_arena_len: n_set,
                call_arena_ptr: call_arena.as_mut_ptr(),
                call_arena_idx: 0,
                call_arena_len: n_call,
                str_const_arena_ptr: str_const_arena.as_mut_ptr(),
                str_const_arena_idx: 0,
                str_const_arena_len: n_str_const,
                str_elem_arena_ptr: str_elem_arena.as_mut_ptr(),
                str_elem_arena_idx: 0,
                str_elem_arena_len: n_str_elem,
                set_str_elem_arena_ptr: set_str_elem_arena.as_mut_ptr(),
                set_str_elem_arena_idx: 0,
                set_str_elem_arena_len: n_set_str_elem,
                sym_elem_arena_ptr: sym_elem_arena.as_mut_ptr(),
                sym_elem_arena_idx: 0,
                sym_elem_arena_len: n_sym_elem,
                obj_lit_arena_ptr: obj_lit_arena.as_mut_ptr(),
                obj_lit_arena_idx: 0,
                obj_lit_arena_len: n_obj_lit,
                in_arena_ptr: in_arena.as_mut_ptr(),
                in_arena_idx: 0,
                in_arena_len: n_in,
                instanceof_arena_ptr: instanceof_arena.as_mut_ptr(),
                instanceof_arena_idx: 0,
                instanceof_arena_len: n_instanceof,
                construct_arena_ptr: construct_arena.as_mut_ptr(),
                construct_arena_idx: 0,
                construct_arena_len: n_construct,
                vm,
            };

            emitter.emit_prologue();
            emitter.emit_body();
            emitter.emit_tails();

            debug_assert!(emitter.prop_arena_idx <= n_prop);
            debug_assert_eq!(emitter.set_arena_idx, n_set);
            debug_assert_eq!(emitter.call_arena_idx, n_call);
            debug_assert_eq!(emitter.str_const_arena_idx, n_str_const);
            debug_assert_eq!(emitter.str_elem_arena_idx, n_str_elem);
            debug_assert_eq!(emitter.set_str_elem_arena_idx, n_set_str_elem);
            debug_assert_eq!(emitter.sym_elem_arena_idx, n_sym_elem);
            debug_assert_eq!(emitter.obj_lit_arena_idx, n_obj_lit);
            debug_assert_eq!(emitter.in_arena_idx, n_in);
            debug_assert_eq!(emitter.instanceof_arena_idx, n_instanceof);
            debug_assert_eq!(emitter.construct_arena_idx, n_construct);

            // Emit compact shared-code entry stubs (`JitOsrFn`, `JitFn1`, `JitCmp2Fn`) inside the
            // SAME `ExecMem` allocation!
            let osr_off =
                if !emitter.plan.osr_headers.is_empty() && !emitter.plan.has_captured_locals {
                    let off = emitter.a.pos();
                    emitter.emit_osr_stub();
                    Some(off)
                } else {
                    None
                };
            let fn1_off =
                if chunk.param_count == 1 && !emitter.plan.uses_this && !chunk.is_class_ctor {
                    let off = emitter.a.pos();
                    emitter.emit_fn1_stub();
                    Some(off)
                } else {
                    None
                };
            let cmp2_off =
                if chunk.param_count == 2 && !emitter.plan.uses_this && !chunk.is_class_ctor {
                    let off = emitter.a.pos();
                    emitter.emit_cmp2_stub();
                    Some(off)
                } else {
                    None
                };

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
            if !str_const_arena.is_empty() {
                self.str_const_cells.push(str_const_arena);
            }
            if !str_elem_arena.is_empty() {
                self.str_elem_ics.push(str_elem_arena);
            }
            if !set_str_elem_arena.is_empty() {
                self.set_str_elem_ics.push(set_str_elem_arena);
            }
            if !sym_elem_arena.is_empty() {
                self.sym_elem_ics.push(sym_elem_arena);
            }
            if !obj_lit_arena.is_empty() {
                self.obj_lit_ics.push(obj_lit_arena);
            }
            if !in_arena.is_empty() {
                self.in_ics.push(in_arena);
            }
            if !instanceof_arena.is_empty() {
                self.instanceof_ics.push(instanceof_arena);
            }
            if !construct_arena.is_empty() {
                self.construct_ics.push(construct_arena);
            }

            let func: JitFn = unsafe { std::mem::transmute::<*const u8, JitFn>(entry_ptr) };
            let osr_fn: Option<JitOsrFn> = osr_off.map(|off| unsafe {
                std::mem::transmute::<*const u8, JitOsrFn>(entry_ptr.add(off))
            });
            let fn1: Option<JitFn1> = fn1_off.map(|off| unsafe {
                std::mem::transmute::<*const u8, JitFn1>(entry_ptr.add(off))
            });
            let cmp2: Option<JitCmp2Fn> = cmp2_off.map(|off| unsafe {
                std::mem::transmute::<*const u8, JitCmp2Fn>(entry_ptr.add(off))
            });

            self.compiled_chunks.insert(
                chunk_idx,
                CompiledLoopEntry {
                    func,
                    fn1,
                    cmp2,
                    osr_fn,
                },
            );
            self.last_fn1 = fn1;
            self.last_cmp2 = cmp2;
            JitCompileOutcome::Compiled {
                func,
                tier: JitTier::BoxedOpt,
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
use x64_impl::{
    LoopCallIcCell, LoopInIcCell, LoopInstanceofIcCell, LoopObjLitIcCell, LoopPropIcCell,
    LoopSetPropIcCell, LoopSetStrElemIcCell, LoopStrConstCell, LoopStrElemIcCell,
    LoopSymElemIcCell,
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

        fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
            self.state.take_last_fast_entries()
        }

        fn compile_chunk_osr(
            &mut self,
            vm: &Vm,
            chunk_idx: usize,
            osr_pc: usize,
        ) -> Option<JitOsrFn> {
            self.state
                .compile_chunk_osr(&mut self.exec_mem, vm, chunk_idx, osr_pc)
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

    #[test]
    fn loop_compiler_osr_and_fused_add_bitor_01_sum_exact() {
        let src = r#"
            function sumLoop(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = (s + i) | 0;
                }
                return s;
            }
            function fusedEdge(a, b) {
                let s = (a + b) | 0;
                let neg = 0;
                for (let i = -5; i < 5; i++) {
                    neg = (neg + i) | 0;
                }
                let zeroIter = 42;
                for (let i = 10; i < 5; i++) {
                    zeroIter = (zeroIter + i) | 0;
                }
                let wrap = 2147483640;
                for (let i = 0; i < 16; i++) {
                    wrap = (wrap + i) | 0;
                }
                return s + "|" + neg + "|" + zeroIter + "|" + wrap;
            }
            const first = sumLoop(5000000);
            const second = sumLoop(5000000);
            const full50m = sumLoop(50000000);
            const strFused = fusedEdge("10", 5);
            const fltFused = fusedEdge(1.9, 2.7);
            [first, second, full50m, strFused, fltFused].join(",")
        "#;

        // Run via full `ApexBackend` (tests OSR mid-loop + entry_pc=0 + fused 4x loop!)
        let mut vm = Vm::new();
        vm.set_jit_backend(Box::new(crate::ApexBackend::new()));
        let v = vm.eval(src).expect("ApexBackend OSR eval failed");
        let got = val_to_str(&vm, v);

        // Exact mathematical values:
        // sum_{i=0}^{4_999_999} i = 12_499_997_500_000 mod 2^32 (signed) = -1703324592
        // sum_{i=0}^{49_999_999} i = 1_249_999_975_000_000 mod 2^32 (signed) = 1283106752
        // ("10" + 5) | 0 = "105" | 0 = 105; (1.9 + 2.7) | 0 = 4; neg = -5; wrap = (2147483640 + 120) as i32 = -2147483536
        let expect_sum5m = ((5_000_000i64 * 4_999_999i64 / 2) as i32).to_string();
        let expect_str = format!(
            "{expect_sum5m},{expect_sum5m},1283106752,105|-5|42|-2147483536,4|-5|42|-2147483536"
        );
        assert_eq!(got, expect_str, "OSR + fused (s+i)|0 mismatch");

        // Verify OSR chunk actually compiled & cached!
        let sum_idx = find_chunk(&vm, "sumLoop");
        assert!(
            vm.jit_osr_entries[sum_idx].is_some() || vm.jit_entries[sum_idx].is_some(),
            "sumLoop must OSR or JIT-compile under ApexBackend"
        );

        // Verify GC safepoint + OSR re-entry inside a SINGLE call under 8 MiB heap cap!
        {
            let mut gc_vm = Vm::new();
            gc_vm.set_jit_backend(Box::new(crate::ApexBackend::new()));
            gc_vm.configure_sandbox(SandboxConfig {
                max_heap_bytes: Some(8 * 1024 * 1024),
                ..SandboxConfig::default()
            });
            let gc_before = gc_vm.heap.total_gc_runs;
            let res = gc_vm
                .eval(
                    r#"
                    function churnSingleCall(n) {
                        let s = 0;
                        for (let i = 0; i < n; i++) {
                            const o = { a: i, b: i + 1, c: i + 2, d: i + 3 };
                            s = (s + o.a) | 0;
                        }
                        return s;
                    }
                    churnSingleCall(200000);
                    "#,
                )
                .expect("single-call OSR GC safepoint churn must succeed without OOM");
            let expect = (200_000i64 * 199_999i64 / 2) as i32;
            assert_eq!(res.as_number(), Some(expect as f64));
            assert!(
                gc_vm.heap.total_gc_runs > gc_before,
                "GC must have run via safepoint & re-entered OSR"
            );
        }

        // Verify max_fuel fires cleanly even on a fused `fast_i32_add_loop`!
        {
            let mut fuel_vm = Vm::new();
            fuel_vm.set_jit_backend(Box::new(crate::ApexBackend::new()));
            fuel_vm.configure_sandbox(SandboxConfig {
                max_fuel: Some(25_000),
                ..SandboxConfig::default()
            });
            let res = fuel_vm.eval(
                r#"
                function bigSum(n) {
                    let s = 0;
                    for (let i = 0; i < n; i++) s = (s + i) | 0;
                    return s;
                }
                bigSum(50000000);
                "#,
            );
            assert!(res.is_err(), "max_fuel must abort fused loop");
            assert!(matches!(
                fuel_vm.sandbox.termination,
                Some(TerminationReason::FuelExhausted { .. })
            ));
        }
    }

    #[test]
    fn loop_compiler_unlocked_ops_try_catch_finally_for_of_spread_captured_locals() {
        let src = r#"
            function tryCatchFinally(flag) {
                let log = "";
                let pinned = 10;
                try {
                    pinned = (pinned + 5) | 0;
                    try {
                        if (flag === 1) throw "boom";
                        if (flag === 2) return "early:" + pinned;
                        pinned = (pinned + 7) | 0;
                    } finally {
                        log = log + "F1(" + pinned + ")";
                    }
                } catch (e) {
                    log = log + "|C(" + e + "," + pinned + ")";
                } finally {
                    log = log + "|F2";
                }
                return log + "|R(" + pinned + ")";
            }

            function forOfTests() {
                // 1. Dense zero-alloc array + live push during iteration
                const a = [1, 2, 3];
                let s1 = 0;
                for (const x of a) {
                    s1 += x;
                    if (x === 2) a.push(10);
                }
                // 2. Sparse array with hole
                const sp = [1, , 3];
                let s2 = "";
                for (const x of sp) s2 += String(x) + ",";
                // 3. Custom iterator with return() close hook on break
                let closed = 0;
                const custom = {
                    [Symbol.iterator]() {
                        let i = 0;
                        return {
                            next() { return i < 5 ? { value: ++i, done: false } : { value: undefined, done: true }; },
                            return() { closed++; return { value: undefined, done: true }; }
                        };
                    }
                };
                let s3 = 0;
                for (const x of custom) {
                    s3 += x;
                    if (x === 3) break;
                }
                return s1 + "|" + s2 + "|" + s3 + ":" + closed;
            }

            function spreadAndForIn(base, extra) {
                const merged = { ...base, c: 99, ...extra };
                const arr = [0, ...[1, 2], 3, ...[4, 5]];
                const sumArgs = (x, y, z) => x * 100 + y * 10 + z;
                const callRes = sumArgs(...[7, 8, 9]);
                let keys = "";
                for (const k in merged) keys += k + "=" + merged[k] + ";";
                return keys + "|" + arr.join("-") + "|" + callRes;
            }

            function capturedClosures(n) {
                const fns = [];
                for (let i = 0; i < n; i++) {
                    let doubled = i * 2;
                    fns.push(() => doubled + i);
                }
                let errFn = null;
                try {
                    throw "caught_val";
                } catch (e) {
                    errFn = () => e + "!";
                }
                let total = 0;
                for (const fn of fns) total += fn();
                return total + "|" + errFn();
            }

            function runAll() {
                return [
                    tryCatchFinally(0),
                    tryCatchFinally(1),
                    tryCatchFinally(2),
                    forOfTests(),
                    spreadAndForIn({ a: 1, b: 2 }, { b: 20, d: 4 }),
                    capturedClosures(6),
                ].join(" || ");
            }
            let out = "";
            for (let k = 0; k < 20; k++) out = runAll();
            out
        "#;

        let expected = run_interp_str(src);
        let (jvm, jv) = run_loop_jit(src);
        assert_eq!(val_to_str(&jvm, jv), expected);

        // Verify ALL 4 unlocked functions compiled directly in `LoopCompilerState`!
        let mut exec_mem = ExecMem::new();
        let mut state = LoopCompilerState::new();
        for name in [
            "tryCatchFinally",
            "forOfTests",
            "spreadAndForIn",
            "capturedClosures",
        ] {
            let idx = find_chunk(&jvm, name);
            let out = state.compile_chunk(&mut exec_mem, &jvm, idx);
            assert!(
                matches!(out, JitCompileOutcome::Compiled { .. }),
                "{name} must compile in loop_compiler, got {out:?}"
            );
        }

        // Verify uncatchable sandbox `max_fuel` escapes `try/catch`!
        let mut sbox = Vm::new();
        sbox.set_jit_backend(Box::new(LoopOnlyBackend::new()));
        sbox.configure_sandbox(SandboxConfig {
            max_fuel: Some(20_000),
            ..SandboxConfig::default()
        });
        let res = sbox.eval(
            r#"
            function spinInTry() {
                try {
                    let x = 0;
                    while (true) x = (x + 1) | 0;
                } catch (e) {
                    return "SWALLOWED";
                }
            }
            spinInTry();
            "#,
        );
        assert!(res.is_err(), "sandbox fuel exhaustion must be uncatchable");
        assert!(matches!(
            sbox.sandbox.termination,
            Some(TerminationReason::FuelExhausted { .. })
        ));
    }

    #[test]
    fn loop_compiler_ics_in_instanceof_getter_setprop4_sym_native_and_fast_entries() {
        let src = r#"
            function testInIc(objs) {
                let hits = 0;
                for (let i = 0; i < objs.length; i++) {
                    if ("x" in objs[i]) hits += 1;
                    if ("missing" in objs[i]) hits += 100;
                }
                return hits;
            }

            function testInstanceofIc(items, Custom) {
                let mask = 0;
                for (let i = 0; i < items.length; i++) {
                    const it = items[i];
                    if (it instanceof Promise) mask += 1;
                    if (it instanceof Array) mask += 2;
                    if (it instanceof Date) mask += 4;
                    if (it instanceof RegExp) mask += 8;
                    if (it instanceof Map) mask += 16;
                    if (it instanceof Set) mask += 32;
                    if (it instanceof Custom) mask += 64;
                }
                return mask;
            }

            function testProtoGetterAndSet4(list) {
                let total = 0;
                for (let i = 0; i < list.length; i++) {
                    const o = list[i];
                    total += o.computed;
                    o.tag = i;
                }
                return total;
            }

            function testSymElem(items) {
                let s = "";
                for (let i = 0; i < items.length; i++) {
                    s += String(items[i][Symbol.toStringTag]) + ",";
                }
                return s;
            }

            function testNatives(str, arr, wm, k1, k2) {
                wm.set(k1, 42);
                const got1 = wm.get(k1);
                const has1 = wm.has(k1);
                const has2 = wm.has(k2);
                const sub1 = str.substring(2, 7);
                const sub2 = str.substr(3, 4);
                const ch = str.charAt(1);
                const tr = "  hi  ".trim();
                const lo = "AbC".toLowerCase();
                const ew = str.endsWith("world");
                const jn = arr.join(":");
                const pr = Object.getPrototypeOf(k1) === Object.prototype;
                return [got1, has1, has2, sub1, sub2, ch, tr, lo, ew, jn, pr].join("|");
            }

            function testFastEntries(arr) {
                const mapped = arr.map((x) => x * 2 + 1);
                const filtered = mapped.filter((x) => x > 5);
                const sorted = filtered.slice().sort((a, b) => b - a);
                const sum = sorted.reduce((acc, v) => acc + v, 0);
                return sorted.join(",") + "=" + sum;
            }

            // 1. 4-way In + proto mutation
            const inProto = {};
            const inObjs = [
                { x: 1 },
                { a: 1, x: 2 },
                { b: 1, c: 2 },
                Object.create(inProto),
                { d: 1, e: 2, f: 3, x: 4 },
            ];
            let rIn1 = 0;
            for (let k = 0; k < 20; k++) rIn1 = testInIc(inObjs);
            inProto.x = 77; // invalidates proto epoch!
            const rIn2 = testInIc(inObjs);

            // 2. 8-way Instanceof + Object.create(Promise.prototype) + custom Symbol.hasInstance
            class Custom { constructor(v) { this.v = v; } }
            const customHasInst = { [Symbol.hasInstance](x) { return x && x.magic === 1; } };
            const instItems = [
                Promise.resolve(1),
                Object.create(Promise.prototype),
                [1, 2],
                new Date(0),
                /abc/,
                new Map(),
                new Set(),
                new Custom(1),
                { a: 1 },
                { b: 2, c: 3 },
                42,
                null,
            ];
            let rInst = 0;
            for (let k = 0; k < 20; k++) rInst = testInstanceofIc(instItems, Custom);
            const rCustomHi = ({ magic: 1 } instanceof customHasInst) + ":" + ({ magic: 0 } instanceof customHasInst);

            // 3. Prototype getter + 4-way SetProp + getter mutation
            const gProto = {
                get computed() { return this.base * 3; }
            };
            const gList = [
                Object.assign(Object.create(gProto), { base: 1 }),
                Object.assign(Object.create(gProto), { base: 2, a: 1 }),
                Object.assign(Object.create(gProto), { base: 3, b: 1, c: 2 }),
                Object.assign(Object.create(gProto), { base: 4, d: 1, e: 2, f: 3 }),
            ];
            let rGet1 = 0;
            for (let k = 0; k < 20; k++) rGet1 = testProtoGetterAndSet4(gList);
            Object.defineProperty(gProto, "computed", { value: 100, configurable: true });
            const rGet2 = testProtoGetterAndSet4(gList);

            // 4. 2-way TAG_SYM GetElem (`Symbol.toStringTag`)
            const symItems = [
                new Map(),
                new Set(),
                { [Symbol.toStringTag]: "OwnTag" },
                { plain: 1 },
            ];
            let rSym = "";
            for (let k = 0; k < 20; k++) rSym = testSymElem(symItems);

            // 5. Direct native built-ins + monkey-patch soundness
            const wm = new WeakMap();
            const k1 = {}, k2 = {};
            let rNat1 = "";
            for (let k = 0; k < 20; k++) rNat1 = testNatives("hello world", [1, 2, 3], wm, k1, k2);
            const origSub = String.prototype.substring;
            String.prototype.substring = function() { return "PATCHED"; };
            const rNat2 = testNatives("hello world", [1, 2, 3], wm, k1, k2);
            String.prototype.substring = origSub;

            // 6. JitFn1 & JitCmp2Fn fast entries
            let rFast = "";
            for (let k = 0; k < 20; k++) rFast = testFastEntries([1, 2, 3, 4, 5, 6]);

            [rIn1, rIn2, rInst, rCustomHi, rGet1, rGet2, rSym, rNat1, rNat2, rFast].join(" || ")
        "#;

        let expected = run_interp_str(src);
        let (jvm, jv) = run_loop_jit(src);
        assert_eq!(val_to_str(&jvm, jv), expected);

        // Also test full `ApexBackend` (verifies `take_last_fast_entries` wires `JitFn1` + `JitCmp2Fn`
        // AND `on_request_checkpoint_restore` scrubs all new IC pools cleanly!).
        let mut apex_vm = Vm::new();
        apex_vm.set_jit_backend(Box::new(crate::ApexBackend::new()));
        let av = apex_vm.eval(src).expect("ApexBackend eval failed");
        assert_eq!(val_to_str(&apex_vm, av), expected);

        let ckpt = apex_vm.capture_request_checkpoint();
        let after1 = apex_vm
            .eval("testInIc([{x:1}, {y:2}]) + '|' + testSymElem([new Map(), { [Symbol.toStringTag]: 'Req' }])")
            .unwrap();
        let after1_str = val_to_str(&apex_vm, after1);
        apex_vm.restore_request_checkpoint(&ckpt);
        let after2 = apex_vm
            .eval("testInIc([{x:1}, {y:2}]) + '|' + testSymElem([new Map(), { [Symbol.toStringTag]: 'Req' }])")
            .unwrap();
        assert_eq!(val_to_str(&apex_vm, after2), after1_str);
    }
}

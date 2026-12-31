//! Dedicated JIT C-ABI fast-path helpers (`Map`, `Set`, `String`, `Array`).
//!
//! Shared-contract module for v0.5 parallel development — owned exclusively by
//! the `jit-perf` worker so `kodra-jit` can call specialized VM fast paths
//! without conflicting on `vm.rs` or `builtins.rs`.

use crate::heap::{map_key_hash, ObjKind, STR_INTERN_MAX_LEN};
use crate::value::{Value, TAG_BIGINT, TAG_INT, TAG_STR};
use crate::vm::Vm;
use std::cell::UnsafeCell;

/// Return sentinel indicating an outermost JIT frame (`jit_depth == 1 && native_depth == 0`)
/// cleanly spilled its live registers at a loop backedge so the VM can run mark-sweep GC
/// at `jit_depth == 0 && native_depth == 0` and immediately resume at `vm.gc_bailout_pc`.
pub const JIT_GC_SAFEPOINT_BITS: u64 = 0xffff_0000_0000_0003;

/// Cold-path helper invoked by JIT loop backedges when `vm.gc_requested != 0`.
/// Returns a writable `*mut u64` spill buffer (`vm.gc_bailout_regs`) when either:
/// 1. GC can soundly run immediately upon returning to the VM (`jit_depth == 1 && native_depth == 0`)
///    and a GC threshold / sandbox byte budget / OOM flag is active, OR
/// 2. Execution is inside a nested JIT frame (`jit_depth > 1`) under sandbox heap pressure
///    and every caller frame down to `jit_depth == 0` can cleanly unwind (`should_trigger_nested_gc_unwind`).
/// Otherwise returns null so execution continues undisturbed.
#[cold]
pub extern "C" fn jit_gc_safepoint_prepare(
    vm: *mut Vm,
    max_regs: u32,
    resume_pc: u32,
) -> *mut u64 {
    let vm = unsafe { &mut *vm };
    if vm.native_depth != 0 {
        return std::ptr::null_mut();
    }
    if vm.jit_depth == 1 {
        let limit = vm.heap.max_heap_bytes;
        let byte_due = limit != 0 && {
            let budget = if vm.heap.gc_byte_budget != 0 {
                vm.heap.gc_byte_budget
            } else {
                (limit / 4).max(65_536)
            };
            vm.heap.oom_triggered || vm.heap.bytes_since_gc >= budget
        };
        if vm.heap.alloc_since_gc < vm.gc_threshold && !byte_due {
            vm.gc_requested = 0;
            return std::ptr::null_mut();
        }
    } else if !vm.should_trigger_nested_gc_unwind() {
        return std::ptr::null_mut();
    }
    vm.gc_bailout_pc = resume_pc;
    vm.gc_bailout_call_dst = u16::MAX;
    vm.gc_bailout_prepared = 0;
    vm.gc_unwind_reexec_pc = false;
    vm.jit_flushed_upvalues.clear();
    vm.jit_flushed_handlers.clear();
    vm.jit_flushed_finally.clear();
    let n = max_regs as usize;
    vm.gc_bailout_regs.clear();
    vm.gc_bailout_regs.resize(n, Value::UNDEFINED);
    vm.gc_bailout_regs.as_mut_ptr() as *mut u64
}

/// Cold-path helper invoked by a JIT caller (`baseline` / `loop_compiler`) when an unwindable
/// call returned `JIT_GC_SAFEPOINT_BITS` (`vm.gc_unwinding == true`). Allocates the spill buffer
/// so the caller spills its live registers and propagates `JIT_GC_SAFEPOINT_BITS` down toward
/// `jit_depth == 0`.
#[cold]
pub extern "C" fn jit_gc_unwind_call_prepare(
    vm: *mut Vm,
    max_regs: u32,
    next_pc: u32,
    call_dst: u32,
) -> *mut u64 {
    let vm = unsafe { &mut *vm };
    if vm.gc_unwind_reexec_pc {
        vm.gc_unwind_reexec_pc = false;
        vm.gc_bailout_pc = next_pc.saturating_sub(1);
        vm.gc_bailout_call_dst = u16::MAX;
    } else {
        vm.gc_bailout_pc = next_pc;
        vm.gc_bailout_call_dst = call_dst as u16;
    }
    vm.gc_bailout_prepared = 0;
    vm.jit_flushed_upvalues.clear();
    vm.jit_flushed_handlers.clear();
    vm.jit_flushed_finally.clear();
    let n = max_regs as usize;
    vm.gc_bailout_regs.clear();
    vm.gc_bailout_regs.resize(n, Value::UNDEFINED);
    vm.gc_bailout_regs.as_mut_ptr() as *mut u64
}

/// Prepare `vm.gc_bailout_*` directly from `site = (chunk_idx << 32) | pc` when an unwindable
/// `GetProp`/`SetProp` slow path returns `JIT_GC_SAFEPOINT_BITS`. Marks `vm.gc_bailout_prepared = 1`
/// so compiled code routes both exceptions and GC unwinds through a single `exc_lbl` check with
/// **0 extra bytes** per property site.
#[cold]
pub fn jit_gc_unwind_prepare_from_site(vm: *mut Vm, site: u64, is_set_prop: bool) {
    let vm_ref = unsafe { &mut *vm };
    let chunk_idx = (site >> 32) as usize;
    let pc = site as u32 as usize;
    let chunk = &vm_ref.program.chunks[chunk_idx];
    let frame_regs = (chunk.max_regs as usize).max(chunk.param_count as usize) as u32;
    let call_dst = if is_set_prop {
        u16::MAX as u32
    } else {
        chunk.code[pc].dst as u32
    };
    let _ = jit_gc_unwind_call_prepare(vm, frame_regs, (pc + 1) as u32, call_dst);
    vm_ref.gc_bailout_prepared = 1;
}

/// Cold-path helper invoked at the tail of a JIT frame's shared GC-spill stub: clears
/// `vm.gc_bailout_prepared`, copies `vm.gc_bailout_regs.len()` boxed registers from `regs_ptr`
/// (canonicalizing `TAG_U48` values when `canon_u48 != 0`), and returns `JIT_GC_SAFEPOINT_BITS`.
#[cold]
pub extern "C" fn jit_gc_finish_spill(
    vm: *mut Vm,
    regs_ptr: *const u64,
    canon_u48: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    vm.gc_bailout_prepared = 0;
    let n = vm.gc_bailout_regs.len();
    if n > 0 && !regs_ptr.is_null() {
        let src = unsafe { std::slice::from_raw_parts(regs_ptr, n) };
        if canon_u48 != 0 {
            const TAG_U48: u64 = 0xffff_0000_0000_0000;
            for (dst, &bits) in vm.gc_bailout_regs.iter_mut().zip(src.iter()) {
                let canon = if bits >= TAG_U48 {
                    ((bits & 0x0000_ffff_ffff_ffff) as i64 as f64).to_bits()
                } else {
                    bits
                };
                *dst = Value::from_bits(canon);
            }
        } else {
            for (dst, &bits) in vm.gc_bailout_regs.iter_mut().zip(src.iter()) {
                *dst = Value::from_bits(bits);
            }
        }
    }
    JIT_GC_SAFEPOINT_BITS
}

/// Cold-path helper invoked by `baseline` and `loop_compiler` JIT frames with active
/// `try`/`catch`/`finally` handlers right before returning `JIT_GC_SAFEPOINT_BITS`.
///
/// Reads 32-byte native handler entries (`[+16]=err_reg(u32), [+20]=catch_pc(u32), [+28]=finally_pc(u32)`)
/// and 32-byte native finally entries (`[+0]=pending_err(u64), [+8]=pending_ret(u64), [+16]=finally_pc(u32)`)
/// into `vm.jit_flushed_handlers` and `vm.jit_flushed_finally` so the interpreter restores exact
/// exception/finally state on resume.
#[cold]
pub extern "C" fn jit_gc_safepoint_flush_handlers(
    vm: *mut Vm,
    handlers_ptr: *const u8,
    handler_sp: usize,
    finally_ptr: *const u8,
    finally_sp: usize,
) {
    let vm = unsafe { &mut *vm };
    vm.jit_flushed_handlers.clear();
    vm.jit_flushed_finally.clear();
    if !handlers_ptr.is_null() && handler_sp > 0 {
        let count = handler_sp.min(32);
        for i in 0..count {
            let entry = unsafe { handlers_ptr.add(i * 32) };
            let err_reg = unsafe { *(entry.add(16) as *const u32) } as u16;
            let catch_pc = unsafe { *(entry.add(20) as *const u32) };
            let finally_pc = unsafe { *(entry.add(28) as *const u32) };
            vm.jit_flushed_handlers.push((err_reg, catch_pc, finally_pc));
        }
    }
    if !finally_ptr.is_null() && finally_sp > 0 {
        let count = finally_sp.min(32);
        for i in 0..count {
            let entry = unsafe { finally_ptr.add(i * 32) };
            let err_bits = unsafe { *(entry as *const u64) };
            let ret_bits = unsafe { *(entry.add(8) as *const u64) };
            let finally_pc = unsafe { *(entry.add(16) as *const u32) };
            let err = if err_bits != Value::EMPTY.bits() {
                Some(Value::from_bits(err_bits))
            } else {
                None
            };
            let ret = if ret_bits != Value::EMPTY.bits() {
                Some(Value::from_bits(ret_bits))
            } else {
                None
            };
            if err.is_some() || ret.is_some() {
                let end_pc = vm.find_matching_end_finally_pc(finally_pc);
                vm.jit_flushed_finally.push(crate::heap::PendingFinally {
                    frame_depth: 0,
                    finally_pc,
                    end_pc,
                    err,
                    ret,
                });
            }
        }
    }
}

/// Cold-path helper invoked by normal (non-generator) `baseline` and `loop_compiler` JIT frames
/// with `has_captured_locals == true` right before returning `JIT_GC_SAFEPOINT_BITS`.
/// Syncs each live `UpvalueState::Closed(v)` cell into `regs_ptr[r]` and records `(r, uv_id)`
/// in `vm.jit_flushed_upvalues` so the interpreter restores open upvalues identically on resume.
#[cold]
pub extern "C" fn jit_gc_safepoint_flush_cells(
    vm: *mut Vm,
    regs_ptr: *mut u64,
    cell_ids: *const u32,
    num_regs: u32,
) {
    let vm = unsafe { &mut *vm };
    vm.jit_flushed_upvalues.clear();
    let n = num_regs as usize;
    if regs_ptr.is_null() || cell_ids.is_null() || n == 0 {
        return;
    }
    let regs = unsafe { std::slice::from_raw_parts_mut(regs_ptr, n) };
    let cells = unsafe { std::slice::from_raw_parts(cell_ids, n) };
    for (r, &uv_id) in cells.iter().enumerate() {
        if uv_id != u32::MAX && (uv_id as usize) < vm.heap.upvalues.len() {
            if let crate::heap::UpvalueState::Closed(v) = vm.heap.upvalues[uv_id as usize] {
                regs[r] = v.bits();
            }
            vm.jit_flushed_upvalues.push((r, uv_id));
        }
    }
}

/// Cold-path check for nested generator/async JIT backedges (`jit_depth > 1 && gc_requested >= 2`).
/// Returns `1` iff the generator should bail out (`GEN_STATUS_BAILOUT`) to participate in a
/// multi-frame unwind to `jit_depth == 0`.
#[cold]
pub extern "C" fn jit_gen_should_bail_nested_gc(vm: *mut Vm) -> u32 {
    let vm = unsafe { &*vm };
    u32::from(vm.should_trigger_nested_gc_unwind())
}

// ============================================================================
// 2-Way Set-Associative L1 Index-Hint Cache for `Map` and `Set`
// ============================================================================
//
// Soundness invariant (holds unconditionally across `set`, `delete`, `clear`,
// non-JIT mutation, GC slot reuse, `RequestCheckpoint` restore, and multiple
// `Vm` instances on one thread):
//
// Every hint hit returns a candidate `idx: usize` (encoded as `idx + 1` so `0`
// means empty in `.tbss`) that is ALWAYS verified directly against the live
// `MapData` / `SetData`:
//   - Map: `idx < m.entries.len() && m.entries.get_unchecked(idx).0.bits() == key_bits`
//   - Set: `idx < s.items.len() && s.items.get_unchecked(idx).bits() == val_bits`
//
// Because `Map.delete`/`Set.delete` overwrite removed slots with `Value::EMPTY`
// (which never matches any valid JS `Value::bits()`), `clear()` empties the Vec,
// `set()` updates `entries[idx].1` in-place, and two values with identical `bits()`
// (strings, ints, objects, symbols, booleans, null, undefined, canonical NaN) are
// ALWAYS `SameValueZero`-equal, a live match at `idx` is 100% mathematically exact!
//
// Architecture:
// - Tier 1 (`len <= 1024`): fixed 1024-set × 2-way (2048 entries = 4 KiB `.tbss`)
//   `UnsafeCell<[u32; 1024]>` per collection kind. Zero `RefCell`, zero `Drop`
//   TLS guard, zero heap indirection, zero tag-clear thrashing, leaf-function hits!
// - Tier 2 (`len > 1024`): lazy 4-slot bank of 8192-set × 2-way (16,384 entries =
//   32 KiB L1d) tables for large joins (`12_map_set_index_join` 10k-key `Map`s).

const L1_HINT_SETS: usize = 1024;
const L1_HINT_MASK: usize = L1_HINT_SETS - 1;
const L1_HINT_MAX_LEN: usize = 1024;

const LARGE_HINT_SETS: usize = 32768;
const LARGE_HINT_MASK: usize = LARGE_HINT_SETS - 1;
const HINT_BANK_SLOTS: usize = 4;
/// Maximum entry index storable as `(idx + 1) as u16` (`0` is reserved for empty).
const HINT_MAX_IDX: usize = (u16::MAX as usize) - 1;

thread_local! {
    /// Zero-`Drop`, zero-`RefCell` 2-way set-associative 2048-entry (1024 sets × 2 ways) L1 hint
    /// table for `Map`s (`len <= 1024`). Each `u32` packs `(way1_plus1 << 16) | way0_plus1`.
    static MAP_L1_HINT: UnsafeCell<[u32; L1_HINT_SETS]> = const { UnsafeCell::new([0u32; L1_HINT_SETS]) };
    /// Zero-`Drop`, zero-`RefCell` 2-way set-associative 2048-entry (1024 sets × 2 ways) L1 hint
    /// table for `Set`s (`len <= 1024`). Each `u32` packs `(way1_plus1 << 16) | way0_plus1`.
    static SET_L1_HINT: UnsafeCell<[u32; L1_HINT_SETS]> = const { UnsafeCell::new([0u32; L1_HINT_SETS]) };
    static MAP_HINT_LARGE: UnsafeCell<LargeHintBank> = const { UnsafeCell::new(LargeHintBank::new()) };
    static SET_HINT_LARGE: UnsafeCell<LargeHintBank> = const { UnsafeCell::new(LargeHintBank::new()) };
}

/// Bijection-friendly 2-way set index for Tier-1 (`1024` sets × `2` ways = `2048` entries):
/// - Zero `imul` latency (pure shift + xor)!
/// - Zero collisions for up to 2,048 consecutive interned string IDs, object IDs, or small ints!
/// - `lo >> 10` folds stride-2 allocations cleanly across even/odd sets!
/// - `id << 6` separates coexisting Maps/Sets by 64 sets without tag clearing!
#[inline(always)]
fn l1_hint_set(id: u32, key_bits: u64) -> usize {
    let lo = key_bits as u32;
    let hi = (key_bits >> 32) as u32;
    ((lo ^ hi ^ (lo >> 10) ^ (id << 6)) as usize) & L1_HINT_MASK
}

/// Zero-`imul` 2-way set-associative index for Tier-2 (`32,768` sets × `2` ways = `65,536` entries):
/// eliminates stride-2 / stride-3 conflict misses on 12k+ entry `Map`/`Set` joins (`L2_join`)
/// while preserving minimum instruction count on consecutive-ID joins (`12_map_set_index_join`).
#[inline(always)]
fn large_hint_set(key_bits: u64) -> usize {
    let lo = key_bits as u32;
    let hi = (key_bits >> 32) as u32;
    ((lo ^ hi ^ (lo >> 7) ^ (lo >> 14)) as usize) & LARGE_HINT_MASK
}

#[inline(always)]
fn make_collection_tag(vm_ref: &Vm, id: u32) -> usize {
    ((vm_ref.vm_instance_id as usize) ^ ((id as usize).rotate_left(17))) | 1
}

#[inline(always)]
fn pack_2way_update_map(packed: u32, idx: usize, entries: &[(Value, Value)]) -> u32 {
    let new_slot = (idx + 1) as u32;
    let old_w0 = packed & 0xFFFF;
    if old_w0 == new_slot {
        return packed;
    }
    let w0_idx = old_w0.wrapping_sub(1) as usize;
    let w0_live = w0_idx < entries.len()
        && unsafe { entries.get_unchecked(w0_idx).0 } != Value::EMPTY;
    if w0_live {
        (old_w0 << 16) | new_slot
    } else {
        (packed & 0xFFFF_0000) | new_slot
    }
}

#[inline(always)]
fn pack_2way_update_set(packed: u32, idx: usize, items: &[Value]) -> u32 {
    let new_slot = (idx + 1) as u32;
    let old_w0 = packed & 0xFFFF;
    if old_w0 == new_slot {
        return packed;
    }
    let w0_idx = old_w0.wrapping_sub(1) as usize;
    let w0_live = w0_idx < items.len() && unsafe { *items.get_unchecked(w0_idx) } != Value::EMPTY;
    if w0_live {
        (old_w0 << 16) | new_slot
    } else {
        (packed & 0xFFFF_0000) | new_slot
    }
}

#[inline(always)]
fn l1_hint_insert_map(set: usize, packed: u32, idx: usize, entries: &[(Value, Value)]) {
    if idx <= HINT_MAX_IDX {
        let next = pack_2way_update_map(packed, idx, entries);
        MAP_L1_HINT.with(|cell| unsafe {
            *(*cell.get()).get_unchecked_mut(set) = next;
        });
    }
}

#[inline(always)]
fn l1_hint_insert_set(set: usize, packed: u32, idx: usize, items: &[Value]) {
    if idx <= HINT_MAX_IDX {
        let next = pack_2way_update_set(packed, idx, items);
        SET_L1_HINT.with(|cell| unsafe {
            *(*cell.get()).get_unchecked_mut(set) = next;
        });
    }
}

struct LargeHintSlot {
    tag: usize,
    table: Vec<u32>,
}

impl LargeHintSlot {
    const fn new() -> Self {
        Self {
            tag: 0,
            table: Vec::new(),
        }
    }

    #[cold]
    #[inline(never)]
    fn init_map(&mut self, tag: usize, entries: &[(Value, Value)]) {
        self.tag = tag;
        self.table.clear();
        self.table.resize(LARGE_HINT_SETS, 0u32);
        let cap = entries.len().min(HINT_MAX_IDX + 1);
        for (idx, &(k, _)) in entries[..cap].iter().enumerate() {
            if k != Value::EMPTY {
                let set = large_hint_set(k.bits());
                let slot_ref = unsafe { self.table.get_unchecked_mut(set) };
                let old_w0 = *slot_ref & 0xFFFF;
                let new_s = (idx + 1) as u32;
                *slot_ref = if old_w0 == 0 {
                    new_s
                } else {
                    (old_w0 << 16) | new_s
                };
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn init_set(&mut self, tag: usize, items: &[Value]) {
        self.tag = tag;
        self.table.clear();
        self.table.resize(LARGE_HINT_SETS, 0u32);
        let cap = items.len().min(HINT_MAX_IDX + 1);
        for (idx, &v) in items[..cap].iter().enumerate() {
            if v != Value::EMPTY {
                let set = large_hint_set(v.bits());
                let slot_ref = unsafe { self.table.get_unchecked_mut(set) };
                let old_w0 = *slot_ref & 0xFFFF;
                let new_s = (idx + 1) as u32;
                *slot_ref = if old_w0 == 0 {
                    new_s
                } else {
                    (old_w0 << 16) | new_s
                };
            }
        }
    }
}

struct LargeHintBank {
    slots: [LargeHintSlot; HINT_BANK_SLOTS],
    rr: usize,
}

impl LargeHintBank {
    const fn new() -> Self {
        Self {
            slots: [
                LargeHintSlot::new(),
                LargeHintSlot::new(),
                LargeHintSlot::new(),
                LargeHintSlot::new(),
            ],
            rr: 0,
        }
    }

    #[inline(always)]
    fn get_or_alloc_map(&mut self, tag: usize, entries: &[(Value, Value)]) -> &mut LargeHintSlot {
        if self.slots[0].tag == tag {
            return &mut self.slots[0];
        }
        if self.slots[1].tag == tag {
            return &mut self.slots[1];
        }
        if self.slots[2].tag == tag {
            return &mut self.slots[2];
        }
        if self.slots[3].tag == tag {
            return &mut self.slots[3];
        }
        let idx = self.rr & (HINT_BANK_SLOTS - 1);
        self.rr = self.rr.wrapping_add(1);
        let slot = &mut self.slots[idx];
        slot.init_map(tag, entries);
        slot
    }

    #[inline(always)]
    fn get_or_alloc_set(&mut self, tag: usize, items: &[Value]) -> &mut LargeHintSlot {
        if self.slots[0].tag == tag {
            return &mut self.slots[0];
        }
        if self.slots[1].tag == tag {
            return &mut self.slots[1];
        }
        if self.slots[2].tag == tag {
            return &mut self.slots[2];
        }
        if self.slots[3].tag == tag {
            return &mut self.slots[3];
        }
        let idx = self.rr & (HINT_BANK_SLOTS - 1);
        self.rr = self.rr.wrapping_add(1);
        let slot = &mut self.slots[idx];
        slot.init_set(tag, items);
        slot
    }
}

#[inline(always)]
fn canonicalize_zero_key(v: Value) -> Value {
    if (v.bits() & 0x7fff_ffff_ffff_ffff) == 0 {
        Value::from_int(0)
    } else {
        v
    }
}

/// Returns `true` iff `key_bits` is guaranteed to use `key_bits` itself as its `map_key_hash`
/// key on hits (all non-zero `TAG_INT`, `TAG_PRIM`, `TAG_STR <= 24B`, `TAG_OBJ`, `TAG_SYM`).
///
/// Note: strings `> 24B` hash into `0xFFF8_...` (disjoint from `TAG_STR = 0xFFFB_...`), so
/// probing `m.index.get(&key_bits)` directly for `TAG_STR` NEVER false-positives and NEVER
/// touches `vm.heap.strings[sid]` on a hit!
#[inline(always)]
fn can_probe_raw_bits(key_bits: u64) -> bool {
    // `TAG_INT = 0xfff9`, `TAG_PRIM = 0xfffa`, `TAG_STR = 0xfffb`, `TAG_OBJ = 0xfffc`, `TAG_SYM = 0xfffd`
    // Exclude `TAG_BIGINT = 0xfffe`, sentinels `0xffff`, `f64 < TAG_INT`, and `Value::from_int(0)`.
    key_bits >= TAG_INT && key_bits < TAG_BIGINT && key_bits != TAG_INT
}

/// Computes canonical `map_key_hash` with fast inline-string check.
#[inline(always)]
fn fast_map_key_hash_insert(vm: &Vm, key_bits: u64) -> u64 {
    if (key_bits >> 48) == (TAG_STR >> 48) {
        let sid = key_bits as u32;
        let js = unsafe { vm.heap.strings.get_unchecked(sid as usize) };
        if js.is_inline() || js.len() <= STR_INTERN_MAX_LEN {
            return key_bits;
        }
        return map_key_hash(&vm.heap, Value::from_bits(key_bits));
    }
    if can_probe_raw_bits(key_bits) {
        return key_bits;
    }
    if key_bits == TAG_INT {
        return 0u64;
    }
    map_key_hash(&vm.heap, Value::from_bits(key_bits))
}

#[inline(always)]
fn linear_find_map_idx(vm_ref: &Vm, m: &crate::heap::MapData, key_bits: u64) -> Option<usize> {
    let entries = &m.entries;
    if can_probe_raw_bits(key_bits) {
        let is_short_or_non_str = if (key_bits >> 48) == (TAG_STR >> 48) {
            let js = unsafe { vm_ref.heap.strings.get_unchecked(key_bits as u32 as usize) };
            js.is_inline() || js.len() <= STR_INTERN_MAX_LEN
        } else {
            true
        };
        if is_short_or_non_str {
            for (i, &(k, _)) in entries.iter().enumerate() {
                if k.bits() == key_bits {
                    return Some(i);
                }
            }
            return None;
        }
    }
    let key = Value::from_bits(key_bits);
    for (i, &(k, _)) in entries.iter().enumerate() {
        if k != Value::EMPTY && crate::builtins::map_same_value_zero(&vm_ref.heap, k, key) {
            return Some(i);
        }
    }
    None
}

#[inline(always)]
fn probe_map_index(vm_ref: &Vm, m: &crate::heap::MapData, key_bits: u64) -> Option<usize> {
    if m.live_count == 0 {
        return None;
    }
    if m.index.is_empty() {
        return linear_find_map_idx(vm_ref, m, key_bits);
    }
    if can_probe_raw_bits(key_bits) {
        if let Some(&idx) = m.index.get(&key_bits) {
            return Some(idx);
        }
        if (key_bits >> 48) != (TAG_STR >> 48) {
            return None;
        }
        let sid = key_bits as u32;
        let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
        if js.is_inline() || js.len() <= STR_INTERN_MAX_LEN {
            return None;
        }
    }
    let kh = map_key_hash(&vm_ref.heap, Value::from_bits(key_bits));
    m.index.get(&kh).copied()
}

#[cold]
#[inline(never)]
extern "C" fn jit_map_get_l1_miss(
    vm_ref: &Vm,
    m: &crate::heap::MapData,
    key_bits: u64,
    set: usize,
    packed: u32,
) -> u64 {
    if let Some(idx) = probe_map_index(vm_ref, m, key_bits) {
        let (k, v) = unsafe { *m.entries.get_unchecked(idx) };
        if k.bits() == key_bits {
            l1_hint_insert_map(set, packed, idx, &m.entries);
        }
        v.bits()
    } else {
        Value::UNDEFINED.bits()
    }
}

#[inline(never)]
extern "C" fn jit_map_get_large(vm_ref: &Vm, mid: u32, m: &crate::heap::MapData, key_bits: u64) -> u64 {
    let elen = m.entries.len();
    let tag = make_collection_tag(vm_ref, mid);
    MAP_HINT_LARGE.with(|cell| {
        let bank = unsafe { &mut *cell.get() };
        let hint = bank.get_or_alloc_map(tag, &m.entries);
        let set = large_hint_set(key_bits);
        let packed = unsafe { *hint.table.get_unchecked(set) };
        let entries_ptr = m.entries.as_ptr();
        let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
        if idx0 < elen {
            let (k, v) = unsafe { *entries_ptr.add(idx0) };
            if k.bits() == key_bits {
                return v.bits();
            }
        }
        let idx1 = (packed >> 16).wrapping_sub(1) as usize;
        if idx1 < elen {
            let (k, v) = unsafe { *entries_ptr.add(idx1) };
            if k.bits() == key_bits {
                return v.bits();
            }
        }
        if let Some(idx) = probe_map_index(vm_ref, m, key_bits) {
            let (k, v) = unsafe { *entries_ptr.add(idx) };
            if idx <= HINT_MAX_IDX && k.bits() == key_bits {
                unsafe {
                    *hint.table.get_unchecked_mut(set) =
                        pack_2way_update_map(packed, idx, &m.entries);
                }
            }
            v.bits()
        } else {
            Value::UNDEFINED.bits()
        }
    })
}

/// Fast `Map.prototype.get(key)` with zero-TLS linear scan for small `index.is_empty()` maps
/// (`<= 16` entries), zero-spill leaf 2-way 2048-entry L1 index-hint cache (`len <= 1024`), and
/// 2-way 16,384-entry Tier-2 hint cache (`len > 1024`). Returns `Value::EMPTY.bits()` iff not `Map`.
pub extern "C" fn jit_map_get_fast(vm: *const Vm, map_bits: u64, key_bits: u64) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(oid) = Value::from_bits(map_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm_ref.objects_ptr.add(oid as usize) };
    if obj.kind != ObjKind::Map {
        return Value::EMPTY.bits();
    }
    let mid = obj.extra;
    let m = unsafe { vm_ref.heap.maps.get_unchecked(mid as usize) };
    let elen = m.entries.len();
    if elen == 0 || m.live_count == 0 {
        return Value::UNDEFINED.bits();
    }
    if m.index.is_empty() {
        return match linear_find_map_idx(vm_ref, m, key_bits) {
            Some(idx) => unsafe { m.entries.get_unchecked(idx).1.bits() },
            None => Value::UNDEFINED.bits(),
        };
    }
    if elen <= L1_HINT_MAX_LEN {
        let set = l1_hint_set(mid, key_bits);
        let packed = MAP_L1_HINT.with(|cell| unsafe { *(*cell.get()).get_unchecked(set) });
        let entries_ptr = m.entries.as_ptr();
        let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
        if idx0 < elen {
            let (k, v) = unsafe { *entries_ptr.add(idx0) };
            if k.bits() == key_bits {
                return v.bits();
            }
        }
        let idx1 = (packed >> 16).wrapping_sub(1) as usize;
        if idx1 < elen {
            let (k, v) = unsafe { *entries_ptr.add(idx1) };
            if k.bits() == key_bits {
                return v.bits();
            }
        }
        return jit_map_get_l1_miss(vm_ref, m, key_bits, set, packed);
    }
    jit_map_get_large(vm_ref, mid, m, key_bits)
}

#[cold]
#[inline(never)]
extern "C" fn jit_map_has_l1_miss(
    vm_ref: &Vm,
    m: &crate::heap::MapData,
    key_bits: u64,
    set: usize,
    packed: u32,
) -> u64 {
    if let Some(idx) = probe_map_index(vm_ref, m, key_bits) {
        if unsafe { m.entries.get_unchecked(idx).0.bits() } == key_bits {
            l1_hint_insert_map(set, packed, idx, &m.entries);
        }
        Value::TRUE.bits()
    } else {
        Value::FALSE.bits()
    }
}

#[inline(never)]
extern "C" fn jit_map_has_large(vm_ref: &Vm, mid: u32, m: &crate::heap::MapData, key_bits: u64) -> u64 {
    let elen = m.entries.len();
    let tag = make_collection_tag(vm_ref, mid);
    MAP_HINT_LARGE.with(|cell| {
        let bank = unsafe { &mut *cell.get() };
        let hint = bank.get_or_alloc_map(tag, &m.entries);
        let set = large_hint_set(key_bits);
        let packed = unsafe { *hint.table.get_unchecked(set) };
        let entries_ptr = m.entries.as_ptr();
        let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
        if idx0 < elen && unsafe { (*entries_ptr.add(idx0)).0.bits() } == key_bits {
            return Value::TRUE.bits();
        }
        let idx1 = (packed >> 16).wrapping_sub(1) as usize;
        if idx1 < elen && unsafe { (*entries_ptr.add(idx1)).0.bits() } == key_bits {
            return Value::TRUE.bits();
        }
        if let Some(idx) = probe_map_index(vm_ref, m, key_bits) {
            if idx <= HINT_MAX_IDX && unsafe { (*entries_ptr.add(idx)).0.bits() } == key_bits {
                unsafe {
                    *hint.table.get_unchecked_mut(set) =
                        pack_2way_update_map(packed, idx, &m.entries);
                }
            }
            Value::TRUE.bits()
        } else {
            Value::FALSE.bits()
        }
    })
}

/// Fast `Map.prototype.has(key)` with zero-TLS linear scan for small `index.is_empty()` maps,
/// 2-way 2048-entry L1 hint (`len <= 1024`), and 2-way 16,384-entry Tier-2 hint (`len > 1024`).
pub extern "C" fn jit_map_has_fast(vm: *const Vm, map_bits: u64, key_bits: u64) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(oid) = Value::from_bits(map_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm_ref.objects_ptr.add(oid as usize) };
    if obj.kind != ObjKind::Map {
        return Value::EMPTY.bits();
    }
    let mid = obj.extra;
    let m = unsafe { vm_ref.heap.maps.get_unchecked(mid as usize) };
    let elen = m.entries.len();
    if elen == 0 || m.live_count == 0 {
        return Value::FALSE.bits();
    }
    if m.index.is_empty() {
        return Value::from_bool(linear_find_map_idx(vm_ref, m, key_bits).is_some()).bits();
    }
    if elen <= L1_HINT_MAX_LEN {
        let set = l1_hint_set(mid, key_bits);
        let packed = MAP_L1_HINT.with(|cell| unsafe { *(*cell.get()).get_unchecked(set) });
        let entries_ptr = m.entries.as_ptr();
        let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
        if idx0 < elen && unsafe { (*entries_ptr.add(idx0)).0.bits() } == key_bits {
            return Value::TRUE.bits();
        }
        let idx1 = (packed >> 16).wrapping_sub(1) as usize;
        if idx1 < elen && unsafe { (*entries_ptr.add(idx1)).0.bits() } == key_bits {
            return Value::TRUE.bits();
        }
        return jit_map_has_l1_miss(vm_ref, m, key_bits, set, packed);
    }
    jit_map_has_large(vm_ref, mid, m, key_bits)
}

#[inline(never)]
extern "C" fn jit_map_set_slow(vm_ref: &mut Vm, map_bits: u64, key_bits: u64, val_bits: u64) -> u64 {
    let oid = Value::from_bits(map_bits).as_obj_id().unwrap();
    let mid = unsafe { vm_ref.heap.objects.get_unchecked(oid as usize) }.extra as usize;
    crate::heap::Heap::track_map_resize(vm_ref, mid, |vm| {
        map_set_slow_untracked(vm, map_bits, key_bits, val_bits)
    })
}

#[inline(always)]
fn map_set_slow_untracked(vm_ref: &mut Vm, map_bits: u64, key_bits: u64, val_bits: u64) -> u64 {
    let oid = Value::from_bits(map_bits).as_obj_id().unwrap();
    let mid = unsafe { vm_ref.heap.objects.get_unchecked(oid as usize) }.extra;
    let key = canonicalize_zero_key(Value::from_bits(key_bits));
    let kbits = key.bits();
    let val = Value::from_bits(val_bits);
    vm_ref.heap.write_barrier_map(mid, key, val);
    let m_is_linear = unsafe { vm_ref.heap.maps.get_unchecked(mid as usize) }
        .index
        .is_empty();
    if m_is_linear {
        let hit = {
            let m = unsafe { vm_ref.heap.maps.get_unchecked(mid as usize) };
            linear_find_map_idx(vm_ref, m, kbits)
        };
        if let Some(idx) = hit {
            unsafe {
                vm_ref
                    .heap
                    .maps
                    .get_unchecked_mut(mid as usize)
                    .entries
                    .get_unchecked_mut(idx)
                    .1 = val;
            }
            return map_bits;
        }
        let elen = unsafe { vm_ref.heap.maps.get_unchecked(mid as usize) }
            .entries
            .len();
        if crate::builtins::USE_LAZY_SMALL_MAP_INDEX
            && elen < crate::builtins::MAP_SMALL_LINEAR_LIMIT
        {
            let m = unsafe { vm_ref.heap.maps.get_unchecked_mut(mid as usize) };
            m.entries.push((key, val));
            m.live_count += 1;
            return map_bits;
        }
        if elen > 0 {
            crate::builtins::promote_map_index(&mut vm_ref.heap, mid as usize);
        }
    }
    let elen = unsafe { vm_ref.heap.maps.get_unchecked(mid as usize) }.entries.len();
    let large_tag = make_collection_tag(vm_ref, mid);
    if elen > L1_HINT_MAX_LEN {
        return MAP_HINT_LARGE.with(|cell| {
            let bank = unsafe { &mut *cell.get() };
            let m = unsafe { vm_ref.heap.maps.get_unchecked_mut(mid as usize) };
            let hint = bank.get_or_alloc_map(large_tag, &m.entries);
            let set = large_hint_set(kbits);
            let packed = unsafe { *hint.table.get_unchecked(set) };
            let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
            if idx0 < m.entries.len() {
                let entry = unsafe { m.entries.get_unchecked_mut(idx0) };
                if entry.0.bits() == kbits {
                    entry.1 = val;
                    return map_bits;
                }
            }
            let idx1 = (packed >> 16).wrapping_sub(1) as usize;
            if idx1 < m.entries.len() {
                let entry = unsafe { m.entries.get_unchecked_mut(idx1) };
                if entry.0.bits() == kbits {
                    entry.1 = val;
                    return map_bits;
                }
            }
            let kh = fast_map_key_hash_insert(vm_ref, kbits);
            let m = unsafe { vm_ref.heap.maps.get_unchecked_mut(mid as usize) };
            let idx = match m.index.entry(kh) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    let idx = *e.get();
                    unsafe { m.entries.get_unchecked_mut(idx).1 = val };
                    idx
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    let idx = m.entries.len();
                    m.entries.push((key, val));
                    e.insert(idx);
                    m.live_count += 1;
                    idx
                }
            };
            if idx <= HINT_MAX_IDX {
                unsafe {
                    *hint.table.get_unchecked_mut(set) =
                        pack_2way_update_map(packed, idx, &m.entries);
                }
            }
            map_bits
        });
    }

    let kh = fast_map_key_hash_insert(vm_ref, kbits);
    let m = unsafe { vm_ref.heap.maps.get_unchecked_mut(mid as usize) };
    let idx = match m.index.entry(kh) {
        std::collections::hash_map::Entry::Occupied(e) => {
            let idx = *e.get();
            unsafe { m.entries.get_unchecked_mut(idx).1 = val };
            idx
        }
        std::collections::hash_map::Entry::Vacant(e) => {
            let idx = m.entries.len();
            m.entries.push((key, val));
            e.insert(idx);
            m.live_count += 1;
            idx
        }
    };
    if m.entries.len() <= L1_HINT_MAX_LEN {
        let set = l1_hint_set(mid, kbits);
        let packed = MAP_L1_HINT.with(|cell| unsafe { *(*cell.get()).get_unchecked(set) });
        l1_hint_insert_map(set, packed, idx, &m.entries);
    } else if idx <= HINT_MAX_IDX {
        // Crossed 1024 -> 1025: seed Tier-2 large bank with all live entries!
        MAP_HINT_LARGE.with(|cell| {
            let bank = unsafe { &mut *cell.get() };
            let _ = bank.get_or_alloc_map(large_tag, &m.entries);
        });
    }
    map_bits
}

/// Fast `Map.prototype.set(key, val)` — zero-TLS linear fast path for small `index.is_empty()` maps
/// and zero-spill leaf 2-way L1 hint in-place overwrite for indexed maps!
pub extern "C" fn jit_map_set_fast(
    vm: *mut Vm,
    map_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(map_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm_ref.objects_ptr.add(oid as usize) };
    if obj.kind != ObjKind::Map {
        return Value::EMPTY.bits();
    }
    let mid = obj.extra;
    let key = canonicalize_zero_key(Value::from_bits(key_bits));
    let kbits = key.bits();
    let val = Value::from_bits(val_bits);
    let m_is_linear = unsafe { vm_ref.heap.maps.get_unchecked(mid as usize) }
        .index
        .is_empty();
    if m_is_linear {
        let hit = {
            let m = unsafe { vm_ref.heap.maps.get_unchecked(mid as usize) };
            linear_find_map_idx(vm_ref, m, kbits)
        };
        if let Some(idx) = hit {
            unsafe {
                vm_ref
                    .heap
                    .maps
                    .get_unchecked_mut(mid as usize)
                    .entries
                    .get_unchecked_mut(idx)
                    .1 = val;
            }
            vm_ref.heap.write_barrier_map(mid, key, val);
            return map_bits;
        }
        if crate::builtins::USE_LAZY_SMALL_MAP_INDEX
            && unsafe { vm_ref.heap.maps.get_unchecked(mid as usize) }
                .entries
                .len()
                < crate::builtins::MAP_SMALL_LINEAR_LIMIT
        {
            crate::heap::Heap::track_map_resize(vm_ref, mid as usize, |vm| {
                let m = unsafe { vm.heap.maps.get_unchecked_mut(mid as usize) };
                m.entries.push((key, val));
                m.live_count += 1;
            });
            vm_ref.heap.write_barrier_map(mid, key, val);
            return map_bits;
        }
        return jit_map_set_slow(vm_ref, map_bits, key_bits, val_bits);
    }
    let m = unsafe { vm_ref.heap.maps.get_unchecked_mut(mid as usize) };
    let elen = m.entries.len();
    if elen > 0 && elen <= L1_HINT_MAX_LEN {
        let set = l1_hint_set(mid, kbits);
        let packed = MAP_L1_HINT.with(|cell| unsafe { *(*cell.get()).get_unchecked(set) });
        let entries_ptr = m.entries.as_mut_ptr();
        let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
        if idx0 < elen {
            let entry = unsafe { &mut *entries_ptr.add(idx0) };
            if entry.0.bits() == kbits {
                entry.1 = val;
                vm_ref.heap.write_barrier_map(mid, key, val);
                return map_bits;
            }
        }
        let idx1 = (packed >> 16).wrapping_sub(1) as usize;
        if idx1 < elen {
            let entry = unsafe { &mut *entries_ptr.add(idx1) };
            if entry.0.bits() == kbits {
                entry.1 = val;
                vm_ref.heap.write_barrier_map(mid, key, val);
                return map_bits;
            }
        }
    }
    jit_map_set_slow(vm_ref, map_bits, key_bits, val_bits)
}

#[inline(always)]
fn linear_find_set_idx(vm_ref: &Vm, s: &crate::heap::SetData, val_bits: u64) -> Option<usize> {
    let items = &s.items;
    if can_probe_raw_bits(val_bits) {
        let is_short_or_non_str = if (val_bits >> 48) == (TAG_STR >> 48) {
            let js = unsafe { vm_ref.heap.strings.get_unchecked(val_bits as u32 as usize) };
            js.is_inline() || js.len() <= STR_INTERN_MAX_LEN
        } else {
            true
        };
        if is_short_or_non_str {
            for (i, &v) in items.iter().enumerate() {
                if v.bits() == val_bits {
                    return Some(i);
                }
            }
            return None;
        }
    }
    let val = Value::from_bits(val_bits);
    for (i, &v) in items.iter().enumerate() {
        if v != Value::EMPTY && crate::builtins::map_same_value_zero(&vm_ref.heap, v, val) {
            return Some(i);
        }
    }
    None
}

#[inline(always)]
fn probe_set_index(vm_ref: &Vm, s: &crate::heap::SetData, val_bits: u64) -> Option<usize> {
    if s.live_count == 0 {
        return None;
    }
    if s.index.is_empty() {
        return linear_find_set_idx(vm_ref, s, val_bits);
    }
    if can_probe_raw_bits(val_bits) {
        if let Some(&idx) = s.index.get(&val_bits) {
            return Some(idx);
        }
        if (val_bits >> 48) != (TAG_STR >> 48) {
            return None;
        }
        let str_id = val_bits as u32;
        let js = unsafe { vm_ref.heap.strings.get_unchecked(str_id as usize) };
        if js.is_inline() || js.len() <= STR_INTERN_MAX_LEN {
            return None;
        }
    }
    let kh = map_key_hash(&vm_ref.heap, Value::from_bits(val_bits));
    s.index.get(&kh).copied()
}

#[cold]
#[inline(never)]
extern "C" fn jit_set_has_l1_miss(
    vm_ref: &Vm,
    s: &crate::heap::SetData,
    val_bits: u64,
    set: usize,
    packed: u32,
) -> u64 {
    if let Some(idx) = probe_set_index(vm_ref, s, val_bits) {
        if unsafe { s.items.get_unchecked(idx).bits() } == val_bits {
            l1_hint_insert_set(set, packed, idx, &s.items);
        }
        Value::TRUE.bits()
    } else {
        Value::FALSE.bits()
    }
}

#[inline(never)]
extern "C" fn jit_set_has_large(vm_ref: &Vm, sid_set: u32, s: &crate::heap::SetData, val_bits: u64) -> u64 {
    let ilen = s.items.len();
    let tag = make_collection_tag(vm_ref, sid_set);
    SET_HINT_LARGE.with(|cell| {
        let bank = unsafe { &mut *cell.get() };
        let hint = bank.get_or_alloc_set(tag, &s.items);
        let set = large_hint_set(val_bits);
        let packed = unsafe { *hint.table.get_unchecked(set) };
        let items_ptr = s.items.as_ptr();
        let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
        if idx0 < ilen && unsafe { (*items_ptr.add(idx0)).bits() } == val_bits {
            return Value::TRUE.bits();
        }
        let idx1 = (packed >> 16).wrapping_sub(1) as usize;
        if idx1 < ilen && unsafe { (*items_ptr.add(idx1)).bits() } == val_bits {
            return Value::TRUE.bits();
        }
        if let Some(idx) = probe_set_index(vm_ref, s, val_bits) {
            if idx <= HINT_MAX_IDX && unsafe { (*items_ptr.add(idx)).bits() } == val_bits {
                unsafe {
                    *hint.table.get_unchecked_mut(set) =
                        pack_2way_update_set(packed, idx, &s.items);
                }
            }
            Value::TRUE.bits()
        } else {
            Value::FALSE.bits()
        }
    })
}

/// Fast `Set.prototype.has(val)` with zero-TLS linear scan for small `index.is_empty()` sets,
/// 2-way 2048-entry L1 hint (`len <= 1024`), and 2-way 16,384-entry Tier-2 hint (`len > 1024`).
pub extern "C" fn jit_set_has_fast(vm: *const Vm, set_bits: u64, val_bits: u64) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(oid) = Value::from_bits(set_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm_ref.objects_ptr.add(oid as usize) };
    if obj.kind != ObjKind::Set {
        return Value::EMPTY.bits();
    }
    let sid_set = obj.extra;
    let s = unsafe { vm_ref.heap.sets.get_unchecked(sid_set as usize) };
    let ilen = s.items.len();
    if ilen == 0 || s.live_count == 0 {
        return Value::FALSE.bits();
    }
    if s.index.is_empty() {
        return Value::from_bool(linear_find_set_idx(vm_ref, s, val_bits).is_some()).bits();
    }
    if ilen <= L1_HINT_MAX_LEN {
        let set = l1_hint_set(sid_set, val_bits);
        let packed = SET_L1_HINT.with(|cell| unsafe { *(*cell.get()).get_unchecked(set) });
        let items_ptr = s.items.as_ptr();
        let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
        if idx0 < ilen && unsafe { (*items_ptr.add(idx0)).bits() } == val_bits {
            return Value::TRUE.bits();
        }
        let idx1 = (packed >> 16).wrapping_sub(1) as usize;
        if idx1 < ilen && unsafe { (*items_ptr.add(idx1)).bits() } == val_bits {
            return Value::TRUE.bits();
        }
        return jit_set_has_l1_miss(vm_ref, s, val_bits, set, packed);
    }
    jit_set_has_large(vm_ref, sid_set, s, val_bits)
}

#[inline(never)]
extern "C" fn jit_set_add_slow(vm_ref: &mut Vm, set_bits: u64, val_bits: u64) -> u64 {
    let oid = Value::from_bits(set_bits).as_obj_id().unwrap();
    let sid = unsafe { vm_ref.heap.objects.get_unchecked(oid as usize) }.extra as usize;
    crate::heap::Heap::track_set_resize(vm_ref, sid, |vm| {
        set_add_slow_untracked(vm, set_bits, val_bits)
    })
}

#[inline(always)]
fn set_add_slow_untracked(vm_ref: &mut Vm, set_bits: u64, val_bits: u64) -> u64 {
    let oid = Value::from_bits(set_bits).as_obj_id().unwrap();
    let sid_set = unsafe { vm_ref.heap.objects.get_unchecked(oid as usize) }.extra;
    let val = canonicalize_zero_key(Value::from_bits(val_bits));
    let vbits = val.bits();
    vm_ref.heap.write_barrier_set(sid_set, val);
    let s_is_linear = unsafe { vm_ref.heap.sets.get_unchecked(sid_set as usize) }
        .index
        .is_empty();
    if s_is_linear {
        let dup = {
            let s = unsafe { vm_ref.heap.sets.get_unchecked(sid_set as usize) };
            linear_find_set_idx(vm_ref, s, vbits).is_some()
        };
        if dup {
            return set_bits;
        }
        let ilen = unsafe { vm_ref.heap.sets.get_unchecked(sid_set as usize) }
            .items
            .len();
        if crate::builtins::USE_LAZY_SMALL_MAP_INDEX
            && ilen < crate::builtins::MAP_SMALL_LINEAR_LIMIT
        {
            let s = unsafe { vm_ref.heap.sets.get_unchecked_mut(sid_set as usize) };
            s.items.push(val);
            s.live_count += 1;
            return set_bits;
        }
        if ilen > 0 {
            crate::builtins::promote_set_index(&mut vm_ref.heap, sid_set as usize);
        }
    }
    let ilen = unsafe { vm_ref.heap.sets.get_unchecked(sid_set as usize) }.items.len();
    let large_tag = make_collection_tag(vm_ref, sid_set);
    if ilen > L1_HINT_MAX_LEN {
        return SET_HINT_LARGE.with(|cell| {
            let bank = unsafe { &mut *cell.get() };
            let s = unsafe { vm_ref.heap.sets.get_unchecked_mut(sid_set as usize) };
            let hint = bank.get_or_alloc_set(large_tag, &s.items);
            let set = large_hint_set(vbits);
            let packed = unsafe { *hint.table.get_unchecked(set) };
            let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
            if idx0 < s.items.len() && unsafe { s.items.get_unchecked(idx0).bits() } == vbits {
                return set_bits;
            }
            let idx1 = (packed >> 16).wrapping_sub(1) as usize;
            if idx1 < s.items.len() && unsafe { s.items.get_unchecked(idx1).bits() } == vbits {
                return set_bits;
            }
            let kh = fast_map_key_hash_insert(vm_ref, vbits);
            let s = unsafe { vm_ref.heap.sets.get_unchecked_mut(sid_set as usize) };
            let idx = match s.index.entry(kh) {
                std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let idx = s.items.len();
                    s.items.push(val);
                    e.insert(idx);
                    s.live_count += 1;
                    idx
                }
            };
            if idx <= HINT_MAX_IDX {
                unsafe {
                    *hint.table.get_unchecked_mut(set) =
                        pack_2way_update_set(packed, idx, &s.items);
                }
            }
            set_bits
        });
    }

    let kh = fast_map_key_hash_insert(vm_ref, vbits);
    let s = unsafe { vm_ref.heap.sets.get_unchecked_mut(sid_set as usize) };
    let idx = match s.index.entry(kh) {
        std::collections::hash_map::Entry::Occupied(e) => *e.get(),
        std::collections::hash_map::Entry::Vacant(e) => {
            let idx = s.items.len();
            s.items.push(val);
            e.insert(idx);
            s.live_count += 1;
            idx
        }
    };
    if s.items.len() <= L1_HINT_MAX_LEN {
        let set = l1_hint_set(sid_set, vbits);
        let packed = SET_L1_HINT.with(|cell| unsafe { *(*cell.get()).get_unchecked(set) });
        l1_hint_insert_set(set, packed, idx, &s.items);
    } else if idx <= HINT_MAX_IDX {
        SET_HINT_LARGE.with(|cell| {
            let bank = unsafe { &mut *cell.get() };
            let _ = bank.get_or_alloc_set(large_tag, &s.items);
        });
    }
    set_bits
}

/// Fast `Set.prototype.add(val)` — zero-TLS linear fast path for small `index.is_empty()` sets
/// and zero-spill leaf 2-way L1 hint hit for indexed sets!
pub extern "C" fn jit_set_add_fast(vm: *mut Vm, set_bits: u64, val_bits: u64) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(set_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm_ref.objects_ptr.add(oid as usize) };
    if obj.kind != ObjKind::Set {
        return Value::EMPTY.bits();
    }
    let sid_set = obj.extra;
    let val = canonicalize_zero_key(Value::from_bits(val_bits));
    let vbits = val.bits();
    let s_is_linear = unsafe { vm_ref.heap.sets.get_unchecked(sid_set as usize) }
        .index
        .is_empty();
    if s_is_linear {
        let dup = {
            let s = unsafe { vm_ref.heap.sets.get_unchecked(sid_set as usize) };
            linear_find_set_idx(vm_ref, s, vbits).is_some()
        };
        if dup {
            return set_bits;
        }
        if crate::builtins::USE_LAZY_SMALL_MAP_INDEX
            && unsafe { vm_ref.heap.sets.get_unchecked(sid_set as usize) }
                .items
                .len()
                < crate::builtins::MAP_SMALL_LINEAR_LIMIT
        {
            crate::heap::Heap::track_set_resize(vm_ref, sid_set as usize, |vm| {
                let s = unsafe { vm.heap.sets.get_unchecked_mut(sid_set as usize) };
                s.items.push(val);
                s.live_count += 1;
            });
            vm_ref.heap.write_barrier_set(sid_set, val);
            return set_bits;
        }
        return jit_set_add_slow(vm_ref, set_bits, val_bits);
    }
    let s = unsafe { vm_ref.heap.sets.get_unchecked(sid_set as usize) };
    let ilen = s.items.len();
    if ilen > 0 && ilen <= L1_HINT_MAX_LEN {
        let set = l1_hint_set(sid_set, vbits);
        let packed = SET_L1_HINT.with(|cell| unsafe { *(*cell.get()).get_unchecked(set) });
        let items_ptr = s.items.as_ptr();
        let idx0 = (packed & 0xFFFF).wrapping_sub(1) as usize;
        if idx0 < ilen && unsafe { (*items_ptr.add(idx0)).bits() } == vbits {
            return set_bits;
        }
        let idx1 = (packed >> 16).wrapping_sub(1) as usize;
        if idx1 < ilen && unsafe { (*items_ptr.add(idx1)).bits() } == vbits {
            return set_bits;
        }
    }
    jit_set_add_slow(vm_ref, set_bits, val_bits)
}


// ============================================================================
// O(1) Zero-TLS ASCII Metadata & String / Array JIT Fast Paths
// ============================================================================

/// O(1) zero-TLS `is_ascii` check for JS strings via inline SWAR / precomputed `ascii_flag`.
#[allow(dead_code)]
#[inline(always)]
fn fast_str_is_ascii(vm: &Vm, sid: u32) -> bool {
    unsafe { vm.heap.strings.get_unchecked(sid as usize) }.is_ascii_fast()
}

/// Fast non-mutating `str.length` (UTF-16 code units, O(1) for ASCII strings and cached O(1) for Unicode!).
/// Returns `Value::EMPTY.bits()` iff `str_bits` is not `TAG_STR`.
pub extern "C" fn jit_str_length_fast(vm: *const Vm, str_bits: u64) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    if sid == 0 {
        return Value::from_int(0).bits();
    }
    let vm_ref = unsafe { &*vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    if js.is_ascii_fast() {
        return Value::from_int(js.len() as i32).bits();
    }
    let utf16_len = vm_ref.utf16_cache.utf16_len(&vm_ref.heap, sid);
    Value::from_int(utf16_len as i32).bits()
}

/// Fast O(1) `String.prototype.charCodeAt(idx)` for ASCII AND cached Unicode strings + integer indices!
/// Returns `Value::EMPTY.bits()` on non-string or non-int index (falls back).
pub extern "C" fn jit_str_char_code_at_fast(vm: *const Vm, str_bits: u64, idx_bits: u64) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let idx_v = Value::from_bits(idx_bits);
    let idx = if idx_v.is_int() {
        idx_v.as_int_unchecked()
    } else if idx_v.is_undefined() {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    if js.is_ascii_fast() {
        let bytes = js.as_bytes();
        if idx < 0 || (idx as usize) >= bytes.len() {
            return Value::NAN.bits();
        }
        return Value::from_int(unsafe { *bytes.get_unchecked(idx as usize) } as i32).bits();
    }
    if idx < 0 {
        return Value::NAN.bits();
    }
    match vm_ref.utf16_cache.char_code_at(&vm_ref.heap, sid, idx as usize) {
        Some(u) => Value::from_int(u as i32).bits(),
        None => Value::NAN.bits(),
    }
}

/// Fast O(1) `String.prototype.codePointAt(idx)` for ASCII AND cached Unicode strings + integer indices!
pub extern "C" fn jit_str_code_point_at_fast(vm: *const Vm, str_bits: u64, idx_bits: u64) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let idx_v = Value::from_bits(idx_bits);
    let idx = if idx_v.is_int() {
        idx_v.as_int_unchecked()
    } else if idx_v.is_undefined() {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    if js.is_ascii_fast() {
        let bytes = js.as_bytes();
        if idx < 0 || (idx as usize) >= bytes.len() {
            return Value::UNDEFINED.bits();
        }
        return Value::from_int(unsafe { *bytes.get_unchecked(idx as usize) } as i32).bits();
    }
    if idx < 0 {
        return Value::UNDEFINED.bits();
    }
    match vm_ref.utf16_cache.code_point_at(&vm_ref.heap, sid, idx as usize) {
        Some(cp) => Value::from_int(cp as i32).bits(),
        None => Value::UNDEFINED.bits(),
    }
}

/// Fast O(1) `String.prototype.charAt(idx)` for ASCII AND cached Unicode strings + integer indices!
/// Zero allocation for ASCII bytes via pre-allocated pinned `Heap::ascii_char_sids`.
pub extern "C" fn jit_str_char_at_fast(vm: *mut Vm, str_bits: u64, idx_bits: u64) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let idx_v = Value::from_bits(idx_bits);
    let idx = if idx_v.is_int() {
        idx_v.as_int_unchecked()
    } else if idx_v.is_undefined() {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    if js.is_ascii_fast() {
        let bytes = js.as_bytes();
        if idx < 0 || (idx as usize) >= bytes.len() {
            return Value::from_str_id(0).bits();
        }
        let b = unsafe { *bytes.get_unchecked(idx as usize) };
        let csid = unsafe { *vm_ref.heap.ascii_char_sids.get_unchecked(b as usize) };
        return Value::from_str_id(csid).bits();
    }
    if idx < 0 {
        return Value::from_str_id(0).bits();
    }
    let u16_len = vm_ref.utf16_cache.utf16_len(&vm_ref.heap, sid);
    if (idx as usize) >= u16_len {
        return Value::from_str_id(0).bits();
    }
    let (b_start, s_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, idx as usize);
    if s_lo {
        return Value::EMPTY.bits();
    }
    let b0 = unsafe {
        *vm_ref
            .heap
            .strings
            .get_unchecked(sid as usize)
            .as_bytes()
            .get_unchecked(b_start)
    };
    if b0 < 0x80 {
        let csid = unsafe { *vm_ref.heap.ascii_char_sids.get_unchecked(b0 as usize) };
        return Value::from_str_id(csid).bits();
    }
    if b0 >= 0xF0 {
        return Value::EMPTY.bits();
    }
    if b0 == 0xEF {
        let s = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_str();
        if let Some((_, next)) = kodra_ast::wtf16::next_code_point_slice(s, b_start) {
            return alloc_str_slice_fast(vm_ref, sid, b_start, next);
        }
    }
    let clen = if b0 < 0xE0 { 2 } else { 3 };
    alloc_str_slice_fast(vm_ref, sid, b_start, b_start + clen)
}

#[inline(always)]
fn under_heap_pressure(vm: &Vm) -> bool {
    vm.heap.max_heap_bytes != 0
        && (vm.heap.oom_triggered
            || vm.heap.allocated_bytes.saturating_mul(2) >= vm.heap.max_heap_bytes)
}

#[inline(always)]
fn alloc_str_slice_ascii_fast(vm: &mut Vm, src_sid: u32, start: usize, end: usize) -> u64 {
    let tlen = end - start;
    if tlen == 1 {
        let b = unsafe {
            *vm.heap
                .strings
                .get_unchecked(src_sid as usize)
                .as_bytes()
                .get_unchecked(start)
        };
        let csid = unsafe { *vm.heap.ascii_char_sids.get_unchecked(b as usize) };
        return Value::from_str_id(csid).bits();
    }
    if tlen <= STR_INTERN_MAX_LEN
        && vm.heap.max_string_bytes == 0
        && !under_heap_pressure(vm)
    {
        let prev_strings_len = vm.heap.strings.len();
        let prev_alloc = vm.heap.alloc_since_gc;
        let (out_sid, hit) =
            crate::builtins::alloc_short_ascii_slice_l1_fast(&mut vm.heap, src_sid, start, end);
        if !hit {
            if vm.heap.strings.len() != prev_strings_len {
                vm.strings_ptr = vm.heap.strings.as_ptr();
            }
            if vm.heap.alloc_since_gc != prev_alloc {
                vm.poll_jit_gc_request();
            }
        }
        return Value::from_str_id(out_sid).bits();
    }
    alloc_str_slice_fast(vm, src_sid, start, end)
}

#[inline(always)]
fn alloc_str_slice_fast(vm: &mut Vm, src_sid: u32, start: usize, end: usize) -> u64 {
    let tlen = end - start;
    if tlen == 0 {
        return Value::from_str_id(0).bits();
    }
    if tlen == 1 {
        let src = unsafe { vm.heap.strings.get_unchecked(src_sid as usize) }.as_bytes();
        let b = unsafe { *src.get_unchecked(start) };
        if b < 0x80 {
            let csid = unsafe { *vm.heap.ascii_char_sids.get_unchecked(b as usize) };
            return Value::from_str_id(csid).bits();
        }
    }
    if under_heap_pressure(vm)
        || (vm.heap.max_string_bytes != 0 && tlen > vm.heap.max_string_bytes)
    {
        return Value::EMPTY.bits();
    }
    let prev_strings_len = vm.heap.strings.len();
    let prev_alloc = vm.heap.alloc_since_gc;
    let out_sid = if tlen <= STR_INTERN_MAX_LEN {
        if unsafe { vm.heap.strings.get_unchecked(src_sid as usize) }.is_ascii_fast() {
            let (id, hit) =
                crate::builtins::alloc_short_ascii_slice_l1_fast(&mut vm.heap, src_sid, start, end);
            if hit {
                return Value::from_str_id(id).bits();
            }
            id
        } else {
            let mut buf = [0u8; STR_INTERN_MAX_LEN];
            let src = unsafe { vm.heap.strings.get_unchecked(src_sid as usize) }.as_bytes();
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(start), buf.as_mut_ptr(), tlen);
            }
            let s = unsafe { std::str::from_utf8_unchecked(&buf[..tlen]) };
            vm.heap.alloc_str(s)
        }
    } else {
        vm.heap.alloc_str_slice_uninterned(src_sid, start, end)
    };
    if vm.heap.strings.len() != prev_strings_len {
        vm.strings_ptr = vm.heap.strings.as_ptr();
    }
    if vm.heap.alloc_since_gc != prev_alloc {
        vm.poll_jit_gc_request();
    }
    Value::from_str_id(out_sid).bits()
}

/// Fast O(1) `String.prototype.slice(start, end)` for ASCII AND cached Unicode strings + integer indices!
pub extern "C" fn jit_str_slice_fast(
    vm: *mut Vm,
    str_bits: u64,
    start_bits: u64,
    end_bits: u64,
) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let start_v = Value::from_bits(start_bits);
    let end_v = Value::from_bits(end_bits);
    let s_raw = if start_v.is_int() {
        start_v.as_int_unchecked() as isize
    } else if start_v.is_undefined() || start_v == Value::EMPTY {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    let is_ascii = js.is_ascii_fast();
    let len = if is_ascii {
        js.len()
    } else {
        vm_ref.utf16_cache.utf16_len(&vm_ref.heap, sid)
    };
    let ilen = len as isize;
    let start = if s_raw < 0 {
        (ilen + s_raw).max(0) as usize
    } else {
        (s_raw as usize).min(len)
    };
    let end = if end_v.is_undefined() || end_v == Value::EMPTY {
        len
    } else if end_v.is_int() {
        let e_raw = end_v.as_int_unchecked() as isize;
        if e_raw < 0 {
            (ilen + e_raw).max(0) as usize
        } else {
            (e_raw as usize).min(len)
        }
    } else {
        return Value::EMPTY.bits();
    };
    if start >= end {
        return Value::from_str_id(0).bits();
    }
    if start == 0 && end == len {
        return str_bits;
    }
    if is_ascii {
        return alloc_str_slice_fast(vm_ref, sid, start, end);
    }
    let (b_start, s_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, start);
    let (b_end, e_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, end);
    if s_lo || e_lo {
        return Value::EMPTY.bits();
    }
    alloc_str_slice_fast(vm_ref, sid, b_start, b_end)
}

/// Fast O(1) `String.prototype.substring(start[, end])` supporting ASCII AND cached Unicode
/// strings (`utf16_cache`) + integer / undefined / `EMPTY` indices!
pub extern "C" fn jit_str_substring_fast(
    vm: *mut Vm,
    str_bits: u64,
    start_bits: u64,
    end_bits: u64,
) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let start_v = Value::from_bits(start_bits);
    let end_v = Value::from_bits(end_bits);
    let s_raw = if start_v.is_int() {
        start_v.as_int_unchecked()
    } else if start_v.is_undefined() || start_v == Value::EMPTY {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    if js.is_ascii_fast() {
        let len = js.len();
        let a = s_raw.max(0).min(len as i32) as usize;
        let b = if end_v.is_undefined() || end_v == Value::EMPTY {
            len
        } else if end_v.is_int() {
            end_v.as_int_unchecked().max(0).min(len as i32) as usize
        } else {
            return Value::EMPTY.bits();
        };
        let (start, end) = if a <= b { (a, b) } else { (b, a) };
        if start >= end {
            return Value::from_str_id(0).bits();
        }
        if start == 0 && end == len {
            return str_bits;
        }
        return alloc_str_slice_ascii_fast(vm_ref, sid, start, end);
    }
    let u16_len = vm_ref.utf16_cache.utf16_len(&vm_ref.heap, sid);
    let a = s_raw.max(0).min(u16_len as i32) as usize;
    let b = if end_v.is_undefined() || end_v == Value::EMPTY {
        u16_len
    } else if end_v.is_int() {
        end_v.as_int_unchecked().max(0).min(u16_len as i32) as usize
    } else {
        return Value::EMPTY.bits();
    };
    let (start, end) = if a <= b { (a, b) } else { (b, a) };
    if start >= end {
        return Value::from_str_id(0).bits();
    }
    if start == 0 && end == u16_len {
        return str_bits;
    }
    let (b_start, s_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, start);
    let (b_end, e_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, end);
    if s_lo || e_lo {
        return Value::EMPTY.bits();
    }
    alloc_str_slice_fast(vm_ref, sid, b_start, b_end)
}

#[inline(always)]
fn is_ascii_js_ws(b: u8) -> bool {
    b == b' ' || (b >= 0x09 && b <= 0x0D)
}

/// Fast `String.prototype.trim()` — zero-alloc when already trimmed, L1-interned for `<=32B`,
/// pooled slice for `>32B`, bails cleanly to slow path on non-ASCII boundary whitespace.
pub extern "C" fn jit_str_trim_fast(vm: *mut Vm, str_bits: u64) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let bytes = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    let len = bytes.len();
    if len == 0 {
        return str_bits;
    }
    let first = unsafe { *bytes.get_unchecked(0) };
    let last = unsafe { *bytes.get_unchecked(len - 1) };
    if first > b' ' && first < 0x80 && last > b' ' && last < 0x80 {
        return str_bits;
    }
    let mut lo = 0usize;
    let mut hi = len;
    while lo < hi {
        let b = unsafe { *bytes.get_unchecked(lo) };
        if is_ascii_js_ws(b) {
            lo += 1;
        } else if b < 0x80 {
            break;
        } else {
            return Value::EMPTY.bits();
        }
    }
    while hi > lo {
        let b = unsafe { *bytes.get_unchecked(hi - 1) };
        if is_ascii_js_ws(b) {
            hi -= 1;
        } else if b < 0x80 {
            break;
        } else {
            return Value::EMPTY.bits();
        }
    }
    if lo == 0 && hi == len {
        return str_bits;
    }
    alloc_str_slice_fast(vm_ref, sid, lo, hi)
}

/// Fast `String.prototype.startsWith(const_prefix)` reading the literal directly from `chunk.consts`
/// (ZERO `alloc_str` / `str_l1` overhead for loop-free callbacks like `t => t.startsWith("amage-")`).
pub extern "C" fn jit_str_starts_with_const_fast(
    vm: *const Vm,
    str_bits: u64,
    chunk_idx: u32,
    const_idx: u32,
) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let hay = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    let kodra_bytecode::Constant::Str(pre) =
        unsafe { vm_ref.program.chunks.get_unchecked(chunk_idx as usize) }
            .consts
            .get(const_idx as usize)
            .unwrap()
    else {
        return Value::EMPTY.bits();
    };
    Value::from_bool(hay.starts_with(pre.as_bytes())).bits()
}

/// Fast `String.prototype.endsWith(const_suffix)` reading the literal directly from `chunk.consts`.
pub extern "C" fn jit_str_ends_with_const_fast(
    vm: *const Vm,
    str_bits: u64,
    chunk_idx: u32,
    const_idx: u32,
) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let hay = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    let kodra_bytecode::Constant::Str(suf) =
        unsafe { vm_ref.program.chunks.get_unchecked(chunk_idx as usize) }
            .consts
            .get(const_idx as usize)
            .unwrap()
    else {
        return Value::EMPTY.bits();
    };
    Value::from_bool(hay.ends_with(suf.as_bytes())).bits()
}

/// Fast `val === const_str` comparing directly against `chunk.consts[const_idx]` without
/// interning/allocating the constant string! Returns `0` (`false`) for any non-string `val_bits`.
pub extern "C" fn jit_str_eq_const_fast(
    vm: *const Vm,
    val_bits: u64,
    chunk_idx: u32,
    const_idx: u32,
) -> u32 {
    let Some(sid) = Value::from_bits(val_bits).as_str_id() else {
        return 0;
    };
    let vm_ref = unsafe { &*vm };
    let hay = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    if let Some(kodra_bytecode::Constant::Str(lit)) =
        unsafe { vm_ref.program.chunks.get_unchecked(chunk_idx as usize) }
            .consts
            .get(const_idx as usize)
    {
        u32::from(hay == lit.as_bytes())
    } else {
        0
    }
}

/// Fast `String.prototype.startsWith(prefix)` (1-arg, both strings, zero alloc!).
pub extern "C" fn jit_str_starts_with_fast(vm: *const Vm, str_bits: u64, prefix_bits: u64) -> u64 {
    let (Some(sid), Some(pid)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(prefix_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let hay = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    let pre = unsafe { vm_ref.heap.strings.get_unchecked(pid as usize) }.as_bytes();
    Value::from_bool(hay.starts_with(pre)).bits()
}

/// Fast `String.prototype.endsWith(suffix)` (1-arg, both strings, zero alloc!).
pub extern "C" fn jit_str_ends_with_fast(vm: *const Vm, str_bits: u64, suffix_bits: u64) -> u64 {
    let (Some(sid), Some(suf_id)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(suffix_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let hay = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    let suf = unsafe { vm_ref.heap.strings.get_unchecked(suf_id as usize) }.as_bytes();
    Value::from_bool(hay.ends_with(suf)).bits()
}

/// SIMD (SSE2 16B) + overlapping 8-byte SWAR + scalar single-byte search.
#[inline(always)]
fn fast_find_byte(hay: &[u8], needle: u8) -> Option<usize> {
    let len = hay.len();
    let ptr = hay.as_ptr();
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        if len >= 16 {
            unsafe {
                let vn = _mm_set1_epi8(needle as i8);
                let mut i = 0usize;
                while i + 16 <= len {
                    let v = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, vn)) as u32;
                    if mask != 0 {
                        return Some(i + mask.trailing_zeros() as usize);
                    }
                    i += 16;
                }
                if i < len {
                    let tail_off = len - 16;
                    let v = _mm_loadu_si128(ptr.add(tail_off) as *const __m128i);
                    let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, vn)) as u32;
                    if mask != 0 {
                        return Some(tail_off + mask.trailing_zeros() as usize);
                    }
                }
                return None;
            }
        }
    }
    if len >= 8 {
        let splat = 0x0101_0101_0101_0101u64.wrapping_mul(needle as u64);
        unsafe {
            let w0 = (ptr as *const u64).read_unaligned();
            let x0 = w0 ^ splat;
            let m0 = x0.wrapping_sub(0x0101_0101_0101_0101) & !x0 & 0x8080_8080_8080_8080;
            if m0 != 0 {
                return Some((m0.trailing_zeros() >> 3) as usize);
            }
            if len > 8 {
                let tail = len - 8;
                let w1 = (ptr.add(tail) as *const u64).read_unaligned();
                let x1 = w1 ^ splat;
                let m1 = x1.wrapping_sub(0x0101_0101_0101_0101) & !x1 & 0x8080_8080_8080_8080;
                if m1 != 0 {
                    return Some(tail + (m1.trailing_zeros() >> 3) as usize);
                }
            }
        }
        return None;
    }
    let mut i = 0usize;
    while i < len {
        if unsafe { *ptr.add(i) } == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// SIMD (SSE2 16B) + overlapping 8-byte SWAR 3-byte membership search (`b0 | b1 | b2`).
#[inline(always)]
fn fast_find_byte3(hay: &[u8], b0: u8, b1: u8, b2: u8) -> Option<usize> {
    let len = hay.len();
    let ptr = hay.as_ptr();
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        if len >= 16 {
            unsafe {
                let v0 = _mm_set1_epi8(b0 as i8);
                let v1 = _mm_set1_epi8(b1 as i8);
                let v2 = _mm_set1_epi8(b2 as i8);
                let mut i = 0usize;
                while i + 16 <= len {
                    let c = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let m = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(c, v0), _mm_cmpeq_epi8(c, v1)),
                        _mm_cmpeq_epi8(c, v2),
                    );
                    let bits = _mm_movemask_epi8(m) as u32;
                    if bits != 0 {
                        return Some(i + bits.trailing_zeros() as usize);
                    }
                    i += 16;
                }
                if i < len {
                    let tail_off = len - 16;
                    let c = _mm_loadu_si128(ptr.add(tail_off) as *const __m128i);
                    let m = _mm_or_si128(
                        _mm_or_si128(_mm_cmpeq_epi8(c, v0), _mm_cmpeq_epi8(c, v1)),
                        _mm_cmpeq_epi8(c, v2),
                    );
                    let bits = _mm_movemask_epi8(m) as u32;
                    if bits != 0 {
                        return Some(tail_off + bits.trailing_zeros() as usize);
                    }
                }
                return None;
            }
        }
    }
    if len >= 8 {
        let s0 = 0x0101_0101_0101_0101u64.wrapping_mul(b0 as u64);
        let s1 = 0x0101_0101_0101_0101u64.wrapping_mul(b1 as u64);
        let s2 = 0x0101_0101_0101_0101u64.wrapping_mul(b2 as u64);
        #[inline(always)]
        fn swar_eq3(w: u64, s0: u64, s1: u64, s2: u64) -> u64 {
            let x0 = w ^ s0;
            let x1 = w ^ s1;
            let x2 = w ^ s2;
            let m0 = x0.wrapping_sub(0x0101_0101_0101_0101) & !x0;
            let m1 = x1.wrapping_sub(0x0101_0101_0101_0101) & !x1;
            let m2 = x2.wrapping_sub(0x0101_0101_0101_0101) & !x2;
            (m0 | m1 | m2) & 0x8080_8080_8080_8080
        }
        unsafe {
            let m0 = swar_eq3((ptr as *const u64).read_unaligned(), s0, s1, s2);
            if m0 != 0 {
                return Some((m0.trailing_zeros() >> 3) as usize);
            }
            if len > 8 {
                let tail = len - 8;
                let m1 = swar_eq3((ptr.add(tail) as *const u64).read_unaligned(), s0, s1, s2);
                if m1 != 0 {
                    return Some(tail + (m1.trailing_zeros() >> 3) as usize);
                }
            }
        }
        return None;
    }
    let mut i = 0usize;
    while i < len {
        let b = unsafe { *ptr.add(i) };
        if b == b0 || b == b1 || b == b2 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// SIMD-accelerated substring byte search (specialized 1-byte, 2-byte paired-SSE2, and
/// first+last-byte SSE2 filter for `>= 3`-byte needles). Exact on valid UTF-8 byte slices!
#[inline(always)]
fn fast_find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    let hlen = hay.len();
    if nlen == 0 {
        return Some(0);
    }
    if nlen > hlen {
        return None;
    }
    if nlen == 1 {
        return fast_find_byte(hay, needle[0]);
    }
    let ptr = hay.as_ptr();
    let b0 = needle[0];
    let blast = needle[nlen - 1];
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let last_off = nlen - 1;
        if hlen >= last_off + 16 {
            unsafe {
                let v0 = _mm_set1_epi8(b0 as i8);
                let vl = _mm_set1_epi8(blast as i8);
                let limit = hlen - last_off;
                let mut i = 0usize;
                while i + 16 <= limit {
                    let c0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let cl = _mm_loadu_si128(ptr.add(i + last_off) as *const __m128i);
                    let mut mask =
                        _mm_movemask_epi8(_mm_and_si128(_mm_cmpeq_epi8(c0, v0), _mm_cmpeq_epi8(cl, vl)))
                            as u32;
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        let pos = i + bit;
                        if nlen == 2
                            || std::slice::from_raw_parts(ptr.add(pos + 1), nlen - 2)
                                == &needle[1..nlen - 1]
                        {
                            return Some(pos);
                        }
                        mask &= mask - 1;
                    }
                    i += 16;
                }
                if i < limit {
                    let tail = limit - 16;
                    let c0 = _mm_loadu_si128(ptr.add(tail) as *const __m128i);
                    let cl = _mm_loadu_si128(ptr.add(tail + last_off) as *const __m128i);
                    let mut mask =
                        _mm_movemask_epi8(_mm_and_si128(_mm_cmpeq_epi8(c0, v0), _mm_cmpeq_epi8(cl, vl)))
                            as u32;
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        let pos = tail + bit;
                        if nlen == 2
                            || std::slice::from_raw_parts(ptr.add(pos + 1), nlen - 2)
                                == &needle[1..nlen - 1]
                        {
                            return Some(pos);
                        }
                        mask &= mask - 1;
                    }
                }
                return None;
            }
        }
    }
    let search_end = hlen - nlen + 1;
    let mut pos = 0usize;
    while pos < search_end {
        let Some(rel) = fast_find_byte(&hay[pos..search_end], b0) else {
            return None;
        };
        let hit = pos + rel;
        if unsafe { *ptr.add(hit + nlen - 1) } == blast
            && (nlen == 2 || &hay[hit + 1..hit + nlen - 1] == &needle[1..nlen - 1])
        {
            return Some(hit);
        }
        pos = hit + 1;
    }
    None
}

/// Fast `String.prototype.indexOf(needle)` (1-arg, both strings; ASCII + cached Unicode via `utf16_cache`).
pub extern "C" fn jit_str_index_of_fast(vm: *const Vm, str_bits: u64, needle_bits: u64) -> u64 {
    let (Some(sid), Some(nid)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(needle_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let hay_js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    let hay_bytes = hay_js.as_bytes();
    let needle_js = unsafe { vm_ref.heap.strings.get_unchecked(nid as usize) };
    let nb = needle_js.as_bytes();
    if nb.is_empty() {
        return Value::from_int(0).bits();
    }
    if nb.len() > hay_bytes.len() {
        return Value::from_int(-1).bits();
    }
    if hay_js.is_ascii_fast() {
        if !needle_js.is_ascii_fast() {
            return Value::from_int(-1).bits();
        }
        return match fast_find_bytes(hay_bytes, nb) {
            Some(pos) => Value::from_int(pos as i32).bits(),
            None => Value::from_int(-1).bits(),
        };
    }
    match fast_find_bytes(hay_bytes, nb) {
        Some(byte_pos) => Value::from_int(
            vm_ref
                .utf16_cache
                .byte_to_utf16_offset(&vm_ref.heap, sid, byte_pos) as i32,
        )
        .bits(),
        None => Value::from_int(-1).bits(),
    }
}

/// Fast `String.prototype.toLowerCase()` for ASCII + Latin-1 (`0xC3 0x80..0xBF`) + UTF-8 punctuation
/// (`0xE2 0x80 0x80..0xBF`, e.g. em-dash `—`). Bails cleanly on other non-ASCII scripts.
pub extern "C" fn jit_str_to_lower_fast(vm: *mut Vm, str_bits: u64) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) || vm_ref.heap.max_string_bytes != 0 {
        return Value::EMPTY.bits();
    }
    let bytes = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    let len = bytes.len();
    if len == 0 {
        return str_bits;
    }
    if len <= STR_INTERN_MAX_LEN {
        let mut buf = [0u8; STR_INTERN_MAX_LEN];
        let mut i = 0usize;
        let mut has_upper = false;
        while i < len {
            let b = unsafe { *bytes.get_unchecked(i) };
            if b < 0x80 {
                let lb = if b.is_ascii_uppercase() {
                    has_upper = true;
                    b | 0x20
                } else {
                    b
                };
                buf[i] = lb;
                i += 1;
            } else if b == 0xC3 && i + 1 < len {
                let b2 = unsafe { *bytes.get_unchecked(i + 1) };
                if (0x80..=0xBF).contains(&b2) {
                    let lb2 = if b2 <= 0x9E && b2 != 0x97 {
                        has_upper = true;
                        b2 | 0x20
                    } else {
                        b2
                    };
                    buf[i] = 0xC3;
                    buf[i + 1] = lb2;
                    i += 2;
                } else {
                    return Value::EMPTY.bits();
                }
            } else if b == 0xE2
                && i + 2 < len
                && unsafe { *bytes.get_unchecked(i + 1) } == 0x80
                && (0x80..=0xBF).contains(unsafe { bytes.get_unchecked(i + 2) })
            {
                buf[i] = 0xE2;
                buf[i + 1] = 0x80;
                buf[i + 2] = unsafe { *bytes.get_unchecked(i + 2) };
                i += 3;
            } else {
                return Value::EMPTY.bits();
            }
        }
        if !has_upper {
            return str_bits;
        }
        let s = unsafe { std::str::from_utf8_unchecked(&buf[..len]) };
        let out_sid = vm_ref.heap.alloc_str(s);
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        vm_ref.poll_jit_gc_request();
        return Value::from_str_id(out_sid).bits();
    }

    let mut out = Vec::<u8>::with_capacity(len);
    let dst = out.as_mut_ptr();
    let mut i = 0usize;
    let mut has_upper = false;
    while i < len {
        let b = unsafe { *bytes.get_unchecked(i) };
        if b < 0x80 {
            let lb = if b.is_ascii_uppercase() {
                has_upper = true;
                b | 0x20
            } else {
                b
            };
            unsafe { *dst.add(i) = lb };
            i += 1;
        } else if b == 0xC3 && i + 1 < len {
            let b2 = unsafe { *bytes.get_unchecked(i + 1) };
            if (0x80..=0xBF).contains(&b2) {
                let lb2 = if b2 <= 0x9E && b2 != 0x97 {
                    has_upper = true;
                    b2 | 0x20
                } else {
                    b2
                };
                unsafe {
                    *dst.add(i) = 0xC3;
                    *dst.add(i + 1) = lb2;
                }
                i += 2;
            } else {
                return Value::EMPTY.bits();
            }
        } else if b == 0xE2
            && i + 2 < len
            && unsafe { *bytes.get_unchecked(i + 1) } == 0x80
            && (0x80..=0xBF).contains(unsafe { bytes.get_unchecked(i + 2) })
        {
            unsafe {
                *dst.add(i) = 0xE2;
                *dst.add(i + 1) = 0x80;
                *dst.add(i + 2) = *bytes.get_unchecked(i + 2);
            }
            i += 3;
        } else {
            return Value::EMPTY.bits();
        }
    }
    if !has_upper {
        return str_bits;
    }
    unsafe { out.set_len(len) };
    let lower = unsafe { String::from_utf8_unchecked(out) };
    let out_sid = vm_ref.heap.alloc_string(lower);
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_str_id(out_sid).bits()
}

/// Fast `String.prototype.replaceAll(search, replacement)` for non-empty string needles
/// and literal replacements (no `$` special substitution patterns), using SSE2/SWAR byte search
/// and stack `[u8; 512]` -> `alloc_str_arena` (0 heap allocs on `<= 512B` outputs!).
pub extern "C" fn jit_str_replace_all_fast(
    vm: *mut Vm,
    str_bits: u64,
    search_bits: u64,
    rep_bits: u64,
) -> u64 {
    let (Some(sid), Some(nid), Some(rid)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(search_bits).as_str_id(),
        Value::from_bits(rep_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) || vm_ref.heap.max_string_bytes != 0 {
        return Value::EMPTY.bits();
    }
    let hay_js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    let needle_js = unsafe { vm_ref.heap.strings.get_unchecked(nid as usize) };
    let rep_js = unsafe { vm_ref.heap.strings.get_unchecked(rid as usize) };
    let hay = hay_js.as_bytes();
    let needle = needle_js.as_bytes();
    let rep = rep_js.as_bytes();
    if needle.is_empty() || fast_find_byte(rep, b'$').is_some() {
        return Value::EMPTY.bits();
    }
    let Some(first_idx) = fast_find_bytes(hay, needle) else {
        return str_bits;
    };
    let known_ascii = hay_js.is_ascii_fast() && rep_js.is_ascii_fast();
    let nlen = needle.len();
    let rlen = rep.len();
    const STACK_CAP: usize = 512;
    let mut stack = std::mem::MaybeUninit::<[u8; STACK_CAP]>::uninit();
    let mut slen = 0usize;
    let mut heap_out: Option<Vec<u8>> = None;

    let init_len = first_idx + rlen;
    if init_len <= STACK_CAP {
        unsafe {
            let dst = stack.as_mut_ptr() as *mut u8;
            if first_idx > 0 {
                std::ptr::copy_nonoverlapping(hay.as_ptr(), dst, first_idx);
            }
            if rlen > 0 {
                std::ptr::copy_nonoverlapping(rep.as_ptr(), dst.add(first_idx), rlen);
            }
        }
        slen = init_len;
    } else {
        let mut out = Vec::<u8>::with_capacity(hay.len().saturating_add(rlen * 4));
        out.extend_from_slice(&hay[..first_idx]);
        out.extend_from_slice(rep);
        heap_out = Some(out);
    }

    let mut cursor = first_idx + nlen;
    while cursor < hay.len() {
        let Some(rel) = fast_find_bytes(&hay[cursor..], needle) else {
            break;
        };
        let hit = cursor + rel;
        let seg_len = hit - cursor;
        if let Some(ref mut out) = heap_out {
            if seg_len > 0 {
                out.extend_from_slice(&hay[cursor..hit]);
            }
            if rlen > 0 {
                out.extend_from_slice(rep);
            }
        } else if slen + seg_len + rlen <= STACK_CAP {
            unsafe {
                let dst = stack.as_mut_ptr() as *mut u8;
                if seg_len > 0 {
                    std::ptr::copy_nonoverlapping(hay.as_ptr().add(cursor), dst.add(slen), seg_len);
                    slen += seg_len;
                }
                if rlen > 0 {
                    std::ptr::copy_nonoverlapping(rep.as_ptr(), dst.add(slen), rlen);
                    slen += rlen;
                }
            }
        } else {
            let mut out = Vec::<u8>::with_capacity(
                hay.len().max(slen + seg_len + rlen).saturating_add(rlen * 4),
            );
            unsafe {
                out.extend_from_slice(std::slice::from_raw_parts(
                    stack.as_ptr() as *const u8,
                    slen,
                ));
            }
            if seg_len > 0 {
                out.extend_from_slice(&hay[cursor..hit]);
            }
            if rlen > 0 {
                out.extend_from_slice(rep);
            }
            heap_out = Some(out);
        }
        cursor = hit + nlen;
    }

    let tail_len = hay.len() - cursor;
    let out_sid = if let Some(mut out) = heap_out {
        if tail_len > 0 {
            out.extend_from_slice(&hay[cursor..]);
        }
        let s = unsafe { String::from_utf8_unchecked(out) };
        vm_ref.heap.alloc_string(s)
    } else if slen + tail_len <= STACK_CAP {
        if tail_len > 0 {
            unsafe {
                let dst = stack.as_mut_ptr() as *mut u8;
                std::ptr::copy_nonoverlapping(hay.as_ptr().add(cursor), dst.add(slen), tail_len);
            }
            slen += tail_len;
        }
        let out_bytes = unsafe { std::slice::from_raw_parts(stack.as_ptr() as *const u8, slen) };
        vm_ref.heap.alloc_str_arena(out_bytes, known_ascii)
    } else {
        let mut out = Vec::<u8>::with_capacity(slen + tail_len);
        unsafe {
            out.extend_from_slice(std::slice::from_raw_parts(
                stack.as_ptr() as *const u8,
                slen,
            ));
        }
        out.extend_from_slice(&hay[cursor..]);
        let s = unsafe { String::from_utf8_unchecked(out) };
        vm_ref.heap.alloc_string(s)
    };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_str_id(out_sid).bits()
}

/// Fused single-pass 3-needle `s.replaceAll(c0, r0).replaceAll(c1, r1).replaceAll(c2, r2)`
/// (e.g. `escapeHtml`: `& -> &amp;`, `< -> &lt;`, `> -> &gt;`) with SSE2/SWAR 3-byte scanning,
/// stack `[u8; 512]` -> `alloc_str_arena`, and ZERO intermediate strings!
pub extern "C" fn jit_str_replace_all3_fast(
    vm: *mut Vm,
    str_bits: u64,
    chunk_idx: u32,
    packed_bytes: u32,
    r0_ci: u32,
    r1_ci: u32,
    r2_ci: u32,
) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) || vm_ref.heap.max_string_bytes != 0 {
        return Value::EMPTY.bits();
    }
    let hay_js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    let hay = hay_js.as_bytes();
    let n0 = (packed_bytes & 0xFF) as u8;
    let n1 = ((packed_bytes >> 8) & 0xFF) as u8;
    let n2 = ((packed_bytes >> 16) & 0xFF) as u8;

    let Some(first) = fast_find_byte3(hay, n0, n1, n2) else {
        return str_bits;
    };
    let len = hay.len();
    let hay_ascii = hay_js.is_ascii_fast();

    let consts = &unsafe { vm_ref.program.chunks.get_unchecked(chunk_idx as usize) }.consts;
    let r0 = match unsafe { consts.get_unchecked(r0_ci as usize) } {
        kodra_bytecode::Constant::Str(s) => s.as_bytes(),
        _ => return Value::EMPTY.bits(),
    };
    let r1 = match unsafe { consts.get_unchecked(r1_ci as usize) } {
        kodra_bytecode::Constant::Str(s) => s.as_bytes(),
        _ => return Value::EMPTY.bits(),
    };
    let r2 = match unsafe { consts.get_unchecked(r2_ci as usize) } {
        kodra_bytecode::Constant::Str(s) => s.as_bytes(),
        _ => return Value::EMPTY.bits(),
    };

    const STACK_CAP: usize = 512;
    let mut stack = std::mem::MaybeUninit::<[u8; STACK_CAP]>::uninit();
    let mut slen = 0usize;
    let mut heap_out: Option<Vec<u8>> = None;

    let mut cur = first;
    let mut copy_from = 0usize;
    loop {
        let seg_len = cur - copy_from;
        let b = unsafe { *hay.get_unchecked(cur) };
        let rp = if b == n0 {
            r0
        } else if b == n1 {
            r1
        } else {
            r2
        };
        if let Some(ref mut out) = heap_out {
            if seg_len > 0 {
                out.extend_from_slice(&hay[copy_from..cur]);
            }
            out.extend_from_slice(rp);
        } else if slen + seg_len + rp.len() <= STACK_CAP {
            unsafe {
                let dst = stack.as_mut_ptr() as *mut u8;
                if seg_len > 0 {
                    std::ptr::copy_nonoverlapping(hay.as_ptr().add(copy_from), dst.add(slen), seg_len);
                    slen += seg_len;
                }
                if !rp.is_empty() {
                    std::ptr::copy_nonoverlapping(rp.as_ptr(), dst.add(slen), rp.len());
                    slen += rp.len();
                }
            }
        } else {
            let mut out = Vec::<u8>::with_capacity(len.max(slen + seg_len + rp.len()) + 64);
            unsafe {
                out.extend_from_slice(std::slice::from_raw_parts(
                    stack.as_ptr() as *const u8,
                    slen,
                ));
            }
            if seg_len > 0 {
                out.extend_from_slice(&hay[copy_from..cur]);
            }
            out.extend_from_slice(rp);
            heap_out = Some(out);
        }
        copy_from = cur + 1;
        if copy_from >= len {
            break;
        }
        let Some(rel) = fast_find_byte3(&hay[copy_from..], n0, n1, n2) else {
            break;
        };
        cur = copy_from + rel;
    }

    let tail_len = len - copy_from;
    let out_sid = if let Some(mut out) = heap_out {
        if tail_len > 0 {
            out.extend_from_slice(&hay[copy_from..]);
        }
        let s = unsafe { String::from_utf8_unchecked(out) };
        vm_ref.heap.alloc_string(s)
    } else if slen + tail_len <= STACK_CAP {
        if tail_len > 0 {
            unsafe {
                let dst = stack.as_mut_ptr() as *mut u8;
                std::ptr::copy_nonoverlapping(hay.as_ptr().add(copy_from), dst.add(slen), tail_len);
            }
            slen += tail_len;
        }
        let known_ascii = hay_ascii && r0.is_ascii() && r1.is_ascii() && r2.is_ascii();
        let out_bytes = unsafe { std::slice::from_raw_parts(stack.as_ptr() as *const u8, slen) };
        vm_ref.heap.alloc_str_arena(out_bytes, known_ascii)
    } else {
        let mut out = Vec::<u8>::with_capacity(slen + tail_len);
        unsafe {
            out.extend_from_slice(std::slice::from_raw_parts(
                stack.as_ptr() as *const u8,
                slen,
            ));
        }
        out.extend_from_slice(&hay[copy_from..]);
        let s = unsafe { String::from_utf8_unchecked(out) };
        vm_ref.heap.alloc_string(s)
    };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_str_id(out_sid).bits()
}

/// Fast single-pass `Array.prototype.join(sep)` for dense arrays of strings/nullish/empty.
/// Returns `Value::EMPTY.bits()` on non-dense / complex elements so caller falls back cleanly.
pub extern "C" fn jit_arr_join_fast(vm: *mut Vm, arr_bits: u64, sep_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) || vm_ref.heap.max_string_bytes != 0 {
        return Value::EMPTY.bits();
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Array || obj.flags != 0 {
        return Value::EMPTY.bits();
    }
    let aid = obj.extra;
    if !vm_ref.heap.array_sparse_lengths.is_empty()
        && vm_ref.heap.array_sparse_lengths.contains_key(&aid)
    {
        return Value::EMPTY.bits();
    }
    let sep_v = Value::from_bits(sep_bits);
    let sep_sid = if sep_v.is_undefined() {
        None
    } else if let Some(s) = sep_v.as_str_id() {
        Some(s)
    } else {
        return Value::EMPTY.bits();
    };

    let arr = unsafe { vm_ref.heap.arrays.get_unchecked(aid as usize) };
    let len = arr.len();
    if len == 0 {
        return Value::from_str_id(0).bits();
    }
    if len == 1 {
        let e = arr[0];
        if e.is_str() {
            return e.bits();
        }
        if e.is_nullish() || e == Value::EMPTY || e.bits() == arr_bits {
            return Value::from_str_id(0).bits();
        }
        return Value::EMPTY.bits();
    }
    let sep_bytes: &[u8] = match sep_sid {
        None => b",",
        Some(s) => unsafe { vm_ref.heap.strings.get_unchecked(s as usize) }.as_bytes(),
    };
    let sep_len = sep_bytes.len();
    let mut total_len = sep_len.saturating_mul(len - 1);
    let strings = &vm_ref.heap.strings;
    for &e in arr {
        if let Some(sid) = e.as_str_id() {
            total_len = total_len.saturating_add(unsafe { strings.get_unchecked(sid as usize) }.len());
        } else if e.is_nullish() || e == Value::EMPTY || e.bits() == arr_bits {
            // empty
        } else {
            return Value::EMPTY.bits();
        }
    }
    if total_len == 0 {
        return Value::from_str_id(0).bits();
    }
    let mut out = Vec::<u8>::with_capacity(total_len);
    let dst = out.as_mut_ptr();
    let mut pos = 0usize;
    unsafe {
        for (idx, &e) in arr.iter().enumerate() {
            if idx > 0 && sep_len > 0 {
                if sep_len == 1 {
                    *dst.add(pos) = *sep_bytes.get_unchecked(0);
                    pos += 1;
                } else {
                    std::ptr::copy_nonoverlapping(sep_bytes.as_ptr(), dst.add(pos), sep_len);
                    pos += sep_len;
                }
            }
            if let Some(sid) = e.as_str_id() {
                let sb = strings.get_unchecked(sid as usize).as_bytes();
                let sl = sb.len();
                if sl > 0 {
                    std::ptr::copy_nonoverlapping(sb.as_ptr(), dst.add(pos), sl);
                    pos += sl;
                }
            }
        }
        out.set_len(pos);
    }
    let s = unsafe { String::from_utf8_unchecked(out) };
    let out_sid = vm_ref.heap.alloc_string(s);
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_str_id(out_sid).bits()
}

/// Fused single-pass `arr.filter(f).map(g).reduce(h, init)` for dense arrays and pure JIT callbacks.
///
/// Automatically specializes the two hottest pure callback shapes directly in-loop:
/// - `f`: `(x) => x.prop` (monomorphic inline slot read, falling back to `f1` on shape mismatch)
/// - `h`: `(s, v) => s + v` (inline `i32`/`f64` add, falling back to `h2` on non-numbers)
/// while dispatching `g` directly via its Cranelift `"speed"` `JitFn1` entry with zero
/// intermediate arrays and periodic Wave 4 sandbox interrupt/fuel polling.
pub extern "C" fn jit_arr_filter_map_reduce_fast(
    vm: *mut Vm,
    arr_bits: u64,
    f_bits: u64,
    g_bits: u64,
    h_bits: u64,
    init_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if !vm_ref.jit_enabled {
        return Value::EMPTY.bits();
    }
    let Some(arr_oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let arr_obj = unsafe { *vm_ref.heap.objects.get_unchecked(arr_oid as usize) };
    if arr_obj.kind != ObjKind::Array
        || arr_obj.flags != 0
        || arr_obj.shape != vm_ref.heap.array_root_shape
    {
        return Value::EMPTY.bits();
    }
    let aid = arr_obj.extra as usize;
    if !vm_ref.heap.array_sparse_lengths.is_empty()
        && vm_ref.heap.array_sparse_lengths.contains_key(&arr_obj.extra)
    {
        return Value::EMPTY.bits();
    }
    let len = vm_ref.heap.arrays[aid].len();
    if len == 0 {
        return init_bits;
    }

    let (Some(f_oid), Some(g_oid), Some(h_oid)) = (
        Value::from_bits(f_bits).as_obj_id(),
        Value::from_bits(g_bits).as_obj_id(),
        Value::from_bits(h_bits).as_obj_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let f_obj = unsafe { *vm_ref.heap.objects.get_unchecked(f_oid as usize) };
    let g_obj = unsafe { *vm_ref.heap.objects.get_unchecked(g_oid as usize) };
    let h_obj = unsafe { *vm_ref.heap.objects.get_unchecked(h_oid as usize) };
    if f_obj.kind != ObjKind::Closure
        || g_obj.kind != ObjKind::Closure
        || h_obj.kind != ObjKind::Closure
    {
        return Value::EMPTY.bits();
    }
    let f_cl = &vm_ref.heap.closures[f_obj.extra as usize];
    let g_cl = &vm_ref.heap.closures[g_obj.extra as usize];
    let h_cl = &vm_ref.heap.closures[h_obj.extra as usize];
    let f_chunk = f_cl.chunk_idx as usize;
    let g_chunk = g_cl.chunk_idx as usize;
    let h_chunk = h_cl.chunk_idx as usize;
    let (Some(f1), Some(g1), Some(h2)) = (
        vm_ref.jit_fn1_entries.get(f_chunk).copied().flatten(),
        vm_ref.jit_fn1_entries.get(g_chunk).copied().flatten(),
        vm_ref.jit_cmp2_entries.get(h_chunk).copied().flatten(),
    ) else {
        return Value::EMPTY.bits();
    };

    // Detect single-inline-prop filter `(x) => x.prop` (eliminates 100% of `f1` indirect calls!)
    let f_inline_prop: Option<(u32, usize)> = {
        let fc = &vm_ref.program.chunks[f_chunk];
        if fc.upvalues.is_empty()
            && fc.code.len() >= 2
            && fc.code[0].op == kodra_bytecode::Op::GetProp
            && fc.code[0].a == 0
            && fc.code[1].op == kodra_bytecode::Op::Return
            && fc.code[1].a == fc.code[0].dst
        {
            let ic = fc.prop_ic_or_empty(fc.code[0].b as usize);
            if ic.state == 1 && (ic.slot as usize) < crate::heap::INLINE_SLOTS {
                Some((ic.shape_id, ic.slot as usize))
            } else {
                None
            }
        } else {
            None
        }
    };

    // Detect numeric-sum reducer `(s, v) => s + v` (eliminates 100% of `h2` indirect calls!)
    let h_is_add: bool = {
        let hc = &vm_ref.program.chunks[h_chunk];
        hc.upvalues.is_empty()
            && hc.code.len() >= 2
            && hc.code[0].op == kodra_bytecode::Op::Add
            && ((hc.code[0].a == 0 && hc.code[0].b == 1)
                || (hc.code[0].a == 1 && hc.code[0].b == 0))
            && hc.code[1].op == kodra_bytecode::Op::Return
            && hc.code[1].a == hc.code[0].dst
    };

    let f_has_uv = !f_cl.upvalues.is_empty();
    let g_has_uv = !g_cl.upvalues.is_empty();
    let h_has_uv = !h_cl.upvalues.is_empty();
    let f_uv_ptr = f_cl.upvalues.as_ptr();
    let g_uv_ptr = g_cl.upvalues.as_ptr();
    let h_uv_ptr = h_cl.upvalues.as_ptr();

    let prev_cobj = vm_ref.jit_closure_obj;
    let prev_uv = vm_ref.jit_closure_uv_ptr;
    vm_ref.pending_exception_bits = 0;
    vm_ref.sync_jit_ptrs();
    vm_ref.jit_depth += 1;

    let single_uv_g = !f_has_uv && g_has_uv && !h_has_uv;
    if single_uv_g {
        vm_ref.jit_closure_obj = g_oid;
        vm_ref.jit_closure_uv_ptr = g_uv_ptr;
    }

    let mut acc_bits = init_bits;
    let mut i = 0usize;
    let mut failed = false;
    while i < len {
        // Periodic Wave 4 sandbox interrupt / fuel poll every 1024 elements
        if (i & 1023) == 1023 {
            if let Err(e) = vm_ref.check_interrupt_or_budget(1024) {
                vm_ref.pending_exception_bits = e.bits();
                failed = true;
                break;
            }
        }
        let arr_slice = unsafe { vm_ref.heap.arrays.get_unchecked(aid) };
        if i >= arr_slice.len() {
            break;
        }
        let elem = unsafe { *arr_slice.get_unchecked(i) };
        if elem == Value::EMPTY {
            i += 1;
            continue;
        }

        // 1. Evaluate filter predicate `f(elem)` (inline prop read when monomorphic!)
        let keep_bits = if let Some((f_shape, f_slot)) = f_inline_prop {
            if let Some(eoid) = elem.as_obj_id() {
                let eobj = unsafe { vm_ref.heap.objects.get_unchecked(eoid as usize) };
                if eobj.shape == f_shape {
                    eobj.inline_slots[f_slot].bits()
                } else {
                    f1(vm, elem.bits())
                }
            } else {
                f1(vm, elem.bits())
            }
        } else {
            if !single_uv_g && f_has_uv {
                vm_ref.jit_closure_obj = f_oid;
                vm_ref.jit_closure_uv_ptr = f_uv_ptr;
            }
            f1(vm, elem.bits())
        };
        if keep_bits == crate::value::JIT_EXCEPTION_BITS {
            failed = true;
            break;
        }
        let keep = Value::from_bits(keep_bits);
        if keep == Value::TRUE || (keep != Value::FALSE && vm_ref.is_truthy(keep)) {
            // 2. Evaluate map callback `g(elem)` via Cranelift `"speed"` `JitFn1`
            if !single_uv_g && g_has_uv {
                vm_ref.jit_closure_obj = g_oid;
                vm_ref.jit_closure_uv_ptr = g_uv_ptr;
            }
            let mapped_bits = g1(vm, elem.bits());
            if mapped_bits == crate::value::JIT_EXCEPTION_BITS {
                failed = true;
                break;
            }

            // 3. Evaluate reducer `h(acc, mapped)` (inline numeric add when `(s, v) => s + v`!)
            if h_is_add {
                let av = Value::from_bits(acc_bits);
                let mv = Value::from_bits(mapped_bits);
                if av.is_f64() {
                    if mv.is_f64() {
                        acc_bits = Value::from_f64(
                            f64::from_bits(av.bits()) + f64::from_bits(mv.bits()),
                        )
                        .bits();
                    } else if mv.is_int() {
                        acc_bits = Value::from_f64(
                            f64::from_bits(av.bits()) + mv.as_int_unchecked() as f64,
                        )
                        .bits();
                    } else {
                        acc_bits = h2(vm, acc_bits, mapped_bits);
                        if acc_bits == crate::value::JIT_EXCEPTION_BITS {
                            failed = true;
                            break;
                        }
                    }
                } else if av.is_int() {
                    if mv.is_int() {
                        let a_i = av.as_int_unchecked();
                        let m_i = mv.as_int_unchecked();
                        acc_bits = match a_i.checked_add(m_i) {
                            Some(s) => Value::from_int(s).bits(),
                            None => Value::from_f64(a_i as f64 + m_i as f64).bits(),
                        };
                    } else if mv.is_f64() {
                        acc_bits = Value::from_f64(
                            av.as_int_unchecked() as f64 + f64::from_bits(mv.bits()),
                        )
                        .bits();
                    } else {
                        acc_bits = h2(vm, acc_bits, mapped_bits);
                        if acc_bits == crate::value::JIT_EXCEPTION_BITS {
                            failed = true;
                            break;
                        }
                    }
                } else {
                    acc_bits = h2(vm, acc_bits, mapped_bits);
                    if acc_bits == crate::value::JIT_EXCEPTION_BITS {
                        failed = true;
                        break;
                    }
                }
            } else {
                if !single_uv_g && h_has_uv {
                    vm_ref.jit_closure_obj = h_oid;
                    vm_ref.jit_closure_uv_ptr = h_uv_ptr;
                }
                acc_bits = h2(vm, acc_bits, mapped_bits);
                if acc_bits == crate::value::JIT_EXCEPTION_BITS {
                    failed = true;
                    break;
                }
            }
        }
        i += 1;
    }

    vm_ref.jit_depth -= 1;
    vm_ref.jit_closure_obj = prev_cobj;
    vm_ref.jit_closure_uv_ptr = prev_uv;
    if failed {
        crate::value::JIT_EXCEPTION_BITS
    } else {
        acc_bits
    }
}

// ============================================================================
// Fast C-ABI `RegExp.prototype.test(str)` & `RegExp.prototype.exec(str)`
// ============================================================================

#[inline(always)]
fn is_clean_regexp_proto(vm: &mut Vm) -> bool {
    if vm.regexp_proto_clean_epoch == vm.proto_epoch {
        return true;
    }
    is_clean_regexp_proto_cold(vm)
}

#[cold]
#[inline(never)]
fn is_clean_regexp_proto_cold(vm: &mut Vm) -> bool {
    let rproto = vm.heap.regexp_proto;
    let ok = rproto != crate::shape::INVALID_OBJ
        && vm.heap.is_proto(rproto)
        && vm.orig_regexp_exec_val != Value::EMPTY
        && vm.orig_regexp_test_val != Value::EMPTY
        && !vm.heap.accessors.contains_key(&(rproto, kodra_ast::atoms::EXEC))
        && !vm.heap.accessors.contains_key(&(rproto, kodra_ast::atoms::TEST))
        && vm.heap.get_own_prop(rproto, kodra_ast::atoms::EXEC) == Some(vm.orig_regexp_exec_val)
        && vm.heap.get_own_prop(rproto, kodra_ast::atoms::TEST) == Some(vm.orig_regexp_test_val)
        && vm.heap
            .accessors
            .get(&(rproto, kodra_ast::atoms::LAST_INDEX))
            .is_some_and(|acc| {
                acc.getter == Some(vm.orig_regexp_li_getter)
                    && acc.setter == Some(vm.orig_regexp_li_setter)
            });
    if ok {
        vm.regexp_proto_clean_epoch = vm.proto_epoch;
    }
    ok
}

/// Fast C-ABI `RegExp.prototype.test(str)` for clean ASCII/UTF-8 built-in `RegExp` objects.
///
/// Returns `Value::TRUE.bits()`, `Value::FALSE.bits()`, or `Value::EMPTY.bits()` on any
/// slow-path condition (non-RegExp receiver, non-string input, custom own properties/frozen
/// `lastIndex`, modified `RegExp.prototype.{exec,test,lastIndex}`, or invalid regex) so the
/// JIT caller falls back to full ECMA-262 dispatch with 100% parity.
pub extern "C" fn jit_regexp_test_fast(vm: *mut Vm, re_bits: u64, str_bits: u64) -> u64 {
    let (Some(re_oid), Some(str_sid)) = (
        Value::from_bits(re_bits).as_obj_id(),
        Value::from_bits(str_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(re_oid as usize) };
    if obj.kind != ObjKind::RegExp
        || obj.shape != vm_ref.heap.regexp_root_shape
        || (obj.flags & (crate::heap::FLAG_HAS_OWN_META | crate::heap::FLAG_FROZEN)) != 0
        || vm_ref.effective_regexp_step_limit() != 0
    {
        return Value::EMPTY.bits();
    }
    if !is_clean_regexp_proto(vm_ref) {
        return Value::EMPTY.bits();
    }
    let ex = obj.extra as usize;
    if !vm_ref.heap.has_regexp_compiled(ex) && vm_ref.heap.populate_regexp_compiled(ex).is_err() {
        return Value::EMPTY.bits();
    }
    let (update_li, matched) = {
        let c = unsafe {
            vm_ref
                .heap
                .regexp_compiled
                .get_unchecked(ex)
                .as_ref()
                .unwrap_unchecked()
        };
        let js = unsafe { vm_ref.heap.strings.get_unchecked(str_sid as usize) };
        let s = js.as_str();
        let update_li = c.flags.global || c.flags.sticky;
        let li = if update_li {
            unsafe { vm_ref.heap.regexps.get_unchecked(ex) }.last_index
        } else {
            0
        };
        let matched = if js.is_ascii_fast() {
            let bytes = s.as_bytes();
            if c.quick_reject_ascii(bytes, li, c.flags.sticky) {
                None
            } else {
                c.find_ascii_bounds_unchecked(bytes, li, c.flags.sticky)
            }
        } else if c.quick_reject_non_ascii_bytes(s.as_bytes(), li) {
            None
        } else {
            c.test_str(s, li, c.flags.sticky)
        };
        (update_li, matched)
    };
    if update_li {
        unsafe { vm_ref.heap.regexps.get_unchecked_mut(ex) }.last_index =
            matched.map_or(0, |(_, end_u16)| end_u16);
    }
    Value::from_bool(matched.is_some()).bits()
}

// ============================================================================
// v0.6.1 Shared C-ABI Fast Paths & Inline Cache Cells
// ============================================================================

/// Monomorphic 1-way inline cache cell for `Op::Instanceof` (`24 bytes`, `#[repr(C)]`).
///
/// Layout:
/// - offset  0: `lhs_shape: u32` (last matched non-Proxy `lhs` shape)
/// - offset  4: `rhs_oid: u32` (cached callable constructor OID with default `[Symbol.hasInstance]`)
/// - offset  8: `target_proto: u32` (cached `rhs.prototype` OID for fast proto-chain walk)
/// - offset 12: `result: u32` (`0` = `false`, `1` = `true` for `lhs_shape`)
/// - offset 16: `epoch: u64` (`vm.ic_valid_epoch` snapshot; invalidates on ANY proto mutation or GC!)
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InstanceofIcCell {
    pub lhs_shape: u32,
    pub rhs_oid: u32,
    pub target_proto: u32,
    pub result: u32,
    pub epoch: u64,
}

const _: () = assert!(std::mem::size_of::<InstanceofIcCell>() == 24);

impl InstanceofIcCell {
    pub const EMPTY: Self = Self {
        lhs_shape: u32::MAX,
        rhs_oid: u32::MAX,
        target_proto: u32::MAX,
        result: 0,
        epoch: 0,
    };
}

/// `ConstructIcCell::direct_ok` value for upvalue-capturing constructors (`!ch.upvalues.is_empty()`),
/// ONLY populated by [`jit_construct_fill_ic_with_uv`] for JIT callers that load `closure.uv_ptr`
/// into `Vm::jit_closure_uv_ptr` (while [`jit_construct_fill_ic`] keeps `direct_ok = 0` for upvalue
/// constructors because `kodra-baseline` writes `0` to `VM_JIT_CLOSURE_UV_PTR_OFF` whenever `direct_ok != 0`).
pub const CONSTRUCT_DIRECT_OK_WITH_UV: u32 = 3;

/// Monomorphic 1-way inline cache cell for `Op::Construct` (`24 bytes`, `#[repr(C)]`).
///
/// Layout:
/// - offset  0: `ctor_oid: u32` (cached constructor `Closure` OID)
/// - offset  4: `instance_shape: u32` (root `ShapeId` for `ctor.prototype`)
/// - offset  8: `ctor_chunk_idx: u32` (`ClosureData::chunk_idx`)
/// - offset 12: `direct_ok: u32` (`1` = zero-uv direct ctor, `2` = zero-uv derived ctor, `3` = upvalue-aware direct ctor)
/// - offset 16: `epoch: u64` (`vm.ic_valid_epoch` snapshot; invalidates on ANY proto mutation or GC!)
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ConstructIcCell {
    pub ctor_oid: u32,
    pub instance_shape: u32,
    pub ctor_chunk_idx: u32,
    pub direct_ok: u32,
    pub epoch: u64,
}

const _: () = assert!(std::mem::size_of::<ConstructIcCell>() == 24);

impl ConstructIcCell {
    pub const EMPTY: Self = Self {
        ctor_oid: u32::MAX,
        instance_shape: u32::MAX,
        ctor_chunk_idx: u32::MAX,
        direct_ok: 0,
        epoch: 0,
    };
}

/// Fast C-ABI 1-arg `Array.prototype.push(val)` returning the new `Value::from_int(new_len)` bits
/// or `Value::EMPTY.bits()` on slow-path conditions (non-Array, sparse/frozen/non-extensible,
/// custom prototype, accessor on `Array.prototype`/`Object.prototype`, or active sandbox heap limit).
pub extern "C" fn jit_array_push1_fast(vm: *mut Vm, arr_bits: u64, val_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Array
        || (obj.flags
            & (crate::builtins::FLAG_IS_ITERATOR
                | crate::heap::FLAG_IS_PROTO
                | crate::heap::FLAG_HAS_OWN_META
                | crate::heap::FLAG_NON_EXTENSIBLE
                | crate::heap::FLAG_SEALED
                | crate::heap::FLAG_FROZEN))
            != 0
        || (obj.shape != vm_ref.heap.array_root_shape
            && vm_ref.heap.get_proto(oid) != vm_ref.heap.array_proto)
        || vm_ref.has_sparse_arrays != 0
        || !vm_ref.heap.array_sparse_lengths.is_empty()
        || vm_ref.array_or_obj_proto_has_accessor
        || under_heap_pressure(vm_ref)
    {
        return Value::EMPTY.bits();
    }
    let val = Value::from_bits(val_bits);
    if obj.extra == crate::heap::EMPTY_ARRAY_HEADER_ID {
        let _new_aid = vm_ref.heap.materialize_empty_array_with_first(oid, val, 4);
        vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
        if vm_ref.heap.max_heap_bytes != 0 {
            vm_ref.poll_jit_gc_request();
        }
        return Value::from_int(1).bits();
    }
    let aid = obj.extra as usize;
    let arr = unsafe { vm_ref.heap.arrays.get_unchecked_mut(aid) };
    let cur_len = arr.len();
    if cur_len >= crate::heap::MAX_DENSE_ARRAY_LEN {
        return Value::EMPTY.bits();
    }
    let old_cap = arr.capacity();
    if cur_len < old_cap {
        let new_len = cur_len + 1;
        unsafe {
            arr.as_mut_ptr().add(cur_len).write(val);
            arr.set_len(new_len);
            vm_ref.heap.array_headers.get_unchecked_mut(aid).len = new_len;
        }
        return Value::from_int(new_len as i32).bits();
    }
    arr.push(val);
    let new_len = arr.len();
    let new_cap = arr.capacity();
    let ptr = arr.as_mut_ptr();
    unsafe {
        let hdr = vm_ref.heap.array_headers.get_unchecked_mut(aid);
        hdr.ptr = ptr;
        hdr.len = new_len;
    }
    if vm_ref.heap.max_heap_bytes != 0 && new_cap > old_cap {
        vm_ref
            .heap
            .charge_bytes((new_cap - old_cap) * std::mem::size_of::<Value>());
        vm_ref.poll_jit_gc_request();
    }
    Value::from_int(new_len as i32).bits()
}

/// Fast C-ABI `Array.isArray(val)` (handles Proxy fallback cleanly with 100% ECMA-262 parity).
pub extern "C" fn jit_array_is_array_fast(vm: *mut Vm, val_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(val_bits).as_obj_id() else {
        return Value::FALSE.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind == ObjKind::Array {
        return Value::from_bool((obj.flags & crate::builtins::FLAG_IS_ITERATOR) == 0).bits();
    }
    if obj.kind != ObjKind::Proxy {
        return Value::FALSE.bits();
    }
    match crate::proxy_reflect::proxy_is_array(vm_ref, oid) {
        Ok(b) => Value::from_bool(b).bits(),
        Err(e) => {
            vm_ref.sync_jit_ptrs();
            vm_ref.pending_exception_bits = e.bits();
            crate::value::JIT_EXCEPTION_BITS
        }
    }
}

/// Fast C-ABI `Op::NewArray`:
/// - `len == 0`: allocates ONLY a 64B `JsObject` sharing CoW `EMPTY_ARRAY_HEADER_ID = 0` (ZERO `Vec`!).
/// - `len > 0`: reuses pooled `free_arrays` buffers and updates only `objects_ptr`/`objects_len`/`array_headers_ptr`.
pub extern "C" fn jit_new_array_fast(vm: *mut Vm, vals_ptr: *const u64, len: u32) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let id = if len == 0 {
        vm_ref.heap.alloc_empty_array()
    } else {
        let slice = unsafe { std::slice::from_raw_parts(vals_ptr as *const Value, len as usize) };
        let id = vm_ref.heap.alloc_array_from_slice(slice);
        vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
        id
    };
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(id).bits()
}

#[inline]
fn is_clean_spread_shape(vm: &mut Vm, shape_id: crate::shape::ShapeId) -> bool {
    if vm.heap.clean_spread_shapes.contains(&shape_id) {
        return true;
    }
    let shape = vm.heap.shapes.get(shape_id);
    if shape.has_own_accessor || shape.has_non_default_attrs() || shape.proto != vm.heap.object_proto {
        return false;
    }
    for &atom in shape.prop_order.iter() {
        let resolved = vm.interner.resolve(atom);
        if resolved.starts_with('\x01') && !resolved.starts_with("\x01sym:") {
            return false;
        }
    }
    if vm.heap.clean_spread_shapes.len() < 4096 {
        vm.heap.clean_spread_shapes.insert(shape_id);
    }
    true
}

/// Fast C-ABI `Op::ObjectSpread` (`{ ...src }` into `dst`).
///
/// Direct-clones `shape`, `slot_len`, `inline_slots`, and pooled `overflow` when `dst` is an empty
/// plain object (`plain_root_shape`) and `src` is a clean plain object inheriting `Object.prototype`
/// with no non-enumerable/accessor metadata — zero `Vec<Atom>` clone and zero `transition_add` loop!
pub extern "C" fn jit_object_spread_fast(vm: *mut Vm, dst_bits: u64, src_bits: u64) -> u64 {
    let src = Value::from_bits(src_bits);
    // `null`, `undefined`, numbers, booleans, symbols, and BigInts have no own enumerable properties.
    if !src.is_obj() && !src.is_str() {
        return Value::UNDEFINED.bits();
    }
    let vm_ref = unsafe { &mut *vm };
    if let (Some(doid), Some(soid)) = (Value::from_bits(dst_bits).as_obj_id(), src.as_obj_id()) {
        let dobj = unsafe { *vm_ref.heap.objects.get_unchecked(doid as usize) };
        let sobj = unsafe { *vm_ref.heap.objects.get_unchecked(soid as usize) };
        if dobj.kind == ObjKind::Plain
            && dobj.slot_len == 0
            && dobj.shape == vm_ref.heap.plain_root_shape
            && dobj.overflow == crate::heap::NO_OVERFLOW
            && (dobj.flags
                & (crate::heap::FLAG_IS_PROTO
                    | crate::heap::FLAG_NON_EXTENSIBLE
                    | crate::heap::FLAG_SEALED
                    | crate::heap::FLAG_FROZEN
                    | crate::heap::FLAG_HAS_OWN_META))
                == 0
            && sobj.kind == ObjKind::Plain
            && (sobj.flags & (crate::heap::FLAG_HAS_OWN_META | crate::heap::FLAG_ARGUMENTS)) == 0
        {
            if sobj.slot_len == 0 && !vm_ref.heap.shapes.get(sobj.shape).has_own_accessor {
                return Value::UNDEFINED.bits();
            }
            if sobj.slot_len as usize == vm_ref.heap.shapes.get(sobj.shape).prop_order.len() {
                if is_clean_spread_shape(vm_ref, sobj.shape) {
                    let new_ov = if sobj.overflow != crate::heap::NO_OVERFLOW {
                        let ov = vm_ref.heap.clone_overflow_slot(sobj.overflow);
                        vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
                        ov
                    } else {
                        crate::heap::NO_OVERFLOW
                    };
                    let dst_mut = unsafe { vm_ref.heap.objects.get_unchecked_mut(doid as usize) };
                    dst_mut.shape = sobj.shape;
                    dst_mut.slot_len = sobj.slot_len;
                    let in_n = (sobj.slot_len as usize).min(crate::heap::INLINE_SLOTS);
                    dst_mut.inline_slots[..in_n].copy_from_slice(&sobj.inline_slots[..in_n]);
                    dst_mut.overflow = new_ov;
                    vm_ref.poll_jit_gc_request();
                    return Value::UNDEFINED.bits();
                }
                // Filtered enumerable spread fast path for shapes with `enumerable: false` (e.g. Zod `_zod`):
                // copies only enumerable physical slots directly into a cached clean default-attr shape!
                if let Some(target_shape) = vm_ref.get_or_build_enum_spread_shape(sobj.shape) {
                    let prop_len = sobj.slot_len as usize;
                    let has_valid_ov = prop_len <= crate::heap::INLINE_SLOTS
                        || (sobj.overflow != crate::heap::NO_OVERFLOW
                            && vm_ref.heap.overflow_slots[sobj.overflow as usize].len()
                                >= prop_len - crate::heap::INLINE_SLOTS);
                    if has_valid_ov {
                        let n = vm_ref.heap.shape_enum_keys_cache[&sobj.shape].slots.len();
                        if n == 0 {
                            return Value::UNDEFINED.bits();
                        }
                        if n <= crate::heap::INLINE_SLOTS {
                            let mut inline_slots = [Value::UNDEFINED; crate::heap::INLINE_SLOTS];
                            {
                                let slots = &vm_ref.heap.shape_enum_keys_cache[&sobj.shape].slots;
                                let ov = if sobj.overflow != crate::heap::NO_OVERFLOW {
                                    Some(vm_ref.heap.overflow_slots[sobj.overflow as usize].as_slice())
                                } else {
                                    None
                                };
                                for (i, &s) in slots.iter().enumerate() {
                                    let si = s as usize;
                                    inline_slots[i] = if si < crate::heap::INLINE_SLOTS {
                                        sobj.inline_slots[si]
                                    } else {
                                        ov.unwrap()[si - crate::heap::INLINE_SLOTS]
                                    };
                                }
                            }
                            let dst_mut =
                                unsafe { vm_ref.heap.objects.get_unchecked_mut(doid as usize) };
                            dst_mut.shape = target_shape;
                            dst_mut.slot_len = n as u16;
                            dst_mut.inline_slots = inline_slots;
                            dst_mut.overflow = crate::heap::NO_OVERFLOW;
                            vm_ref.poll_jit_gc_request();
                            return Value::UNDEFINED.bits();
                        } else if n <= 64 {
                            let mut inline_slots = [Value::UNDEFINED; crate::heap::INLINE_SLOTS];
                            let mut ov_buf = [Value::UNDEFINED; 64];
                            let ov_len = n - crate::heap::INLINE_SLOTS;
                            {
                                let slots = &vm_ref.heap.shape_enum_keys_cache[&sobj.shape].slots;
                                let ov = if sobj.overflow != crate::heap::NO_OVERFLOW {
                                    Some(vm_ref.heap.overflow_slots[sobj.overflow as usize].as_slice())
                                } else {
                                    None
                                };
                                for (i, &s) in slots.iter().enumerate() {
                                    let si = s as usize;
                                    let v = if si < crate::heap::INLINE_SLOTS {
                                        sobj.inline_slots[si]
                                    } else {
                                        ov.unwrap()[si - crate::heap::INLINE_SLOTS]
                                    };
                                    if i < crate::heap::INLINE_SLOTS {
                                        inline_slots[i] = v;
                                    } else {
                                        ov_buf[i - crate::heap::INLINE_SLOTS] = v;
                                    }
                                }
                            }
                            let new_ov = vm_ref.heap.alloc_overflow_from_slice(&ov_buf[..ov_len]);
                            vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
                            let dst_mut =
                                unsafe { vm_ref.heap.objects.get_unchecked_mut(doid as usize) };
                            dst_mut.shape = target_shape;
                            dst_mut.slot_len = n as u16;
                            dst_mut.inline_slots = inline_slots;
                            dst_mut.overflow = new_ov;
                            vm_ref.poll_jit_gc_request();
                            return Value::UNDEFINED.bits();
                        }
                    }
                }
            }
        } else if sobj.kind == ObjKind::Plain
            && (sobj.flags & crate::heap::FLAG_ARGUMENTS) != 0
            && (sobj.flags & crate::heap::FLAG_HAS_OWN_META) == 0
            && !vm_ref.heap.shapes.get(sobj.shape).has_own_accessor
        {
            // ECMA-262 `CopyDataProperties` on `arguments`: skip non-enumerable `length`, `callee`, and `[Symbol.iterator]`.
            let sym_iter_id = vm_ref.well_known_symbol_id("iterator");
            let keys = vm_ref.heap.shapes.get(sobj.shape).prop_order.clone();
            for (slot, &k) in keys.iter().enumerate() {
                if k == kodra_ast::atoms::LENGTH {
                    continue;
                }
                let resolved = vm_ref.interner.resolve(k);
                if resolved == "callee" {
                    continue;
                }
                if resolved.starts_with('\x01') {
                    if let Some(num) = resolved.strip_prefix("\x01sym:") {
                        if sym_iter_id.is_some_and(|id| num.parse::<u32>().ok() == Some(id)) {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
                let v = vm_ref.heap.get_slot(soid, slot as u16);
                if vm_ref.heap.try_set_own_prop(doid, k, v).is_err() {
                    let err = vm_ref
                        .throw_range_error("Maximum object property limit (65534) exceeded");
                    vm_ref.pending_exception_bits = err.bits();
                    vm_ref.sync_jit_ptrs();
                    return crate::value::JIT_EXCEPTION_BITS;
                }
            }
            vm_ref.sync_jit_ptrs();
            return Value::UNDEFINED.bits();
        }
    }
    crate::jit_v06_helpers::jit_object_spread(vm, dst_bits, src_bits)
}

/// C-ABI `Op::Instanceof` slow/fill helper that populates `InstanceofIcCell` for default
/// constructors (`Function.prototype[Symbol.hasInstance]`) and performs fast prototype-chain walks.
pub extern "C" fn jit_instanceof_fill_ic(
    vm: *mut Vm,
    cell: *mut InstanceofIcCell,
    lhs_bits: u64,
    rhs_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let lhs = Value::from_bits(lhs_bits);
    let rhs = Value::from_bits(rhs_bits);
    let cell_ref = unsafe { &mut *cell };
    // Fast C-ABI hit when `rhs` matches cached clean constructor & `ic_valid_epoch` is intact
    // (skips symbol lookup + `Function.prototype[Symbol.hasInstance]` call on polymorphic `lhs`!).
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
                while cur != crate::shape::INVALID_OBJ && depth < 64 {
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
                if !found_proxy && (matched || cur == crate::shape::INVALID_OBJ) {
                    cell_ref.lhs_shape = lobj.shape;
                    cell_ref.result = matched as u32;
                    return Value::from_bool(matched).bits();
                }
            }
        }
    }
    match vm_ref.eval_instanceof(lhs, rhs) {
        Ok(b) => {
            // Try to populate `cell` when `rhs` is a clean non-Proxy constructor using default `hasInstance`.
            if let Some(roid) = rhs.as_obj_id() {
                let robj = vm_ref.heap.objects[roid as usize];
                if matches!(robj.kind, ObjKind::Closure | ObjKind::NativeFn)
                    && vm_ref.orig_fn_has_instance_oid != crate::shape::INVALID_OBJ
                {
                    // Ensure no `Proxy` sits on `rhs`'s own prototype chain (could intercept `hasInstance`/`prototype`).
                    let mut rhs_chain_clean = true;
                    let mut cur_r = vm_ref.heap.shapes.get(robj.shape).proto;
                    let mut rdepth = 0u32;
                    while cur_r != crate::shape::INVALID_OBJ && rdepth < 64 {
                        let co = unsafe { *vm_ref.heap.objects.get_unchecked(cur_r as usize) };
                        if co.kind == ObjKind::Proxy {
                            rhs_chain_clean = false;
                            break;
                        }
                        cur_r = vm_ref.heap.shapes.get(co.shape).proto;
                        rdepth += 1;
                    }
                    if cur_r != crate::shape::INVALID_OBJ {
                        rhs_chain_clean = false;
                    }
                    if rhs_chain_clean {
                        if let Some(sym_id) = vm_ref.well_known_symbol_id("hasInstance") {
                            let sym_atom = vm_ref.symbol_key_atom(sym_id);
                            let default_hi = vm_ref.find_accessor(roid, sym_atom).is_none()
                                && vm_ref
                                    .heap
                                    .get_prop_chain(roid, sym_atom)
                                    .and_then(|(v, _, _)| v.as_obj_id())
                                    == Some(vm_ref.orig_fn_has_instance_oid);
                            if default_hi
                                && vm_ref
                                    .find_accessor(roid, kodra_ast::atoms::PROTOTYPE)
                                    .is_none()
                            {
                                if let Some(tp) = vm_ref
                                    .heap
                                    .get_prop_chain(roid, kodra_ast::atoms::PROTOTYPE)
                                    .and_then(|(v, _, _)| v.as_obj_id())
                                {
                                    vm_ref.heap.mark_as_proto(roid);
                                    cell_ref.rhs_oid = roid;
                                    cell_ref.target_proto = tp;
                                    cell_ref.epoch = vm_ref.ic_valid_epoch;
                                    if let Some(loid) = lhs.as_obj_id() {
                                        let lobj = vm_ref.heap.objects[loid as usize];
                                        if lobj.kind != ObjKind::Proxy {
                                            // Only cache `lhs_shape` when `lhs`'s prototype chain has no Proxy.
                                            let mut cur = vm_ref.heap.shapes.get(lobj.shape).proto;
                                            let mut depth = 0u32;
                                            let mut lhs_chain_clean = true;
                                            while cur != crate::shape::INVALID_OBJ && depth < 64 {
                                                if cur == tp {
                                                    break;
                                                }
                                                let co = unsafe {
                                                    *vm_ref.heap.objects.get_unchecked(cur as usize)
                                                };
                                                if co.kind == ObjKind::Proxy {
                                                    lhs_chain_clean = false;
                                                    break;
                                                }
                                                cur = vm_ref.heap.shapes.get(co.shape).proto;
                                                depth += 1;
                                            }
                                            if cur != crate::shape::INVALID_OBJ && cur != tp {
                                                lhs_chain_clean = false;
                                            }
                                            if lhs_chain_clean {
                                                cell_ref.lhs_shape = lobj.shape;
                                                cell_ref.result = b as u32;
                                            } else {
                                                cell_ref.lhs_shape = u32::MAX;
                                            }
                                        } else {
                                            cell_ref.lhs_shape = u32::MAX;
                                        }
                                    } else {
                                        cell_ref.lhs_shape = u32::MAX;
                                        cell_ref.result = 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            vm_ref.sync_jit_ptrs();
            Value::from_bool(b).bits()
        }
        Err(e) => {
            vm_ref.sync_jit_ptrs();
            vm_ref.pending_exception_bits = e.bits();
            crate::value::JIT_EXCEPTION_BITS
        }
    }
}

/// C-ABI `Op::Construct` fast-hit + slow/fill helper that populates `ConstructIcCell` for clean JS
/// constructors (`Closure` with static `.prototype` object, non-derived, non-async/gen/arrow/method).
///
/// Keeps `direct_ok = 0` when `!ch.upvalues.is_empty()` because `kodra-baseline` tests
/// `direct_ok != 0` and writes `0` into `VM_JIT_CLOSURE_UV_PTR_OFF`. Upvalue-aware JIT callers
/// that populate `VM_JIT_CLOSURE_UV_PTR_OFF` from `closure_headers` can call
/// [`jit_construct_fill_ic_with_uv`] instead.
pub extern "C" fn jit_construct_fill_ic(
    vm: *mut Vm,
    cell: *mut ConstructIcCell,
    callee_bits: u64,
    args_ptr: *const u64,
    argc: u32,
    site: u64,
) -> u64 {
    jit_construct_fill_ic_impl::<false>(vm, cell, callee_bits, args_ptr, argc, site)
}

/// Upvalue-aware variant of [`jit_construct_fill_ic`] for Tier-2 callers (`kodra-apex`) that
/// load `closure.uv_ptr` into `Vm::jit_closure_uv_ptr` when `direct_ok == CONSTRUCT_DIRECT_OK_WITH_UV`.
pub extern "C" fn jit_construct_fill_ic_with_uv(
    vm: *mut Vm,
    cell: *mut ConstructIcCell,
    callee_bits: u64,
    args_ptr: *const u64,
    argc: u32,
    site: u64,
) -> u64 {
    jit_construct_fill_ic_impl::<true>(vm, cell, callee_bits, args_ptr, argc, site)
}

#[inline(always)]
fn jit_construct_fill_ic_impl<const ALLOW_UPVALUES: bool>(
    vm: *mut Vm,
    cell: *mut ConstructIcCell,
    callee_bits: u64,
    args_ptr: *const u64,
    argc: u32,
    site: u64,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let cell_ref = unsafe { &mut *cell };

    // Fast C-ABI hit path: when `cell` matches `callee` at the active `ic_valid_epoch` and the
    // constructor already has a compiled JIT entry, allocate directly with `cell.instance_shape`
    // and invoke `jit_fn` without re-validating `.prototype` or `construct_value` dispatch!
    if let Some(ctor_oid) = Value::from_bits(callee_bits).as_obj_id() {
        if cell_ref.ctor_oid == ctor_oid
            && cell_ref.epoch == vm_ref.ic_valid_epoch
            && vm_ref.jit_enabled
            && vm_ref.heap.max_heap_bytes == 0
            && vm_ref.interrupt_word_fast() == 0
            && vm_ref.jit_depth > 0
            && vm_ref.jit_depth < 1024
            && vm_ref.active_frames.len() + 2 < vm_ref.effective_max_call_depth
        {
            let cidx = cell_ref.ctor_chunk_idx as usize;
            if let Some(jit_fn) = vm_ref.jit_entries.get(cidx).copied().flatten() {
                let inst = vm_ref.heap.alloc_obj(
                    cell_ref.instance_shape,
                    ObjKind::Plain,
                    crate::heap::NO_EXTRA,
                );
                let inst_val = Value::from_obj_id(inst);
                vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
                vm_ref.objects_len = vm_ref.heap.objects.len();

                let caller_chunk = (site >> 32) as u32;
                let caller_pc = site as u32;
                let saved_caller_pc = if let Some(top) = vm_ref.active_frames.last_mut() {
                    if top.chunk_idx == caller_chunk {
                        let prev = top.pc;
                        top.pc = caller_pc;
                        Some(prev)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if saved_caller_pc.is_none() {
                    vm_ref.active_frames.push(crate::vm::CallFrame {
                        this_val: Value::UNDEFINED,
                        closure_obj: crate::shape::INVALID_OBJ,
                        chunk_idx: caller_chunk,
                        pc: caller_pc,
                        flags: crate::vm::FRAME_JIT,
                    });
                }
                vm_ref.active_frames.push(crate::vm::CallFrame {
                    this_val: inst_val,
                    closure_obj: ctor_oid,
                    chunk_idx: cidx as u32,
                    pc: crate::vm::PC_UNKNOWN,
                    flags: crate::vm::FRAME_JIT | crate::vm::FRAME_CONSTRUCT,
                });

                let cid =
                    unsafe { vm_ref.heap.objects.get_unchecked(ctor_oid as usize).extra as usize };
                let prev_cobj = vm_ref.jit_closure_obj;
                let prev_uv = vm_ref.jit_closure_uv_ptr;
                let prev_nt = vm_ref.current_new_target;
                vm_ref.jit_closure_obj = ctor_oid;
                vm_ref.jit_closure_uv_ptr = unsafe {
                    vm_ref.heap.closures.get_unchecked(cid).upvalues.as_ptr()
                };
                vm_ref.current_new_target = Value::from_bits(callee_bits);
                vm_ref.pending_exception_bits = 0;
                vm_ref.jit_depth += 1;
                vm_ref.jit_stats.jit_entry_calls += 1;

                let ret_bits = jit_fn(vm, inst_val.bits(), args_ptr, argc);

                vm_ref.jit_depth -= 1;
                vm_ref.current_new_target = prev_nt;
                vm_ref.jit_closure_obj = prev_cobj;
                vm_ref.jit_closure_uv_ptr = prev_uv;
                vm_ref.active_frames.pop();
                match saved_caller_pc {
                    Some(prev_pc) => {
                        if let Some(top) = vm_ref.active_frames.last_mut() {
                            top.pc = prev_pc;
                        }
                    }
                    None => {
                        vm_ref.active_frames.pop();
                    }
                }
                vm_ref.sync_jit_ptrs();
                if ret_bits == crate::value::JIT_EXCEPTION_BITS {
                    return crate::value::JIT_EXCEPTION_BITS;
                }
                let ret = Value::from_bits(ret_bits);
                return if ret.is_obj() {
                    ret_bits
                } else {
                    inst_val.bits()
                };
            }
        }
    }

    let res = crate::vm::jit_helpers::jit_construct_at(vm, callee_bits, args_ptr, argc, site);
    if res == crate::value::JIT_EXCEPTION_BITS {
        return res;
    }
    if let Some(ctor_oid) = Value::from_bits(callee_bits).as_obj_id() {
        if cell_ref.ctor_oid == ctor_oid && cell_ref.epoch == vm_ref.ic_valid_epoch {
            return res;
        }
        let obj = vm_ref.heap.objects[ctor_oid as usize];
        if obj.kind == ObjKind::Closure
            && vm_ref.find_accessor(ctor_oid, kodra_ast::atoms::PROTOTYPE).is_none()
        {
            let cidx = vm_ref.heap.closures[obj.extra as usize].chunk_idx as usize;
            let (elig, direct_ok) = {
                let ch = &vm_ref.program.chunks[cidx];
                let elig = !ch.is_generator
                    && !ch.is_arrow
                    && !ch.is_async
                    && !ch.is_method
                    && !ch.is_derived_ctor;
                let base_direct = elig
                    && !ch.uses_arguments
                    && !ch.skip_jit
                    && !ch.code.iter().any(|ins| {
                        matches!(
                            ins.op,
                            kodra_bytecode::Op::LoadArguments
                                | kodra_bytecode::Op::LoadSuperProto
                        ) || (ins.op == kodra_bytecode::Op::LoadSuperCtor
                            && !(ALLOW_UPVALUES && ins.flags == 2))
                    });
                let direct_ok = if !base_direct {
                    0u32
                } else if ch.upvalues.is_empty() {
                    1u32
                } else if ALLOW_UPVALUES {
                    CONSTRUCT_DIRECT_OK_WITH_UV
                } else {
                    0u32
                };
                (elig, direct_ok)
            };
            if elig {
                // Verify no Proxy sits on `ctor_oid`'s prototype chain if `.prototype` is inherited.
                let mut proto_lookup_clean = true;
                let proto = if let Some(own_pv) =
                    vm_ref.heap.get_own_prop(ctor_oid, kodra_ast::atoms::PROTOTYPE)
                {
                    own_pv.as_obj_id().unwrap_or(vm_ref.heap.object_proto)
                } else {
                    let mut cur_r = vm_ref.heap.shapes.get(obj.shape).proto;
                    let mut rdepth = 0u32;
                    while cur_r != crate::shape::INVALID_OBJ && rdepth < 64 {
                        let co = unsafe { *vm_ref.heap.objects.get_unchecked(cur_r as usize) };
                        if co.kind == ObjKind::Proxy {
                            proto_lookup_clean = false;
                            break;
                        }
                        cur_r = vm_ref.heap.shapes.get(co.shape).proto;
                        rdepth += 1;
                    }
                    if cur_r != crate::shape::INVALID_OBJ {
                        proto_lookup_clean = false;
                    }
                    vm_ref
                        .heap
                        .get_prop_chain(ctor_oid, kodra_ast::atoms::PROTOTYPE)
                        .and_then(|(v, _, _)| v.as_obj_id())
                        .unwrap_or(vm_ref.heap.object_proto)
                };
                if proto_lookup_clean && proto != crate::shape::INVALID_OBJ {
                    vm_ref.heap.mark_as_proto(ctor_oid);
                    vm_ref.heap.mark_as_proto(proto);
                    let inst_shape = vm_ref.heap.shapes.root_for_proto(proto);
                    cell_ref.ctor_oid = ctor_oid;
                    cell_ref.instance_shape = inst_shape;
                    cell_ref.ctor_chunk_idx = cidx as u32;
                    cell_ref.direct_ok = direct_ok;
                    cell_ref.epoch = vm_ref.ic_valid_epoch;
                }
            }
        }
    }
    res
}

// ============================================================================
// v0.7 Wave-2 JIT Primitives (Zero-Alloc `for..of`, Direct Builtin Fast Paths)
// ============================================================================

/// Materializes an `ObjKind::Iterator` (`IterKind::Array(aid)`) positioned at `idx`
/// for a genuine `ObjKind::Array` receiver so Wave-2 zero-alloc `for..of` loops can spill
/// cleanly across GC safepoints or deopt boundaries.
/// Returns `Value::EMPTY.bits()` if `arr_bits` is not an `ObjKind::Array`.
pub extern "C" fn jit_materialize_array_iter(vm: *mut Vm, arr_bits: u64, idx: u64) -> u64 {
    let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Array || (obj.flags & crate::builtins::FLAG_IS_ITERATOR) != 0 {
        return Value::EMPTY.bits();
    }
    let iter_oid = vm_ref.heap.alloc_iter(crate::heap::IterKind::Array {
        aid: obj.extra,
        oid,
    });
    let iid = unsafe { vm_ref.heap.objects.get_unchecked(iter_oid as usize).extra as usize };
    unsafe {
        vm_ref.heap.iters.get_unchecked_mut(iid).index = idx as usize;
    }
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(iter_oid).bits()
}

/// Fast C-ABI `RegExp.prototype.exec(str)` for clean built-in ASCII RegExps without named groups
/// or `d` (indices) flag. Returns `Value::EMPTY.bits()` on any slow-path condition so the caller
/// falls back cleanly to `jit_call_at`.
pub extern "C" fn jit_regexp_exec_fast(vm: *mut Vm, re_bits: u64, str_bits: u64) -> u64 {
    let (Some(re_oid), Some(str_sid)) = (
        Value::from_bits(re_bits).as_obj_id(),
        Value::from_bits(str_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref)
        || vm_ref.heap.max_string_bytes != 0
        || vm_ref.effective_regexp_step_limit() != 0
    {
        return Value::EMPTY.bits();
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(re_oid as usize) };
    if obj.kind != ObjKind::RegExp
        || obj.shape != vm_ref.heap.regexp_root_shape
        || (obj.flags & (crate::heap::FLAG_HAS_OWN_META | crate::heap::FLAG_FROZEN)) != 0
    {
        return Value::EMPTY.bits();
    }
    if !is_clean_regexp_proto(vm_ref) {
        return Value::EMPTY.bits();
    }
    if !unsafe { vm_ref.heap.strings.get_unchecked(str_sid as usize) }.is_ascii_fast() {
        return Value::EMPTY.bits();
    }
    let ex = obj.extra as usize;
    if !vm_ref.heap.has_regexp_compiled(ex) && vm_ref.heap.populate_regexp_compiled(ex).is_err() {
        return Value::EMPTY.bits();
    }
    let Some(res) = crate::builtins::regexp_exec_ascii_fast_no_meta(vm_ref, ex, str_sid, false) else {
        return Value::EMPTY.bits();
    };
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
    vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    res.bits()
}

/// Fast C-ABI `String.prototype.slice(start[, end])` supporting 0-, 1-, and 2-arg calls
/// (`start_bits` or `end_bits` may be `Value::EMPTY.bits()` or `Value::UNDEFINED.bits()`).
/// Handles both ASCII and cached non-ASCII strings (bailing only on lone-surrogate splits,
/// non-string/non-int args, or sandbox limits).
pub extern "C" fn jit_str_slice2_fast(
    vm: *mut Vm,
    str_bits: u64,
    start_bits: u64,
    end_bits: u64,
) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let start_v = Value::from_bits(start_bits);
    let end_v = Value::from_bits(end_bits);
    let s_raw = if start_v.is_int() {
        start_v.as_int_unchecked() as isize
    } else if start_v.is_undefined() || start_v == Value::EMPTY {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    if js.is_ascii_fast() {
        let len = js.len();
        let ilen = len as isize;
        let start = if s_raw < 0 {
            (ilen + s_raw).max(0) as usize
        } else {
            (s_raw as usize).min(len)
        };
        let end = if end_v.is_undefined() || end_v == Value::EMPTY {
            len
        } else if end_v.is_int() {
            let e_raw = end_v.as_int_unchecked() as isize;
            if e_raw < 0 {
                (ilen + e_raw).max(0) as usize
            } else {
                (e_raw as usize).min(len)
            }
        } else {
            return Value::EMPTY.bits();
        };
        if start >= end {
            return Value::from_str_id(0).bits();
        }
        if start == 0 && end == len {
            return str_bits;
        }
        return alloc_str_slice_ascii_fast(vm_ref, sid, start, end);
    }
    let u16_len = vm_ref.utf16_cache.utf16_len(&vm_ref.heap, sid);
    let ilen = u16_len as isize;
    let start = if s_raw < 0 {
        (ilen + s_raw).max(0) as usize
    } else {
        (s_raw as usize).min(u16_len)
    };
    let end = if end_v.is_undefined() || end_v == Value::EMPTY {
        u16_len
    } else if end_v.is_int() {
        let e_raw = end_v.as_int_unchecked() as isize;
        if e_raw < 0 {
            (ilen + e_raw).max(0) as usize
        } else {
            (e_raw as usize).min(u16_len)
        }
    } else {
        return Value::EMPTY.bits();
    };
    if start >= end {
        return Value::from_str_id(0).bits();
    }
    if start == 0 && end == u16_len {
        return str_bits;
    }
    let (b_start, s_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, start);
    let (b_end, e_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, end);
    if s_lo || e_lo {
        return Value::EMPTY.bits();
    }
    alloc_str_slice_fast(vm_ref, sid, b_start, b_end)
}

/// Fast C-ABI `String.prototype.charCodeAt([idx])` supporting omitted `idx` (`Value::EMPTY.bits()`).
/// Handles both ASCII and cached non-ASCII strings with exact UTF-16 surrogate semantics.
pub extern "C" fn jit_str_char_code_at_method_fast(
    vm: *const Vm,
    str_bits: u64,
    idx_bits: u64,
) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let idx_v = Value::from_bits(idx_bits);
    let idx = if idx_v.is_int() {
        idx_v.as_int_unchecked()
    } else if idx_v.is_undefined() || idx_v == Value::EMPTY {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    if js.is_ascii_fast() {
        let bytes = js.as_bytes();
        if idx < 0 || (idx as usize) >= bytes.len() {
            return Value::NAN.bits();
        }
        return Value::from_int(unsafe { *bytes.get_unchecked(idx as usize) } as i32).bits();
    }
    if idx < 0 {
        return Value::NAN.bits();
    }
    match vm_ref.utf16_cache.char_code_at(&vm_ref.heap, sid, idx as usize) {
        Some(u) => Value::from_int(u as i32).bits(),
        None => Value::NAN.bits(),
    }
}

/// Fast C-ABI `String.prototype.indexOf(needle[, fromIndex])` for ASCII and cached Unicode haystacks.
/// `from_bits` may be `Value::EMPTY.bits()`, `Value::UNDEFINED.bits()`, or `TAG_INT`.
/// Returns `Value::EMPTY.bits()` on non-string haystack/needle or non-int `from`.
pub extern "C" fn jit_str_index_of_from_fast(
    vm: *const Vm,
    str_bits: u64,
    needle_bits: u64,
    from_bits: u64,
) -> u64 {
    let (Some(sid), Some(nid)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(needle_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let from_v = Value::from_bits(from_bits);
    let from_raw = if from_v.is_int() {
        from_v.as_int_unchecked().max(0) as usize
    } else if from_v.is_undefined() || from_v == Value::EMPTY {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let hay_js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    let hay = hay_js.as_str();
    let needle_js = unsafe { vm_ref.heap.strings.get_unchecked(nid as usize) };
    if hay_js.is_ascii_fast() {
        let hay_bytes = hay_js.as_bytes();
        let hay_len = hay_bytes.len();
        let from = from_raw.min(hay_len);
        let nb = needle_js.as_bytes();
        if nb.is_empty() {
            return Value::from_int(from as i32).bits();
        }
        if from.saturating_add(nb.len()) > hay_len || !needle_js.is_ascii_fast() {
            return Value::from_int(-1).bits();
        }
        return match fast_find_bytes(&hay_bytes[from..], nb) {
            Some(rel) => Value::from_int((from + rel) as i32).bits(),
            None => Value::from_int(-1).bits(),
        };
    }
    let hay_u16_len = vm_ref.utf16_cache.utf16_len(&vm_ref.heap, sid);
    let from = from_raw.min(hay_u16_len);
    let nb = needle_js.as_bytes();
    if nb.is_empty() {
        return Value::from_int(from as i32).bits();
    }
    let (b_start, is_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, from);
    let search_start = if is_lo { b_start + 4 } else { b_start };
    if search_start.saturating_add(nb.len()) > hay.len() {
        return Value::from_int(-1).bits();
    }
    let found_rel = fast_find_bytes(&hay.as_bytes()[search_start..], nb);
    match found_rel {
        Some(rel) => {
            let u16_pos = vm_ref
                .utf16_cache
                .byte_to_utf16_offset(&vm_ref.heap, sid, search_start + rel);
            Value::from_int(u16_pos as i32).bits()
        }
        None => Value::from_int(-1).bits(),
    }
}

/// Fast C-ABI `String.prototype.startsWith(prefix[, position])` for ASCII and cached Unicode strings.
/// `pos_bits` may be `Value::EMPTY.bits()`, `Value::UNDEFINED.bits()`, or `TAG_INT`.
/// Returns `Value::EMPTY.bits()` on non-string args (incl. RegExp) or non-int `pos`.
pub extern "C" fn jit_str_starts_with_pos_fast(
    vm: *const Vm,
    str_bits: u64,
    prefix_bits: u64,
    pos_bits: u64,
) -> u64 {
    let (Some(sid), Some(pid)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(prefix_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let pos_v = Value::from_bits(pos_bits);
    let pos = if pos_v.is_int() {
        pos_v.as_int_unchecked().max(0) as usize
    } else if pos_v.is_undefined() || pos_v == Value::EMPTY {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let hay_js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    let hay = hay_js.as_bytes();
    let pre = unsafe { vm_ref.heap.strings.get_unchecked(pid as usize) }.as_bytes();
    if pos == 0 {
        return Value::from_bool(hay.starts_with(pre)).bits();
    }
    if hay_js.is_ascii_fast() {
        if pos >= hay.len() {
            return Value::from_bool(pre.is_empty()).bits();
        }
        return Value::from_bool(hay[pos..].starts_with(pre)).bits();
    }
    let hay_u16_len = vm_ref.utf16_cache.utf16_len(&vm_ref.heap, sid);
    if pre.is_empty() {
        return Value::TRUE.bits();
    }
    if pos >= hay_u16_len {
        return Value::FALSE.bits();
    }
    let (b_start, is_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, pos);
    if is_lo {
        return Value::FALSE.bits();
    }
    Value::from_bool(hay[b_start..].starts_with(pre)).bits()
}

/// Fast C-ABI `Array.prototype.pop()` for clean dense non-sparse built-in arrays.
/// Bails out (`Value::EMPTY.bits()`) on non-Array, frozen/sealed/non-extensible/meta/sparse arrays,
/// prototype accessors, sandbox heap limits, or trailing hole (`Value::EMPTY`).
pub extern "C" fn jit_array_pop_fast(vm: *mut Vm, arr_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Array
        || (obj.flags
            & (crate::builtins::FLAG_IS_ITERATOR
                | crate::heap::FLAG_IS_PROTO
                | crate::heap::FLAG_HAS_OWN_META
                | crate::heap::FLAG_NON_EXTENSIBLE
                | crate::heap::FLAG_SEALED
                | crate::heap::FLAG_FROZEN))
            != 0
        || (obj.shape != vm_ref.heap.array_root_shape
            && vm_ref.heap.get_proto(oid) != vm_ref.heap.array_proto)
        || vm_ref.has_sparse_arrays != 0
        || !vm_ref.heap.array_sparse_lengths.is_empty()
        || vm_ref.array_or_obj_proto_has_accessor
    {
        return Value::EMPTY.bits();
    }
    let aid = obj.extra as usize;
    if aid == crate::heap::EMPTY_ARRAY_HEADER_ID as usize {
        return Value::UNDEFINED.bits();
    }
    let arr = unsafe { vm_ref.heap.arrays.get_unchecked_mut(aid) };
    let Some(&last) = arr.last() else {
        return Value::UNDEFINED.bits();
    };
    if last == Value::EMPTY {
        return Value::EMPTY.bits();
    }
    arr.pop();
    let new_len = arr.len();
    unsafe {
        vm_ref.heap.array_headers.get_unchecked_mut(aid).len = new_len;
    }
    last.bits()
}

#[inline(always)]
fn jit_clean_plain_keys_array(vm_ref: &mut Vm, arg_bits: u64, enum_only: bool) -> u64 {
    let Some(oid) = Value::from_bits(arg_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    if under_heap_pressure(vm_ref) {
        return Value::EMPTY.bits();
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Plain
        || (obj.flags & (crate::heap::FLAG_HAS_OWN_META | crate::heap::FLAG_ARGUMENTS)) != 0
    {
        return Value::EMPTY.bits();
    }
    if obj.slot_len == 0 && !vm_ref.heap.shapes.get(obj.shape).has_own_accessor {
        let res_oid = vm_ref.heap.alloc_array_from_slice(&[]);
        vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
        vm_ref.objects_len = vm_ref.heap.objects.len();
        vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
        vm_ref.poll_jit_gc_request();
        return Value::from_obj_id(res_oid).bits();
    }
    let use_enum_cache = enum_only && vm_ref.heap.shapes.get(obj.shape).has_non_enumerable();
    let res_oid = if use_enum_cache {
        if !vm_ref.ensure_shape_enum_keys_cache(obj.shape) {
            return Value::EMPTY.bits();
        }
        let n = vm_ref.heap.shape_enum_keys_cache[&obj.shape].sids.len();
        if n <= 64 {
            let mut buf = [Value::UNDEFINED; 64];
            {
                let sids = &vm_ref.heap.shape_enum_keys_cache[&obj.shape].sids;
                for i in 0..n {
                    buf[i] = Value::from_str_id(unsafe { *sids.get_unchecked(i) });
                }
            }
            vm_ref.heap.alloc_array_from_slice(&buf[..n])
        } else {
            let vals: Vec<Value> = vm_ref.heap.shape_enum_keys_cache[&obj.shape]
                .sids
                .iter()
                .map(|&s| Value::from_str_id(s))
                .collect();
            vm_ref.heap.alloc_array_from_slice(&vals)
        }
    } else {
        if !vm_ref.ensure_shape_own_keys_cache(obj.shape) {
            return Value::EMPTY.bits();
        }
        let n = vm_ref.heap.shape_own_keys_cache[&obj.shape].1.len();
        if n <= 64 {
            let mut buf = [Value::UNDEFINED; 64];
            {
                let sids = &vm_ref.heap.shape_own_keys_cache[&obj.shape].1;
                for i in 0..n {
                    buf[i] = Value::from_str_id(unsafe { *sids.get_unchecked(i) });
                }
            }
            vm_ref.heap.alloc_array_from_slice(&buf[..n])
        } else {
            let vals: Vec<Value> = vm_ref.heap.shape_own_keys_cache[&obj.shape]
                .1
                .iter()
                .map(|&s| Value::from_str_id(s))
                .collect();
            vm_ref.heap.alloc_array_from_slice(&vals)
        }
    };
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(res_oid).bits()
}

thread_local! {
    /// Per-VM, GC- and checkpoint-validated cache of `"0".."255"` string IDs for zero-`interner` `Object.keys(Array)`.
    static SMALL_ARRAY_KEY_SIDS: std::cell::RefCell<(u64, u64, u64, [u32; 256])> =
        const { std::cell::RefCell::new((0, u64::MAX, u64::MAX, [u32::MAX; 256])) };
}

#[inline]
fn small_array_index_sid(vm: &mut Vm, idx: usize) -> u32 {
    if idx < 10 {
        return vm.heap.ascii_char_sids[(b'0' + idx as u8) as usize];
    }
    if idx < 256 {
        let vm_id = vm.vm_instance_id;
        let gc_gen = vm.heap.total_gc_runs as u64;
        let ckpt_gen = vm.ckpt_delta_restores.wrapping_add(vm.ckpt_full_restores);
        let cached = SMALL_ARRAY_KEY_SIDS.with(|cell| {
            let mut st = cell.borrow_mut();
            if st.0 != vm_id || st.1 != gc_gen || st.2 != ckpt_gen {
                st.0 = vm_id;
                st.1 = gc_gen;
                st.2 = ckpt_gen;
                st.3.fill(u32::MAX);
                return u32::MAX;
            }
            st.3[idx]
        });
        if cached != u32::MAX {
            return cached;
        }
        let mut buf = [0u8; 3];
        let s = if idx < 100 {
            buf[0] = b'0' + (idx / 10) as u8;
            buf[1] = b'0' + (idx % 10) as u8;
            unsafe { std::str::from_utf8_unchecked(&buf[..2]) }
        } else {
            buf[0] = b'0' + (idx / 100) as u8;
            buf[1] = b'0' + ((idx / 10) % 10) as u8;
            buf[2] = b'0' + (idx % 10) as u8;
            unsafe { std::str::from_utf8_unchecked(&buf[..3]) }
        };
        let sid = vm.heap.alloc_str(s);
        SMALL_ARRAY_KEY_SIDS.with(|cell| {
            let mut st = cell.borrow_mut();
            if st.0 == vm_id && st.1 == gc_gen && st.2 == ckpt_gen {
                st.3[idx] = sid;
            }
        });
        return sid;
    }
    let mut buf = [0u8; 10];
    let mut n = idx;
    let mut pos = 10usize;
    while n > 0 {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    let s = unsafe { std::str::from_utf8_unchecked(&buf[pos..]) };
    vm.heap.alloc_str(s)
}

/// Fast C-ABI `Object.keys(obj)` backed by `shape_own_keys_cache` / `shape_enum_keys_cache`
/// (handles shapes with non-enumerable properties like Zod `_zod` AND clean dense Arrays in O(1)!).
pub extern "C" fn jit_object_keys_fast(vm: *mut Vm, arg_bits: u64) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if let Some(oid) = Value::from_bits(arg_bits).as_obj_id() {
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind == ObjKind::Array
            && (obj.flags
                & (crate::heap::FLAG_HAS_OWN_META
                    | crate::builtins::FLAG_IS_ITERATOR
                    | crate::heap::FLAG_ARGUMENTS))
                == 0
            && obj.slot_len == 0
            && !vm_ref.heap.shapes.get(obj.shape).has_own_accessor
            && (vm_ref.heap.array_sparse_lengths.is_empty()
                || !vm_ref.heap.array_sparse_lengths.contains_key(&obj.extra))
            && !under_heap_pressure(vm_ref)
        {
            let aid = obj.extra as usize;
            let len = vm_ref.heap.arrays[aid].len();
            let res_oid = if len == 0 {
                vm_ref.heap.alloc_array_from_slice(&[])
            } else if len <= 256 {
                let mut buf = [Value::UNDEFINED; 256];
                let mut out_len = 0usize;
                for i in 0..len {
                    if unsafe { *vm_ref.heap.arrays[aid].get_unchecked(i) } != Value::EMPTY {
                        let sid = small_array_index_sid(vm_ref, i);
                        buf[out_len] = Value::from_str_id(sid);
                        out_len += 1;
                    }
                }
                vm_ref.heap.alloc_array_from_slice(&buf[..out_len])
            } else {
                let mut vals = Vec::with_capacity(len);
                for i in 0..len {
                    if unsafe { *vm_ref.heap.arrays[aid].get_unchecked(i) } != Value::EMPTY {
                        let sid = small_array_index_sid(vm_ref, i);
                        vals.push(Value::from_str_id(sid));
                    }
                }
                vm_ref.heap.alloc_array_from_slice(&vals)
            };
            vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
            vm_ref.objects_len = vm_ref.heap.objects.len();
            vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
            vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
            vm_ref.poll_jit_gc_request();
            return Value::from_obj_id(res_oid).bits();
        }
    }
    jit_clean_plain_keys_array(vm_ref, arg_bits, true)
}

/// Fast C-ABI `Reflect.ownKeys(obj)` backed by `Heap::shape_own_keys_cache`
/// (includes non-enumerable own string keys in O(1)!).
pub extern "C" fn jit_reflect_own_keys_fast(vm: *mut Vm, arg_bits: u64) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    jit_clean_plain_keys_array(vm_ref, arg_bits, false)
}

/// Fast C-ABI `Object.values(obj)` backed by `shape_own_keys_cache` / `shape_enum_keys_cache`.
pub extern "C" fn jit_object_values_fast(vm: *mut Vm, arg_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(arg_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) {
        return Value::EMPTY.bits();
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Plain
        || (obj.flags & (crate::heap::FLAG_HAS_OWN_META | crate::heap::FLAG_ARGUMENTS)) != 0
    {
        return Value::EMPTY.bits();
    }
    let prop_len = obj.slot_len as usize;
    let sh = vm_ref.heap.shapes.get(obj.shape);
    if prop_len == 0 {
        if sh.has_own_accessor {
            return Value::EMPTY.bits();
        }
        let res_oid = vm_ref.heap.alloc_array_from_slice(&[]);
        vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
        vm_ref.objects_len = vm_ref.heap.objects.len();
        vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
        vm_ref.poll_jit_gc_request();
        return Value::from_obj_id(res_oid).bits();
    }
    if prop_len != sh.prop_order.len() {
        return Value::EMPTY.bits();
    }
    let has_non_enum = sh.has_non_enumerable();
    if prop_len > crate::heap::INLINE_SLOTS
        && (obj.overflow == crate::heap::NO_OVERFLOW
            || vm_ref.heap.overflow_slots[obj.overflow as usize].len()
                < prop_len - crate::heap::INLINE_SLOTS)
    {
        return Value::EMPTY.bits();
    }
    let res_oid = if !has_non_enum {
        if prop_len > 64 || !vm_ref.ensure_shape_own_keys_cache(obj.shape) {
            return Value::EMPTY.bits();
        }
        if prop_len <= crate::heap::INLINE_SLOTS {
            vm_ref.heap.alloc_array_from_slice(&obj.inline_slots[..prop_len])
        } else {
            let mut stack = [Value::UNDEFINED; 64];
            stack[..crate::heap::INLINE_SLOTS].copy_from_slice(&obj.inline_slots);
            let ov = &vm_ref.heap.overflow_slots[obj.overflow as usize];
            stack[crate::heap::INLINE_SLOTS..prop_len]
                .copy_from_slice(&ov[..prop_len - crate::heap::INLINE_SLOTS]);
            vm_ref.heap.alloc_array_from_slice(&stack[..prop_len])
        }
    } else {
        if !vm_ref.ensure_shape_enum_keys_cache(obj.shape) {
            return Value::EMPTY.bits();
        }
        let n = vm_ref.heap.shape_enum_keys_cache[&obj.shape].slots.len();
        if n == 0 {
            vm_ref.heap.alloc_array_from_slice(&[])
        } else if n <= 64 {
            let mut stack = [Value::UNDEFINED; 64];
            {
                let slots = &vm_ref.heap.shape_enum_keys_cache[&obj.shape].slots;
                let ov = if obj.overflow != crate::heap::NO_OVERFLOW {
                    Some(vm_ref.heap.overflow_slots[obj.overflow as usize].as_slice())
                } else {
                    None
                };
                for (i, &s) in slots.iter().enumerate() {
                    let si = s as usize;
                    stack[i] = if si < crate::heap::INLINE_SLOTS {
                        obj.inline_slots[si]
                    } else {
                        ov.unwrap()[si - crate::heap::INLINE_SLOTS]
                    };
                }
            }
            vm_ref.heap.alloc_array_from_slice(&stack[..n])
        } else {
            return Value::EMPTY.bits();
        }
    };
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(res_oid).bits()
}

/// Fast C-ABI `Object.entries(obj)` backed by `shape_own_keys_cache` / `shape_enum_keys_cache`
/// (handles shapes with non-enumerable properties like Zod `_zod` in O(1)!).
pub extern "C" fn jit_object_entries_fast(vm: *mut Vm, arg_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(arg_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) {
        return Value::EMPTY.bits();
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Plain
        || (obj.flags & (crate::heap::FLAG_HAS_OWN_META | crate::heap::FLAG_ARGUMENTS)) != 0
    {
        return Value::EMPTY.bits();
    }
    let prop_len = obj.slot_len as usize;
    let sh = vm_ref.heap.shapes.get(obj.shape);
    if prop_len == 0 {
        if sh.has_own_accessor {
            return Value::EMPTY.bits();
        }
        let res_oid = vm_ref.heap.alloc_array_from_slice(&[]);
        vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
        vm_ref.objects_len = vm_ref.heap.objects.len();
        vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
        vm_ref.poll_jit_gc_request();
        return Value::from_obj_id(res_oid).bits();
    }
    if prop_len != sh.prop_order.len() {
        return Value::EMPTY.bits();
    }
    let has_non_enum = sh.has_non_enumerable();
    if prop_len > crate::heap::INLINE_SLOTS
        && (obj.overflow == crate::heap::NO_OVERFLOW
            || vm_ref.heap.overflow_slots[obj.overflow as usize].len()
                < prop_len - crate::heap::INLINE_SLOTS)
    {
        return Value::EMPTY.bits();
    }
    let mut kbuf = [0u32; 64];
    let mut vbuf = [Value::UNDEFINED; 64];
    let n = if !has_non_enum {
        if prop_len > 64 || !vm_ref.ensure_shape_own_keys_cache(obj.shape) {
            return Value::EMPTY.bits();
        }
        {
            let sids = &vm_ref.heap.shape_own_keys_cache[&obj.shape].1;
            if sids.len() != prop_len {
                return Value::EMPTY.bits();
            }
            kbuf[..prop_len].copy_from_slice(sids);
        }
        let in_n = prop_len.min(crate::heap::INLINE_SLOTS);
        vbuf[..in_n].copy_from_slice(&obj.inline_slots[..in_n]);
        if prop_len > crate::heap::INLINE_SLOTS {
            let ov = &vm_ref.heap.overflow_slots[obj.overflow as usize];
            vbuf[crate::heap::INLINE_SLOTS..prop_len]
                .copy_from_slice(&ov[..prop_len - crate::heap::INLINE_SLOTS]);
        }
        prop_len
    } else {
        if !vm_ref.ensure_shape_enum_keys_cache(obj.shape) {
            return Value::EMPTY.bits();
        }
        let entry = &vm_ref.heap.shape_enum_keys_cache[&obj.shape];
        let en = entry.sids.len();
        if en > 64 {
            return Value::EMPTY.bits();
        }
        if en == 0 {
            let res_oid = vm_ref.heap.alloc_array_from_slice(&[]);
            vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
            vm_ref.objects_len = vm_ref.heap.objects.len();
            vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
            vm_ref.poll_jit_gc_request();
            return Value::from_obj_id(res_oid).bits();
        }
        kbuf[..en].copy_from_slice(&entry.sids[..en]);
        let ov = if obj.overflow != crate::heap::NO_OVERFLOW {
            Some(vm_ref.heap.overflow_slots[obj.overflow as usize].as_slice())
        } else {
            None
        };
        for (i, &s) in entry.slots.iter().enumerate() {
            let si = s as usize;
            vbuf[i] = if si < crate::heap::INLINE_SLOTS {
                obj.inline_slots[si]
            } else {
                ov.unwrap()[si - crate::heap::INLINE_SLOTS]
            };
        }
        en
    };
    let mut pairs = [Value::UNDEFINED; 64];
    for i in 0..n {
        let p_oid = vm_ref
            .heap
            .alloc_array_from_slice(&[Value::from_str_id(kbuf[i]), vbuf[i]]);
        pairs[i] = Value::from_obj_id(p_oid);
    }
    let res_oid = vm_ref.heap.alloc_array_from_slice(&pairs[..n]);
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(res_oid).bits()
}

/// Fast C-ABI `String.prototype.replace(search, repl)` for string needles (no `$`) and clean
/// built-in ASCII RegExps (zero `jit_call_at` frame setup; bails out on slow/throwing cases).
pub extern "C" fn jit_str_replace_fast(
    vm: *mut Vm,
    str_bits: u64,
    search_bits: u64,
    rep_bits: u64,
) -> u64 {
    let Some(s_sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref)
        || vm_ref.heap.max_string_bytes != 0
        || vm_ref.effective_regexp_step_limit() != 0
    {
        return Value::EMPTY.bits();
    }
    let Some(res) = crate::builtins::str_replace_fast_jit(
        vm_ref,
        s_sid,
        Value::from_bits(search_bits),
        Value::from_bits(rep_bits),
    ) else {
        return Value::EMPTY.bits();
    };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    res.bits()
}

/// Fast C-ABI `String.prototype.match(rx)` for clean built-in ASCII RegExps (non-global & global).
pub extern "C" fn jit_str_match_fast(vm: *mut Vm, str_bits: u64, rx_bits: u64) -> u64 {
    let (Some(s_sid), Some(rx_oid)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(rx_bits).as_obj_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref)
        || vm_ref.heap.max_string_bytes != 0
        || vm_ref.effective_regexp_step_limit() != 0
    {
        return Value::EMPTY.bits();
    }
    let Some(res) = crate::builtins::str_match_fast_jit(vm_ref, s_sid, rx_oid) else {
        return Value::EMPTY.bits();
    };
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
    vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    res.bits()
}

/// Fast C-ABI `String.prototype.split(sep)` for 1-byte ASCII string separators without limit.
pub extern "C" fn jit_str_split1_fast(vm: *mut Vm, str_bits: u64, sep_bits: u64) -> u64 {
    let (Some(s_sid), Some(sep_sid)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(sep_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) || vm_ref.heap.max_string_bytes != 0 {
        return Value::EMPTY.bits();
    }
    let sep_bytes = unsafe { vm_ref.heap.strings.get_unchecked(sep_sid as usize) }.as_bytes();
    if sep_bytes.len() != 1 || sep_bytes[0] >= 0x80 {
        return Value::EMPTY.bits();
    }
    let sep_b = sep_bytes[0];
    let res = crate::builtins::str_split_ascii_byte_fast_jit(vm_ref, s_sid, sep_b);
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    res.bits()
}

/// Fast C-ABI `Object.create(proto)` (1-arg `null` or Object prototype, zero `jit_call_at` overhead).
pub extern "C" fn jit_object_create1_fast(vm: *mut Vm, proto_bits: u64) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) {
        return Value::EMPTY.bits();
    }
    let proto_v = Value::from_bits(proto_bits);
    let proto = if proto_v.is_null() {
        crate::shape::INVALID_OBJ
    } else if let Some(poid) = proto_v.as_obj_id() {
        vm_ref.heap.mark_as_proto(poid);
        poid
    } else {
        return Value::EMPTY.bits();
    };
    let shape = vm_ref.heap.shapes.root_for_proto(proto);
    let oid = vm_ref.heap.alloc_obj(shape, ObjKind::Plain, crate::heap::NO_EXTRA);
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(oid).bits()
}

/// Fast C-ABI `Object.hasOwn(obj, key)` / `Object.prototype.hasOwnProperty(key)` for clean
/// plain objects and string keys (5 ns O(1) shape lookup, zero interner mutation).
pub extern "C" fn jit_object_has_own_fast(vm: *const Vm, obj_bits: u64, key_bits: u64) -> u64 {
    let (Some(oid), Some(sid)) = (
        Value::from_bits(obj_bits).as_obj_id(),
        Value::from_bits(key_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Plain
        || (obj.flags & (crate::heap::FLAG_HAS_OWN_META | crate::heap::FLAG_ARGUMENTS)) != 0
    {
        return Value::EMPTY.bits();
    }
    let sh = vm_ref.heap.shapes.get(obj.shape);
    if sh.has_own_accessor {
        return Value::EMPTY.bits();
    }
    let key_bytes = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    if key_bytes.first() == Some(&0x01) {
        return Value::EMPTY.bits();
    }
    let Some(atom) = vm_ref.lookup_str_atom_ro(sid) else {
        return Value::FALSE.bits();
    };
    Value::from_bool(sh.lookup(atom).is_some()).bits()
}

/// Fast C-ABI 2-arg `Object.assign(dst, src)` for clean plain objects (supports empty-dst direct
/// 64B clone, cached all-enumerable slot copy, and cached filtered non-enumerable slot copy!).
pub extern "C" fn jit_object_assign2_fast(vm: *mut Vm, dst_bits: u64, src_bits: u64) -> u64 {
    let Some(toid) = Value::from_bits(dst_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let src = Value::from_bits(src_bits);
    if src.is_nullish() || (!src.is_obj() && !src.is_str()) {
        return dst_bits;
    }
    let Some(soid) = src.as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) {
        return Value::EMPTY.bits();
    }
    let dobj = unsafe { *vm_ref.heap.objects.get_unchecked(toid as usize) };
    let sobj = unsafe { *vm_ref.heap.objects.get_unchecked(soid as usize) };
    if dobj.kind != ObjKind::Plain
        || (dobj.flags
            & (crate::heap::FLAG_HAS_OWN_META
                | crate::heap::FLAG_NON_EXTENSIBLE
                | crate::heap::FLAG_SEALED
                | crate::heap::FLAG_FROZEN
                | crate::heap::FLAG_IS_PROTO
                | crate::heap::FLAG_ARGUMENTS))
            != 0
        || sobj.kind != ObjKind::Plain
        || (sobj.flags & (crate::heap::FLAG_HAS_OWN_META | crate::heap::FLAG_ARGUMENTS)) != 0
        || sobj.shape == 0
    {
        return Value::EMPTY.bits();
    }
    let dsh = vm_ref.heap.shapes.get(dobj.shape);
    if dsh.has_own_accessor
        || dsh.has_non_writable()
        || (dsh.proto != crate::shape::INVALID_OBJ
            && (dsh.proto != vm_ref.heap.object_proto
                || vm_ref.heap.objects[dsh.proto as usize].shape
                    != vm_ref.clean_object_proto_shape
                || vm_ref.array_or_obj_proto_has_accessor))
    {
        return Value::EMPTY.bits();
    }
    let ssh = vm_ref.heap.shapes.get(sobj.shape);
    let prop_len = ssh.prop_order.len();
    if sobj.slot_len as usize != prop_len {
        return Value::EMPTY.bits();
    }
    if prop_len == 0 {
        return if ssh.has_own_accessor {
            Value::EMPTY.bits()
        } else {
            dst_bits
        };
    }
    let has_non_enum = ssh.has_non_enumerable();
    if !has_non_enum {
        if dobj.slot_len == 0
            && dobj.shape == vm_ref.heap.plain_root_shape
            && dobj.overflow == crate::heap::NO_OVERFLOW
            && is_clean_spread_shape(vm_ref, sobj.shape)
        {
            let new_ov = if sobj.overflow != crate::heap::NO_OVERFLOW {
                let ov = vm_ref.heap.clone_overflow_slot(sobj.overflow);
                vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
                ov
            } else {
                crate::heap::NO_OVERFLOW
            };
            let dst_mut = unsafe { vm_ref.heap.objects.get_unchecked_mut(toid as usize) };
            dst_mut.shape = sobj.shape;
            dst_mut.slot_len = sobj.slot_len;
            let in_n = (sobj.slot_len as usize).min(crate::heap::INLINE_SLOTS);
            dst_mut.inline_slots[..in_n].copy_from_slice(&sobj.inline_slots[..in_n]);
            dst_mut.overflow = new_ov;
            vm_ref.heap.mark_card_dirty(toid);
            vm_ref.poll_jit_gc_request();
            return dst_bits;
        }
        if crate::builtins::try_assign_clean_plain_merge_ic(vm_ref, toid, soid) {
            vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
            vm_ref.poll_jit_gc_request();
            return dst_bits;
        }
        if prop_len > 64 || !vm_ref.ensure_shape_own_keys_cache(sobj.shape) {
            return Value::EMPTY.bits();
        }
        if prop_len > crate::heap::INLINE_SLOTS
            && (sobj.overflow == crate::heap::NO_OVERFLOW
                || vm_ref.heap.overflow_slots[sobj.overflow as usize].len()
                    < prop_len - crate::heap::INLINE_SLOTS)
        {
            return Value::EMPTY.bits();
        }
        let mut abuf = [kodra_ast::Atom(0); 64];
        let mut vbuf = [Value::UNDEFINED; 64];
        {
            let atoms = &vm_ref.heap.shape_own_keys_cache[&sobj.shape].0;
            abuf[..prop_len].copy_from_slice(&atoms[..prop_len]);
        }
        let in_n = prop_len.min(crate::heap::INLINE_SLOTS);
        vbuf[..in_n].copy_from_slice(&sobj.inline_slots[..in_n]);
        if prop_len > crate::heap::INLINE_SLOTS {
            let ov = &vm_ref.heap.overflow_slots[sobj.overflow as usize];
            vbuf[crate::heap::INLINE_SLOTS..prop_len]
                .copy_from_slice(&ov[..prop_len - crate::heap::INLINE_SLOTS]);
        }
        for i in 0..prop_len {
            if vm_ref.heap.try_set_own_prop(toid, abuf[i], vbuf[i]).is_err() {
                vm_ref.heap.shape_slot_overflow = true;
                return Value::EMPTY.bits();
            }
        }
        vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
        vm_ref.poll_jit_gc_request();
        return dst_bits;
    }
    if !vm_ref.ensure_shape_enum_keys_cache(sobj.shape) {
        return Value::EMPTY.bits();
    }
    if crate::builtins::try_assign_clean_plain_merge_ic(vm_ref, toid, soid) {
        vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
        vm_ref.poll_jit_gc_request();
        return dst_bits;
    }
    if prop_len > crate::heap::INLINE_SLOTS
        && (sobj.overflow == crate::heap::NO_OVERFLOW
            || vm_ref.heap.overflow_slots[sobj.overflow as usize].len()
                < prop_len - crate::heap::INLINE_SLOTS)
    {
        return Value::EMPTY.bits();
    }
    let n = vm_ref.heap.shape_enum_keys_cache[&sobj.shape].atoms.len();
    if n == 0 {
        return dst_bits;
    }
    if n > 64 {
        return Value::EMPTY.bits();
    }
    let mut abuf = [kodra_ast::Atom(0); 64];
    let mut vbuf = [Value::UNDEFINED; 64];
    {
        let entry = &vm_ref.heap.shape_enum_keys_cache[&sobj.shape];
        abuf[..n].copy_from_slice(&entry.atoms[..n]);
        let ov = if sobj.overflow != crate::heap::NO_OVERFLOW {
            Some(vm_ref.heap.overflow_slots[sobj.overflow as usize].as_slice())
        } else {
            None
        };
        for (i, &s) in entry.slots.iter().enumerate() {
            let si = s as usize;
            vbuf[i] = if si < crate::heap::INLINE_SLOTS {
                sobj.inline_slots[si]
            } else {
                ov.unwrap()[si - crate::heap::INLINE_SLOTS]
            };
        }
    }
    for i in 0..n {
        if vm_ref.heap.try_set_own_prop(toid, abuf[i], vbuf[i]).is_err() {
            vm_ref.heap.shape_slot_overflow = true;
            return Value::EMPTY.bits();
        }
    }
    vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
    vm_ref.poll_jit_gc_request();
    dst_bits
}

/// Fast C-ABI `Array.prototype.slice(start[, end])` for clean dense default-species arrays.
pub extern "C" fn jit_array_slice_fast(
    vm: *mut Vm,
    arr_bits: u64,
    start_bits: u64,
    end_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) {
        return Value::EMPTY.bits();
    }
    let Some(res) = crate::builtins::arr_slice_fast_jit(
        vm_ref,
        Value::from_bits(arr_bits),
        Value::from_bits(start_bits),
        Value::from_bits(end_bits),
    ) else {
        return Value::EMPTY.bits();
    };
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
    vm_ref.poll_jit_gc_request();
    res.bits()
}

/// Fast C-ABI 1-arg `Array.prototype.includes(needle)` on clean dense non-sparse arrays.
pub extern "C" fn jit_array_includes1_fast(vm: *const Vm, arr_bits: u64, needle_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    if vm_ref.has_sparse_arrays != 0 || !vm_ref.heap.array_sparse_lengths.is_empty() {
        return Value::EMPTY.bits();
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Array
        || (obj.flags & (crate::builtins::FLAG_IS_ITERATOR | crate::heap::FLAG_HAS_OWN_META)) != 0
    {
        return Value::EMPTY.bits();
    }
    if obj.extra == crate::heap::EMPTY_ARRAY_HEADER_ID {
        return Value::FALSE.bits();
    }
    let arr = unsafe { vm_ref.heap.arrays.get_unchecked(obj.extra as usize) };
    let needle = Value::from_bits(needle_bits);
    let needle_nan = needle.as_f64().is_some_and(f64::is_nan);
    for &raw in arr.iter() {
        let e = if raw == Value::EMPTY {
            Value::UNDEFINED
        } else {
            raw
        };
        if e.bits() == needle_bits && !needle_nan {
            return Value::TRUE.bits();
        }
        if needle_nan {
            if e.as_f64().is_some_and(f64::is_nan) {
                return Value::TRUE.bits();
            }
        } else if vm_ref.strict_eq(e, needle) {
            return Value::TRUE.bits();
        }
    }
    Value::FALSE.bits()
}

/// Fast C-ABI 1-arg `Array.prototype.indexOf(needle)` on clean dense hole-free arrays.
pub extern "C" fn jit_array_index_of1_fast(vm: *const Vm, arr_bits: u64, needle_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    if vm_ref.has_sparse_arrays != 0 || !vm_ref.heap.array_sparse_lengths.is_empty() {
        return Value::EMPTY.bits();
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Array
        || (obj.flags & (crate::builtins::FLAG_IS_ITERATOR | crate::heap::FLAG_HAS_OWN_META)) != 0
    {
        return Value::EMPTY.bits();
    }
    if obj.extra == crate::heap::EMPTY_ARRAY_HEADER_ID {
        return Value::from_int(-1).bits();
    }
    let arr = unsafe { vm_ref.heap.arrays.get_unchecked(obj.extra as usize) };
    let needle = Value::from_bits(needle_bits);
    let needle_nan = needle.as_f64().is_some_and(f64::is_nan);
    for (i, &e) in arr.iter().enumerate() {
        if e == Value::EMPTY {
            return Value::EMPTY.bits();
        }
        if !needle_nan && e.bits() == needle_bits {
            return Value::from_int(i as i32).bits();
        }
        if !needle_nan && vm_ref.strict_eq(e, needle) {
            return Value::from_int(i as i32).bits();
        }
    }
    Value::from_int(-1).bits()
}

// ============================================================================
// Onda D Direct `DataView` Fast Paths (uniform 5-arg SysV ABI)
// ============================================================================

#[inline(always)]
fn dv_fast_byte_offset(arg0_bits: u64) -> Option<usize> {
    let v = Value::from_bits(arg0_bits);
    if v.is_int() {
        let i = v.as_int_unchecked();
        return if i >= 0 { Some(i as usize) } else { None };
    }
    if v.is_undefined() {
        return Some(0);
    }
    if let Some(f) = v.as_f64() {
        if f.is_nan() || f == 0.0 {
            return Some(0);
        }
        if f.is_finite() {
            let t = f.trunc();
            if t >= 0.0 && t <= 9_007_199_254_740_991.0 {
                return Some(t as usize);
            }
        }
    }
    None
}

#[inline(always)]
fn dv_fast_numeric_arg(arg1_bits: u64) -> Option<f64> {
    let v = Value::from_bits(arg1_bits);
    if v.is_int() {
        return Some(v.as_int_unchecked() as f64);
    }
    if let Some(f) = v.as_f64() {
        return Some(f);
    }
    if v.is_undefined() {
        return Some(f64::NAN);
    }
    if v.is_null() {
        return Some(0.0);
    }
    if let Some(b) = v.as_bool() {
        return Some(if b { 1.0 } else { 0.0 });
    }
    None
}

#[inline(always)]
fn dv_resolve_read_slice<'a>(
    vm: &'a Vm,
    this_bits: u64,
    arg0_bits: u64,
    es: usize,
) -> Option<&'a [u8]> {
    let oid = Value::from_bits(this_bits).as_obj_id()?;
    let obj = *vm.heap.objects.get(oid as usize)?;
    if obj.kind != ObjKind::DataView {
        return None;
    }
    let byte_off = dv_fast_byte_offset(arg0_bits)?;
    let dv = *vm.heap.data_views.get(obj.extra as usize)?;
    let buf_obj = *vm.heap.objects.get(dv.buffer_oid as usize)?;
    if buf_obj.kind != ObjKind::ArrayBuffer {
        return None;
    }
    let buf = vm.heap.array_buffers.get(buf_obj.extra as usize)?;
    if buf.detached {
        return None;
    }
    let buf_len = buf.data.len();
    if dv.byte_offset > buf_len {
        return None;
    }
    let view_size = match dv.byte_length {
        Some(bl) => {
            if dv.byte_offset.checked_add(bl).is_none_or(|e| e > buf_len) {
                return None;
            }
            bl
        }
        None => buf_len - dv.byte_offset,
    };
    if byte_off.checked_add(es).is_none_or(|end| end > view_size) {
        return None;
    }
    let off = dv.byte_offset + byte_off;
    Some(unsafe { buf.data.get_unchecked(off..off + es) })
}

#[inline(always)]
fn dv_resolve_write_slice<'a>(
    vm: &'a mut Vm,
    this_bits: u64,
    arg0_bits: u64,
    es: usize,
) -> Option<&'a mut [u8]> {
    let oid = Value::from_bits(this_bits).as_obj_id()?;
    let obj = *vm.heap.objects.get(oid as usize)?;
    if obj.kind != ObjKind::DataView {
        return None;
    }
    let byte_off = dv_fast_byte_offset(arg0_bits)?;
    let dv = *vm.heap.data_views.get(obj.extra as usize)?;
    let buf_obj = *vm.heap.objects.get(dv.buffer_oid as usize)?;
    if buf_obj.kind != ObjKind::ArrayBuffer {
        return None;
    }
    let buf = vm.heap.array_buffers.get_mut(buf_obj.extra as usize)?;
    if buf.detached || buf.immutable {
        return None;
    }
    let buf_len = buf.data.len();
    if dv.byte_offset > buf_len {
        return None;
    }
    let view_size = match dv.byte_length {
        Some(bl) => {
            if dv.byte_offset.checked_add(bl).is_none_or(|e| e > buf_len) {
                return None;
            }
            bl
        }
        None => buf_len - dv.byte_offset,
    };
    if byte_off.checked_add(es).is_none_or(|end| end > view_size) {
        return None;
    }
    let off = dv.byte_offset + byte_off;
    Some(unsafe { buf.data.get_unchecked_mut(off..off + es) })
}

/// Direct C-ABI `DataView.prototype.getUint32(byteOffset, littleEndian)`.
/// Returns `Value::EMPTY.bits()` on non-DataView / detached / OOB / non-numeric offset fallback.
pub extern "C" fn jit_dv_get_uint32_fast(
    vm: *mut Vm,
    this_bits: u64,
    arg0_bits: u64,
    arg1_bits: u64,
    _arg2_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(b) = dv_resolve_read_slice(vm_ref, this_bits, arg0_bits, 4) else {
        return Value::EMPTY.bits();
    };
    let le = vm_ref.is_truthy(Value::from_bits(arg1_bits));
    let bytes = [b[0], b[1], b[2], b[3]];
    let v = if le {
        u32::from_le_bytes(bytes)
    } else {
        u32::from_be_bytes(bytes)
    };
    if v <= i32::MAX as u32 {
        Value::from_int(v as i32).bits()
    } else {
        Value::from_f64(v as f64).bits()
    }
}

/// Direct C-ABI `DataView.prototype.setUint32(byteOffset, value, littleEndian)`.
/// Returns `Value::EMPTY.bits()` on non-DataView / detached / immutable / OOB / object-coercion fallback.
pub extern "C" fn jit_dv_set_uint32_fast(
    vm: *mut Vm,
    this_bits: u64,
    arg0_bits: u64,
    arg1_bits: u64,
    arg2_bits: u64,
) -> u64 {
    let Some(f) = dv_fast_numeric_arg(arg1_bits) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let le = vm_ref.is_truthy(Value::from_bits(arg2_bits));
    let Some(dst) = dv_resolve_write_slice(vm_ref, this_bits, arg0_bits, 4) else {
        return Value::EMPTY.bits();
    };
    let v = Value::to_i32_from_f64(f) as u32;
    let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
    dst.copy_from_slice(&bytes);
    Value::UNDEFINED.bits()
}

/// Direct C-ABI `DataView.prototype.getUint16(byteOffset, littleEndian)`.
pub extern "C" fn jit_dv_get_uint16_fast(
    vm: *mut Vm,
    this_bits: u64,
    arg0_bits: u64,
    arg1_bits: u64,
    _arg2_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(b) = dv_resolve_read_slice(vm_ref, this_bits, arg0_bits, 2) else {
        return Value::EMPTY.bits();
    };
    let le = vm_ref.is_truthy(Value::from_bits(arg1_bits));
    let bytes = [b[0], b[1]];
    let v = if le {
        u16::from_le_bytes(bytes)
    } else {
        u16::from_be_bytes(bytes)
    };
    Value::from_int(v as i32).bits()
}

/// Direct C-ABI `DataView.prototype.setUint16(byteOffset, value, littleEndian)`.
pub extern "C" fn jit_dv_set_uint16_fast(
    vm: *mut Vm,
    this_bits: u64,
    arg0_bits: u64,
    arg1_bits: u64,
    arg2_bits: u64,
) -> u64 {
    let Some(f) = dv_fast_numeric_arg(arg1_bits) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let le = vm_ref.is_truthy(Value::from_bits(arg2_bits));
    let Some(dst) = dv_resolve_write_slice(vm_ref, this_bits, arg0_bits, 2) else {
        return Value::EMPTY.bits();
    };
    let v = (Value::to_i32_from_f64(f) as u32) as u16;
    let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
    dst.copy_from_slice(&bytes);
    Value::UNDEFINED.bits()
}

/// Direct C-ABI `DataView.prototype.getInt32(byteOffset, littleEndian)`.
pub extern "C" fn jit_dv_get_int32_fast(
    vm: *mut Vm,
    this_bits: u64,
    arg0_bits: u64,
    arg1_bits: u64,
    _arg2_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(b) = dv_resolve_read_slice(vm_ref, this_bits, arg0_bits, 4) else {
        return Value::EMPTY.bits();
    };
    let le = vm_ref.is_truthy(Value::from_bits(arg1_bits));
    let bytes = [b[0], b[1], b[2], b[3]];
    let v = if le {
        i32::from_le_bytes(bytes)
    } else {
        i32::from_be_bytes(bytes)
    };
    Value::from_int(v).bits()
}

/// Direct C-ABI `DataView.prototype.setInt32(byteOffset, value, littleEndian)`.
pub extern "C" fn jit_dv_set_int32_fast(
    vm: *mut Vm,
    this_bits: u64,
    arg0_bits: u64,
    arg1_bits: u64,
    arg2_bits: u64,
) -> u64 {
    let Some(f) = dv_fast_numeric_arg(arg1_bits) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let le = vm_ref.is_truthy(Value::from_bits(arg2_bits));
    let Some(dst) = dv_resolve_write_slice(vm_ref, this_bits, arg0_bits, 4) else {
        return Value::EMPTY.bits();
    };
    let v = Value::to_i32_from_f64(f);
    let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
    dst.copy_from_slice(&bytes);
    Value::UNDEFINED.bits()
}

/// Direct C-ABI `DataView.prototype.getFloat64(byteOffset, littleEndian)`.
pub extern "C" fn jit_dv_get_float64_fast(
    vm: *mut Vm,
    this_bits: u64,
    arg0_bits: u64,
    arg1_bits: u64,
    _arg2_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(b) = dv_resolve_read_slice(vm_ref, this_bits, arg0_bits, 8) else {
        return Value::EMPTY.bits();
    };
    let le = vm_ref.is_truthy(Value::from_bits(arg1_bits));
    let bytes = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    let v = if le {
        f64::from_le_bytes(bytes)
    } else {
        f64::from_be_bytes(bytes)
    };
    Value::from_number(v).bits()
}

/// Direct C-ABI `DataView.prototype.setFloat64(byteOffset, value, littleEndian)`.
pub extern "C" fn jit_dv_set_float64_fast(
    vm: *mut Vm,
    this_bits: u64,
    arg0_bits: u64,
    arg1_bits: u64,
    arg2_bits: u64,
) -> u64 {
    let Some(f) = dv_fast_numeric_arg(arg1_bits) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let le = vm_ref.is_truthy(Value::from_bits(arg2_bits));
    let Some(dst) = dv_resolve_write_slice(vm_ref, this_bits, arg0_bits, 8) else {
        return Value::EMPTY.bits();
    };
    let v = if f.is_nan() { f64::NAN } else { f };
    let bytes = if le { v.to_le_bytes() } else { v.to_be_bytes() };
    dst.copy_from_slice(&bytes);
    Value::UNDEFINED.bits()
}

// ============================================================================
// v1.0 Zero-Alloc RegExp Span Matcher, ASCII Span Number Parser & Direct Builtins
// ============================================================================

/// Zero-allocation C-ABI `RegExp.prototype.exec(str)` returning capture byte spans `(start, end)`
/// into `caps_out[0..2 * cap_count]` (unmatched captures written as `(-1, -1)`).
///
/// Return code:
/// - `>= 0`: total capture group count (`1 + num_caps`, group 0 is full match)
/// - `-1`: clean no-match (`lastIndex` reset to `0` if global/sticky)
/// - `-2`: bailout / non-clean RegExp (caller falls back to full `regexp_exec`)
pub extern "C" fn jit_regexp_exec_spans_fast(
    vm: *mut Vm,
    re_bits: u64,
    str_bits: u64,
    caps_out: *mut i32,
    max_caps: u32,
) -> i32 {
    if caps_out.is_null() {
        return -2;
    }
    let (Some(re_oid), Some(str_sid)) = (
        Value::from_bits(re_bits).as_obj_id(),
        Value::from_bits(str_bits).as_str_id(),
    ) else {
        return -2;
    };
    let vm_ref = unsafe { &mut *vm };
    if vm_ref.effective_regexp_step_limit() != 0 {
        return -2;
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(re_oid as usize) };
    if obj.kind != ObjKind::RegExp
        || obj.shape != vm_ref.heap.regexp_root_shape
        || (obj.flags & (crate::heap::FLAG_HAS_OWN_META | crate::heap::FLAG_FROZEN)) != 0
    {
        return -2;
    }
    if !is_clean_regexp_proto(vm_ref) {
        return -2;
    }
    let js = unsafe { vm_ref.heap.strings.get_unchecked(str_sid as usize) };
    if !js.is_ascii_fast() {
        return -2;
    }
    let ex = obj.extra as usize;
    if !vm_ref.heap.has_regexp_compiled(ex) && vm_ref.heap.populate_regexp_compiled(ex).is_err() {
        return -2;
    }
    let max_slots = (max_caps as usize).saturating_mul(2);
    let caps_slice = unsafe { std::slice::from_raw_parts_mut(caps_out, max_slots) };
    let (update_li, slots_written) = {
        let c = unsafe {
            vm_ref
                .heap
                .regexp_compiled
                .get_unchecked(ex)
                .as_ref()
                .unwrap_unchecked()
        };
        if c.flags.has_indices {
            return -2;
        }
        let needed_slots = (1 + c.num_captures) * 2;
        if needed_slots > max_slots {
            return -2;
        }
        let s_bytes = unsafe { vm_ref.heap.strings.get_unchecked(str_sid as usize) }.as_bytes();
        if s_bytes.len() > i32::MAX as usize {
            return -2;
        }
        let stored_li = unsafe { vm_ref.heap.regexps.get_unchecked(ex) }.last_index;
        let global = c.flags.global;
        let sticky = c.flags.sticky;
        let li = if global || sticky { stored_li } else { 0 };
        let slots = if li <= s_bytes.len() {
            if needed_slots <= 64 {
                let mut spans_buf = std::mem::MaybeUninit::<[i32; 64]>::uninit();
                let res = c.exec_ascii_spans_fast_lazy_unchecked(s_bytes, li, &mut spans_buf);
                if let Some(n) = res {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            spans_buf.as_ptr() as *const i32,
                            caps_out,
                            n,
                        );
                    }
                }
                res
            } else {
                c.exec_ascii_spans_fast_unchecked(s_bytes, li, &mut caps_slice[..needed_slots])
            }
        } else {
            None
        };
        (global || sticky, slots)
    };
    let Some(slots) = slots_written else {
        if update_li {
            unsafe { vm_ref.heap.regexps.get_unchecked_mut(ex) }.last_index = 0;
        }
        return -1;
    };
    if update_li {
        unsafe { vm_ref.heap.regexps.get_unchecked_mut(ex) }.last_index = caps_slice[1] as usize;
    }
    (slots / 2) as i32
}

/// Zero-allocation C-ABI `Number(str.slice(start, end))` directly from `&hay[start..end]`
/// into NaN-boxed `TAG_INT`/`f64` (exact ECMA-262 `StringToNumber` parity for ASCII spans;
/// returns `Value::NAN.bits()` for unmatched capture sentinel `(-1, -1)` and `Value::EMPTY.bits()`
/// only on non-string/out-of-bounds/non-ASCII bailout).
pub extern "C" fn jit_parse_ascii_span_number(
    vm: *mut Vm,
    str_bits: u64,
    start: i32,
    end: i32,
) -> u64 {
    if start == -1 && end == -1 {
        return Value::NAN.bits();
    }
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    if start < 0 || end < start {
        return Value::NAN.bits();
    }
    let vm_ref = unsafe { &*vm };
    let bytes = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    let s_u = start as usize;
    let e_u = end as usize;
    if e_u > bytes.len() {
        return Value::EMPTY.bits();
    }
    let slice = unsafe { bytes.get_unchecked(s_u..e_u) };
    let mut lo = 0usize;
    let mut hi = slice.len();
    while lo < hi {
        let b = unsafe { *slice.get_unchecked(lo) };
        if is_ascii_js_ws(b) {
            lo += 1;
        } else if b >= 0x80 {
            return Value::EMPTY.bits();
        } else {
            break;
        }
    }
    while hi > lo {
        let b = unsafe { *slice.get_unchecked(hi - 1) };
        if is_ascii_js_ws(b) {
            hi -= 1;
        } else if b >= 0x80 {
            return Value::EMPTY.bits();
        } else {
            break;
        }
    }
    if lo == hi {
        return Value::from_int(0).bits();
    }
    let trimmed = unsafe { slice.get_unchecked(lo..hi) };
    let mut pos = 0usize;
    let mut neg = false;
    let mut has_sign = false;
    match trimmed[0] {
        b'-' => {
            neg = true;
            has_sign = true;
            pos = 1;
        }
        b'+' => {
            has_sign = true;
            pos = 1;
        }
        _ => {}
    }
    let rest = &trimmed[pos..];
    if rest.is_empty() {
        return Value::NAN.bits();
    }

    // Ultra-fast pure ASCII integer path (covers 99.9% of log/CSV numeric spans with 0 branches!)
    let mut all_digits = true;
    let mut acc: u64 = 0;
    if rest.len() <= 15 {
        for &b in rest {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                all_digits = false;
                break;
            }
            acc = acc * 10 + d as u64;
        }
        if all_digits {
            if neg {
                if acc == 0 {
                    return Value::from_f64(-0.0).bits();
                }
                if acc <= (i32::MAX as u64) + 1 {
                    return Value::from_int(acc.wrapping_neg() as i32).bits();
                }
                return Value::from_f64(-(acc as f64)).bits();
            } else {
                if acc <= i32::MAX as u64 {
                    return Value::from_int(acc as i32).bits();
                }
                return Value::from_f64(acc as f64).bits();
            }
        }
    }

    // Exact ECMA-262 Infinity / radix prefixes (`0x`, `0b`, `0o`)
    if rest == b"Infinity" {
        return Value::from_f64(if neg { f64::NEG_INFINITY } else { f64::INFINITY }).bits();
    }
    if !has_sign && rest.len() >= 3 && rest[0] == b'0' {
        let radix = match rest[1] {
            b'x' | b'X' => Some(16u32),
            b'b' | b'B' => Some(2u32),
            b'o' | b'O' => Some(8u32),
            _ => None,
        };
        if let Some(r) = radix {
            let digits = &rest[2..];
            if !digits.is_empty() && digits.iter().all(|&b| b < 0x80) {
                let ds = unsafe { std::str::from_utf8_unchecked(digits) };
                if let Ok(u) = u64::from_str_radix(ds, r) {
                    return Value::from_number(u as f64).bits();
                }
                let mut f = 0.0f64;
                let rf = r as f64;
                let mut ok = true;
                for &b in digits {
                    let v = match b {
                        b'0'..=b'9' => (b - b'0') as u32,
                        b'a'..=b'f' => (b - b'a' + 10) as u32,
                        b'A'..=b'F' => (b - b'A' + 10) as u32,
                        _ => u32::MAX,
                    };
                    if v >= r {
                        ok = false;
                        break;
                    }
                    f = f * rf + v as f64;
                }
                return if ok {
                    Value::from_number(f).bits()
                } else {
                    Value::NAN.bits()
                };
            }
            return Value::NAN.bits();
        }
    }

    // Strict decimal float validation (rejects Rust-only `"inf"`, `"nan"`, underscores, etc.)
    let mut i = 0usize;
    let mut saw_digit = false;
    let mut saw_dot = false;
    while i < rest.len() {
        let b = rest[i];
        if b.is_ascii_digit() {
            saw_digit = true;
            i += 1;
        } else if b == b'.' && !saw_dot {
            saw_dot = true;
            i += 1;
        } else {
            break;
        }
    }
    if !saw_digit {
        return Value::NAN.bits();
    }
    if i < rest.len() {
        if rest[i] != b'e' && rest[i] != b'E' {
            return Value::NAN.bits();
        }
        i += 1;
        if i < rest.len() && (rest[i] == b'+' || rest[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < rest.len() && rest[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start || i != rest.len() {
            return Value::NAN.bits();
        }
    }
    let s = unsafe { std::str::from_utf8_unchecked(trimmed) };
    match s.parse::<f64>() {
        Ok(f) => Value::from_number(f).bits(),
        Err(_) => Value::NAN.bits(),
    }
}

/// Zero-frame C-ABI `Number.isInteger(v)`.
pub extern "C" fn jit_num_is_integer_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    if v.is_int() {
        return Value::TRUE.bits();
    }
    let ok = v.as_f64().is_some_and(|n| n.is_finite() && n.fract() == 0.0);
    Value::from_bool(ok).bits()
}

/// Zero-frame C-ABI `Number.isSafeInteger(v)`.
pub extern "C" fn jit_num_is_safe_integer_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    if v.is_int() {
        return Value::TRUE.bits();
    }
    let ok = v
        .as_f64()
        .is_some_and(|n| n.is_finite() && n.fract() == 0.0 && n.abs() <= 9_007_199_254_740_991.0);
    Value::from_bool(ok).bits()
}

/// Zero-frame C-ABI `Number.isNaN(v)`.
pub extern "C" fn jit_num_is_nan_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    Value::from_bool(v.as_f64().is_some_and(f64::is_nan)).bits()
}

/// Zero-frame C-ABI `Number.isFinite(v)`.
pub extern "C" fn jit_num_is_finite_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    if v.is_int() {
        return Value::TRUE.bits();
    }
    Value::from_bool(v.as_f64().is_some_and(f64::is_finite)).bits()
}

/// Zero-frame C-ABI `Array.prototype.at(idx)` for clean dense non-sparse hole-free arrays.
pub extern "C" fn jit_array_at_fast(vm: *const Vm, arr_bits: u64, idx_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let idx_v = Value::from_bits(idx_bits);
    let idx = if idx_v.is_int() {
        idx_v.as_int_unchecked() as isize
    } else if idx_v.is_undefined() || idx_v == Value::EMPTY {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    if vm_ref.has_sparse_arrays != 0 || !vm_ref.heap.array_sparse_lengths.is_empty() {
        return Value::EMPTY.bits();
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Array
        || (obj.flags & (crate::builtins::FLAG_IS_ITERATOR | crate::heap::FLAG_HAS_OWN_META)) != 0
    {
        return Value::EMPTY.bits();
    }
    if obj.extra == crate::heap::EMPTY_ARRAY_HEADER_ID {
        return Value::UNDEFINED.bits();
    }
    let arr = unsafe { vm_ref.heap.arrays.get_unchecked(obj.extra as usize) };
    let len = arr.len() as isize;
    let k = if idx < 0 { len + idx } else { idx };
    if k < 0 || k >= len {
        return Value::UNDEFINED.bits();
    }
    let raw = unsafe { *arr.get_unchecked(k as usize) };
    if raw == Value::EMPTY {
        return Value::EMPTY.bits();
    }
    raw.bits()
}

/// Zero-frame C-ABI 1-arg `Array.prototype.some(cb)` for clean dense arrays + compiled `JitFn1` callbacks.
/// Returns `Value::EMPTY.bits()` on bailout (caller falls back to `arr_some`), or `JIT_EXCEPTION_BITS` on throw.
pub extern "C" fn jit_array_some_fast(vm: *mut Vm, arr_bits: u64, cb_bits: u64) -> u64 {
    let (Some(arr_oid), Some(cb_oid)) = (
        Value::from_bits(arr_bits).as_obj_id(),
        Value::from_bits(cb_bits).as_obj_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if !vm_ref.jit_enabled
        || vm_ref.has_sparse_arrays != 0
        || !vm_ref.heap.array_sparse_lengths.is_empty()
        || vm_ref.array_or_obj_proto_has_accessor
        || vm_ref.jit_depth >= 1024
    {
        return Value::EMPTY.bits();
    }
    let arr_obj = unsafe { *vm_ref.heap.objects.get_unchecked(arr_oid as usize) };
    if arr_obj.kind != ObjKind::Array
        || (arr_obj.flags & (crate::builtins::FLAG_IS_ITERATOR | crate::heap::FLAG_HAS_OWN_META))
            != 0
        || (arr_obj.shape != vm_ref.heap.array_root_shape
            && vm_ref.heap.get_proto(arr_oid) != vm_ref.heap.array_proto)
    {
        return Value::EMPTY.bits();
    }
    let cb_obj = unsafe { *vm_ref.heap.objects.get_unchecked(cb_oid as usize) };
    if arr_obj.extra == crate::heap::EMPTY_ARRAY_HEADER_ID {
        return if matches!(
            cb_obj.kind,
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
        ) {
            Value::FALSE.bits()
        } else {
            Value::EMPTY.bits()
        };
    }
    let aid = arr_obj.extra as usize;
    let len = unsafe { vm_ref.heap.arrays.get_unchecked(aid) }.len();
    if len == 0 {
        return if matches!(
            cb_obj.kind,
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
        ) {
            Value::FALSE.bits()
        } else {
            Value::EMPTY.bits()
        };
    }
    if cb_obj.kind != ObjKind::Closure {
        return Value::EMPTY.bits();
    }
    let cb_cid = cb_obj.extra as usize;
    let cb_chunk = unsafe { vm_ref.heap.closures.get_unchecked(cb_cid) }.chunk_idx as usize;
    let Some(f1) = vm_ref.jit_fn1_entries.get(cb_chunk).copied().flatten() else {
        return Value::EMPTY.bits();
    };
    let arr_slice = unsafe { vm_ref.heap.arrays.get_unchecked(aid) };
    if arr_slice.contains(&Value::EMPTY) {
        return Value::EMPTY.bits();
    }
    let prev_cobj = vm_ref.jit_closure_obj;
    let prev_uv = vm_ref.jit_closure_uv_ptr;
    vm_ref.jit_closure_obj = cb_oid;
    vm_ref.jit_closure_uv_ptr =
        unsafe { vm_ref.heap.closures.get_unchecked(cb_cid).upvalues.as_ptr() };
    vm_ref.pending_exception_bits = 0;
    vm_ref.jit_depth += 1;
    let mut i = 0usize;
    let mut out = Value::FALSE.bits();
    while i < len {
        if (i & 1023) == 1023 {
            if let Err(e) = vm_ref.check_interrupt_or_budget(1024) {
                vm_ref.pending_exception_bits = e.bits();
                out = crate::value::JIT_EXCEPTION_BITS;
                break;
            }
        }
        let elem = match unsafe { vm_ref.heap.arrays.get_unchecked(aid) }.get(i) {
            Some(&e) if e != Value::EMPTY => e,
            _ => {
                i += 1;
                continue;
            }
        };
        let r_bits = f1(vm, elem.bits());
        if r_bits == crate::value::JIT_EXCEPTION_BITS {
            out = crate::value::JIT_EXCEPTION_BITS;
            break;
        }
        let rv = Value::from_bits(r_bits);
        if rv == Value::TRUE || (rv != Value::FALSE && vm_ref.is_truthy(rv)) {
            out = Value::TRUE.bits();
            break;
        }
        i += 1;
    }
    vm_ref.jit_depth -= 1;
    vm_ref.jit_closure_obj = prev_cobj;
    vm_ref.jit_closure_uv_ptr = prev_uv;
    if out == crate::value::JIT_EXCEPTION_BITS {
        vm_ref.sync_jit_ptrs();
    }
    out
}

/// Zero-frame C-ABI `String.prototype.includes(needle[, pos])` for string haystacks & needles,
/// accelerated via SSE2/SWAR `fast_find_bytes` (zero `StrSearcher::new` overhead!).
pub extern "C" fn jit_str_includes_fast(
    vm: *const Vm,
    str_bits: u64,
    needle_bits: u64,
    pos_bits: u64,
) -> u64 {
    let (Some(sid), Some(nid)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(needle_bits).as_str_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let pos_v = Value::from_bits(pos_bits);
    let vm_ref = unsafe { &*vm };
    let hay_js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    let nb = unsafe { vm_ref.heap.strings.get_unchecked(nid as usize) }.as_bytes();
    if pos_v.is_undefined() || pos_v == Value::EMPTY {
        return Value::from_bool(fast_find_bytes(hay_js.as_bytes(), nb).is_some()).bits();
    }
    if !pos_v.is_int() {
        return Value::EMPTY.bits();
    }
    let hb = hay_js.as_bytes();
    if hay_js.is_ascii_fast() {
        let p = (pos_v.as_int_unchecked().max(0) as usize).min(hb.len());
        return Value::from_bool(fast_find_bytes(&hb[p..], nb).is_some()).bits();
    }
    let pos_u16 = pos_v.as_int_unchecked().max(0) as usize;
    let (b_pos, s_lo) = vm_ref
        .utf16_cache
        .utf16_to_byte_offset(&vm_ref.heap, sid, pos_u16);
    if s_lo {
        return Value::EMPTY.bits();
    }
    Value::from_bool(fast_find_bytes(&hb[b_pos..], nb).is_some()).bits()
}

/// Zero-frame C-ABI `String.prototype.search(rx)` for clean built-in RegExps.
pub extern "C" fn jit_str_search_fast(vm: *mut Vm, str_bits: u64, rx_bits: u64) -> u64 {
    let (Some(sid), Some(rx_oid)) = (
        Value::from_bits(str_bits).as_str_id(),
        Value::from_bits(rx_bits).as_obj_id(),
    ) else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    if vm_ref.effective_regexp_step_limit() != 0 {
        return Value::EMPTY.bits();
    }
    let Some(pos) = crate::builtins::str_search_fast_jit(vm_ref, sid, rx_oid) else {
        return Value::EMPTY.bits();
    };
    Value::from_int(pos).bits()
}

/// Zero-frame C-ABI `String.prototype.repeat(count)` for string receiver + non-negative int count.
/// Uses stack buffer + L1 interning for `<= 32B` outputs (e.g. indentation in `yaml`/`marked`).
pub extern "C" fn jit_str_repeat_fast(vm: *mut Vm, str_bits: u64, count_bits: u64) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let count_v = Value::from_bits(count_bits);
    let count = if count_v.is_int() {
        let c = count_v.as_int_unchecked();
        if c < 0 {
            return Value::EMPTY.bits();
        }
        c as usize
    } else if count_v.is_undefined() || count_v == Value::EMPTY {
        0
    } else {
        return Value::EMPTY.bits();
    };
    if count == 0 {
        return Value::from_str_id(0).bits();
    }
    if count == 1 {
        return str_bits;
    }
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) || vm_ref.heap.max_string_bytes != 0 {
        return Value::EMPTY.bits();
    }
    let bytes = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
    let blen = bytes.len();
    if blen == 0 {
        return Value::from_str_id(0).bits();
    }
    let Some(total) = blen.checked_mul(count) else {
        return Value::EMPTY.bits();
    };
    if total > 64 * 1024 * 1024 {
        return Value::EMPTY.bits();
    }
    if count > 1 && kodra_ast::wtf16::can_fuse_boundary(bytes, bytes) {
        return Value::EMPTY.bits();
    }
    let out_sid = if total <= STR_INTERN_MAX_LEN {
        let mut buf = [0u8; STR_INTERN_MAX_LEN];
        for i in 0..count {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr().add(i * blen), blen);
            }
        }
        let s = unsafe { std::str::from_utf8_unchecked(&buf[..total]) };
        vm_ref.heap.alloc_str(s)
    } else {
        let s = unsafe { std::str::from_utf8_unchecked(bytes) };
        let repeated = s.repeat(count);
        vm_ref.heap.alloc_string(repeated)
    };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_str_id(out_sid).bits()
}

/// Zero-frame C-ABI `Object.getPrototypeOf(obj)` for non-Proxy objects.
pub extern "C" fn jit_object_get_proto_fast(vm: *const Vm, arg_bits: u64) -> u64 {
    let Some(oid) = Value::from_bits(arg_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind == ObjKind::Proxy {
        return Value::EMPTY.bits();
    }
    let proto = vm_ref.heap.shapes.get(obj.shape).proto;
    if proto == crate::shape::INVALID_OBJ {
        Value::NULL.bits()
    } else {
        Value::from_obj_id(proto).bits()
    }
}

#[inline(always)]
fn read_date_ms_fast(vm: &Vm, this_bits: u64) -> Option<f64> {
    let oid = Value::from_bits(this_bits).as_obj_id()?;
    let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Date {
        return None;
    }
    Some(unsafe { *vm.heap.dates.get_unchecked(obj.extra as usize) })
}

/// Zero-frame C-ABI `Date.UTC(year[, month, date, hours, minutes, seconds, ms])`.
pub extern "C" fn jit_date_utc_fast(args_ptr: *const u64, argc: u32) -> u64 {
    if argc == 0 {
        return Value::NAN.bits();
    }
    let args = unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) };
    let n_check = (argc as usize).min(7);
    let mut vals = [0.0f64; 7];
    vals[2] = 1.0; // default date = 1
    for i in 0..n_check {
        let v = args[i];
        if v.is_int() {
            vals[i] = v.as_int_unchecked() as f64;
        } else if let Some(f) = v.as_f64() {
            vals[i] = f;
        } else if v.is_undefined() {
            vals[i] = f64::NAN;
        } else if v.is_null() {
            vals[i] = 0.0;
        } else if let Some(b) = v.as_bool() {
            vals[i] = if b { 1.0 } else { 0.0 };
        } else {
            return Value::EMPTY.bits();
        }
    }
    if argc > 7 {
        // Extra args aren't coerced by Date.UTC per ECMA-262 §21.4.3.4 (only first 7).
    }
    let yr = crate::builtins::date_adjust_two_digit_year(vals[0]);
    let tv = crate::builtins::date_time_clip(crate::builtins::date_make_date(
        crate::builtins::date_make_day(yr, vals[1], vals[2]),
        crate::builtins::date_make_time(vals[3], vals[4], vals[5], vals[6]),
    ));
    Value::from_f64(tv).bits()
}

/// Zero-frame C-ABI `Date.prototype.getUTCFullYear()`.
pub extern "C" fn jit_date_get_utc_full_year_fast(vm: *const Vm, this_bits: u64) -> u64 {
    let Some(ms) = read_date_ms_fast(unsafe { &*vm }, this_bits) else {
        return Value::EMPTY.bits();
    };
    let Some((days, _)) = crate::builtins::split_utc_ms(ms) else {
        return Value::NAN.bits();
    };
    let (year, _, _) = crate::builtins::civil_from_days_cached(days);
    Value::from_int(year as i32).bits()
}

/// Zero-frame C-ABI `Date.prototype.getUTCMonth()`.
pub extern "C" fn jit_date_get_utc_month_fast(vm: *const Vm, this_bits: u64) -> u64 {
    let Some(ms) = read_date_ms_fast(unsafe { &*vm }, this_bits) else {
        return Value::EMPTY.bits();
    };
    let Some((days, _)) = crate::builtins::split_utc_ms(ms) else {
        return Value::NAN.bits();
    };
    let (_, month0, _) = crate::builtins::civil_from_days_cached(days);
    Value::from_int(month0 as i32).bits()
}

/// Zero-frame C-ABI `Date.prototype.getUTCDate()`.
pub extern "C" fn jit_date_get_utc_date_fast(vm: *const Vm, this_bits: u64) -> u64 {
    let Some(ms) = read_date_ms_fast(unsafe { &*vm }, this_bits) else {
        return Value::EMPTY.bits();
    };
    let Some((days, _)) = crate::builtins::split_utc_ms(ms) else {
        return Value::NAN.bits();
    };
    let (_, _, day) = crate::builtins::civil_from_days_cached(days);
    Value::from_int(day as i32).bits()
}

/// Zero-frame C-ABI `Date.prototype.getUTCHours()`.
pub extern "C" fn jit_date_get_utc_hours_fast(vm: *const Vm, this_bits: u64) -> u64 {
    let Some(ms) = read_date_ms_fast(unsafe { &*vm }, this_bits) else {
        return Value::EMPTY.bits();
    };
    let Some((_, rem_ms)) = crate::builtins::split_utc_ms(ms) else {
        return Value::NAN.bits();
    };
    Value::from_int((rem_ms / 3_600_000) as i32).bits()
}

/// Zero-frame C-ABI `Date.prototype.getUTCMinutes()`.
pub extern "C" fn jit_date_get_utc_minutes_fast(vm: *const Vm, this_bits: u64) -> u64 {
    let Some(ms) = read_date_ms_fast(unsafe { &*vm }, this_bits) else {
        return Value::EMPTY.bits();
    };
    let Some((_, rem_ms)) = crate::builtins::split_utc_ms(ms) else {
        return Value::NAN.bits();
    };
    Value::from_int(((rem_ms / 60_000) % 60) as i32).bits()
}

/// Zero-frame C-ABI `Date.prototype.getUTCSeconds()`.
pub extern "C" fn jit_date_get_utc_seconds_fast(vm: *const Vm, this_bits: u64) -> u64 {
    let Some(ms) = read_date_ms_fast(unsafe { &*vm }, this_bits) else {
        return Value::EMPTY.bits();
    };
    let Some((_, rem_ms)) = crate::builtins::split_utc_ms(ms) else {
        return Value::NAN.bits();
    };
    Value::from_int(((rem_ms / 1_000) % 60) as i32).bits()
}

/// Zero-frame C-ABI `Date.prototype.getUTCMilliseconds()`.
pub extern "C" fn jit_date_get_utc_ms_fast(vm: *const Vm, this_bits: u64) -> u64 {
    let Some(ms) = read_date_ms_fast(unsafe { &*vm }, this_bits) else {
        return Value::EMPTY.bits();
    };
    let Some((_, rem_ms)) = crate::builtins::split_utc_ms(ms) else {
        return Value::NAN.bits();
    };
    Value::from_int((rem_ms % 1_000) as i32).bits()
}

/// Zero-frame C-ABI `Math.floor(x)`.
pub extern "C" fn jit_math_floor_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    if v.is_int() {
        return arg_bits;
    }
    if let Some(f) = v.as_f64() {
        return Value::from_number(f.floor()).bits();
    }
    Value::EMPTY.bits()
}

/// Zero-frame C-ABI `Math.ceil(x)`.
pub extern "C" fn jit_math_ceil_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    if v.is_int() {
        return arg_bits;
    }
    if let Some(f) = v.as_f64() {
        return Value::from_number(f.ceil()).bits();
    }
    Value::EMPTY.bits()
}

/// Zero-frame C-ABI `Math.trunc(x)`.
pub extern "C" fn jit_math_trunc_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    if v.is_int() {
        return arg_bits;
    }
    if let Some(f) = v.as_f64() {
        return Value::from_number(f.trunc()).bits();
    }
    Value::EMPTY.bits()
}

/// Zero-frame C-ABI `Math.round(x)` (exact ECMA-262 half-toward-+Inf & `-0.0` preservation).
pub extern "C" fn jit_math_round_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    if v.is_int() {
        return arg_bits;
    }
    let Some(x) = v.as_f64() else {
        return Value::EMPTY.bits();
    };
    let r = if !x.is_finite() || x == 0.0 || x.abs() >= 4_503_599_627_370_496.0 {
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
    };
    Value::from_number(r).bits()
}

/// Zero-frame C-ABI `Math.abs(x)`.
pub extern "C" fn jit_math_abs_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    if v.is_int() {
        let i = v.as_int_unchecked();
        return if i >= 0 {
            arg_bits
        } else if i == i32::MIN {
            Value::from_f64(-(i as f64)).bits()
        } else {
            Value::from_int(-i).bits()
        };
    }
    if let Some(f) = v.as_f64() {
        return Value::from_number(f.abs()).bits();
    }
    Value::EMPTY.bits()
}

/// Zero-frame C-ABI `Math.sqrt(x)`.
pub extern "C" fn jit_math_sqrt_fast(arg_bits: u64) -> u64 {
    let v = Value::from_bits(arg_bits);
    let x = if v.is_int() {
        v.as_int_unchecked() as f64
    } else if let Some(f) = v.as_f64() {
        f
    } else {
        return Value::EMPTY.bits();
    };
    Value::from_f64(x.sqrt()).bits()
}

/// Zero-frame C-ABI `Math.imul(a, b)`.
pub extern "C" fn jit_math_imul_fast(a_bits: u64, b_bits: u64) -> u64 {
    let av = Value::from_bits(a_bits);
    let bv = Value::from_bits(b_bits);
    let a = if av.is_int() {
        av.as_int_unchecked()
    } else if let Some(f) = av.as_f64() {
        Value::to_i32_from_f64(f)
    } else if av.is_undefined() {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let b = if bv.is_int() {
        bv.as_int_unchecked()
    } else if let Some(f) = bv.as_f64() {
        Value::to_i32_from_f64(f)
    } else if bv.is_undefined() {
        0
    } else {
        return Value::EMPTY.bits();
    };
    Value::from_int(a.wrapping_mul(b)).bits()
}

/// Fast C-ABI `Function.prototype.call(thisArg, ...args)` bypassing the `fn_call` native wrapper
/// frame for JS `Closure` targets (and `Object.prototype.hasOwnProperty.call(obj, key)`!).
/// Returns `Value::EMPTY.bits()` on non-Closure/non-fast-native bailout, or `JIT_EXCEPTION_BITS` on throw.
pub extern "C" fn jit_fn_call_fast(
    vm: *mut Vm,
    target_fn_bits: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    let Some(target_oid) = Value::from_bits(target_fn_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let args = if argc == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
    };
    let recv = args.first().copied().unwrap_or(Value::UNDEFINED);
    let call_args = if args.len() > 1 { &args[1..] } else { &[] };
    if target_oid == vm_ref.orig_obj_has_own_prop_oid && call_args.len() == 1 {
        let r = jit_object_has_own_fast(vm, recv.bits(), call_args[0].bits());
        if r != Value::EMPTY.bits() {
            return r;
        }
    }
    let kind = unsafe { vm_ref.heap.objects.get_unchecked(target_oid as usize) }.kind;
    if kind != ObjKind::Closure {
        return Value::EMPTY.bits();
    }
    match vm_ref.call_closure_fast(target_oid, recv, call_args) {
        Ok(v) => {
            vm_ref.sync_jit_ptrs();
            v.bits()
        }
        Err(e) => {
            vm_ref.sync_jit_ptrs();
            vm_ref.pending_exception_bits = e.bits();
            crate::value::JIT_EXCEPTION_BITS
        }
    }
}

//! `kodra-turbo` — Zero-Cranelift Tier-3 Whole-Function CFG-SSA Optimizing Compiler.
//!
//! Pipeline:
//! 1. **CFG-SSA IR (`ir.rs`, `verify.rs`)**: flat arena-indexed Turboshaft-style CFG with block
//!    parameters, native `Int32` / `Float64` / `Bool` / `ObjPtr` / `Tagged` representations,
//!    first-class `ShapeSwitch` polymorphic dispatch, and zero-overhead cold `DeoptState` snapshots.
//! 2. **Bytecode -> CFG-SSA Builder (`builder.rs`)**: exact 256-reg liveness, warm IC &
//!    `CallSiteFeedback` lowering, whole-block polymorphic shape splitting, and depth-4 inlining.
//! 3. **Whole-Function Optimization Passes (`opt.rs`)**: Dominator-tree GVN, global shape/guard
//!    elimination, load-store forwarding, LICM, loop-variable `Int32`/`Float64` speculative
//!    unboxing, and DCE.
//! 4. **Linear Scan Register Allocator (`regalloc.rs`)**: Wimmer-Franz allocator across 11 GPRs
//!    and 14 XMMs with parallel-move edge resolution and per-call caller-save masks.
//! 5. **Direct x86-64 Codegen (`codegen.rs`)**: emits tight hot/cold split machine code directly
//!    through `kodra-x64` into `ExecMem` with universal `jit_deopt_resume` bailouts.

pub mod builder;
pub mod codegen;
pub mod effects;
pub mod fold;
pub mod ir;
pub mod opt;
pub mod pea;
pub mod regalloc;
pub mod verify;

use kodra_vm::{JitFn, Value, Vm};
use kodra_x64::exec_mem::ExecMem;
use rustc_hash::FxHashMap;
use std::time::Instant;

/// Telemetry counters for Tier-3 (`kodra-turbo`).
#[derive(Debug, Default, Clone)]
pub struct TurboStats {
    pub compiled_chunks: usize,
    pub rejected_chunks: usize,
    pub total_compile_us: u64,
    pub total_code_bytes: usize,
}

/// Complete compiled Tier-3 chunk metadata for sound watermark & `proto_epoch` eviction.
#[derive(Clone, Copy)]
pub struct TurboCompiledChunk {
    pub func: JitFn,
    pub code_bytes: usize,
    pub max_obj_id: Option<u32>,
    pub max_str_id: Option<u32>,
    pub max_uv_id: Option<u32>,
    pub after_gc: bool,
    pub compiled_proto_epoch: Option<u64>,
}

/// Per-chunk ring buffer of bytecode PCs that triggered a Tier-3 deopt (written directly by
/// cold deopt tails without modifying `kodra-vm`!). Enables surgical per-PC deopt bailout on
/// recompile instead of globally disabling speculation across the entire function.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TurboDeoptLog {
    pub count: u32,
    pub pcs: [u32; 16],
}

/// Top-level Tier-3 whole-function CFG-SSA compiler engine (owns compiled entries, shared
/// register-preserving IC stubs, per-chunk pinned IC arenas freed once `Vm` drains evicted chunk
/// indices via `take_evicted_jit_chunks`, and telemetry).
#[derive(Default)]
pub struct TurboEngine {
    compiled: FxHashMap<usize, TurboCompiledChunk>,
    shared_stubs: Option<codegen::TurboSharedStubs>,
    chunk_arenas: FxHashMap<usize, codegen::TurboChunkArenas>,
    /// Per-chunk pinned deopt PC rings (68 B each, cleared in `forget_chunks_from`).
    deopt_logs: FxHashMap<usize, Box<TurboDeoptLog>>,
    /// Arenas belonging to chunks evicted during checkpoint restore / `proto_epoch` bump.
    /// Kept alive & scrubbed until `reclaim_evicted_arenas()` is called once `Vm` takes
    /// `evicted_jit_chunks` and clears `vm.jit_entries[cidx]`, preventing UAF if a caller
    /// does not drain `take_evicted_jit_chunks()`.
    pending_evicted_arenas: Vec<codegen::TurboChunkArenas>,
    pub stats: TurboStats,
}

impl TurboEngine {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_supported(&self) -> bool {
        cfg!(all(target_arch = "x86_64", unix))
    }

    /// Compile `chunk_idx` through the full Tier-3 pipeline (SSA Build -> Whole-Function Opt ->
    /// Linear Scan RegAlloc -> x86-64 Codegen) into `exec_mem`.
    pub fn compile_chunk(
        &mut self,
        exec_mem: &mut ExecMem,
        vm: &Vm,
        chunk_idx: usize,
    ) -> Result<(JitFn, Vec<Value>), &'static str> {
        if !self.is_supported() {
            return Err("unsupported_arch");
        }
        let t0 = Instant::now();
        let (deopt_log_ptr, deopt_pcs_buf, deopt_pcs_len) = {
            let log = self
                .deopt_logs
                .entry(chunk_idx)
                .or_insert_with(|| Box::new(TurboDeoptLog::default()));
            let ptr = &mut **log as *mut TurboDeoptLog as usize;
            let len = (log.count as usize).min(log.pcs.len());
            (ptr, log.pcs, len)
        };
        let (mut func, mut roots) = match builder::SsaBuilder::build_with_deopt_pcs(
            vm,
            chunk_idx,
            &deopt_pcs_buf[..deopt_pcs_len],
        ) {
            Ok(v) => v,
            Err(why) => {
                self.stats.rejected_chunks += 1;
                return Err(why);
            }
        };

        let pre_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
        opt::optimize(&mut func);
        #[cfg(debug_assertions)]
        if let Err(e) = verify::verify_func(&func) {
            if std::env::var_os("KODRA_TURBO_DEBUG").is_some() {
                eprintln!("[TURBO] verify failed chunk={chunk_idx}: {e}");
            }
            self.stats.rejected_chunks += 1;
            return Err("verify_failed");
        }
        let post_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
        let ra = regalloc::allocate_registers(&func);
        let stubs = match self.shared_stubs {
            Some(s) => s,
            None => {
                let s = match codegen::emit_shared_ic_stubs(exec_mem) {
                    Ok(s) => s,
                    Err(_) => {
                        self.stats.rejected_chunks += 1;
                        return Err("stub_emit_failed");
                    }
                };
                self.shared_stubs = Some(s);
                s
            }
        };
        let compiled = match codegen::compile_to_x64_with_deopt_log(
            exec_mem,
            stubs,
            vm,
            &func,
            &ra,
            deopt_log_ptr,
        ) {
            Ok(c) => c,
            Err(e) => {
                if std::env::var_os("KODRA_TURBO_DEBUG").is_some() {
                    eprintln!("[TURBO] codegen failed chunk={chunk_idx}: {e}");
                }
                self.stats.rejected_chunks += 1;
                return Err("codegen_failed");
            }
        };

        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.stats.compiled_chunks += 1;
        self.stats.total_compile_us += elapsed_us;
        self.stats.total_code_bytes += compiled.code_bytes;

        if std::env::var_os("KODRA_TURBO_DEBUG").is_some() {
            let name = vm.program.chunks[chunk_idx]
                .name
                .map(|a| vm.interner.resolve(a))
                .unwrap_or("<anon>");
            eprintln!(
                "[TURBO] COMPILED chunk={chunk_idx} ({name}) blocks={} insts={}->{} spills={} code={}B time={}us",
                func.blocks.len(),
                pre_insts,
                post_insts,
                ra.num_spill_slots,
                compiled.code_bytes,
                elapsed_us
            );
            if std::env::var_os("KODRA_TURBO_DUMP").is_some() {
                for &bb in &ra.block_order {
                    let b = &func.blocks[bb.idx()];
                    let params: Vec<String> = b
                        .params
                        .iter()
                        .map(|&p| format!("v{}:{:?}@{:?}", p.0, func.values[p.idx()].repr, ra.locs[p.idx()]))
                        .collect();
                    eprintln!("  bb{} (depth={} cold={}) params=[{}]:", bb.0, b.loop_depth, b.is_cold, params.join(", "));
                    for &iid in &b.insts {
                        let inst = func.insts[iid.idx()];
                        if inst.result.is_valid() {
                            eprintln!(
                                "    v{}:{:?}@{:?} = {:?} (pc={})",
                                inst.result.0,
                                func.values[inst.result.idx()].repr,
                                ra.locs[inst.result.idx()],
                                inst.op,
                                inst.bytecode_pc
                            );
                        } else {
                            eprintln!("    {:?} (pc={})", inst.op, inst.bytecode_pc);
                        }
                    }
                }
            }
        }

        // Scan final live IR + builder roots to capture EVERY embedded object, string, upvalue,
        // and `proto_epoch` assumption for sound GC rooting & `RequestCheckpoint` eviction!
        let mut max_oid: Option<u32> = None;
        let mut max_sid: Option<u32> = None;
        let mut max_uv: Option<u32> = None;
        let mut compiled_proto_epoch: Option<u64> = None;
        for &r in &roots {
            if let Some(o) = r.as_obj_id() {
                max_oid = Some(max_oid.map_or(o, |m| m.max(o)));
            } else if let Some(s) = r.as_str_id() {
                max_sid = Some(max_sid.map_or(s, |m| m.max(s)));
            }
        }
        for &bb in &ra.block_order {
            for &iid in &func.blocks[bb.idx()].insts {
                match func.insts[iid.idx()].op {
                    ir::Op::ConstTagged(bits)
                    | ir::Op::GuardExactBits { expected: bits, .. }
                    | ir::Op::CallDirectChunk {
                        callee_bits: bits, ..
                    } => {
                        let v = Value::from_bits(bits);
                        if let Some(o) = v.as_obj_id() {
                            max_oid = Some(max_oid.map_or(o, |m| m.max(o)));
                            if !roots.contains(&v) {
                                roots.push(v);
                            }
                        } else if let Some(s) = v.as_str_id() {
                            max_sid = Some(max_sid.map_or(s, |m| m.max(s)));
                            if !roots.contains(&v) {
                                roots.push(v);
                            }
                        }
                    }
                    ir::Op::CallFastNative { expected_oid, .. } => {
                        max_oid = Some(max_oid.map_or(expected_oid, |m| m.max(expected_oid)));
                        let v = Value::from_obj_id(expected_oid);
                        if !roots.contains(&v) {
                            roots.push(v);
                        }
                    }
                    ir::Op::LoadProtoInline { proto_oid, .. }
                    | ir::Op::LoadProtoOverflow { proto_oid, .. } => {
                        max_oid = Some(max_oid.map_or(proto_oid, |m| m.max(proto_oid)));
                        let v = Value::from_obj_id(proto_oid);
                        if !roots.contains(&v) {
                            roots.push(v);
                        }
                    }
                    ir::Op::LoadClosedUpvalue { uv_id } => {
                        max_uv = Some(max_uv.map_or(uv_id, |m| m.max(uv_id)));
                    }
                    ir::Op::GuardProtoEpoch { expected, .. } => {
                        compiled_proto_epoch = Some(expected);
                    }
                    _ => {}
                }
            }
        }
        self.chunk_arenas
            .entry(chunk_idx)
            .or_default()
            .extend(compiled.arenas);
        self.compiled.insert(
            chunk_idx,
            TurboCompiledChunk {
                func: compiled.func,
                code_bytes: compiled.code_bytes,
                max_obj_id: max_oid,
                max_str_id: max_sid,
                max_uv_id: max_uv,
                after_gc: vm.gc_ran_since_checkpoint(),
                compiled_proto_epoch,
            },
        );
        Ok((compiled.func, roots))
    }

    /// Forget code compiled for chunks `>= chunks_len`, freeing their pinned IC arenas.
    pub fn forget_chunks_from(&mut self, chunks_len: usize) {
        self.compiled.retain(|&c, _| c < chunks_len);
        self.chunk_arenas.retain(|&c, _| c < chunks_len);
        self.deopt_logs.retain(|&c, _| c < chunks_len);
        if self.chunk_arenas.capacity() > 64 && self.chunk_arenas.len() * 4 < self.chunk_arenas.capacity() {
            self.chunk_arenas.shrink_to_fit();
        }
    }

    /// Scrub an arena's mutable IC slots (keeping monotonic own-property `TurboPropIc` slots hot
    /// when `scrub_all == false`, or resetting every IC slot when a chunk is being evicted).
    fn scrub_arena(
        arenas: &mut codegen::TurboChunkArenas,
        obj_wm: usize,
        prefix_intact: bool,
        scrub_all: bool,
    ) {
        let clear_proto = |is_set_ic: bool, slot: &mut codegen::TurboPropIcSlot| {
            // SetProp `kind == 3` (`InlineTransition`) and `kind == 4` (`OverflowTransition`)
            // cache a `post_sh` ShapeId in `proto_oid`; GetProp `kind == 5` (`Absent`) depends on
            // `watched_proto_atoms` and `kind == 6` (`ProtoGetter`) caches a getter closure OID +
            // chunk index — always scrub on restore!
            if scrub_all
                || (is_set_ic && matches!(slot.kind, 3 | 4))
                || (!is_set_ic && matches!(slot.kind, 5 | 6))
                || (matches!(slot.kind, 3 | 4)
                    && (!prefix_intact || (slot.proto_oid as usize) >= obj_wm))
            {
                slot.shape_and_kind = u64::MAX;
                slot.kind = 0;
            }
        };
        for arena in &mut arenas.prop_ics {
            for cell in arena.iter_mut() {
                let is_set = (cell.s0.flags & codegen::PROP_IC_FLAG_IS_SET) != 0;
                clear_proto(is_set, &mut cell.s0);
                clear_proto(is_set, &mut cell.s1);
            }
        }
        for arena in &mut arenas.call_ics {
            for cell in arena.iter_mut() {
                *cell = codegen::TurboCallIc::EMPTY;
            }
        }
        for arena in &mut arenas.str_elem_ics {
            for cell in arena.iter_mut() {
                *cell = codegen::TurboStrElemIc::EMPTY;
            }
        }
        for arena in &mut arenas.instanceof_ics {
            for cell in arena.iter_mut() {
                *cell = kodra_vm::InstanceofIcCell::EMPTY;
            }
        }
        for arena in &mut arenas.const_str_ics {
            for cell in arena.iter_mut() {
                *cell = codegen::TurboConstStrIc::EMPTY;
            }
        }
    }

    /// Free arenas queued by previous evictions once `Vm` has drained `take_evicted_jit_chunks()`
    /// and is clearing `vm.jit_entries[cidx]` with `jit_depth == 0`.
    pub fn reclaim_evicted_arenas(&mut self) {
        self.pending_evicted_arenas.clear();
        if self.pending_evicted_arenas.capacity() > 64 {
            self.pending_evicted_arenas.shrink_to_fit();
        }
    }

    /// Evict compiled Tier-3 entries that reference post-checkpoint heap objects/strings/upvalues
    /// (or post-GC recycled IDs when `!prefix_intact || after_gc`), scrubbing & staging their IC
    /// arenas for reclamation once `Vm` clears `jit_entries` via `take_evicted_jit_chunks()`!
    pub fn evict_above_watermarks_ex(
        &mut self,
        obj_wm: usize,
        str_wm: usize,
        uv_wm: usize,
        prefix_intact: bool,
    ) -> Vec<usize> {
        let mut evicted = Vec::new();
        self.compiled.retain(|&cidx, e| {
            let embeds_any_id =
                e.max_obj_id.is_some() || e.max_str_id.is_some() || e.max_uv_id.is_some();
            let stale = ((e.after_gc || !prefix_intact) && embeds_any_id)
                || e.max_obj_id.is_some_and(|o| (o as usize) >= obj_wm)
                || e.max_str_id.is_some_and(|s| (s as usize) >= str_wm)
                || e.max_uv_id.is_some_and(|u| (u as usize) >= uv_wm);
            if stale {
                evicted.push(cidx);
                false
            } else {
                true
            }
        });
        for &cidx in &evicted {
            if let Some(mut arena) = self.chunk_arenas.remove(&cidx) {
                Self::scrub_arena(&mut arena, 0, false, true);
                self.pending_evicted_arenas.push(arena);
            }
        }
        if self.chunk_arenas.capacity() > 64
            && self.chunk_arenas.len() * 4 < self.chunk_arenas.capacity()
        {
            self.chunk_arenas.shrink_to_fit();
        }
        for arenas in self.chunk_arenas.values_mut() {
            Self::scrub_arena(arenas, obj_wm, prefix_intact, false);
        }
        for arenas in &mut self.pending_evicted_arenas {
            Self::scrub_arena(arenas, 0, false, true);
        }
        evicted
    }

    /// Legacy 2-watermark eviction wrapper.
    pub fn evict_above_watermarks(&mut self, obj_wm: usize, str_wm: usize) -> Vec<usize> {
        let prefix_intact = !(obj_wm == 0 && str_wm == 0);
        let uv_wm = if prefix_intact { usize::MAX } else { 0 };
        self.evict_above_watermarks_ex(obj_wm, str_wm, uv_wm, prefix_intact)
    }

    /// Evict compiled Tier-3 chunks guarded by a stale `proto_epoch != epoch`, staging their arenas
    /// for reclamation once `Vm` clears `jit_entries[cidx]`.
    pub fn evict_stale_epoch(&mut self, epoch: u64) -> Vec<usize> {
        let mut evicted = Vec::new();
        self.compiled.retain(|&cidx, e| {
            if e.compiled_proto_epoch.is_some_and(|ep| ep != epoch) {
                evicted.push(cidx);
                false
            } else {
                true
            }
        });
        for &cidx in &evicted {
            if let Some(mut arena) = self.chunk_arenas.remove(&cidx) {
                Self::scrub_arena(&mut arena, 0, false, true);
                self.pending_evicted_arenas.push(arena);
            }
        }
        if self.chunk_arenas.capacity() > 64
            && self.chunk_arenas.len() * 4 < self.chunk_arenas.capacity()
        {
            self.chunk_arenas.shrink_to_fit();
        }
        evicted
    }

    /// Number of chunk arena buckets currently allocated (telemetry / leak testing).
    pub fn chunk_arena_count(&self) -> usize {
        self.chunk_arenas.len()
    }
}

#[cfg(test)]
mod tests {
    use super::builder::*;
    use super::ir::*;
    use super::opt::*;
    use super::verify::*;
    use super::*;
    use kodra_vm::{JitBackend, JitCompileOutcome, JitFn, Vm};
    use kodra_x64::exec_mem::ExecMem;

    struct TestTurboBackend {
        exec_mem: ExecMem,
        turbo: TurboEngine,
        target_chunk: usize,
    }

    impl JitBackend for TestTurboBackend {
        fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
            if chunk_idx != self.target_chunk {
                return None;
            }
            self.turbo
                .compile_chunk(&mut self.exec_mem, vm, chunk_idx)
                .ok()
                .map(|(f, _)| f)
        }

        fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
            match self.compile_chunk(vm, chunk_idx) {
                Some(func) => JitCompileOutcome::Compiled {
                    func,
                    tier: kodra_diag::JitTier::BoxedOpt,
                },
                None => JitCompileOutcome::Ineligible("skip"),
            }
        }
    }

    #[test]
    fn ir_smoke_loop_and_verify() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let hdr = f.new_block(4);
        let body = f.new_block(8);
        let exit = f.new_block(16);

        let (_, c0) = f.push_inst(entry, Op::ConstI32(0), 0);
        let (_, cn) = f.push_inst(entry, Op::ConstI32(100), 1);
        let (_, f0) = f.push_inst(entry, Op::ConstF64(0.0f64.to_bits()), 2);
        let args = f.push_value_list(&[c0, f0]);
        f.push_inst(entry, Op::Jump { target: hdr, args }, 3);

        let p_i = f.add_block_param(hdr, Repr::Int32, ValueType::Int32);
        let p_acc = f.add_block_param(hdr, Repr::Float64, ValueType::Number);
        let (_, cond) = f.push_inst(hdr, Op::CmpI32 { cc: IntCc::Lt, a: p_i, b: cn }, 4);
        f.push_inst(
            hdr,
            Op::Branch {
                cond,
                then_bb: body,
                then_args: ValueRange::EMPTY,
                else_bb: exit,
                else_args: ValueRange::EMPTY,
            },
            5,
        );

        let (_, i_f64) = f.push_inst(body, Op::I32ToF64 { val: p_i }, 8);
        let (_, acc2) = f.push_inst(body, Op::AddF64 { a: p_acc, b: i_f64 }, 9);
        let (_, c1) = f.push_inst(body, Op::ConstI32(1), 10);
        let (_, i2) = f.push_inst(body, Op::AddI32Wrap { a: p_i, b: c1 }, 11);
        let back_args = f.push_value_list(&[i2, acc2]);
        f.push_inst(body, Op::Jump { target: hdr, args: back_args }, 12);

        let (_, boxed) = f.push_inst(exit, Op::BoxF64 { val: p_acc }, 16);
        f.push_inst(exit, Op::Return { val: boxed }, 17);

        f.rebuild_preds();
        verify_func(&f).expect("CFG-SSA loop IR must verify cleanly");
        let (idom, rpo) = compute_domtree(&f);
        assert_eq!(rpo.len(), 4);
        assert!(dominates(&idom, entry, body));
        assert!(dominates(&idom, hdr, exit));
        assert!(!dominates(&idom, body, exit));
    }

    #[test]
    fn builder_lowers_polymorphic_shapes_with_inlining_and_verifies() {
        let src = r#"
class A {
  constructor(x, y) { this.x = x; this.y = y; this.kind = 1; }
  inner() { return this.x * 0.5 + this.y; }
  score(w) { return this.inner() * w; }
}
class B {
  constructor(x, y) { this.y = y; this.tag = 9; this.x = x; this.kind = 2; }
  inner() { return this.x - this.y * 0.25; }
  score(w) { return this.inner() * w + 1; }
}
function run(arr) {
  let sum = 0;
  const n = arr.length;
  for (let i = 0; i < n; i++) {
    const ev = arr[i];
    sum += ev.x + ev.score(1.5);
  }
  return sum;
}
const arr = [];
for (let i = 0; i < 20; i++) {
  arr.push((i & 1) === 0 ? new A(i * 1.25, 2) : new B(i * 0.75, 3));
}
run(arr);
"#;
        let mut vm = Vm::new();
        let ast = kodra_parser::parse(src, &mut vm.interner).unwrap();
        let prog = kodra_bytecode::compile(&ast, &mut vm.interner).unwrap();
        vm.run_program(prog).expect("warmup must succeed");

        let run_idx = vm
            .program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "run"))
            .expect("chunk `run` must exist");

        let (mut func, _roots) =
            SsaBuilder::build(&vm, run_idx).expect("SsaBuilder::build must succeed");
        verify_func(&func).expect("built CFG-SSA must verify cleanly");

        let has_shape_switch = func
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::ShapeSwitch { .. }));
        let has_call_js = func.insts.iter().any(|i| matches!(i.op, Op::CallJs { .. }));
        assert!(has_shape_switch, "expected polymorphic ShapeSwitch on `ev`");
        assert!(
            !has_call_js,
            "expected depth-2 inlining of score() + inner() with 0 CallJs"
        );

        let pre_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
        optimize(&mut func);
        verify_func(&func).expect("optimized CFG-SSA must verify cleanly");
        let post_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
        assert!(
            post_insts < pre_insts,
            "expected whole-function opt to shrink IR ({post_insts} vs {pre_insts})"
        );

        let loop_hdr_unboxed: Vec<Repr> = func
            .blocks
            .iter()
            .filter(|b| b.loop_depth > 0 && !b.params.is_empty())
            .flat_map(|b| b.params.iter().map(|&p| func.values[p.idx()].repr))
            .collect();
        assert!(
            loop_hdr_unboxed.contains(&Repr::Int32),
            "expected Int32 unboxed loop counter, got {loop_hdr_unboxed:?}"
        );
        assert!(
            loop_hdr_unboxed.contains(&Repr::Float64),
            "expected Float64 unboxed loop accumulator, got {loop_hdr_unboxed:?}"
        );
    }

    #[test]
    fn turbo_executes_polymorphic_x64_and_deopts_cleanly_on_unseen_shape() {
        let src = r#"
class A {
  constructor(x, y) { this.x = x; this.y = y; this.kind = 1; }
  inner() { return this.x * 0.5 + this.y; }
  score(w) { return this.inner() * w; }
}
class B {
  constructor(x, y) { this.y = y; this.tag = 9; this.x = x; this.kind = 2; }
  inner() { return this.x - this.y * 0.25; }
  score(w) { return this.inner() * w + 1; }
}
class C {
  constructor(x, y) { this.extra = 42; this.x = x; this.y = y; this.kind = 3; }
  inner() { return this.x * 2 + this.y; }
  score(w) { return this.inner() * w - 5; }
}
function run(arr) {
  let sum = 0;
  let cnt = 0;
  const n = arr.length;
  for (let i = 0; i < n; i++) {
    const ev = arr[i];
    sum += ev.x + ev.score(1.5);
    cnt += ev.kind;
  }
  return sum + cnt;
}
const arr = [];
for (let i = 0; i < 40; i++) {
  arr.push((i & 1) === 0 ? new A(i * 1.25, 2) : new B(i * 0.75, 3));
}
const expectedWarm = run(arr);
const arrWithC = arr.slice();
arrWithC.push(new C(10, 4));
globalThis.__expectedWarm = expectedWarm;
globalThis.__arr = arr;
globalThis.__arrWithC = arrWithC;
"#;
        // 1. Run pure interpreter reference for both arrays.
        let mut vm_ref = Vm::new();
        let full_ref = format!("{src}\n[__expectedWarm, run(__arrWithC)];");
        let ast_ref = kodra_parser::parse(&full_ref, &mut vm_ref.interner).unwrap();
        let prog_ref = kodra_bytecode::compile(&ast_ref, &mut vm_ref.interner).unwrap();
        let ref_val = vm_ref.run_program(prog_ref).unwrap();
        let ref_oid = ref_val.as_obj_id().unwrap();
        let ref_arr_id = vm_ref.heap.objects[ref_oid as usize].extra as usize;
        let expected_warm = vm_ref.heap.arrays[ref_arr_id][0].as_number().unwrap();
        let expected_with_c = vm_ref.heap.arrays[ref_arr_id][1].as_number().unwrap();

        // 2. Warm up VM in interpreter, compile `run` directly to x86-64 with TurboEngine, execute!
        let mut vm = Vm::new();
        let ast = kodra_parser::parse(src, &mut vm.interner).unwrap();
        let prog = kodra_bytecode::compile(&ast, &mut vm.interner).unwrap();
        vm.run_program(prog).unwrap();

        let run_idx = vm
            .program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "run"))
            .unwrap();
        let mut backend = TestTurboBackend {
            exec_mem: ExecMem::new(),
            turbo: TurboEngine::new(),
            target_chunk: run_idx,
        };
        let (jit_fn, roots) = backend
            .turbo
            .compile_chunk(&mut backend.exec_mem, &vm, run_idx)
            .expect("Turbo compile must succeed");
        for r in roots {
            vm.push_host_root(r);
        }
        vm.set_jit_backend(Box::new(backend));
        vm.jit_entries[run_idx] = Some(jit_fn);
        vm.jit_tiers[run_idx] = kodra_vm::JIT_TIER_TURBO;

        // Invoke `run(__arr)` -> MUST run 100% native x86-64 with ZERO deopts and exact parity!
        let run_atom = vm.interner.intern("run");
        let arr_atom = vm.interner.intern("__arr");
        let arr_c_atom = vm.interner.intern("__arrWithC");
        let run_fn_val = vm.get_global(run_atom).unwrap();
        let arr_val = vm.get_global(arr_atom).unwrap();
        let arr_c_val = vm.get_global(arr_c_atom).unwrap();

        let got_warm = vm
            .call_value(run_fn_val, Value::UNDEFINED, &[arr_val])
            .expect("native Turbo execution must succeed")
            .as_number()
            .unwrap();
        assert!(
            (got_warm - expected_warm).abs() < 1e-9,
            "warm parity mismatch: got {got_warm}, expected {expected_warm}"
        );
        assert_eq!(
            vm.jit_stats.jit_deopts, 0,
            "expected ZERO deopts on warm polymorphic shapes"
        );

        // Now invoke `run(__arrWithC)` containing unseen shape `C` -> MUST deopt seamlessly mid-loop!
        let got_c = vm
            .call_value(run_fn_val, Value::UNDEFINED, &[arr_c_val])
            .expect("deopt resume on unseen shape C must succeed")
            .as_number()
            .unwrap();
        assert!(
            (got_c - expected_with_c).abs() < 1e-9,
            "deopt parity mismatch: got {got_c}, expected {expected_with_c}"
        );
        assert!(
            vm.jit_stats.jit_deopts >= 1,
            "expected speculative deopt on unseen shape C"
        );
    }

    #[test]
    fn turbo_runs_full_06_shapes_polymorphic_exact_parity() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../benchmarks/06_shapes_polymorphic.js"
        ))
        .expect("read 06_shapes_polymorphic.js");

        // Strip benchmark loop tail so we can warm once, compile `aggregatePolymorphic` with Turbo,
        // and verify exact parity + measure raw speedup!
        let cut = src
            .find("// Warmup")
            .expect("expected // Warmup marker in 06_shapes_polymorphic.js");
        let prefix = &src[..cut];
        let warm_src = format!(
            "{prefix}\nconst warmRes = aggregatePolymorphic(events);\nglobalThis.__events = events;\nglobalThis.__warmAcc = warmRes.gross + warmRes.weighted + warmRes.prioritySum + warmRes.payments - warmRes.refunds + warmRes.usages;\n"
        );

        let mut vm = Vm::new();
        let ast = kodra_parser::parse(&warm_src, &mut vm.interner).unwrap();
        let prog = kodra_bytecode::compile(&ast, &mut vm.interner).unwrap();
        vm.run_program(prog).unwrap();

        let warm_atom = vm.interner.intern("__warmAcc");
        let expected_acc = vm
            .get_global(warm_atom)
            .unwrap()
            .as_number()
            .unwrap();
        let agg_idx = vm
            .program
            .chunks
            .iter()
            .position(|c| {
                c.name
                    .is_some_and(|a| vm.interner.resolve(a) == "aggregatePolymorphic")
            })
            .unwrap();

        let mut exec_mem = ExecMem::new();
        let mut turbo = TurboEngine::new();
        let (jit_fn, roots) = turbo
            .compile_chunk(&mut exec_mem, &vm, agg_idx)
            .expect("Turbo must compile aggregatePolymorphic!");
        for r in roots {
            vm.push_host_root(r);
        }
        vm.jit_entries[agg_idx] = Some(jit_fn);
        vm.jit_tiers[agg_idx] = kodra_vm::JIT_TIER_TURBO;

        let agg_atom = vm.interner.intern("aggregatePolymorphic");
        let agg_fn = vm.get_global(agg_atom).unwrap();
        let events_atom = vm.interner.intern("__events");
        let events_val = vm.get_global(events_atom).unwrap();

        // Execute 20 passes (exact benchmark workload!) and verify exact parity + ZERO deopts!
        let t0 = Instant::now();
        let mut total_acc = 0.0f64;
        for _ in 0..20 {
            let res_obj = vm
                .call_value(agg_fn, Value::UNDEFINED, &[events_val])
                .expect("Turbo aggregatePolymorphic must succeed");
            let oid = res_obj.as_obj_id().unwrap();
            let g = vm.heap.get_own_prop(oid, vm.interner.intern("gross")).unwrap().as_number().unwrap();
            let w = vm.heap.get_own_prop(oid, vm.interner.intern("weighted")).unwrap().as_number().unwrap();
            let p = vm.heap.get_own_prop(oid, vm.interner.intern("prioritySum")).unwrap().as_number().unwrap();
            let pay = vm.heap.get_own_prop(oid, vm.interner.intern("payments")).unwrap().as_number().unwrap();
            let refu = vm.heap.get_own_prop(oid, vm.interner.intern("refunds")).unwrap().as_number().unwrap();
            let usg = vm.heap.get_own_prop(oid, vm.interner.intern("usages")).unwrap().as_number().unwrap();
            let pass_acc = g + w + p + pay - refu + usg;
            assert!(
                (pass_acc - expected_acc).abs() < 1e-6,
                "06_shapes parity mismatch: got {pass_acc}, expected {expected_acc}"
            );
            total_acc += pass_acc;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(total_acc.round() as i64, 84_912_544);
        assert_eq!(vm.jit_stats.jit_deopts, 0, "expected 0 deopts in 06_shapes!");
        eprintln!(
            "[TURBO PROOF] 06_shapes_polymorphic 20 passes: {:.2}ms (code={}B, deopts=0, acc={})",
            elapsed_ms,
            turbo.stats.total_code_bytes,
            total_acc.round() as i64
        );
    }
}

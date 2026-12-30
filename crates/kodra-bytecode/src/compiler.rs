use crate::op::*;
use kodra_ast::*;
use kodra_diag::codes;
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicU64, Ordering};

static GLOBAL_CLASS_UID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct CompileError {
    pub message: String,
    pub span: Span,
    pub code: &'static str,
    pub hint: Option<String>,
}

impl CompileError {
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
            code: codes::E5001_COMPILE_ERROR,
            hint: None,
        }
    }

    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = code;
        self
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompileError at {}..{}: {}", self.span.start, self.span.end, self.message)
    }
}

impl std::error::Error for CompileError {}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Local {
    name: Atom,
    reg: u16,
    depth: u32,
    with_depth: u32,
    /// `0` = mutable, `1` = const (always throws TypeError on assign), `2` = NFE self-binding (throws in strict, ignores in sloppy)
    const_kind: u8,
    captured: bool,
    is_tdz_checked: bool,
    /// Previous `locals` index sharing the same `name` (used to restore `local_map` in O(1) on `end_scope`).
    prev_same_name: u32,
}

#[derive(Clone, Copy, Default)]
struct FnCompileOpts<'a> {
    is_method: bool,
    name_override: Option<Atom>,
    is_class_ctor: bool,
    is_derived_ctor: bool,
    has_own_inst_fields: bool,
    bind_self_name: bool,
    return_inferred_name: Option<Atom>,
    instance_fields: Option<(&'a [ClassField], &'a [Option<Atom>])>,
    inst_priv_methods: Option<&'a [(u16, u16, Atom)]>,
}

#[derive(Clone, Copy, Default)]
struct InnerArrowUses {
    uses_arguments: bool,
    uses_this: bool,
    uses_new_target: bool,
    uses_super_prop: bool,
    uses_super_call: bool,
}

impl InnerArrowUses {
    #[inline(always)]
    fn is_saturated(&self, check_args: bool) -> bool {
        (!check_args || self.uses_arguments)
            && self.uses_this
            && self.uses_new_target
            && self.uses_super_prop
            && self.uses_super_call
    }
}

#[allow(dead_code)]
struct LoopCtx {
    label: Option<Atom>,
    extra_labels: Vec<Atom>,
    continue_target: Option<usize>,
    continue_patches: Vec<usize>,
    break_patches: Vec<usize>,
    scope_depth: u32,
    with_depth: u32,
    is_switch: bool,
    /// Optional target register for statement completion value propagation.
    completion_target: Option<u16>,
    completion_stack_len: usize,
}

struct FinallyCtx {
    ret_val_reg: u16,
    /// `0` = normal/throw fallthrough, `1` = pending return, `2 + k` = pending break/continue `exit_targets[k]`
    exit_kind_reg: u16,
    exit_targets: Vec<(usize, bool)>,
    return_jumps: Vec<usize>,
    handler_depth: usize,
    scope_depth: u32,
    with_depth: u32,
    loop_depth: usize,
}

#[derive(Clone, Copy)]
struct ActiveFinallyBody {
    loop_depth: usize,
    finally_stack_len: usize,
}

#[derive(Clone, Copy)]
struct ActiveIterCtx {
    iter_reg: u16,
    done_reg: u16,
    close_flag: u8,
    loop_depth: usize,
    finally_depth: usize,
}

#[derive(Clone, Copy)]
struct DisposeScopeFrame {
    list_reg: u16,
    err_reg: u16,
    has_err_reg: u16,
    ret_val_reg: u16,
    exit_kind_reg: u16,
    push_idx: usize,
    is_async: bool,
}

struct FnCompiler {
    chunk: ChunkBuilder,
    locals: Vec<Local>,
    /// 128-bit superset bloom filter of local `Atom`s in `locals` (1-insn miss reject in `resolve_local`/`resolve_upvalue_meta`).
    local_bloom: [u64; 2],
    /// Lazily materialized O(1) `Atom -> latest locals idx` map when `locals.len() >= 16` (eliminates O(N^2) scans in large ESM wrappers!).
    local_map: Option<FxHashMap<Atom, usize>>,
    /// Highest `loc.reg + 1` among active `locals` (turns `free_temps_to` from O(N) scan per expr into O(1)!).
    max_local_end: u16,
    scope_depth: u32,
    body_var_depth: u32,
    with_depth: u32,
    enclosing_with: bool,
    in_finally_bodies: Vec<ActiveFinallyBody>,
    next_reg: u16,
    temp_floor: u16,
    loops: Vec<LoopCtx>,
    pending_loop_labels: Vec<Atom>,
    finally_stack: Vec<FinallyCtx>,
    handler_loop_depths: Vec<usize>,
    iter_close_stack: Vec<ActiveIterCtx>,
    dispose_list_stack: Vec<u16>,
    /// `(reg, coalesce_empty_to_undef)` — `true` for `if`/`try`/`switch`/`with`, `false` for loop body / label.
    completion_stack: Vec<(u16, bool)>,
    is_script: bool,
    has_own_inst_fields: bool,
    current_span: Span,
    prop_ic_overflow: bool,
}

impl FnCompiler {
    fn new(name: Option<Atom>, is_script: bool) -> Self {
        let mut chunk = ChunkBuilder::new(name);
        chunk.kind = if is_script {
            ChunkKind::Script
        } else {
            ChunkKind::Function
        };
        Self {
            chunk,
            locals: Vec::new(),
            local_bloom: [0; 2],
            local_map: None,
            max_local_end: 0,
            scope_depth: 0,
            body_var_depth: 0,
            with_depth: 0,
            enclosing_with: false,
            in_finally_bodies: Vec::new(),
            next_reg: 0,
            temp_floor: 0,
            loops: Vec::new(),
            pending_loop_labels: Vec::new(),
            finally_stack: Vec::new(),
            handler_loop_depths: Vec::new(),
            iter_close_stack: Vec::new(),
            dispose_list_stack: Vec::new(),
            completion_stack: Vec::new(),
            is_script,
            has_own_inst_fields: false,
            current_span: Span::NONE,
            prop_ic_overflow: false,
        }
    }

    #[inline]
    fn has_active_with(&self) -> bool {
        self.with_depth > 0 || self.enclosing_with
    }

    #[inline]
    fn should_check_with(&self, atom: Atom) -> bool {
        if !self.has_active_with() {
            return false;
        }
        if let Some(idx) = self.resolve_local(atom) {
            // Locals declared inside the current `with` scope (or in a function inside an
            // enclosing `with` at `with_depth == 0`) shadow the enclosing `with` object!
            if self.locals[idx].with_depth == self.with_depth {
                return false;
            }
        }
        true
    }

    #[inline]
    fn alloc_reg(&mut self) -> u16 {
        let r = self.next_reg;
        self.next_reg += 1;
        if self.next_reg > self.chunk.max_regs {
            self.chunk.max_regs = self.next_reg;
        }
        r
    }

    #[inline]
    fn alloc_regs(&mut self, count: u16) -> u16 {
        let base = self.next_reg;
        self.next_reg += count;
        if self.next_reg > self.chunk.max_regs {
            self.chunk.max_regs = self.next_reg;
        }
        base
    }

    #[inline]
    fn emit(&mut self, instr: Instr) -> usize {
        let idx = self.chunk.code.len();
        self.chunk.code.push(instr);
        if self.current_span.is_valid() {
            let need_push = self
                .chunk
                .spans
                .last()
                .is_none_or(|last| last.span != self.current_span);
            if need_push {
                self.chunk.spans.push(PcSpanEntry {
                    pc: idx as u32,
                    span: self.current_span,
                });
            }
        }
        idx
    }

    #[inline]
    fn current_pc(&self) -> usize {
        self.chunk.code.len()
    }

    #[inline]
    fn patch_jump(&mut self, idx: usize, target: usize) {
        self.chunk.code[idx].set_u32(target as u32);
    }

    fn patch_handler(
        &mut self,
        push_idx: usize,
        catch_pc: Option<usize>,
        finally_pc: Option<usize>,
    ) -> Result<(), CompileError> {
        let c_fits = catch_pc.is_none_or(|p| p < 0xFFFF);
        let f_fits = finally_pc.is_none_or(|p| p < 0xFFFF);
        if c_fits && f_fits {
            self.chunk.code[push_idx].flags = 0;
            self.chunk.code[push_idx].a = catch_pc.map_or(0xFFFF, |p| p as u16);
            self.chunk.code[push_idx].b = finally_pc.map_or(0xFFFF, |p| p as u16);
            return Ok(());
        }
        let idx = self.chunk.wide_handlers.len();
        if idx >= u16::MAX as usize {
            return Err(CompileError::new(
                "Function exceeded 65,535 wide exception handlers",
                self.current_span,
            )
            .with_code(codes::E5002_BYTECODE_LIMIT)
            .with_hint("Split this function into smaller helper functions."));
        }
        self.chunk.wide_handlers.push(WideHandler {
            catch_pc: catch_pc.map_or(u32::MAX, |p| p as u32),
            finally_pc: finally_pc.map_or(u32::MAX, |p| p as u32),
        });
        self.chunk.code[push_idx].flags = 1;
        self.chunk.code[push_idx].a = idx as u16;
        self.chunk.code[push_idx].b = 0;
        Ok(())
    }

    #[inline]
    fn add_const(&mut self, c: Constant) -> u32 {
        let idx = self.chunk.consts.len() as u32;
        self.chunk.consts.push(c);
        idx
    }

    #[inline]
    fn add_prop_ic(&mut self, atom: Atom) -> u16 {
        let len = self.chunk.prop_ic_atoms.len();
        if len >= u16::MAX as usize {
            self.prop_ic_overflow = true;
            return u16::MAX;
        }
        let idx = len as u16;
        self.chunk.prop_ic_atoms.push(atom);
        idx
    }

    #[inline(always)]
    fn bloom_has(&self, name: Atom) -> bool {
        let h = name.0.wrapping_mul(0x9E37_79B9) >> 25;
        let word = (h >> 6) as usize & 1;
        (self.local_bloom[word] & (1u64 << (h & 63))) != 0
    }

    #[inline(always)]
    fn bloom_set(&mut self, name: Atom) {
        let h = name.0.wrapping_mul(0x9E37_79B9) >> 25;
        let word = (h >> 6) as usize & 1;
        self.local_bloom[word] |= 1u64 << (h & 63);
    }

    fn record_local_name(&mut self, name: Atom) {
        if name != atoms::EMPTY && self.chunk.local_names.len() < 256 {
            if !self.bloom_has(name) || !self.chunk.local_names.contains(&name) {
                self.chunk.local_names.push(name);
            }
        }
    }

    fn declare_local(&mut self, name: Atom, is_const: bool) -> u16 {
        self.declare_local_kind(name, u8::from(is_const))
    }

    /// Always allocates a fresh sequential register for a formal parameter so duplicate
    /// sloppy-mode parameter names (e.g. `function f(a, a, b)`) preserve argument slot alignment
    /// while binding the name to the rightmost parameter slot.
    fn declare_param_local(&mut self, name: Atom) -> u16 {
        self.record_local_name(name);
        let reg = self.alloc_reg();
        let new_idx = self.locals.len();
        if self.local_map.is_none() && new_idx == 16 {
            let mut map = FxHashMap::with_capacity_and_hasher(32, Default::default());
            for i in 0..self.locals.len() {
                let n = self.locals[i].name;
                let prev = map.insert(n, i);
                self.locals[i].prev_same_name = prev.map_or(u32::MAX, |p| p as u32);
            }
            self.local_map = Some(map);
        }
        let prev_same_name = if let Some(ref mut map) = self.local_map {
            map.insert(name, new_idx).map_or(u32::MAX, |p| p as u32)
        } else {
            u32::MAX
        };
        self.bloom_set(name);
        self.locals.push(Local {
            name,
            reg,
            depth: self.scope_depth,
            with_depth: self.with_depth,
            const_kind: 0,
            captured: false,
            is_tdz_checked: false,
            prev_same_name,
        });
        let end = reg + 1;
        if end > self.max_local_end {
            self.max_local_end = end;
        }
        reg
    }

    fn declare_local_kind(&mut self, name: Atom, const_kind: u8) -> u16 {
        // Check if already declared at same scope depth (for `var` re-declarations)
        if self.scope_depth == 0 {
            if let Some(idx) = self.resolve_local(name) {
                if self.locals[idx].depth == 0 {
                    return self.locals[idx].reg;
                }
            }
        }
        self.record_local_name(name);
        let reg = self.alloc_reg();
        let new_idx = self.locals.len();
        if self.local_map.is_none() && new_idx == 16 {
            let mut map = FxHashMap::with_capacity_and_hasher(32, Default::default());
            for i in 0..self.locals.len() {
                let n = self.locals[i].name;
                let prev = map.insert(n, i);
                self.locals[i].prev_same_name = prev.map_or(u32::MAX, |p| p as u32);
            }
            self.local_map = Some(map);
        }
        let prev_same_name = if let Some(ref mut map) = self.local_map {
            map.insert(name, new_idx).map_or(u32::MAX, |p| p as u32)
        } else {
            u32::MAX
        };
        self.bloom_set(name);
        self.locals.push(Local {
            name,
            reg,
            depth: self.scope_depth,
            with_depth: self.with_depth,
            const_kind,
            captured: false,
            is_tdz_checked: false,
            prev_same_name,
        });
        let end = reg + 1;
        if end > self.max_local_end {
            self.max_local_end = end;
        }
        reg
    }

    #[inline]
    fn resolve_local(&self, name: Atom) -> Option<usize> {
        if !self.bloom_has(name) {
            return None;
        }
        if let Some(ref map) = self.local_map {
            return map.get(&name).copied();
        }
        for (i, loc) in self.locals.iter().enumerate().rev() {
            if loc.name == name {
                return Some(i);
            }
        }
        None
    }

    fn add_upvalue(&mut self, is_local: bool, index: u16) -> u16 {
        for (i, uv) in self.chunk.upvalues.iter().enumerate() {
            if uv.is_local == is_local && uv.index == index {
                return i as u16;
            }
        }
        let idx = self.chunk.upvalues.len() as u16;
        self.chunk.upvalues.push(UpvalueDesc { is_local, index });
        idx
    }

    fn begin_scope(&mut self) {
        self.scope_depth += 1;
    }

    fn end_scope(&mut self) {
        let depth = self.scope_depth;
        self.scope_depth -= 1;
        let mut lowest_captured: Option<u16> = None;
        while let Some(loc) = self.locals.last() {
            if loc.depth == depth {
                let loc = self.locals.pop().unwrap();
                if let Some(ref mut map) = self.local_map {
                    if loc.prev_same_name != u32::MAX {
                        map.insert(loc.name, loc.prev_same_name as usize);
                    } else {
                        map.remove(&loc.name);
                    }
                }
                if loc.captured {
                    lowest_captured = Some(match lowest_captured {
                        Some(cur) => cur.min(loc.reg),
                        None => loc.reg,
                    });
                }
            } else {
                break;
            }
        }
        if self.locals.is_empty() {
            self.local_bloom = [0; 2];
        }
        if let Some(from_reg) = lowest_captured {
            self.emit(Instr::new(Op::CloseUpvalues, 0, from_reg, 0));
        }
        // Reclaim temporary/scoped registers above highest active local!
        self.max_local_end = self.locals.iter().map(|l| l.reg + 1).max().unwrap_or(0);
        self.next_reg = self.max_local_end.max(self.temp_floor);
    }

    /// Reclaim any temporary registers allocated since `saved_reg`, preserving locals.
    #[inline(always)]
    fn free_temps_to(&mut self, saved_reg: u16) {
        let min_live = self.max_local_end.max(self.temp_floor);
        self.next_reg = saved_reg.max(min_live);
    }
}

struct ClassPrivTable {
    brand_atom: Atom,
    entries: Vec<(Atom, u16)>,
}

pub fn compile(program: &Program, interner: &mut Interner) -> Result<CompiledProgram, CompileError> {
    compile_with_hints(program, interner, None)
}

pub fn compile_with_hints(
    program: &Program,
    interner: &mut Interner,
    hints: Option<&ProgramTypeHints>,
) -> Result<CompiledProgram, CompileError> {
    let mut main_fc = FnCompiler::new(None, true);
    main_fc.chunk.is_strict = program.is_strict;
    let mut compiler = Compiler {
        chunks: vec![Chunk::new(None)],
        stack: vec![main_fc],
        interner,
        class_priv_stack: Vec::new(),
        type_hints: hints.filter(|h| !h.is_empty()),
    };
    compiler.compile_script(&program.body)?;
    let main_fn = compiler.stack.pop().unwrap();
    if main_fn.prop_ic_overflow {
        return Err(CompileError::new(
            "Top-level script exceeded 65,535 property inline caches",
            main_fn.chunk.span,
        )
        .with_code(codes::E5002_BYTECODE_LIMIT)
        .with_hint("Split large top-level code into smaller helper functions."));
    }
    compiler.chunks[0] = main_fn.chunk.finish();
    Ok(CompiledProgram {
        chunks: compiler.chunks,
    })
}

struct Compiler<'a> {
    chunks: Vec<Chunk>,
    stack: Vec<FnCompiler>,
    interner: &'a mut Interner,
    class_priv_stack: Vec<ClassPrivTable>,
    type_hints: Option<&'a ProgramTypeHints>,
}

impl<'a> Compiler<'a> {
    fn resolve_private_slot(&self, raw: Atom, span: Span) -> Result<(Atom, u16), CompileError> {
        for table in self.class_priv_stack.iter().rev() {
            for &(k, slot) in &table.entries {
                if k == raw {
                    return Ok((table.brand_atom, slot));
                }
            }
        }
        Err(CompileError::new(
            format!(
                "Private field '{}' must be declared in an enclosing class",
                self.interner.resolve(raw)
            ),
            span,
        )
        .with_code(codes::E5003_UNDECLARED_PRIVATE)
        .with_hint("Declare the private field inside the enclosing class body."))
    }

    fn emit_load_brand(&mut self, brand_atom: Atom, dst: u16) {
        if let Some(loc_idx) = self.cur().resolve_local(brand_atom) {
            let r = self.cur().locals[loc_idx].reg;
            if r != dst {
                self.cur_mut().emit(Instr::new(Op::Move, dst, r, 0));
            }
        } else {
            let fn_idx = self.stack.len() - 1;
            if let Some(uv) = self.resolve_upvalue(fn_idx, brand_atom) {
                self.cur_mut().emit(Instr::new(Op::GetUpvalue, dst, uv, 0));
            } else {
                self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, dst, 0));
            }
        }
    }

    fn emit_define_private(
        &mut self,
        obj_reg: u16,
        brand_atom: Atom,
        slot: u16,
        kind: u16,
        val_reg: u16,
    ) {
        self.cur_mut().chunk.skip_jit = true;
        let pair = self.cur_mut().alloc_regs(2);
        self.emit_load_brand(brand_atom, pair);
        self.cur_mut().emit(Instr::new(Op::Move, pair + 1, val_reg, 0));
        self.cur_mut().emit(Instr::with_flags(
            Op::LoadSuperCtor,
            37,
            obj_reg,
            pair,
            (slot << 2) | (kind & 3),
        ));
        self.cur_mut().free_temps_to(pair);
    }

    fn emit_get_private(&mut self, obj_reg: u16, brand_atom: Atom, slot: u16, dst: u16) {
        self.cur_mut().chunk.skip_jit = true;
        let pair = self.cur_mut().alloc_regs(2);
        self.cur_mut().emit(Instr::new(Op::Move, pair, obj_reg, 0));
        self.emit_load_brand(brand_atom, pair + 1);
        self.cur_mut().emit(Instr::with_flags(
            Op::LoadSuperCtor,
            38,
            dst,
            pair,
            slot,
        ));
        self.cur_mut().free_temps_to(pair);
    }

    fn emit_set_private(&mut self, obj_reg: u16, brand_atom: Atom, slot: u16, val_reg: u16) {
        self.cur_mut().chunk.skip_jit = true;
        let triple = self.cur_mut().alloc_regs(3);
        self.cur_mut().emit(Instr::new(Op::Move, triple, obj_reg, 0));
        self.emit_load_brand(brand_atom, triple + 1);
        self.cur_mut().emit(Instr::new(Op::Move, triple + 2, val_reg, 0));
        self.cur_mut().emit(Instr::with_flags(
            Op::LoadSuperCtor,
            39,
            triple,
            slot,
            0,
        ));
        self.cur_mut().free_temps_to(triple);
    }

    fn emit_has_private(&mut self, obj_reg: u16, brand_atom: Atom, slot: u16, dst: u16) {
        self.cur_mut().chunk.skip_jit = true;
        let pair = self.cur_mut().alloc_regs(2);
        self.cur_mut().emit(Instr::new(Op::Move, pair, obj_reg, 0));
        self.emit_load_brand(brand_atom, pair + 1);
        self.cur_mut().emit(Instr::with_flags(
            Op::LoadSuperCtor,
            40,
            dst,
            pair,
            slot,
        ));
        self.cur_mut().free_temps_to(pair);
    }
    #[inline]
    fn cur(&self) -> &FnCompiler {
        self.stack.last().unwrap()
    }

    #[inline]
    fn cur_mut(&mut self) -> &mut FnCompiler {
        self.stack.last_mut().unwrap()
    }

    fn resolve_upvalue(&mut self, fn_idx: usize, name: Atom) -> Option<u16> {
        self.resolve_upvalue_meta(fn_idx, name).map(|(uv, _, _)| uv)
    }

    fn resolve_upvalue_meta(&mut self, fn_idx: usize, name: Atom) -> Option<(u16, u8, bool)> {
        if fn_idx == 0 {
            return None;
        }
        let parent_idx = fn_idx - 1;
        // Scripts store top-level variables in globals, unless inside a block scope!
        if let Some(loc_idx) = self.stack[parent_idx].resolve_local(name) {
            self.stack[parent_idx].locals[loc_idx].captured = true;
            let reg = self.stack[parent_idx].locals[loc_idx].reg;
            let ck = self.stack[parent_idx].locals[loc_idx].const_kind;
            let tdz = self.stack[parent_idx].locals[loc_idx].is_tdz_checked;
            return Some((self.stack[fn_idx].add_upvalue(true, reg), ck, tdz));
        }
        if let Some((parent_uv, ck, tdz)) = self.resolve_upvalue_meta(parent_idx, name) {
            return Some((self.stack[fn_idx].add_upvalue(false, parent_uv), ck, tdz));
        }
        None
    }

    fn emit_pop_with(&mut self, count: u32) {
        for _ in 0..count {
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 11, 0, 0, 0));
        }
    }

    fn emit_merge_if_not_empty(&mut self, dst: u16, src: u16) {
        if dst == src {
            return;
        }
        let flag = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, flag, src, 0));
        let skip = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, flag, 0));
        self.cur_mut().emit(Instr::new(Op::Move, dst, src, 0));
        let after = self.cur().current_pc();
        self.cur_mut().patch_jump(skip, after);
        self.cur_mut().free_temps_to(flag);
    }

    fn emit_flush_completions(&mut self, target_idx: usize) {
        if let Some(target_reg) = self.cur().loops[target_idx].completion_target {
            let start = self.cur().loops[target_idx].completion_stack_len;
            let entries: Vec<(u16, bool)> = self.cur().completion_stack[start..].to_vec();
            for (r, coalesce) in entries {
                if coalesce {
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        20,
                        target_reg,
                        r,
                        0,
                    ));
                } else {
                    self.emit_merge_if_not_empty(target_reg, r);
                }
            }
        }
    }

    fn emit_end_finally_for_finally_stack(&mut self, cur_fin_depth: usize) {
        let count = self
            .cur()
            .in_finally_bodies
            .iter()
            .rev()
            .take_while(|b| b.finally_stack_len >= cur_fin_depth)
            .count();
        for _ in 0..count {
            self.cur_mut()
                .emit(Instr::with_flags(Op::EndFinally, 1, 0, 0, 0));
        }
    }

    fn emit_end_finally_for_loop_target(&mut self, target_idx: usize) {
        let count = self
            .cur()
            .in_finally_bodies
            .iter()
            .rev()
            .take_while(|b| b.loop_depth > target_idx)
            .count();
        for _ in 0..count {
            self.cur_mut()
                .emit(Instr::with_flags(Op::EndFinally, 1, 0, 0, 0));
        }
    }

    fn emit_close_upvalues_above_depth(&mut self, target_depth: u32) {
        let lowest = self
            .cur()
            .locals
            .iter()
            .rev()
            .take_while(|l| l.depth > target_depth)
            .map(|l| l.reg)
            .min();
        if let Some(from_reg) = lowest {
            self.cur_mut()
                .emit(Instr::new(Op::CloseUpvalues, 0, from_reg, 0));
        }
    }

    fn emit_break_or_continue(&mut self, target_idx: usize, is_break: bool) {
        // Check if an active `try { ... } finally { ... }` lies inside the target loop/switch/label!
        if let Some(fin_info) = self.cur().finally_stack.last().and_then(|f| {
            if f.loop_depth > target_idx {
                Some((f.exit_kind_reg, f.handler_depth, f.scope_depth, f.with_depth))
            } else {
                None
            }
        }) {
            let (exit_kind_reg, fin_handler_depth, fin_scope_depth, fin_with_depth) = fin_info;
            let cur_fin_depth = self.cur().finally_stack.len();
            let cur_wd = self.cur().with_depth;
            if cur_wd > fin_with_depth {
                self.emit_pop_with(cur_wd - fin_with_depth);
            }
            let inner_iters: Vec<ActiveIterCtx> = self
                .cur()
                .iter_close_stack
                .iter()
                .rev()
                .take_while(|it| it.finally_depth == cur_fin_depth && it.loop_depth > target_idx + 1)
                .copied()
                .collect();
            for it in inner_iters {
                self.cur_mut().emit(Instr::with_flags(
                    Op::IterClose,
                    it.close_flag,
                    0,
                    it.iter_reg,
                    it.done_reg,
                ));
            }
            self.emit_close_upvalues_above_depth(fin_scope_depth);
            let fctx = self.cur_mut().finally_stack.last_mut().unwrap();
            let slot = if let Some(pos) = fctx.exit_targets.iter().position(|&e| e == (target_idx, is_break)) {
                pos
            } else {
                let p = fctx.exit_targets.len();
                fctx.exit_targets.push((target_idx, is_break));
                p
            };
            self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, exit_kind_reg, (2 + slot) as i32));
            self.emit_end_finally_for_finally_stack(cur_fin_depth);
            let handlers_to_pop = self
                .cur()
                .handler_loop_depths
                .len()
                .saturating_sub(fin_handler_depth);
            for _ in 0..handlers_to_pop {
                self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
            }
            let j = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
            self.cur_mut().finally_stack.last_mut().unwrap().return_jumps.push(j);
            return;
        }
        // Jumping directly to `target_idx`: clear pending state ONLY for `finally` bodies
        // actually crossed by this jump (never for an outer `finally` enclosing `target_idx`!),
        // pop any `try/catch` (non-finally) handlers inside `target_idx`, pop `with`, close iters!
        self.emit_end_finally_for_loop_target(target_idx);
        let handlers_to_pop = self
            .cur()
            .handler_loop_depths
            .iter()
            .rev()
            .take_while(|&&d| d > target_idx)
            .count();
        for _ in 0..handlers_to_pop {
            self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
        }
        let cur_wd = self.cur().with_depth;
        let tgt_wd = self.cur().loops[target_idx].with_depth;
        if cur_wd > tgt_wd {
            self.emit_pop_with(cur_wd - tgt_wd);
        }
        let inner_iters: Vec<ActiveIterCtx> = self
            .cur()
            .iter_close_stack
            .iter()
            .rev()
            .take_while(|it| it.loop_depth > target_idx + 1)
            .copied()
            .collect();
        for it in inner_iters {
            self.cur_mut().emit(Instr::with_flags(
                Op::IterClose,
                it.close_flag,
                0,
                it.iter_reg,
                it.done_reg,
            ));
        }
        let tgt_scope_depth = self.cur().loops[target_idx].scope_depth;
        self.emit_close_upvalues_above_depth(tgt_scope_depth);
        if is_break {
            let jump = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
            self.cur_mut().loops[target_idx].break_patches.push(jump);
        } else if let Some(pc) = self.cur().loops[target_idx].continue_target {
            self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, pc as u32));
        } else {
            let jump = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
            self.cur_mut().loops[target_idx].continue_patches.push(jump);
        }
    }

    fn emit_load_this(&mut self, dst: u16) {
        let this_atom = self.interner.intern("\x01this");
        if self.cur().chunk.is_arrow {
            let fn_idx = self.stack.len() - 1;
            if let Some(uv) = self.resolve_upvalue(fn_idx, this_atom) {
                self.cur_mut().emit(Instr::new(Op::GetUpvalue, dst, uv, 0));
                if self.stack.iter().any(|f| f.chunk.is_derived_ctor) {
                    self.cur_mut().chunk.skip_jit = true;
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 3, dst, dst, 0));
                }
                return;
            }
        } else if self.cur().chunk.is_derived_ctor {
            if let Some(loc_idx) = self.cur().resolve_local(this_atom) {
                let reg = self.cur().locals[loc_idx].reg;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 3, dst, reg, 0));
                return;
            }
        }
        self.cur_mut().emit(Instr::new(Op::LoadThis, dst, 0, 0));
    }

    fn emit_load_super_proto(&mut self, dst: u16) {
        if self.cur().chunk.is_arrow {
            let hp_atom = self.interner.intern("\x01home_proto");
            let fn_idx = self.stack.len() - 1;
            if let Some(uv) = self.resolve_upvalue(fn_idx, hp_atom) {
                self.cur_mut().chunk.skip_jit = true;
                self.cur_mut().emit(Instr::new(Op::GetUpvalue, dst, uv, 0));
                self.cur_mut()
                    .emit(Instr::with_flags(Op::LoadSuperCtor, 35, dst, dst, 0));
                return;
            }
        }
        self.cur_mut().emit(Instr::new(Op::LoadSuperProto, dst, 0, 0));
    }

    fn begin_dispose_scope(&mut self, is_async: bool) -> DisposeScopeFrame {
        self.cur_mut().chunk.skip_jit = true;
        self.cur_mut().begin_scope();
        let list_reg = self.cur_mut().declare_local(atoms::EMPTY, false);
        let err_reg = self.cur_mut().declare_local(atoms::EMPTY, false);
        let has_err_reg = self.cur_mut().declare_local(atoms::EMPTY, false);
        let ret_val_reg = self.cur_mut().declare_local(atoms::EMPTY, false);
        let exit_kind_reg = self.cur_mut().declare_local(atoms::EMPTY, false);
        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 24, list_reg, 0, 0));
        self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 0, has_err_reg, 0, 0));
        self.cur_mut().emit(Instr::new(Op::LoadUndefined, ret_val_reg, 0, 0));
        self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, exit_kind_reg, 0));
        let sd = self.cur().scope_depth;
        let wd = self.cur().with_depth;
        let ld = self.cur().loops.len();
        let hd = self.cur().handler_loop_depths.len();
        self.cur_mut().finally_stack.push(FinallyCtx {
            ret_val_reg,
            exit_kind_reg,
            exit_targets: Vec::new(),
            return_jumps: Vec::new(),
            handler_depth: hd,
            scope_depth: sd,
            with_depth: wd,
            loop_depth: ld,
        });
        let push_idx = self.cur_mut().emit(Instr::new(Op::PushHandler, err_reg, 0xFFFF, 0xFFFF));
        self.cur_mut().handler_loop_depths.push(ld);
        self.cur_mut().dispose_list_stack.push(list_reg);
        DisposeScopeFrame {
            list_reg,
            err_reg,
            has_err_reg,
            ret_val_reg,
            exit_kind_reg,
            push_idx,
            is_async,
        }
    }

    fn predeclare_using_tdz(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if let StmtKind::VarDecl { kind: VarKind::Using | VarKind::AwaitUsing, decls } = &s.kind {
                for d in decls {
                    if let BindingPattern::Ident(name, _) = d.pattern {
                        let reg = self.cur_mut().declare_local_kind(name, 1);
                        if let Some(loc) = self.cur_mut().locals.last_mut() {
                            loc.is_tdz_checked = true;
                        }
                        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, reg, 0, 0));
                    }
                }
            }
        }
    }

    fn end_dispose_scope(&mut self, frame: DisposeScopeFrame) -> Result<(), CompileError> {
        self.cur_mut().dispose_list_stack.pop();
        self.cur_mut().handler_loop_depths.pop();
        self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
        let j_dispose = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));

        let catch_pc = self.cur().current_pc();
        self.cur_mut().patch_handler(frame.push_idx, Some(catch_pc), None)?;
        self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, frame.has_err_reg, 0, 0));

        let dispose_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(j_dispose, dispose_pc);
        let fctx = self.cur_mut().finally_stack.pop().unwrap();
        for rj in fctx.return_jumps {
            self.cur_mut().patch_jump(rj, dispose_pc);
        }

        if !frame.is_async {
            self.cur_mut().emit(Instr::with_flags(
                Op::LoadSuperCtor,
                26,
                frame.list_reg,
                frame.err_reg,
                frame.has_err_reg,
            ));
        } else {
            let entry_base = self.cur_mut().alloc_regs(3);
            let disp_err = self.cur_mut().alloc_reg();
            let loop_pc = self.cur().current_pc();
            self.cur_mut().emit(Instr::with_flags(
                Op::LoadSuperCtor,
                27,
                entry_base,
                frame.list_reg,
                0,
            ));
            let not_empty = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, not_empty, entry_base, 0));
            let j_loop_end = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, not_empty, 0));
            let inner_push = self.cur_mut().emit(Instr::new(Op::PushHandler, disp_err, 0xFFFF, 0xFFFF));

            let u_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, u_reg, 0, 0));
            let is_undef = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::StrictEq, is_undef, entry_base, u_reg));
            let j_call = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, is_undef, 0));
            // null/undefined placeholder: await undefined
            self.cur_mut().emit(Instr::new(Op::Await, u_reg, u_reg, 0));
            let j_after_step = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));

            let call_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(j_call, call_pc);
            let call_base = self.cur_mut().alloc_regs(1);
            self.cur_mut().emit(Instr::new(Op::Move, call_base, entry_base + 1, 0));
            let res_r = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::with_flags(Op::CallThis, 0, res_r, entry_base, call_base));
            // If sync fallback inside `await using`, discard sync return value and await undefined
            let j_is_async = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, entry_base + 2, 0));
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, res_r, 0, 0));
            let await_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(j_is_async, await_pc);
            self.cur_mut().emit(Instr::new(Op::Await, res_r, res_r, 0));

            let after_step_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(j_after_step, after_step_pc);
            self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
            self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, loop_pc as u32));

            let inner_catch_pc = self.cur().current_pc();
            self.cur_mut().patch_handler(inner_push, Some(inner_catch_pc), None)?;
            self.cur_mut().emit(Instr::with_flags(
                Op::LoadSuperCtor,
                28,
                frame.err_reg,
                frame.has_err_reg,
                disp_err,
            ));
            self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, loop_pc as u32));

            let loop_end_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(j_loop_end, loop_end_pc);
            let skip_throw = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, frame.has_err_reg, 0));
            self.cur_mut().emit(Instr::new(Op::Throw, 0, frame.err_reg, 0));
            let after_throw_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(skip_throw, after_throw_pc);
            self.cur_mut().free_temps_to(entry_base);
        }

        // Complete any pending return / break / continue!
        let skip_abrupt = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, frame.exit_kind_reg, 0));
        let one_r = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, one_r, 1));
        let is_ret = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::StrictEq, is_ret, frame.exit_kind_reg, one_r));
        let skip_ret = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, is_ret, 0));
        self.emit_complete_pending_return(frame.ret_val_reg);
        let after_ret = self.cur().current_pc();
        self.cur_mut().patch_jump(skip_ret, after_ret);
        for (k, &(target_idx, is_break)) in fctx.exit_targets.iter().enumerate() {
            let kr = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, kr, (2 + k) as i32));
            let eqr = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::StrictEq, eqr, frame.exit_kind_reg, kr));
            let skip_k = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, eqr, 0));
            self.emit_break_or_continue(target_idx, is_break);
            let after_k = self.cur().current_pc();
            self.cur_mut().patch_jump(skip_k, after_k);
            self.cur_mut().free_temps_to(kr);
        }
        self.cur_mut().free_temps_to(one_r);
        let after_abrupt = self.cur().current_pc();
        self.cur_mut().patch_jump(skip_abrupt, after_abrupt);
        self.cur_mut().end_scope();
        Ok(())
    }

    /// Dispatches a pending `return` exiting a `finally` or `using` dispose block:
    /// pops crossed `with` scopes, closes exited `for-of` iterators, closes upvalues,
    /// and pops crossed exception handlers before either forwarding to an outer `finally`
    /// or returning from the function.
    fn emit_complete_pending_return(&mut self, ret_val_reg: u16) {
        if let Some(outer) = self.cur().finally_stack.last().map(|f| {
            (
                f.ret_val_reg,
                f.exit_kind_reg,
                f.handler_depth,
                f.scope_depth,
                f.with_depth,
            )
        }) {
            let (o_rv, o_ek, o_hd, o_sd, o_wd) = outer;
            let outer_fin_depth = self.cur().finally_stack.len();
            let cur_wd = self.cur().with_depth;
            if cur_wd > o_wd {
                self.emit_pop_with(cur_wd - o_wd);
            }
            let iters_to_close: Vec<ActiveIterCtx> = self
                .cur()
                .iter_close_stack
                .iter()
                .rev()
                .take_while(|it| it.finally_depth == outer_fin_depth)
                .copied()
                .collect();
            for it in iters_to_close {
                self.cur_mut().emit(Instr::with_flags(
                    Op::IterClose,
                    it.close_flag,
                    0,
                    it.iter_reg,
                    it.done_reg,
                ));
            }
            self.emit_close_upvalues_above_depth(o_sd);
            self.cur_mut().emit(Instr::new(Op::Move, o_rv, ret_val_reg, 0));
            self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, o_ek, 1));
            self.emit_end_finally_for_finally_stack(outer_fin_depth);
            let handlers_to_pop = self
                .cur()
                .handler_loop_depths
                .len()
                .saturating_sub(o_hd);
            for _ in 0..handlers_to_pop {
                self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
            }
            let oj = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
            self.cur_mut()
                .finally_stack
                .last_mut()
                .unwrap()
                .return_jumps
                .push(oj);
        } else {
            let cur_wd = self.cur().with_depth;
            if cur_wd > 0 {
                self.emit_pop_with(cur_wd);
            }
            let iters_to_close: Vec<ActiveIterCtx> =
                self.cur().iter_close_stack.iter().rev().copied().collect();
            for it in iters_to_close {
                self.cur_mut().emit(Instr::with_flags(
                    Op::IterClose,
                    it.close_flag,
                    0,
                    it.iter_reg,
                    it.done_reg,
                ));
            }
            if self.cur().chunk.is_derived_ctor {
                let this_atom = self.interner.intern("\x01this");
                if let Some(loc_idx) = self.cur().resolve_local(this_atom) {
                    let treg = self.cur().locals[loc_idx].reg;
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        7,
                        ret_val_reg,
                        ret_val_reg,
                        treg,
                    ));
                }
            }
            self.cur_mut()
                .emit(Instr::new(Op::Return, 0, ret_val_reg, 0));
        }
    }

    fn compile_script(&mut self, stmts: &[Stmt]) -> Result<(), CompileError> {
        if let (Some(first), Some(last)) = (stmts.first(), stmts.last()) {
            self.cur_mut().chunk.span = first.span.merge(last.span);
        }
        // If any top-level arrow function captures `this`, capture script `this` into a synthetic local.
        let arrow_uses = scan_fn_non_arrow_meta(stmts, &[], false);
        if arrow_uses.uses_this {
            let this_atom = self.interner.intern("\x01this");
            let r = self.cur_mut().declare_local(this_atom, false);
            self.cur_mut().emit(Instr::new(Op::LoadThis, r, 0, 0));
        }
        let (has_using, has_await_using) = stmts_using_info(stmts);
        let dispose_frame = if has_using {
            let f = self.begin_dispose_scope(has_await_using);
            self.predeclare_using_tdz(stmts);
            Some(f)
        } else {
            None
        };
        // Hoist top-level `var` declarations (define as undefined only if absent on globalThis)
        self.hoist_global_vars_in_stmts(stmts);
        if !self.cur().chunk.is_strict {
            let mut blocked = Vec::new();
            collect_top_lex_names(stmts, &mut blocked);
            let mut annex_b = Vec::new();
            collect_annex_b_block_fns(stmts, &blocked, &mut annex_b, false);
            for name in annex_b {
                let mut ins = Instr::imm_u32(Op::DefineGlobal, 0, name.0);
                ins.flags = 1;
                self.cur_mut().emit(ins);
            }
        }
        // Hoist top-level function declarations so mutual recursion works cleanly.
        self.hoist_functions(stmts, true)?;
        // Pre-declare top-level script lexical `let`/`const`/`class` in TDZ (ECMA-262 §16.1.7)
        // so forward accesses throw ReferenceError and `const` stays immutable (off `globalThis`).
        for stmt in stmts {
            match &stmt.kind {
                StmtKind::VarDecl {
                    kind: k @ (VarKind::Let | VarKind::Const),
                    decls,
                } => {
                    let tdz_flag = if *k == VarKind::Const { 5 } else { 4 };
                    for d in decls {
                        let mut ns = Vec::new();
                        Self::collect_binding_names(&d.pattern, &mut ns);
                        for n in ns {
                            let mut ins = Instr::imm_u32(Op::DefineGlobal, 0, n.0);
                            ins.flags = tdz_flag;
                            self.cur_mut().emit(ins);
                        }
                    }
                }
                StmtKind::ClassDecl(cls) => {
                    if let Some(n) = cls.name {
                        let mut ins = Instr::imm_u32(Op::DefineGlobal, 0, n.0);
                        ins.flags = 4;
                        self.cur_mut().emit(ins);
                    }
                }
                _ => {}
            }
        }

        let result_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::LoadUndefined, result_reg, 0, 0));

        for (i, stmt) in stmts.iter().enumerate() {
            let is_last = i + 1 == stmts.len();
            if is_last {
                if let StmtKind::Expr(expr) = &stmt.kind {
                    self.compile_expr_into(expr, result_reg)?;
                    continue;
                }
            }
            self.compile_stmt(stmt, Some(result_reg))?;
        }
        if let Some(df) = dispose_frame {
            self.end_dispose_scope(df)?;
        }
        self.cur_mut().emit(Instr::new(Op::Return, 0, result_reg, 0));
        Ok(())
    }

    fn hoist_functions(&mut self, stmts: &[Stmt], is_global: bool) -> Result<(), CompileError> {
        // First declare all local function names (for mutual recursion inside functions)
        let mut hoisted = Vec::new();
        for stmt in stmts {
            match &stmt.kind {
                StmtKind::FnDecl(func) => {
                    if let Some(name) = func.name {
                        let local_reg = if !is_global {
                            Some(self.cur_mut().declare_local(name, false))
                        } else {
                            None
                        };
                        hoisted.push((name, func, local_reg));
                    }
                }
                StmtKind::ExportDecl(inner) => {
                    if let StmtKind::FnDecl(func) = &inner.kind {
                        if let Some(name) = func.name {
                            let local_reg = if !is_global {
                                Some(self.cur_mut().declare_local(name, false))
                            } else {
                                None
                            };
                            hoisted.push((name, func, local_reg));
                        }
                    }
                }
                StmtKind::ExportDefault(ExportDefaultKind::FnDecl(func)) => {
                    if let Some(name) = func.name {
                        let local_reg = if !is_global {
                            Some(self.cur_mut().declare_local(name, false))
                        } else {
                            None
                        };
                        hoisted.push((name, func, local_reg));
                    }
                }
                _ => {}
            }
        }
        // Hoist `var` declarations AND pre-declare top-level lexical bindings (including `class`)
        // so hoisted nested closures (even 3 levels deep) can resolve outer bindings!
        if !is_global {
            self.hoist_vars_in_stmts(stmts);
            if !self.cur().chunk.is_strict {
                let mut blocked = Vec::new();
                collect_top_lex_names(stmts, &mut blocked);
                let mut annex_b = Vec::new();
                collect_annex_b_block_fns(stmts, &blocked, &mut annex_b, false);
                let cur_depth = self.cur().scope_depth;
                for name in annex_b {
                    let exists_here = self
                        .cur()
                        .locals
                        .iter()
                        .any(|l| l.depth == cur_depth && l.name == name);
                    if !exists_here {
                        let reg = self.cur_mut().declare_local_kind(name, 0);
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, reg, 0, 0));
                    }
                }
            }
            for stmt in stmts {
                match &stmt.kind {
                    StmtKind::VarDecl { kind: kind @ (VarKind::Let | VarKind::Const), decls } => {
                        for d in decls {
                            self.hoist_pattern_kind(&d.pattern, u8::from(*kind == VarKind::Const));
                        }
                    }
                    StmtKind::ClassDecl(cls) => {
                        if let Some(name) = cls.name {
                            if self.cur().resolve_local(name).is_none() {
                                let reg = self.cur_mut().declare_local(name, false);
                                self.cur_mut().emit(Instr::new(Op::LoadUndefined, reg, 0, 0));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Now compile function bodies and bind them
        for (name, func, local_reg) in hoisted {
            let chunk_idx = self.compile_function(func)?;
            if let Some(reg) = local_reg {
                self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, reg, chunk_idx));
            } else {
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, tmp, chunk_idx));
                self.cur_mut().emit(Instr::imm_u32(Op::DefineGlobal, tmp, name.0));
                self.cur_mut().free_temps_to(tmp);
            }
        }
        Ok(())
    }

    fn hoist_vars_in_stmts(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            self.hoist_vars_in_stmt(stmt);
        }
    }

    fn hoist_vars_in_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { kind: VarKind::Var, decls } => {
                for d in decls {
                    self.hoist_pattern(&d.pattern);
                }
            }
            StmtKind::Block(ss) => self.hoist_vars_in_stmts(ss),
            StmtKind::If { consequent, alternate, .. } => {
                self.hoist_vars_in_stmt(consequent);
                if let Some(alt) = alternate {
                    self.hoist_vars_in_stmt(alt);
                }
            }
            StmtKind::While { body, .. } | StmtKind::DoWhile { body, .. } => {
                self.hoist_vars_in_stmt(body);
            }
            StmtKind::For { init, body, .. } => {
                if let Some(ForInit::VarDecl(VarKind::Var, decls)) = init {
                    for d in decls {
                        self.hoist_pattern(&d.pattern);
                    }
                }
                self.hoist_vars_in_stmt(body);
            }
            StmtKind::ForIn { lhs, body, .. } | StmtKind::ForOf { lhs, body, .. } => {
                if let ForLhs::VarDecl(VarKind::Var, pat) = lhs {
                    self.hoist_pattern(pat);
                }
                self.hoist_vars_in_stmt(body);
            }
            StmtKind::Switch { cases, .. } => {
                for c in cases {
                    self.hoist_vars_in_stmts(&c.consequent);
                }
            }
            StmtKind::Try { block, catch, finally } => {
                self.hoist_vars_in_stmts(block);
                if let Some(c) = catch {
                    self.hoist_vars_in_stmts(&c.body);
                }
                if let Some(f) = finally {
                    self.hoist_vars_in_stmts(f);
                }
            }
            StmtKind::Labeled { body, .. } | StmtKind::With { body, .. } => {
                self.hoist_vars_in_stmt(body);
            }
            _ => {}
        }
    }

    fn hoist_global_vars_in_stmts(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            self.hoist_global_vars_in_stmt(stmt);
        }
    }

    fn hoist_global_vars_in_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::VarDecl { kind: VarKind::Var, decls } => {
                for d in decls {
                    self.hoist_global_pattern(&d.pattern);
                }
            }
            StmtKind::Block(ss) => self.hoist_global_vars_in_stmts(ss),
            StmtKind::If { consequent, alternate, .. } => {
                self.hoist_global_vars_in_stmt(consequent);
                if let Some(alt) = alternate {
                    self.hoist_global_vars_in_stmt(alt);
                }
            }
            StmtKind::While { body, .. } | StmtKind::DoWhile { body, .. } => {
                self.hoist_global_vars_in_stmt(body);
            }
            StmtKind::For { init, body, .. } => {
                if let Some(ForInit::VarDecl(VarKind::Var, decls)) = init {
                    for d in decls {
                        self.hoist_global_pattern(&d.pattern);
                    }
                }
                self.hoist_global_vars_in_stmt(body);
            }
            StmtKind::ForIn { lhs, body, .. } | StmtKind::ForOf { lhs, body, .. } => {
                if let ForLhs::VarDecl(VarKind::Var, pat) = lhs {
                    self.hoist_global_pattern(pat);
                }
                self.hoist_global_vars_in_stmt(body);
            }
            StmtKind::Switch { cases, .. } => {
                for c in cases {
                    self.hoist_global_vars_in_stmts(&c.consequent);
                }
            }
            StmtKind::Try { block, catch, finally } => {
                self.hoist_global_vars_in_stmts(block);
                if let Some(c) = catch {
                    self.hoist_global_vars_in_stmts(&c.body);
                }
                if let Some(f) = finally {
                    self.hoist_global_vars_in_stmts(f);
                }
            }
            StmtKind::Labeled { body, .. } | StmtKind::With { body, .. } => {
                self.hoist_global_vars_in_stmt(body);
            }
            _ => {}
        }
    }

    fn hoist_global_pattern(&mut self, pat: &BindingPattern) {
        match pat {
            BindingPattern::Ident(name, _) => {
                let mut ins = Instr::imm_u32(Op::DefineGlobal, 0, name.0);
                ins.flags = 1; // hoist: define as undefined only if absent
                self.cur_mut().emit(ins);
            }
            BindingPattern::Array { elems, rest, .. } => {
                for e in elems.iter().flatten() {
                    self.hoist_global_pattern(&e.pattern);
                }
                if let Some(r) = rest {
                    self.hoist_global_pattern(r);
                }
            }
            BindingPattern::Object { props, rest, .. } => {
                for p in props {
                    self.hoist_global_pattern(&p.pattern);
                }
                if let Some(r) = rest {
                    let mut ins = Instr::imm_u32(Op::DefineGlobal, 0, r.0);
                    ins.flags = 1;
                    self.cur_mut().emit(ins);
                }
            }
        }
    }

    fn hoist_pattern(&mut self, pat: &BindingPattern) {
        self.hoist_pattern_kind(pat, 0);
    }

    fn hoist_pattern_kind(&mut self, pat: &BindingPattern, const_kind: u8) {
        match pat {
            BindingPattern::Ident(name, _) => {
                if self.cur().resolve_local(*name).is_none() {
                    let reg = self.cur_mut().declare_local_kind(*name, const_kind);
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, reg, 0, 0));
                }
            }
            BindingPattern::Array { elems, rest, .. } => {
                for e in elems.iter().flatten() {
                    self.hoist_pattern_kind(&e.pattern, const_kind);
                }
                if let Some(r) = rest {
                    self.hoist_pattern_kind(r, const_kind);
                }
            }
            BindingPattern::Object { props, rest, .. } => {
                for p in props {
                    self.hoist_pattern_kind(&p.pattern, const_kind);
                }
                if let Some(r) = rest {
                    if self.cur().resolve_local(*r).is_none() {
                        let reg = self.cur_mut().declare_local_kind(*r, const_kind);
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, reg, 0, 0));
                    }
                }
            }
        }
    }

    fn compile_function(&mut self, func: &Function) -> Result<u32, CompileError> {
        self.compile_function_opts(func, FnCompileOpts::default())
    }

    fn compile_function_ex(&mut self, func: &Function, is_method: bool) -> Result<u32, CompileError> {
        self.compile_function_opts(
            func,
            FnCompileOpts {
                is_method,
                ..FnCompileOpts::default()
            },
        )
    }

    fn compile_function_full(
        &mut self,
        func: &Function,
        is_method: bool,
        name_override: Option<Atom>,
    ) -> Result<u32, CompileError> {
        self.compile_function_opts(
            func,
            FnCompileOpts {
                is_method,
                name_override,
                ..FnCompileOpts::default()
            },
        )
    }

    fn compile_function_opts(
        &mut self,
        func: &Function,
        opts: FnCompileOpts,
    ) -> Result<u32, CompileError> {
        let effective_name = func.name.or(opts.name_override);
        let parent_strict = self.stack.last().is_some_and(|f| f.chunk.is_strict);
        let chunk_idx = self.chunks.len() as u32;
        self.chunks.push(Chunk::new(effective_name));

        let mut fc = FnCompiler::new(effective_name, false);
        fc.chunk.span = func.span;
        fc.current_span = func.span;
        fc.chunk.is_async = func.is_async;
        fc.chunk.is_generator = func.is_generator;
        fc.chunk.is_arrow = func.is_arrow;
        fc.chunk.is_method = opts.is_method && !func.is_generator;
        fc.chunk.is_strict = func.is_strict || parent_strict || opts.is_class_ctor;
        fc.chunk.is_class_ctor = opts.is_class_ctor;
        fc.chunk.is_derived_ctor = opts.is_derived_ctor;
        fc.has_own_inst_fields = opts.has_own_inst_fields;
        fc.enclosing_with = self.stack.last().is_some_and(|f| f.has_active_with());
        if fc.enclosing_with {
            fc.chunk.skip_jit = true;
        }

        // Allocate parameter registers `r0 .. r(param_count - 1)` directly so calls
        // copy args right into `r0..` with zero shuffling!
        let has_param_exprs = params_need_tdz(&func.params);
        let mut non_rest_count = 0u16;
        let mut fn_length = 0u16;
        let mut seen_default = false;
        let mut complex_params: Vec<(u16, &Param)> = Vec::new();
        if has_param_exprs {
            fc.chunk.skip_jit = true;
            for p in &func.params {
                if p.is_rest {
                    seen_default = true;
                    fc.chunk.has_rest_param = true;
                } else {
                    if p.default.is_some() {
                        seen_default = true;
                    } else if !seen_default {
                        fn_length += 1;
                    }
                    non_rest_count += 1;
                }
                let raw_r = fc.alloc_reg();
                complex_params.push((raw_r, p));
            }
            // Pre-declare all parameter bindings as TDZ (`Value::EMPTY`) so default
            // expressions referencing themselves or later parameters throw ReferenceError!
            let mut param_names = Vec::new();
            for p in &func.params {
                collect_pattern_names(&p.pattern, &mut param_names);
            }
            for name in param_names {
                if fc.resolve_local(name).is_none() {
                    let reg = fc.declare_local(name, false);
                    fc.locals.last_mut().unwrap().is_tdz_checked = true;
                    fc.emit(Instr::with_flags(Op::LoadSuperCtor, 5, reg, 0, 0));
                }
            }
        } else {
            for p in &func.params {
                if p.is_rest {
                    seen_default = true;
                    fc.chunk.has_rest_param = true;
                    let reg = match &p.pattern {
                        BindingPattern::Ident(name, _) => fc.declare_param_local(*name),
                        _ => {
                            let r = fc.alloc_reg();
                            complex_params.push((r, p));
                            r
                        }
                    };
                    let _ = reg;
                } else {
                    if p.default.is_some() {
                        seen_default = true;
                    } else if !seen_default {
                        fn_length += 1;
                    }
                    non_rest_count += 1;
                    match (&p.pattern, &p.default) {
                        (BindingPattern::Ident(name, _), None) => {
                            fc.declare_param_local(*name);
                        }
                        (BindingPattern::Ident(name, _), Some(_)) => {
                            let r = fc.declare_param_local(*name);
                            complex_params.push((r, p));
                        }
                        _ => {
                            let r = fc.alloc_reg();
                            complex_params.push((r, p));
                        }
                    }
                }
            }
        }
        fc.chunk.param_count = non_rest_count;
        fc.chunk.fn_length = fn_length;

        // Single-pass AST scan for both implicit `arguments` binding and lexical captures of
        // inner arrow functions (eliminates walking every non-arrow function body twice!).
        // Also scan class instance field initializers compiled into this constructor / `init_fields`
        // helper so arrow functions in class fields (e.g. `wrapDB = (ctx) => ... this ...`)
        // lexically capture THIS class instance (`\x01this` / `\x01super_proto`) instead of
        // leaking to an outer scope or resolving to `undefined`.
        if !func.is_arrow {
            let check_args = !params_bind_atom(&func.params, atoms::ARGUMENTS);
            let mut arrow_uses = scan_fn_non_arrow_meta(&func.body, &func.params, check_args);
            if let Some((fields, _)) = opts.instance_fields {
                for f in fields {
                    if !f.is_static {
                        if let Some(init) = &f.init {
                            scan_expr_meta(init, false, false, &mut arrow_uses);
                        }
                    }
                }
            }
            if check_args && arrow_uses.uses_arguments {
                fc.chunk.uses_arguments = true;
                let args_reg = fc.declare_local(atoms::ARGUMENTS, false);
                let is_mapped = !fc.chunk.is_strict
                    && !fc.chunk.has_rest_param
                    && non_rest_count > 0
                    && func.params.iter().all(|p| {
                        p.default.is_none() && matches!(p.pattern, BindingPattern::Ident(_, _))
                    });
                if is_mapped {
                    let mut seen_names = Vec::with_capacity(non_rest_count as usize);
                    let mut all_unique = true;
                    for p in &func.params {
                        if let BindingPattern::Ident(a, _) = p.pattern {
                            if seen_names.contains(&a) {
                                all_unique = false;
                                break;
                            }
                            seen_names.push(a);
                        }
                    }
                    if all_unique {
                        for loc in fc.locals.iter_mut().take(non_rest_count as usize) {
                            loc.captured = true;
                        }
                        fc.emit(Instr::with_flags(
                            Op::LoadArguments,
                            1,
                            args_reg,
                            non_rest_count,
                            0,
                        ));
                    } else {
                        fc.emit(Instr::new(Op::LoadArguments, args_reg, 0, 0));
                    }
                } else {
                    fc.emit(Instr::new(Op::LoadArguments, args_reg, 0, 0));
                }
            }
            if opts.is_derived_ctor
                || arrow_uses.uses_this
                || arrow_uses.uses_super_prop
                || arrow_uses.uses_super_call
            {
                let this_atom = self.interner.intern("\x01this");
                let r = fc.declare_local(this_atom, false);
                fc.emit(Instr::new(Op::LoadThis, r, 0, 0));
            }
            if arrow_uses.uses_new_target || (opts.is_derived_ctor && arrow_uses.uses_super_call) {
                let nt_atom = self.interner.intern("\x01new_target");
                let r = fc.declare_local(nt_atom, false);
                fc.chunk.skip_jit = true;
                fc.emit(Instr::with_flags(Op::LoadSuperCtor, 1, r, 0, 0));
            }
            if arrow_uses.uses_super_prop {
                let hp_atom = self.interner.intern("\x01home_proto");
                let r = fc.declare_local(hp_atom, false);
                fc.chunk.skip_jit = true;
                fc.emit(Instr::with_flags(Op::LoadSuperCtor, 34, r, 0, 0));
            }
            if opts.is_derived_ctor && arrow_uses.uses_super_call {
                let cf_atom = self.interner.intern("\x01ctor_fn");
                let r = fc.declare_local(cf_atom, false);
                fc.chunk.skip_jit = true;
                fc.emit(Instr::with_flags(Op::LoadSuperCtor, 2, r, 0, 0));
            }
        }

        // Named Function Expression self-binding: `(function f(n) { return f(n-1); })`
        if opts.bind_self_name {
            if let Some(self_name) = func.name {
                if !params_bind_atom(&func.params, self_name)
                    && !stmts_declare_var_or_fn(&func.body, self_name)
                    && !stmts_declare_top_lex(&func.body, self_name)
                {
                    let r = fc.declare_local_kind(self_name, 2);
                    fc.emit(Instr::with_flags(Op::LoadSuperCtor, 2, r, 0, 0));
                }
            }
        }

        self.stack.push(fc);

        // ECMA-262 §10.2.2 [[Construct]] for base class constructors:
        // `InitializeInstanceElements(thisArgument, F)` runs BEFORE parameter defaults &
        // body hoisting, in the class's enclosing scope with `new.target === undefined`!
        if opts.is_class_ctor && !opts.is_derived_ctor && opts.has_own_inst_fields {
            let init_atom = self.interner.intern("\x01init_fields");
            let fn_idx = self.stack.len() - 1;
            if let Some(uv) = self.resolve_upvalue(fn_idx, init_atom) {
                let init_fn = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::GetUpvalue, init_fn, uv, 0));
                let this_slot = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::LoadThis, this_slot, 0, 0));
                let ign = self.cur_mut().alloc_reg();
                self.cur_mut()
                    .emit(Instr::with_flags(Op::CallThis, 0, ign, init_fn, this_slot));
                self.cur_mut().free_temps_to(init_fn);
            }
        }

        // Emit default parameter evaluation and destructuring prologue
        for (param_reg, param) in complex_params {
            if let Some(def_expr) = &param.default {
                let inferred = match &param.pattern {
                    BindingPattern::Ident(a, _) => Some(*a),
                    _ => None,
                };
                self.emit_default_if_undef_named(param_reg, def_expr, inferred)?;
            }
            if has_param_exprs || !matches!(&param.pattern, BindingPattern::Ident(_, _)) {
                self.compile_bind_pattern(&param.pattern, param_reg, false, false, false)?;
            }
        }
        // Once all parameter initializers complete, every parameter binding is initialized.
        if has_param_exprs {
            for loc in &mut self.cur_mut().locals {
                loc.is_tdz_checked = false;
            }
        }

        // ES6 §10.2.11 Parameter/Body Environment split: when a function has parameter expressions
        // (defaults or pattern defaults), body `var`/function declarations that share a parameter
        // name live in a separate body scope initialized from the parameter's final value so
        // closures created in parameter defaults stay bound to the parameter binding!
        let has_param_body_split = if params_have_any_expr(&func.params) {
            let mut body_var_names = Vec::new();
            collect_var_names_in_stmts(&func.body, &mut body_var_names);
            let mut top_fn_names = Vec::new();
            for s in &func.body {
                if let StmtKind::FnDecl(f) = &s.kind {
                    if let Some(n) = f.name {
                        if !top_fn_names.contains(&n) {
                            top_fn_names.push(n);
                        }
                    }
                }
            }
            let overlapping_vars: Vec<(Atom, u16)> = body_var_names
                .iter()
                .filter(|n| !top_fn_names.contains(n))
                .filter_map(|&n| {
                    self.cur()
                        .resolve_local(n)
                        .map(|idx| (n, self.cur().locals[idx].reg))
                })
                .collect();
            let has_overlapping_fn = top_fn_names
                .iter()
                .any(|&n| self.cur().resolve_local(n).is_some());
            if !overlapping_vars.is_empty() || has_overlapping_fn {
                self.cur_mut().begin_scope();
                self.cur_mut().body_var_depth = self.cur().scope_depth;
                for (name, param_reg) in overlapping_vars {
                    let body_reg = self.cur_mut().declare_local(name, false);
                    self.cur_mut().emit(Instr::new(Op::Move, body_reg, param_reg, 0));
                }
                true
            } else {
                false
            }
        } else {
            false
        };

        // Hoist nested functions and `var` declarations (predeclare `using`/`await using` AND
        // hazardous `let`/`const`/`class` TDZ BEFORE hoisting so forward/self/closure accesses
        // throw ReferenceError!)
        let (fn_has_using, fn_has_await_using) = stmts_using_info(&func.body);
        let fn_dispose_frame = if fn_has_using {
            let f = self.begin_dispose_scope(fn_has_await_using);
            self.predeclare_using_tdz(&func.body);
            Some(f)
        } else {
            None
        };
        self.predeclare_block_lex_tdz(&func.body);
        self.hoist_functions(&func.body, false)?;

        // Install instance private methods/accessors BEFORE instance fields (ECMA-262 §7.3.30)
        if let Some(priv_methods) = opts.inst_priv_methods {
            if let Some(brand_atom) = self.class_priv_stack.last().map(|t| t.brand_atom) {
                let this_reg = self.cur_mut().alloc_reg();
                self.emit_load_this(this_reg);
                let fn_idx = self.stack.len() - 1;
                for &(slot, kind, pm_atom) in priv_methods {
                    let fn_reg = self.cur_mut().alloc_reg();
                    if let Some(uv) = self.resolve_upvalue(fn_idx, pm_atom) {
                        self.cur_mut().emit(Instr::new(Op::GetUpvalue, fn_reg, uv, 0));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, fn_reg, 0, 0));
                    }
                    self.emit_define_private(this_reg, brand_atom, slot, kind, fn_reg);
                    self.cur_mut().free_temps_to(fn_reg);
                }
                self.cur_mut().free_temps_to(this_reg);
            }
        }

        // Initialize class instance fields using DefineOwnProperty semantics (after hoisting, before ctor body)
        if let Some((fields, key_atoms)) = opts.instance_fields {
            self.compile_instance_field_inits(fields, key_atoms)?;
        }

        // For generators (both sync & async), suspend at SuspendedStart right after
        // FunctionDeclarationInstantiation (params, defaults, destructuring, hoisting).
        if func.is_generator {
            self.cur_mut().emit(Instr::with_flags(Op::Yield, 1, 0, 0, 0));
        }

        if let Some(inferred_ret) = opts.return_inferred_name {
            if let [Stmt { kind: StmtKind::Return(Some(e)), .. }] = func.body.as_slice() {
                let r = self.cur_mut().alloc_reg();
                self.compile_expr_with_name(e, r, Some(inferred_ret))?;
                self.cur_mut().emit(Instr::new(Op::Return, 0, r, 0));
            } else {
                for stmt in &func.body {
                    self.compile_stmt(stmt, None)?;
                }
            }
        } else {
            for stmt in &func.body {
                self.compile_stmt(stmt, None)?;
            }
        }
        if let Some(df) = fn_dispose_frame {
            self.end_dispose_scope(df)?;
        }
        if has_param_body_split {
            self.cur_mut().end_scope();
        }

        // Implicit return undefined (or Promise.resolve(undefined) for non-generator async,
        // or initialized `this` for derived class constructors).
        if opts.is_derived_ctor {
            let r = self.cur_mut().alloc_reg();
            self.emit_load_this(r);
            self.cur_mut().emit(Instr::new(Op::Return, 0, r, 0));
        } else if func.is_async && !func.is_generator {
            let r = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, r, 0, 0));
            self.cur_mut().emit(Instr::new(Op::WrapPromise, r, r, 0));
            self.cur_mut().emit(Instr::new(Op::Return, 0, r, 0));
        } else {
            self.cur_mut().emit(Instr::new(Op::ReturnUndefined, 0, 0, 0));
        }

        let mut finished = self.stack.pop().unwrap();
        if finished.prop_ic_overflow {
            return Err(CompileError::new(
                "Function exceeded 65,535 property inline caches",
                func.span,
            )
            .with_code(codes::E5002_BYTECODE_LIMIT)
            .with_hint("Split this function into smaller helper functions."));
        }
        if let Some(hints) = self.type_hints {
            if finished.chunk.span.is_valid() {
                if let Some(h) = hints.find_at_offset(finished.chunk.span.start) {
                    finished.chunk.type_hints = Some(Box::new(h.clone()));
                }
            }
        }
        self.chunks[chunk_idx as usize] = finished.chunk.finish();
        Ok(chunk_idx)
    }

    fn compile_stmt(&mut self, stmt: &Stmt, script_result: Option<u16>) -> Result<(), CompileError> {
        let prev_span = self.cur().current_span;
        if stmt.span.is_valid() {
            self.cur_mut().current_span = stmt.span;
        }
        let res = self.compile_stmt_inner(stmt, script_result);
        self.cur_mut().current_span = prev_span;
        res
    }

    fn compile_stmt_inner(&mut self, stmt: &Stmt, script_result: Option<u16>) -> Result<(), CompileError> {
        let saved = self.cur().next_reg;
        match &stmt.kind {
            StmtKind::Empty
            | StmtKind::Import(_)
            | StmtKind::ExportNamed(_)
            | StmtKind::ExportAll(_) => {}
            StmtKind::FnDecl(func) => {
                // Already hoisted! In sloppy mode inside a block, Annex B.3.3 copies the block's
                // function binding into the enclosing function/global `var` binding when reached.
                let base_depth = self.cur().body_var_depth;
                if self.cur().scope_depth > base_depth
                    && !self.cur().chunk.is_strict
                    && !func.is_async
                    && !func.is_generator
                {
                    if let Some(name) = func.name {
                        let cur_depth = self.cur().scope_depth;
                        if let Some(cur_reg) = self
                            .cur()
                            .locals
                            .iter()
                            .rev()
                            .find(|l| l.depth == cur_depth && l.name == name)
                            .map(|l| l.reg)
                        {
                            let shadowed_by_block = self
                                .cur()
                                .locals
                                .iter()
                                .any(|l| l.name == name && l.depth > base_depth && l.depth < cur_depth);
                            if !shadowed_by_block {
                                if let Some(outer_reg) = self
                                    .cur()
                                    .locals
                                    .iter()
                                    .find(|l| l.name == name && l.depth == base_depth && l.const_kind == 0)
                                    .map(|l| l.reg)
                                {
                                    self.cur_mut().emit(Instr::new(Op::Move, outer_reg, cur_reg, 0));
                                } else if self.cur().is_script {
                                    self.cur_mut()
                                        .emit(Instr::imm_u32(Op::DefineGlobal, cur_reg, name.0));
                                }
                            }
                        }
                    }
                }
            }
            StmtKind::ExportDecl(inner) => {
                self.compile_stmt(inner, script_result)?;
            }
            StmtKind::ExportDefault(kind) => match kind {
                ExportDefaultKind::Expr(expr) => {
                    let dst = script_result.unwrap_or_else(|| self.cur_mut().alloc_reg());
                    self.compile_expr_with_name(expr, dst, Some(atoms::DEFAULT))?;
                    self.cur_mut().emit(Instr::imm_u32(Op::DefineGlobal, dst, atoms::DEFAULT.0));
                }
                ExportDefaultKind::FnDecl(func) => {
                    let dst = script_result.unwrap_or_else(|| self.cur_mut().alloc_reg());
                    let ci = self.compile_function_full(func, false, Some(atoms::DEFAULT))?;
                    self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, dst, ci));
                    self.cur_mut().emit(Instr::imm_u32(Op::DefineGlobal, dst, atoms::DEFAULT.0));
                }
                ExportDefaultKind::ClassDecl(cls) => {
                    let dst = script_result.unwrap_or_else(|| self.cur_mut().alloc_reg());
                    self.compile_class_with_name(cls, dst, Some(atoms::DEFAULT))?;
                    self.cur_mut().emit(Instr::imm_u32(Op::DefineGlobal, dst, atoms::DEFAULT.0));
                }
            },
            StmtKind::Block(stmts) => {
                let (blk_using, blk_await_using) = stmts_using_info(stmts);
                if blk_using {
                    let df = self.begin_dispose_scope(blk_await_using);
                    self.predeclare_using_tdz(stmts);
                    self.predeclare_block_lex_tdz(stmts);
                    self.hoist_block_functions(stmts)?;
                    for s in stmts {
                        self.compile_stmt(s, script_result)?;
                    }
                    self.end_dispose_scope(df)?;
                } else {
                    self.cur_mut().begin_scope();
                    self.predeclare_block_lex_tdz(stmts);
                    self.hoist_block_functions(stmts)?;
                    for s in stmts {
                        self.compile_stmt(s, script_result)?;
                    }
                    self.cur_mut().end_scope();
                }
            }
            StmtKind::Expr(expr) => {
                if let Some(res) = script_result {
                    self.compile_expr_into(expr, res)?;
                } else {
                    self.compile_expr_discard(expr)?;
                }
            }
            StmtKind::VarDecl { kind, decls } => {
                let is_using = matches!(kind, VarKind::Using | VarKind::AwaitUsing);
                let is_global = !is_using
                    && self.cur().is_script
                    && (*kind == VarKind::Var || self.cur().scope_depth == 0);
                let is_const = matches!(kind, VarKind::Const | VarKind::Using | VarKind::AwaitUsing);
                for d in decls {
                    self.compile_var_declarator(d, *kind, is_global, is_const)?;
                }
            }
            StmtKind::If { test, consequent, alternate } => {
                if let Some(res) = script_result {
                    self.cur_mut().chunk.skip_jit = true;
                    let if_res = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, if_res, 0, 0));
                    let jump_false = self.compile_cond_jump_false(test)?;
                    self.cur_mut().completion_stack.push((if_res, true));
                    self.compile_if_branch(consequent, Some(if_res))?;
                    if let Some(alt) = alternate {
                        let jump_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                        let else_pc = self.cur().current_pc();
                        self.patch_cond_jump(jump_false, else_pc)?;
                        self.compile_if_branch(alt, Some(if_res))?;
                        let end_pc = self.cur().current_pc();
                        self.cur_mut().patch_jump(jump_end, end_pc);
                    } else {
                        let end_pc = self.cur().current_pc();
                        self.patch_cond_jump(jump_false, end_pc)?;
                    }
                    self.cur_mut().completion_stack.pop();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 20, res, if_res, 0));
                } else {
                    let jump_false = self.compile_cond_jump_false(test)?;
                    self.compile_if_branch(consequent, None)?;
                    if let Some(alt) = alternate {
                        let jump_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                        let else_pc = self.cur().current_pc();
                        self.patch_cond_jump(jump_false, else_pc)?;
                        self.compile_if_branch(alt, None)?;
                        let end_pc = self.cur().current_pc();
                        self.cur_mut().patch_jump(jump_end, end_pc);
                    } else {
                        let end_pc = self.cur().current_pc();
                        self.patch_cond_jump(jump_false, end_pc)?;
                    }
                }
            }
            StmtKind::While { test, body } => {
                self.compile_while(None, test, body, script_result)?;
            }
            StmtKind::DoWhile { body, test } => {
                self.compile_do_while(None, body, test, script_result)?;
            }
            StmtKind::For { init, test, update, body } => {
                self.compile_for(None, init.as_ref(), test.as_ref(), update.as_ref(), body, script_result)?;
            }
            StmtKind::ForIn { lhs, rhs, body } => {
                self.compile_for_in(None, lhs, rhs, body, script_result)?;
            }
            StmtKind::ForOf { lhs, rhs, body, is_await } => {
                self.compile_for_of(None, lhs, rhs, body, *is_await, script_result)?;
            }
            StmtKind::Switch { discriminant, cases } => {
                self.compile_switch(discriminant, cases, script_result)?;
            }
            StmtKind::Return(opt_expr) => {
                let is_async = self.cur().chunk.is_async;
                let is_generator = self.cur().chunk.is_generator;
                let is_derived_ctor = self.cur().chunk.is_derived_ctor;
                let cur_fin_depth = self.cur().finally_stack.len();
                let iters_to_close: Vec<ActiveIterCtx> = self
                    .cur()
                    .iter_close_stack
                    .iter()
                    .rev()
                    .take_while(|it| it.finally_depth == cur_fin_depth)
                    .copied()
                    .collect();
                if let Some(fctx) = self.cur().finally_stack.last().map(|f| (f.ret_val_reg, f.exit_kind_reg, f.handler_depth, f.scope_depth, f.with_depth)) {
                    let (ret_val_reg, exit_kind_reg, fin_handler_depth, fin_scope_depth, fin_with_depth) = fctx;
                    if let Some(e) = opt_expr {
                        self.compile_expr_into(e, ret_val_reg)?;
                        if is_async && is_generator {
                            self.cur_mut().emit(Instr::new(Op::Await, ret_val_reg, ret_val_reg, 0));
                        }
                    } else {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, ret_val_reg, 0, 0));
                    }
                    let cur_wd = self.cur().with_depth;
                    if cur_wd > fin_with_depth {
                        self.emit_pop_with(cur_wd - fin_with_depth);
                    }
                    for it in iters_to_close {
                        self.cur_mut().emit(Instr::with_flags(
                            Op::IterClose,
                            it.close_flag,
                            0,
                            it.iter_reg,
                            it.done_reg,
                        ));
                    }
                    self.emit_close_upvalues_above_depth(fin_scope_depth);
                    if is_async && !is_generator {
                        self.cur_mut().emit(Instr::new(Op::WrapPromise, ret_val_reg, ret_val_reg, 0));
                    }
                    self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, exit_kind_reg, 1));
                    // Clear pending state ONLY for inner `finally` bodies exited by this jump
                    self.emit_end_finally_for_finally_stack(cur_fin_depth);
                    let handlers_to_pop = self
                        .cur()
                        .handler_loop_depths
                        .len()
                        .saturating_sub(fin_handler_depth);
                    for _ in 0..handlers_to_pop {
                        self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
                    }
                    let j = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    self.cur_mut().finally_stack.last_mut().unwrap().return_jumps.push(j);
                } else if let Some(e) = opt_expr {
                    let r = self.cur_mut().alloc_reg();
                    self.compile_expr_into(e, r)?;
                    for it in iters_to_close {
                        self.cur_mut().emit(Instr::with_flags(
                            Op::IterClose,
                            it.close_flag,
                            0,
                            it.iter_reg,
                            it.done_reg,
                        ));
                    }
                    if is_derived_ctor {
                        let active_handlers = self.cur().handler_loop_depths.len();
                        for _ in 0..active_handlers {
                            self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
                        }
                        let this_atom = self.interner.intern("\x01this");
                        if let Some(loc_idx) = self.cur().resolve_local(this_atom) {
                            let treg = self.cur().locals[loc_idx].reg;
                            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 7, r, r, treg));
                        }
                    } else if is_async && is_generator {
                        self.cur_mut().emit(Instr::new(Op::Await, r, r, 0));
                    } else if is_async {
                        self.cur_mut().emit(Instr::new(Op::WrapPromise, r, r, 0));
                    }
                    self.cur_mut().emit(Instr::new(Op::Return, 0, r, 0));
                } else if is_derived_ctor {
                    for it in iters_to_close {
                        self.cur_mut().emit(Instr::with_flags(
                            Op::IterClose,
                            it.close_flag,
                            0,
                            it.iter_reg,
                            it.done_reg,
                        ));
                    }
                    let active_handlers = self.cur().handler_loop_depths.len();
                    for _ in 0..active_handlers {
                        self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
                    }
                    let r = self.cur_mut().alloc_reg();
                    self.emit_load_this(r);
                    self.cur_mut().emit(Instr::new(Op::Return, 0, r, 0));
                } else if is_async && !is_generator {
                    for it in iters_to_close {
                        self.cur_mut().emit(Instr::with_flags(
                            Op::IterClose,
                            it.close_flag,
                            0,
                            it.iter_reg,
                            it.done_reg,
                        ));
                    }
                    let r = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, r, 0, 0));
                    self.cur_mut().emit(Instr::new(Op::WrapPromise, r, r, 0));
                    self.cur_mut().emit(Instr::new(Op::Return, 0, r, 0));
                } else {
                    for it in iters_to_close {
                        self.cur_mut().emit(Instr::with_flags(
                            Op::IterClose,
                            it.close_flag,
                            0,
                            it.iter_reg,
                            it.done_reg,
                        ));
                    }
                    self.cur_mut().emit(Instr::new(Op::ReturnUndefined, 0, 0, 0));
                }
            }
            StmtKind::Break(label) => {
                let target_idx = self
                    .find_loop(*label, true)
                    .ok_or_else(|| CompileError::new("Illegal break statement", stmt.span))?;
                self.emit_flush_completions(target_idx);
                self.emit_break_or_continue(target_idx, true);
            }
            StmtKind::Continue(label) => {
                let target_idx = self
                    .find_loop(*label, false)
                    .ok_or_else(|| CompileError::new("Illegal continue statement", stmt.span))?;
                self.emit_flush_completions(target_idx);
                self.emit_break_or_continue(target_idx, false);
            }
            StmtKind::Throw(expr) => {
                let r = self.cur_mut().alloc_reg();
                self.compile_expr_into(expr, r)?;
                self.cur_mut().emit(Instr::new(Op::Throw, 0, r, 0));
            }
            StmtKind::Try { block, catch, finally } => {
                self.compile_try(block, catch.as_ref(), finally.as_deref(), script_result)?;
            }
            StmtKind::Labeled { label, body } => {
                let mut labels = vec![*label];
                let mut cur_body = body.as_ref();
                while let StmtKind::Labeled { label: l2, body: b2 } = &cur_body.kind {
                    labels.push(*l2);
                    cur_body = b2.as_ref();
                }
                let is_loop = matches!(
                    cur_body.kind,
                    StmtKind::While { .. }
                        | StmtKind::DoWhile { .. }
                        | StmtKind::For { .. }
                        | StmtKind::ForIn { .. }
                        | StmtKind::ForOf { .. }
                );
                if is_loop {
                    let inner_label = labels.pop().unwrap();
                    self.cur_mut().pending_loop_labels = labels;
                    self.compile_labeled_loop(inner_label, cur_body, script_result)?;
                } else {
                    let inner_label = labels.pop().unwrap();
                    let scope_depth = self.cur().scope_depth;
                    let with_depth = self.cur().with_depth;
                    if let Some(res) = script_result {
                        self.cur_mut().chunk.skip_jit = true;
                        let lbl_res = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, lbl_res, 0, 0));
                        let cslen = self.cur().completion_stack.len();
                        self.cur_mut().loops.push(LoopCtx {
                            label: Some(inner_label),
                            extra_labels: labels,
                            continue_target: None,
                            continue_patches: Vec::new(),
                            break_patches: Vec::new(),
                            scope_depth,
                            with_depth,
                            is_switch: true,
                            completion_target: Some(lbl_res),
                            completion_stack_len: cslen,
                        });
                        self.cur_mut().completion_stack.push((lbl_res, false));
                        self.compile_stmt(cur_body, Some(lbl_res))?;
                        self.cur_mut().completion_stack.pop();
                        self.emit_merge_if_not_empty(res, lbl_res);
                        let j_normal_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                        let break_pc = self.cur().current_pc();
                        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 20, res, lbl_res, 0));
                        let end_pc = self.cur().current_pc();
                        self.cur_mut().patch_jump(j_normal_end, end_pc);
                        let lctx = self.cur_mut().loops.pop().unwrap();
                        for bp in lctx.break_patches {
                            self.cur_mut().patch_jump(bp, break_pc);
                        }
                    } else {
                        let cslen = self.cur().completion_stack.len();
                        self.cur_mut().loops.push(LoopCtx {
                            label: Some(inner_label),
                            extra_labels: labels,
                            continue_target: None,
                            continue_patches: Vec::new(),
                            break_patches: Vec::new(),
                            scope_depth,
                            with_depth,
                            is_switch: true,
                            completion_target: None,
                            completion_stack_len: cslen,
                        });
                        self.compile_stmt(cur_body, None)?;
                        let exit_pc = self.cur().current_pc();
                        let lctx = self.cur_mut().loops.pop().unwrap();
                        for bp in lctx.break_patches {
                            self.cur_mut().patch_jump(bp, exit_pc);
                        }
                    }
                }
            }
            StmtKind::With { obj, body } => {
                self.cur_mut().chunk.skip_jit = true;
                let obj_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(obj, obj_reg)?;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 10, 0, obj_reg, 0));
                self.cur_mut().free_temps_to(obj_reg);
                self.cur_mut().with_depth += 1;
                if let Some(res) = script_result {
                    let w_res = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, w_res, 0, 0));
                    self.cur_mut().completion_stack.push((w_res, true));
                    self.compile_stmt(body, Some(w_res))?;
                    self.cur_mut().completion_stack.pop();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 20, res, w_res, 0));
                } else {
                    self.compile_stmt(body, None)?;
                }
                self.cur_mut().with_depth -= 1;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 11, 0, 0, 0));
            }
            StmtKind::ClassDecl(cls) => {
                let is_global = self.cur().is_script && self.cur().scope_depth == 0;
                let existing = if !is_global {
                    cls.name.and_then(|name| {
                        let cur_depth = self.cur().scope_depth;
                        self.cur()
                            .locals
                            .iter()
                            .rev()
                            .find(|l| l.depth == cur_depth && l.name == name)
                            .map(|l| (l.reg, l.is_tdz_checked))
                    })
                } else {
                    None
                };
                if let Some((reg, is_tdz)) = existing {
                    if is_tdz {
                        let tmp = self.cur_mut().alloc_reg();
                        self.compile_class(cls, tmp)?;
                        self.cur_mut().emit(Instr::new(Op::Move, reg, tmp, 0));
                        self.cur_mut().free_temps_to(tmp);
                        self.clear_local_tdz_if_linear(reg);
                    } else {
                        self.compile_class(cls, reg)?;
                    }
                } else {
                    let dst = if let Some(name) = cls.name {
                        if !is_global {
                            self.cur_mut().declare_local(name, false)
                        } else {
                            self.cur_mut().alloc_reg()
                        }
                    } else {
                        self.cur_mut().alloc_reg()
                    };
                    self.compile_class(cls, dst)?;
                    if is_global {
                        if let Some(name) = cls.name {
                            let mut ins = Instr::imm_u32(Op::DefineGlobal, dst, name.0);
                            ins.flags = 2;
                            self.cur_mut().emit(ins);
                        }
                    }
                }
            }
        }
        self.cur_mut().free_temps_to(saved);
        Ok(())
    }

    fn compile_if_branch(
        &mut self,
        branch: &Stmt,
        script_result: Option<u16>,
    ) -> Result<(), CompileError> {
        // Annex B.3.4: sloppy-mode bare `if (cond) function h() {}` executes as a single-statement
        // block so the closure is instantiated when the branch runs and copied to the hoisted var.
        if !self.cur().chunk.is_strict && matches!(branch.kind, StmtKind::FnDecl(_)) {
            self.cur_mut().begin_scope();
            let slice = std::slice::from_ref(branch);
            self.hoist_block_functions(slice)?;
            self.compile_stmt(branch, script_result)?;
            self.cur_mut().end_scope();
            Ok(())
        } else {
            self.compile_stmt(branch, script_result)
        }
    }

    fn predeclare_lex_tdz_names(&mut self, names: &[(Atom, u8)]) -> Vec<u16> {
        let mut regs = Vec::with_capacity(names.len());
        let cur_depth = self.cur().scope_depth;
        for &(name, const_kind) in names {
            let already = self
                .cur()
                .locals
                .iter()
                .rev()
                .any(|l| l.depth == cur_depth && l.name == name);
            if !already {
                self.cur_mut().chunk.skip_jit = true;
                let reg = self.cur_mut().declare_local_kind(name, const_kind);
                if let Some(loc) = self.cur_mut().locals.last_mut() {
                    loc.is_tdz_checked = true;
                }
                self.cur_mut()
                    .emit(Instr::with_flags(Op::LoadSuperCtor, 5, reg, 0, 0));
                regs.push(reg);
            }
        }
        regs
    }

    fn clear_local_tdz_if_linear(&mut self, reg: u16) {
        let cur_depth = self.cur().scope_depth;
        // `LoopCtx.scope_depth` is recorded before `begin_scope()` for `switch`, so top-level
        // switch-case lexical bindings live at `l.scope_depth + 1` and must stay TDZ-checked
        // across all cases (jumping directly to a later case skips earlier initializers!).
        let in_switch_same_depth = self
            .cur()
            .loops
            .iter()
            .rev()
            .any(|l| l.is_switch && l.scope_depth + 1 == cur_depth);
        if !in_switch_same_depth {
            if let Some(loc) = self
                .cur_mut()
                .locals
                .iter_mut()
                .rev()
                .find(|l| l.depth == cur_depth && l.reg == reg)
            {
                loc.is_tdz_checked = false;
            }
        }
    }

    fn predeclare_block_lex_tdz(&mut self, stmts: &[Stmt]) {
        let mut lex_decls: Vec<(usize, Atom, u8)> = Vec::new();
        let mut block_fns: Vec<(Atom, &Function)> = Vec::new();
        for (idx, s) in stmts.iter().enumerate() {
            match &s.kind {
                StmtKind::FnDecl(f) => {
                    if let Some(n) = f.name {
                        block_fns.push((n, f));
                    }
                }
                StmtKind::ExportDecl(inner) => match &inner.kind {
                    StmtKind::FnDecl(f) => {
                        if let Some(n) = f.name {
                            block_fns.push((n, f));
                        }
                    }
                    StmtKind::VarDecl {
                        kind: k @ (VarKind::Let | VarKind::Const),
                        decls,
                    } => {
                        let ck = u8::from(*k == VarKind::Const);
                        for d in decls {
                            let mut ns = Vec::new();
                            Self::collect_binding_names(&d.pattern, &mut ns);
                            for n in ns {
                                if !lex_decls.iter().any(|&(_, a, _)| a == n) {
                                    lex_decls.push((idx, n, ck));
                                }
                            }
                        }
                    }
                    StmtKind::ClassDecl(cls) => {
                        if let Some(n) = cls.name {
                            if !lex_decls.iter().any(|&(_, a, _)| a == n) {
                                lex_decls.push((idx, n, 0));
                            }
                        }
                    }
                    _ => {}
                },
                StmtKind::ExportDefault(ExportDefaultKind::FnDecl(f)) => {
                    if let Some(n) = f.name {
                        block_fns.push((n, f));
                    }
                }
                StmtKind::VarDecl {
                    kind: k @ (VarKind::Let | VarKind::Const),
                    decls,
                } => {
                    let ck = u8::from(*k == VarKind::Const);
                    for d in decls {
                        let mut ns = Vec::new();
                        Self::collect_binding_names(&d.pattern, &mut ns);
                        for n in ns {
                            if !lex_decls.iter().any(|&(_, a, _)| a == n) {
                                lex_decls.push((idx, n, ck));
                            }
                        }
                    }
                }
                StmtKind::ClassDecl(cls) => {
                    if let Some(n) = cls.name {
                        if !lex_decls.iter().any(|&(_, a, _)| a == n) {
                            lex_decls.push((idx, n, 0));
                        }
                    }
                }
                _ => {}
            }
        }
        if lex_decls.is_empty() {
            return;
        }
        let is_inert_hoisted_fn = |s: &Stmt| -> bool {
            matches!(
                &s.kind,
                StmtKind::FnDecl(_) | StmtKind::ExportDefault(ExportDefaultKind::FnDecl(_))
            ) || matches!(
                &s.kind,
                StmtKind::ExportDecl(inner) if matches!(inner.kind, StmtKind::FnDecl(_))
            )
        };
        let mut hazardous: Vec<(Atom, u8)> = Vec::new();
        for &(decl_idx, name, ck) in &lex_decls {
            let target = [name];
            // 1. Executed statements strictly before `decl_idx` directly referencing `name`
            let mut needs = stmts[..decl_idx]
                .iter()
                .filter(|s| !is_inert_hoisted_fn(s))
                .any(|s| Self::stmt_may_reference_names(s, &target, self.interner));
            // 2. Self/forward reference inside `decl_idx`'s own initializer/pattern/super_class
            if !needs {
                let decl_stmt = match &stmts[decl_idx].kind {
                    StmtKind::ExportDecl(inner) => inner.as_ref(),
                    _ => &stmts[decl_idx],
                };
                match &decl_stmt.kind {
                    StmtKind::VarDecl { decls, .. } => {
                        let mut decl_names: Vec<Vec<Atom>> = Vec::with_capacity(decls.len());
                        for d in decls {
                            let mut ns = Vec::new();
                            Self::collect_binding_names(&d.pattern, &mut ns);
                            decl_names.push(ns);
                        }
                        for (di, d) in decls.iter().enumerate() {
                            let mut uninit = Vec::new();
                            for grp in &decl_names[di..] {
                                uninit.extend(grp.iter().copied());
                            }
                            let is_own_decl = decl_names[di].contains(&name);
                            if uninit.contains(&name)
                                && (Self::pattern_may_reference_names(
                                    &d.pattern,
                                    &target,
                                    self.interner,
                                ) || d.init.as_ref().is_some_and(|init_e| {
                                    if is_own_decl {
                                        Self::expr_may_sync_reference_names(
                                            init_e,
                                            &target,
                                            self.interner,
                                        )
                                    } else {
                                        Self::expr_may_reference_names(
                                            init_e,
                                            &target,
                                            self.interner,
                                        )
                                    }
                                }))
                            {
                                needs = true;
                                break;
                            }
                        }
                    }
                    StmtKind::ClassDecl(cls) => {
                        if cls
                            .super_class
                            .as_ref()
                            .is_some_and(|sc| Self::expr_may_reference_names(sc, &target, self.interner))
                        {
                            needs = true;
                        }
                    }
                    _ => {}
                }
            }
            // 3. Hoisted `function f()` in this block that is ACTUALLY reachable from an executed
            //    statement in `stmts[..=decl_idx]` (prevents marking every post-init closure TDZ!).
            if !needs && !block_fns.is_empty() {
                let mut reachable: Vec<usize> = Vec::new();
                for (fi, &(fn_name, _)) in block_fns.iter().enumerate() {
                    let fn_target = [fn_name];
                    let direct = stmts[..=decl_idx]
                        .iter()
                        .filter(|s| !is_inert_hoisted_fn(s))
                        .any(|s| Self::stmt_may_reference_names(s, &fn_target, self.interner));
                    if direct {
                        reachable.push(fi);
                    }
                }
                let mut cursor = 0;
                while cursor < reachable.len() {
                    let cur_fn = block_fns[reachable[cursor]].1;
                    cursor += 1;
                    if Self::func_may_reference_names(cur_fn, &target, self.interner) {
                        needs = true;
                        break;
                    }
                    for (fi, &(fn_name, _)) in block_fns.iter().enumerate() {
                        if !reachable.contains(&fi)
                            && Self::func_may_reference_names(cur_fn, &[fn_name], self.interner)
                        {
                            reachable.push(fi);
                        }
                    }
                }
            }
            if needs {
                hazardous.push((name, ck));
            }
        }
        if !hazardous.is_empty() {
            self.predeclare_lex_tdz_names(&hazardous);
        }
    }

    /// Checks whether `expr` can synchronously evaluate a reference to any atom in `names`
    /// while `expr` itself is being evaluated (i.e. NOT solely inside an uncalled closure/method
    /// literal such as `const fib = n => fib(n-1)` or `const fns = [() => fns.push(...)]`).
    fn expr_may_sync_reference_names(expr: &Expr, names: &[Atom], interner: &Interner) -> bool {
        match &expr.kind {
            ExprKind::FnExpr(_) | ExprKind::Arrow(_) => false,
            ExprKind::Paren(e) => Self::expr_may_sync_reference_names(e, names, interner),
            ExprKind::Array(elems) => elems.iter().any(|el| match el {
                ArrayElem::Hole => false,
                ArrayElem::Expr(e) => Self::expr_may_sync_reference_names(e, names, interner),
                ArrayElem::Spread(e, _) => Self::expr_may_reference_names(e, names, interner),
            }),
            ExprKind::Object(props) => props.iter().any(|p| match p {
                ObjProp::KeyValue { key, value, .. } => {
                    let k_ref = match key {
                        PropKey::Computed(k) => Self::expr_may_reference_names(k, names, interner),
                        _ => false,
                    };
                    k_ref || Self::expr_may_sync_reference_names(value, names, interner)
                }
                ObjProp::Method { key, .. } => match key {
                    PropKey::Computed(k) => Self::expr_may_reference_names(k, names, interner),
                    _ => false,
                },
                ObjProp::CoverInit { default, .. } => {
                    Self::expr_may_reference_names(default, names, interner)
                }
                ObjProp::Spread(e, _) => Self::expr_may_reference_names(e, names, interner),
            }),
            _ => Self::expr_may_reference_names(expr, names, interner),
        }
    }

    /// Returns `true` iff `expr` syntactically contains a nested function, arrow, or class
    /// literal that could capture a loop variable as an upvalue during `for (let ...; ...; update)`.
    fn expr_contains_nested_fn(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::FnExpr(_) | ExprKind::Arrow(_) | ExprKind::ClassExpr(_) => true,
            ExprKind::Paren(e) | ExprKind::Unary { arg: e, .. } | ExprKind::Update { arg: e, .. }
            | ExprKind::Await(e) | ExprKind::Member { object: e, .. }
            | ExprKind::PrivateMember { object: e, .. } | ExprKind::PrivateIn { rhs: e, .. } => {
                Self::expr_contains_nested_fn(e)
            }
            ExprKind::Yield { arg, .. } => arg.as_deref().is_some_and(Self::expr_contains_nested_fn),
            ExprKind::Binary { lhs, rhs, .. }
            | ExprKind::Logical { lhs, rhs, .. }
            | ExprKind::Assign { lhs, rhs, .. } => {
                Self::expr_contains_nested_fn(lhs) || Self::expr_contains_nested_fn(rhs)
            }
            ExprKind::Index { object, index, .. } => {
                Self::expr_contains_nested_fn(object) || Self::expr_contains_nested_fn(index)
            }
            ExprKind::Conditional { test, consequent, alternate } => {
                Self::expr_contains_nested_fn(test)
                    || Self::expr_contains_nested_fn(consequent)
                    || Self::expr_contains_nested_fn(alternate)
            }
            ExprKind::Sequence(es) => es.iter().any(Self::expr_contains_nested_fn),
            ExprKind::Array(elems) => elems.iter().any(|el| match el {
                ArrayElem::Hole => false,
                ArrayElem::Expr(e) | ArrayElem::Spread(e, _) => Self::expr_contains_nested_fn(e),
            }),
            ExprKind::Object(props) => props.iter().any(|p| match p {
                ObjProp::Method { .. } => true,
                ObjProp::KeyValue { key, value, .. } => {
                    matches!(key, PropKey::Computed(k) if Self::expr_contains_nested_fn(k))
                        || Self::expr_contains_nested_fn(value)
                }
                ObjProp::CoverInit { default, .. } => Self::expr_contains_nested_fn(default),
                ObjProp::Spread(e, _) => Self::expr_contains_nested_fn(e),
            }),
            ExprKind::Call { callee, args, .. } | ExprKind::New { callee, args } => {
                Self::expr_contains_nested_fn(callee)
                    || args.iter().any(|a| match a {
                        CallArg::Expr(e) | CallArg::Spread(e) => Self::expr_contains_nested_fn(e),
                    })
            }
            ExprKind::Template { exprs, .. } => exprs.iter().any(Self::expr_contains_nested_fn),
            ExprKind::DynamicImport { specifier, options, .. } => {
                Self::expr_contains_nested_fn(specifier)
                    || options.as_deref().is_some_and(Self::expr_contains_nested_fn)
            }
            _ => false,
        }
    }

    fn stmt_may_reference_names(stmt: &Stmt, names: &[Atom], interner: &Interner) -> bool {
        match &stmt.kind {
            StmtKind::Empty
            | StmtKind::Break(_)
            | StmtKind::Continue(_)
            | StmtKind::Import(_)
            | StmtKind::ExportNamed(_)
            | StmtKind::ExportAll(_) => false,
            StmtKind::FnDecl(f) => Self::func_may_reference_names(f, names, interner),
            StmtKind::ExportDecl(inner) => Self::stmt_may_reference_names(inner, names, interner),
            StmtKind::ExportDefault(ExportDefaultKind::Expr(e)) => {
                Self::expr_may_reference_names(e, names, interner)
            }
            StmtKind::ExportDefault(ExportDefaultKind::FnDecl(f)) => {
                Self::func_may_reference_names(f, names, interner)
            }
            StmtKind::ExportDefault(ExportDefaultKind::ClassDecl(c)) => {
                Self::class_may_reference_names(c, names, interner)
            }
            StmtKind::Expr(e) | StmtKind::Throw(e) => {
                Self::expr_may_reference_names(e, names, interner)
            }
            StmtKind::Return(opt_e) => opt_e
                .as_ref()
                .is_some_and(|e| Self::expr_may_reference_names(e, names, interner)),
            StmtKind::VarDecl { decls, .. } => decls.iter().any(|d| {
                Self::pattern_may_reference_names(&d.pattern, names, interner)
                    || d.init
                        .as_ref()
                        .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
            }),
            StmtKind::Block(ss) => ss
                .iter()
                .any(|s| Self::stmt_may_reference_names(s, names, interner)),
            StmtKind::If {
                test,
                consequent,
                alternate,
            } => {
                Self::expr_may_reference_names(test, names, interner)
                    || Self::stmt_may_reference_names(consequent, names, interner)
                    || alternate
                        .as_deref()
                        .is_some_and(|a| Self::stmt_may_reference_names(a, names, interner))
            }
            StmtKind::While { test, body } | StmtKind::DoWhile { test, body } => {
                Self::expr_may_reference_names(test, names, interner)
                    || Self::stmt_may_reference_names(body, names, interner)
            }
            StmtKind::For {
                init,
                test,
                update,
                body,
            } => {
                init.as_ref().is_some_and(|fi| match fi {
                    ForInit::Expr(e) => Self::expr_may_reference_names(e, names, interner),
                    ForInit::VarDecl(_, ds) => ds.iter().any(|d| {
                        Self::pattern_may_reference_names(&d.pattern, names, interner)
                            || d.init
                                .as_ref()
                                .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
                    }),
                }) || test
                    .as_ref()
                    .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
                    || update
                        .as_ref()
                        .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
                    || Self::stmt_may_reference_names(body, names, interner)
            }
            StmtKind::ForIn { lhs, rhs, body } | StmtKind::ForOf { lhs, rhs, body, .. } => {
                (match lhs {
                    ForLhs::VarDecl(_, p) => Self::pattern_may_reference_names(p, names, interner),
                    ForLhs::Target(e) => Self::expr_may_reference_names(e, names, interner),
                }) || Self::expr_may_reference_names(rhs, names, interner)
                    || Self::stmt_may_reference_names(body, names, interner)
            }
            StmtKind::Switch {
                discriminant,
                cases,
            } => {
                Self::expr_may_reference_names(discriminant, names, interner)
                    || cases.iter().any(|c| {
                        c.test
                            .as_ref()
                            .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
                            || c.consequent
                                .iter()
                                .any(|s| Self::stmt_may_reference_names(s, names, interner))
                    })
            }
            StmtKind::Try {
                block,
                catch,
                finally,
            } => {
                block
                    .iter()
                    .any(|s| Self::stmt_may_reference_names(s, names, interner))
                    || catch.as_ref().is_some_and(|c| {
                        c.param.as_ref().is_some_and(|p| {
                            Self::pattern_may_reference_names(p, names, interner)
                        }) || c
                            .body
                            .iter()
                            .any(|s| Self::stmt_may_reference_names(s, names, interner))
                    })
                    || finally.as_ref().is_some_and(|f| {
                        f.iter()
                            .any(|s| Self::stmt_may_reference_names(s, names, interner))
                    })
            }
            StmtKind::Labeled { body, .. } => Self::stmt_may_reference_names(body, names, interner),
            StmtKind::With { .. } => true,
            StmtKind::ClassDecl(c) => Self::class_may_reference_names(c, names, interner),
        }
    }

    fn pattern_may_reference_names(pat: &BindingPattern, names: &[Atom], interner: &Interner) -> bool {
        match pat {
            BindingPattern::Ident(_, _) => false,
            BindingPattern::Array { elems, rest, .. } => {
                elems.iter().flatten().any(|el| {
                    el.default
                        .as_ref()
                        .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
                        || Self::pattern_may_reference_names(&el.pattern, names, interner)
                }) || rest
                    .as_deref()
                    .is_some_and(|r| Self::pattern_may_reference_names(r, names, interner))
            }
            BindingPattern::Object { props, .. } => props.iter().any(|p| {
                matches!(&p.key, PropKey::Computed(e) if Self::expr_may_reference_names(e, names, interner))
                    || p.default
                        .as_ref()
                        .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
                    || Self::pattern_may_reference_names(&p.pattern, names, interner)
            }),
        }
    }

    fn func_may_reference_names(f: &Function, names: &[Atom], interner: &Interner) -> bool {
        f.params.iter().any(|p| {
            p.default
                .as_ref()
                .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
                || Self::pattern_may_reference_names(&p.pattern, names, interner)
        }) || f
            .body
            .iter()
            .any(|s| Self::stmt_may_reference_names(s, names, interner))
    }

    fn class_may_reference_names(c: &Class, names: &[Atom], interner: &Interner) -> bool {
        c.super_class
            .as_ref()
            .is_some_and(|sc| Self::expr_may_reference_names(sc, names, interner))
            || c.constructor
                .as_ref()
                .is_some_and(|ctor| Self::func_may_reference_names(ctor, names, interner))
            || c.methods.iter().any(|m| {
                matches!(&m.key, PropKey::Computed(e) if Self::expr_may_reference_names(e, names, interner))
                    || Self::func_may_reference_names(&m.func, names, interner)
            })
            || c.fields.iter().any(|f| {
                matches!(&f.key, PropKey::Computed(e) if Self::expr_may_reference_names(e, names, interner))
                    || f.init
                        .as_ref()
                        .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
            })
            || c.static_blocks.iter().any(|blk| {
                blk.iter()
                    .any(|s| Self::stmt_may_reference_names(s, names, interner))
            })
    }

    fn hoist_block_functions(&mut self, stmts: &[Stmt]) -> Result<(), CompileError> {
        let mut hoisted = Vec::new();
        for s in stmts {
            if let StmtKind::FnDecl(f) = &s.kind {
                if let Some(name) = f.name {
                    let reg = self.cur_mut().declare_local(name, false);
                    hoisted.push((f, reg));
                }
            }
        }
        for (f, reg) in hoisted {
            let chunk_idx = self.compile_function(f)?;
            self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, reg, chunk_idx));
        }
        Ok(())
    }

    fn compile_labeled_loop(
        &mut self,
        label: Atom,
        body: &Stmt,
        script_result: Option<u16>,
    ) -> Result<(), CompileError> {
        match &body.kind {
            StmtKind::For { init, test, update, body: inner } => {
                self.compile_for(Some(label), init.as_ref(), test.as_ref(), update.as_ref(), inner, script_result)
            }
            StmtKind::While { test, body: inner } => self.compile_while(Some(label), test, inner, script_result),
            StmtKind::DoWhile { body: inner, test } => {
                self.compile_do_while(Some(label), inner, test, script_result)
            }
            StmtKind::ForIn { lhs, rhs, body: inner } => {
                self.compile_for_in(Some(label), lhs, rhs, inner, script_result)
            }
            StmtKind::ForOf { lhs, rhs, body: inner, is_await } => {
                self.compile_for_of(Some(label), lhs, rhs, inner, *is_await, script_result)
            }
            _ => self.compile_stmt(body, script_result),
        }
    }

    fn compile_while(
        &mut self,
        label: Option<Atom>,
        test: &Expr,
        body: &Stmt,
        script_result: Option<u16>,
    ) -> Result<(), CompileError> {
        let loop_res = script_result.map(|_| {
            self.cur_mut().chunk.skip_jit = true;
            let lv = self.cur_mut().alloc_reg();
            let ir = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, lv, 0, 0));
            (lv, ir)
        });
        let loop_start = self.cur().current_pc();
        let scope_depth = self.cur().scope_depth;
        let with_depth = self.cur().with_depth;
        let cslen = self.cur().completion_stack.len();
        let extra_labels = std::mem::take(&mut self.cur_mut().pending_loop_labels);
        self.cur_mut().loops.push(LoopCtx {
            label,
            extra_labels,
            continue_target: Some(loop_start),
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            scope_depth,
            with_depth,
            is_switch: false,
            completion_target: loop_res.map(|(lv, _)| lv),
            completion_stack_len: cslen,
        });
        let jump_exit = self.compile_cond_jump_false(test)?;
        if let Some((lv, ir)) = loop_res {
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, ir, 0, 0));
            self.cur_mut().completion_stack.push((ir, false));
            self.compile_stmt(body, Some(ir))?;
            self.cur_mut().completion_stack.pop();
            self.emit_merge_if_not_empty(lv, ir);
        } else {
            self.compile_stmt(body, None)?;
        }
        self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, loop_start as u32));
        let exit_pc = self.cur().current_pc();
        self.patch_cond_jump(jump_exit, exit_pc)?;
        let lctx = self.cur_mut().loops.pop().unwrap();
        for bp in lctx.break_patches {
            self.cur_mut().patch_jump(bp, exit_pc);
        }
        if let (Some(res), Some((lv, _))) = (script_result, loop_res) {
            self.cur_mut().emit(Instr::new(Op::Move, res, lv, 0));
        }
        Ok(())
    }

    fn compile_do_while(
        &mut self,
        label: Option<Atom>,
        body: &Stmt,
        test: &Expr,
        script_result: Option<u16>,
    ) -> Result<(), CompileError> {
        let loop_res = script_result.map(|_| {
            self.cur_mut().chunk.skip_jit = true;
            let lv = self.cur_mut().alloc_reg();
            let ir = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, lv, 0, 0));
            (lv, ir)
        });
        let loop_start = self.cur().current_pc();
        let scope_depth = self.cur().scope_depth;
        let with_depth = self.cur().with_depth;
        let cslen = self.cur().completion_stack.len();
        let extra_labels = std::mem::take(&mut self.cur_mut().pending_loop_labels);
        self.cur_mut().loops.push(LoopCtx {
            label,
            extra_labels,
            continue_target: None,
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            scope_depth,
            with_depth,
            is_switch: false,
            completion_target: loop_res.map(|(lv, _)| lv),
            completion_stack_len: cslen,
        });
        if let Some((lv, ir)) = loop_res {
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, ir, 0, 0));
            self.cur_mut().completion_stack.push((ir, false));
            self.compile_stmt(body, Some(ir))?;
            self.cur_mut().completion_stack.pop();
            self.emit_merge_if_not_empty(lv, ir);
        } else {
            self.compile_stmt(body, None)?;
        }
        let test_pc = self.cur().current_pc();
        let cond_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(test, cond_reg)?;
        self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, cond_reg, loop_start as u32));
        let exit_pc = self.cur().current_pc();
        let lctx = self.cur_mut().loops.pop().unwrap();
        for cp in lctx.continue_patches {
            self.cur_mut().patch_jump(cp, test_pc);
        }
        for bp in lctx.break_patches {
            self.cur_mut().patch_jump(bp, exit_pc);
        }
        if let (Some(res), Some((lv, _))) = (script_result, loop_res) {
            self.cur_mut().emit(Instr::new(Op::Move, res, lv, 0));
        }
        Ok(())
    }

    fn compile_for(
        &mut self,
        label: Option<Atom>,
        init: Option<&ForInit>,
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
        script_result: Option<u16>,
    ) -> Result<(), CompileError> {
        let for_using = match init {
            Some(ForInit::VarDecl(VarKind::Using, _)) => Some(false),
            Some(ForInit::VarDecl(VarKind::AwaitUsing, _)) => Some(true),
            _ => None,
        };
        let has_lex_scope =
            for_using.is_none() && matches!(init, Some(ForInit::VarDecl(VarKind::Let | VarKind::Const, _)));
        let for_dispose = for_using.map(|is_async| self.begin_dispose_scope(is_async));
        let locals_mark = self.cur().locals.len();
        if has_lex_scope {
            self.cur_mut().begin_scope();
        }
        if let Some(init) = init {
            match init {
                ForInit::VarDecl(kind, decls) => {
                    if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                        for d in decls {
                            if let BindingPattern::Ident(name, _) = d.pattern {
                                let reg = self.cur_mut().declare_local_kind(name, 1);
                                if let Some(loc) = self.cur_mut().locals.last_mut() {
                                    loc.is_tdz_checked = true;
                                }
                                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, reg, 0, 0));
                            }
                        }
                    }
                    let is_using = matches!(kind, VarKind::Using | VarKind::AwaitUsing);
                    let is_global = !is_using
                        && self.cur().is_script
                        && (*kind == VarKind::Var || self.cur().scope_depth == 0);
                    let is_const = matches!(kind, VarKind::Const | VarKind::Using | VarKind::AwaitUsing);
                    let mut for_tdz_regs: Vec<u16> = Vec::new();
                    if has_lex_scope && !is_global {
                        let mut decl_names: Vec<Vec<Atom>> = Vec::with_capacity(decls.len());
                        let mut all_names: Vec<Atom> = Vec::new();
                        for d in decls {
                            let mut ns = Vec::new();
                            Self::collect_binding_names(&d.pattern, &mut ns);
                            for &n in &ns {
                                if !all_names.contains(&n) {
                                    all_names.push(n);
                                }
                            }
                            decl_names.push(ns);
                        }
                        let mut needs_tdz = false;
                        for (di, d) in decls.iter().enumerate() {
                            if let Some(init_e) = &d.init {
                                let mut uninit = Vec::new();
                                for grp in &decl_names[di..] {
                                    uninit.extend(grp.iter().copied());
                                }
                                if Self::expr_may_reference_names(init_e, &uninit, self.interner) {
                                    needs_tdz = true;
                                    break;
                                }
                            }
                        }
                        if needs_tdz && !all_names.is_empty() {
                            let pairs: Vec<(Atom, u8)> = all_names
                                .into_iter()
                                .map(|n| (n, u8::from(is_const)))
                                .collect();
                            for_tdz_regs = self.predeclare_lex_tdz_names(&pairs);
                        }
                    }
                    for d in decls {
                        self.compile_var_declarator(d, *kind, is_global, is_const)?;
                    }
                    if !for_tdz_regs.is_empty() {
                        for loc in &mut self.cur_mut().locals {
                            if for_tdz_regs.contains(&loc.reg) {
                                loc.is_tdz_checked = false;
                            }
                        }
                    }
                }
                ForInit::Expr(e) => {
                    self.compile_expr_discard(e)?;
                }
            }
        }
        let header_locals_end = self.cur().locals.len();
        // ECMA-262 §14.7.4.3 CreatePerIterationEnvironment:
        // Reserve `CloseUpvalues` slots right after `init` (so closures created in `init` capture
        // the init binding, not iteration 0's mutations) and right before `update` (patched after
        // compiling `test`, `body`, AND `update` so closures created inside `update` also close!).
        let init_close_pc = if has_lex_scope {
            let init_already_cap = self.cur().locals[locals_mark..header_locals_end]
                .iter()
                .any(|l| l.captured);
            if init_already_cap {
                Some(self.cur_mut().emit(Instr::new(Op::Move, 0, 0, 0)))
            } else {
                None
            }
        } else {
            None
        };
        let loop_res = script_result.map(|_| {
            self.cur_mut().chunk.skip_jit = true;
            let lv = self.cur_mut().alloc_reg();
            let ir = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, lv, 0, 0));
            (lv, ir)
        });
        let cond_pc = self.cur().current_pc();
        let scope_depth = self.cur().scope_depth;
        let with_depth = self.cur().with_depth;
        let cslen = self.cur().completion_stack.len();
        let extra_labels = std::mem::take(&mut self.cur_mut().pending_loop_labels);
        self.cur_mut().loops.push(LoopCtx {
            label,
            extra_labels,
            continue_target: None,
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            scope_depth,
            with_depth,
            is_switch: false,
            completion_target: loop_res.map(|(lv, _)| lv),
            completion_stack_len: cslen,
        });
        let jump_exit = if let Some(test_expr) = test {
            Some(self.compile_cond_jump_false(test_expr)?)
        } else {
            None
        };
        if let Some((lv, ir)) = loop_res {
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, ir, 0, 0));
            self.cur_mut().completion_stack.push((ir, false));
            self.compile_stmt(body, Some(ir))?;
            self.cur_mut().completion_stack.pop();
            self.emit_merge_if_not_empty(lv, ir);
        } else {
            self.compile_stmt(body, None)?;
        }
        let update_pc = self.cur().current_pc();
        let upd_close_pc = if has_lex_scope {
            let need_slot = init_close_pc.is_some()
                || self.cur().locals[locals_mark..header_locals_end]
                    .iter()
                    .any(|l| l.captured)
                || update.is_some_and(Self::expr_contains_nested_fn);
            if need_slot {
                Some(self.cur_mut().emit(Instr::new(Op::Move, 0, 0, 0)))
            } else {
                None
            }
        } else {
            None
        };
        if let Some(upd) = update {
            self.compile_expr_discard(upd)?;
        }
        if has_lex_scope {
            let lowest_cap = self.cur().locals[locals_mark..header_locals_end]
                .iter()
                .filter(|l| l.captured)
                .map(|l| l.reg)
                .min();
            if let Some(from_reg) = lowest_cap {
                if let Some(pc) = init_close_pc {
                    self.cur_mut().chunk.code[pc] = Instr::new(Op::CloseUpvalues, 0, from_reg, 0);
                }
                if let Some(pc) = upd_close_pc {
                    self.cur_mut().chunk.code[pc] = Instr::new(Op::CloseUpvalues, 0, from_reg, 0);
                }
            }
        }
        self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, cond_pc as u32));
        let exit_pc = self.cur().current_pc();
        if let Some(je) = jump_exit {
            self.patch_cond_jump(je, exit_pc)?;
        }
        let lctx = self.cur_mut().loops.pop().unwrap();
        for cp in lctx.continue_patches {
            self.cur_mut().patch_jump(cp, update_pc);
        }
        for bp in lctx.break_patches {
            self.cur_mut().patch_jump(bp, exit_pc);
        }
        if let (Some(res), Some((lv, _))) = (script_result, loop_res) {
            self.cur_mut().emit(Instr::new(Op::Move, res, lv, 0));
        }
        if has_lex_scope {
            self.cur_mut().end_scope();
        }
        if let Some(df) = for_dispose {
            self.end_dispose_scope(df)?;
        }
        Ok(())
    }

    fn find_loop(&self, label: Option<Atom>, allow_switch: bool) -> Option<usize> {
        for (i, l) in self.cur().loops.iter().enumerate().rev() {
            if let Some(want) = label {
                if (l.label == Some(want) || l.extra_labels.contains(&want))
                    && (allow_switch || !l.is_switch)
                {
                    return Some(i);
                }
            } else if allow_switch || !l.is_switch {
                return Some(i);
            }
        }
        None
    }

    fn collect_binding_names(pat: &BindingPattern, out: &mut Vec<Atom>) {
        match pat {
            BindingPattern::Ident(a, _) => {
                if !out.contains(a) {
                    out.push(*a);
                }
            }
            BindingPattern::Array { elems, rest, .. } => {
                for el in elems.iter().flatten() {
                    Self::collect_binding_names(&el.pattern, out);
                }
                if let Some(r) = rest {
                    Self::collect_binding_names(r, out);
                }
            }
            BindingPattern::Object { props, rest, .. } => {
                for p in props {
                    Self::collect_binding_names(&p.pattern, out);
                }
                if let Some(r) = rest {
                    if !out.contains(r) {
                        out.push(*r);
                    }
                }
            }
        }
    }

    fn expr_may_reference_names(expr: &Expr, names: &[Atom], interner: &Interner) -> bool {
        match &expr.kind {
            ExprKind::Null
            | ExprKind::Bool(_)
            | ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::BigInt(_)
            | ExprKind::Str(_)
            | ExprKind::RegExp { .. }
            | ExprKind::This
            | ExprKind::Super
            | ExprKind::NewTarget
            | ExprKind::ImportMeta => false,
            ExprKind::Ident(a) => names.contains(a),
            ExprKind::Paren(e) | ExprKind::Unary { arg: e, .. } | ExprKind::Await(e) => {
                Self::expr_may_reference_names(e, names, interner)
            }
            ExprKind::Member { object, .. } | ExprKind::PrivateMember { object, .. } => {
                Self::expr_may_reference_names(object, names, interner)
            }
            ExprKind::PrivateIn { rhs, .. } => {
                Self::expr_may_reference_names(rhs, names, interner)
            }
            ExprKind::Index { object, index, .. } => {
                Self::expr_may_reference_names(object, names, interner)
                    || Self::expr_may_reference_names(index, names, interner)
            }
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
                Self::expr_may_reference_names(lhs, names, interner)
                    || Self::expr_may_reference_names(rhs, names, interner)
            }
            ExprKind::Conditional {
                test,
                consequent,
                alternate,
            } => {
                Self::expr_may_reference_names(test, names, interner)
                    || Self::expr_may_reference_names(consequent, names, interner)
                    || Self::expr_may_reference_names(alternate, names, interner)
            }
            ExprKind::Sequence(es) => es
                .iter()
                .any(|e| Self::expr_may_reference_names(e, names, interner)),
            ExprKind::Array(elems) => elems.iter().any(|el| match el {
                ArrayElem::Hole => false,
                ArrayElem::Expr(e) | ArrayElem::Spread(e, _) => {
                    Self::expr_may_reference_names(e, names, interner)
                }
            }),
            ExprKind::Template { exprs, .. } => exprs
                .iter()
                .any(|e| Self::expr_may_reference_names(e, names, interner)),
            ExprKind::TemplateObject { .. } => false,
            ExprKind::Call { callee, args, .. } => {
                if matches!(callee.kind, ExprKind::Ident(a) if interner.resolve(a) == "eval") {
                    return true;
                }
                Self::expr_may_reference_names(callee, names, interner)
                    || args.iter().any(|a| match a {
                        CallArg::Expr(e) | CallArg::Spread(e) => {
                            Self::expr_may_reference_names(e, names, interner)
                        }
                    })
            }
            ExprKind::New { callee, args } => {
                Self::expr_may_reference_names(callee, names, interner)
                    || args.iter().any(|a| match a {
                        CallArg::Expr(e) | CallArg::Spread(e) => {
                            Self::expr_may_reference_names(e, names, interner)
                        }
                    })
            }
            ExprKind::Yield { arg, .. } => arg
                .as_deref()
                .is_some_and(|e| Self::expr_may_reference_names(e, names, interner)),
            ExprKind::DynamicImport {
                specifier, options, ..
            } => {
                Self::expr_may_reference_names(specifier, names, interner)
                    || options
                        .as_deref()
                        .is_some_and(|e| Self::expr_may_reference_names(e, names, interner))
            }
            ExprKind::Object(props) => props.iter().any(|p| match p {
                ObjProp::KeyValue { key, value, .. } => {
                    matches!(key, PropKey::Computed(e) if Self::expr_may_reference_names(e, names, interner))
                        || Self::expr_may_reference_names(value, names, interner)
                }
                ObjProp::CoverInit { key, default, .. } => {
                    names.contains(key) || Self::expr_may_reference_names(default, names, interner)
                }
                ObjProp::Method { key, func, .. } => {
                    matches!(key, PropKey::Computed(e) if Self::expr_may_reference_names(e, names, interner))
                        || Self::func_may_reference_names(func, names, interner)
                }
                ObjProp::Spread(e, _) => Self::expr_may_reference_names(e, names, interner),
            }),
            ExprKind::FnExpr(f) | ExprKind::Arrow(f) => {
                Self::func_may_reference_names(f, names, interner)
            }
            ExprKind::ClassExpr(c) => Self::class_may_reference_names(c, names, interner),
            ExprKind::Update { arg, .. } => Self::expr_may_reference_names(arg, names, interner),
            ExprKind::Assign { lhs, rhs, .. } => {
                Self::expr_may_reference_names(lhs, names, interner)
                    || Self::expr_may_reference_names(rhs, names, interner)
            }
        }
    }

    fn compile_for_in(
        &mut self,
        label: Option<Atom>,
        lhs: &ForLhs,
        rhs: &Expr,
        body: &Stmt,
        script_result: Option<u16>,
    ) -> Result<(), CompileError> {
        let prev_floor = self.cur().temp_floor;
        self.cur_mut().begin_scope();
        let obj_reg = self.cur_mut().alloc_reg();
        self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);

        // ECMA-262 §14.7.5.6 ForIn/OfHeadEvaluation: for `let`/`const` declarations, evaluate
        // `rhs` inside a TDZ environment containing the loop's bound names so accesses or closures
        // referencing them during head evaluation throw ReferenceError! Skip emitting TDZ sentinels
        // when `rhs` statically cannot reference any bound name (keeps `for (const k in obj)` clean
        // for Wasm AOT & JIT without `Op::LoadSuperCtor`).
        let lex_decl = match lhs {
            ForLhs::VarDecl(kind @ (VarKind::Let | VarKind::Const), pat) => {
                Some((*kind == VarKind::Const, pat))
            }
            _ => None,
        };
        if let Some((is_const, pat)) = lex_decl {
            let mut head_names = Vec::new();
            Self::collect_binding_names(pat, &mut head_names);
            if !head_names.is_empty()
                && Self::expr_may_reference_names(rhs, &head_names, self.interner)
            {
                self.cur_mut().begin_scope();
                for name in head_names {
                    let reg = self.cur_mut().declare_local_kind(name, u8::from(is_const));
                    if let Some(loc) = self.cur_mut().locals.last_mut() {
                        loc.is_tdz_checked = true;
                    }
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, reg, 0, 0));
                }
                self.compile_expr_into(rhs, obj_reg)?;
                self.cur_mut().end_scope();
            } else {
                self.compile_expr_into(rhs, obj_reg)?;
            }
        } else {
            self.compile_expr_into(rhs, obj_reg)?;
        }

        let keys_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::ForInKeys, keys_reg, obj_reg, 0));
        let idx_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, idx_reg, 0));
        let len_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::GetLength, len_reg, keys_reg, 0));
        let key_reg = self.cur_mut().alloc_reg();
        let loop_res = script_result.map(|_| {
            self.cur_mut().chunk.skip_jit = true;
            let lv = self.cur_mut().alloc_reg();
            let ir = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, lv, 0, 0));
            (lv, ir)
        });
        let cmp_reg = self.cur_mut().alloc_reg();
        self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);

        let cond_pc = self.cur().current_pc();
        let iter_locals_mark = self.cur().locals.len();
        if lex_decl.is_some() {
            self.cur_mut().begin_scope();
        }
        let scope_depth = self.cur().scope_depth;
        let with_depth = self.cur().with_depth;
        let cslen = self.cur().completion_stack.len();
        let extra_labels = std::mem::take(&mut self.cur_mut().pending_loop_labels);
        self.cur_mut().loops.push(LoopCtx {
            label,
            extra_labels,
            continue_target: None,
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            scope_depth,
            with_depth,
            is_switch: false,
            completion_target: loop_res.map(|(lv, _)| lv),
            completion_stack_len: cslen,
        });

        self.cur_mut().emit(Instr::new(Op::Lt, cmp_reg, idx_reg, len_reg));
        let exit_jump = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, cmp_reg, 0));
        self.cur_mut().emit(Instr::new(Op::GetElem, key_reg, keys_reg, idx_reg));
        // ECMA-262 §14.7.5.9: skip properties deleted before being visited.
        self.cur_mut().emit(Instr::with_flags(Op::In, 1, cmp_reg, key_reg, obj_reg));
        let skip_deleted_jump = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, cmp_reg, 0));

        self.bind_for_lhs(lhs, key_reg)?;
        if let Some((lv, ir)) = loop_res {
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, ir, 0, 0));
            self.cur_mut().completion_stack.push((ir, false));
            self.compile_stmt(body, Some(ir))?;
            self.cur_mut().completion_stack.pop();
            self.emit_merge_if_not_empty(lv, ir);
        } else {
            self.compile_stmt(body, None)?;
        }

        let upd_pc = self.cur().current_pc();
        if lex_decl.is_some() {
            let lowest_cap = self.cur().locals[iter_locals_mark..]
                .iter()
                .filter(|l| l.captured)
                .map(|l| l.reg)
                .min();
            if let Some(from_reg) = lowest_cap {
                self.cur_mut().emit(Instr::new(Op::CloseUpvalues, 0, from_reg, 0));
            }
        }
        let inc_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(skip_deleted_jump, inc_pc);
        self.cur_mut().emit(Instr::new(Op::Inc, idx_reg, 0, 0));
        self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, cond_pc as u32));
        let exit_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(exit_jump, exit_pc);

        let lctx = self.cur_mut().loops.pop().unwrap();
        for cp in lctx.continue_patches { self.cur_mut().patch_jump(cp, upd_pc); }
        for bp in lctx.break_patches { self.cur_mut().patch_jump(bp, exit_pc); }
        if lex_decl.is_some() {
            self.cur_mut().end_scope();
        }
        if let (Some(res), Some((lv, _))) = (script_result, loop_res) {
            self.cur_mut().emit(Instr::new(Op::Move, res, lv, 0));
        }
        self.cur_mut().temp_floor = prev_floor;
        self.cur_mut().end_scope();
        Ok(())
    }

    fn compile_for_of(
        &mut self,
        label: Option<Atom>,
        lhs: &ForLhs,
        rhs: &Expr,
        body: &Stmt,
        is_await: bool,
        script_result: Option<u16>,
    ) -> Result<(), CompileError> {
        self.cur_mut().begin_scope();
        let iterable_reg = self.cur_mut().alloc_reg();
        // ECMA-262 §14.7.5.6 ForIn/OfHeadEvaluation: evaluate `rhs` inside a TDZ environment
        // containing `let`/`const`/`using` bound names when `rhs` may reference them!
        let lex_head = match lhs {
            ForLhs::VarDecl(
                kind @ (VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing),
                pat,
            ) => Some((!matches!(kind, VarKind::Let), pat)),
            _ => None,
        };
        if let Some((is_const, pat)) = lex_head {
            let mut head_names = Vec::new();
            Self::collect_binding_names(pat, &mut head_names);
            if !head_names.is_empty()
                && Self::expr_may_reference_names(rhs, &head_names, self.interner)
            {
                self.cur_mut().begin_scope();
                for name in head_names {
                    let reg = self.cur_mut().declare_local_kind(name, u8::from(is_const));
                    if let Some(loc) = self.cur_mut().locals.last_mut() {
                        loc.is_tdz_checked = true;
                    }
                    self.cur_mut().chunk.skip_jit = true;
                    self.cur_mut()
                        .emit(Instr::with_flags(Op::LoadSuperCtor, 5, reg, 0, 0));
                }
                self.compile_expr_into(rhs, iterable_reg)?;
                self.cur_mut().end_scope();
            } else {
                self.compile_expr_into(rhs, iterable_reg)?;
            }
        } else {
            self.compile_expr_into(rhs, iterable_reg)?;
        }
        let iter_reg = self.cur_mut().alloc_reg();
        let async_flag = u8::from(is_await);
        self.cur_mut().emit(Instr::with_flags(Op::IterInit, async_flag, iter_reg, iterable_reg, 0));
        let val_reg = self.cur_mut().alloc_reg();
        let done_reg = self.cur_mut().alloc_reg();
        // Start with `done_reg = true` so the iterator is active (`Value::FALSE`)
        // strictly while `IterNext` has yielded an item and before `IterClose`.
        self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, done_reg, 0, 0));
        let loop_res = script_result.map(|_| {
            self.cur_mut().chunk.skip_jit = true;
            let lv = self.cur_mut().alloc_reg();
            let ir = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, lv, 0, 0));
            (lv, ir)
        });

        let is_lex_decl = matches!(
            lhs,
            ForLhs::VarDecl(
                VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                _
            )
        );
        let loop_pc = self.cur().current_pc();
        let iter_locals_mark = self.cur().locals.len();
        if is_lex_decl {
            self.cur_mut().begin_scope();
        }
        let scope_depth = self.cur().scope_depth;
        let with_depth = self.cur().with_depth;
        let cslen = self.cur().completion_stack.len();
        let extra_labels = std::mem::take(&mut self.cur_mut().pending_loop_labels);
        self.cur_mut().loops.push(LoopCtx {
            label,
            extra_labels,
            continue_target: if is_lex_decl { None } else { Some(loop_pc) },
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            scope_depth,
            with_depth,
            is_switch: false,
            completion_target: loop_res.map(|(lv, _)| lv),
            completion_stack_len: cslen,
        });

        self.cur_mut().emit(Instr::with_flags(Op::IterNext, async_flag, val_reg, iter_reg, done_reg));
        let exit_jump = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));
        let region_start_pc = self.cur().current_pc() as u32;

        let close_flag = if is_await { 2 } else { 0 };
        let loop_depth = self.cur().loops.len();
        let finally_depth = self.cur().finally_stack.len();
        self.cur_mut().iter_close_stack.push(ActiveIterCtx {
            iter_reg,
            done_reg,
            close_flag,
            loop_depth,
            finally_depth,
        });
        let iter_using = match lhs {
            ForLhs::VarDecl(VarKind::Using, _) => Some(false),
            ForLhs::VarDecl(VarKind::AwaitUsing, _) => Some(true),
            _ => None,
        };
        let iter_dispose = iter_using.map(|is_async_u| self.begin_dispose_scope(is_async_u));
        self.bind_for_lhs(lhs, val_reg)?;
        if let Some((lv, ir)) = loop_res {
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, ir, 0, 0));
            self.cur_mut().completion_stack.push((ir, false));
            self.compile_stmt(body, Some(ir))?;
            self.cur_mut().completion_stack.pop();
            self.emit_merge_if_not_empty(lv, ir);
        } else {
            self.compile_stmt(body, None)?;
        }
        if let Some(df) = iter_dispose {
            self.end_dispose_scope(df)?;
        }
        self.cur_mut().iter_close_stack.pop();

        let upd_pc = self.cur().current_pc();
        if is_lex_decl {
            let lowest_cap = self.cur().locals[iter_locals_mark..]
                .iter()
                .filter(|l| l.captured)
                .map(|l| l.reg)
                .min();
            if let Some(from_reg) = lowest_cap {
                self.cur_mut().emit(Instr::new(Op::CloseUpvalues, 0, from_reg, 0));
            }
        }
        self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, loop_pc as u32));
        let break_close_pc = self.cur().current_pc();
        self.cur_mut()
            .chunk
            .iter_close_regions
            .push(crate::op::IterCloseRegion {
                start_pc: region_start_pc,
                end_pc: break_close_pc as u32,
                iter_reg,
                done_reg,
                is_async: is_await,
            });
        self.cur_mut().emit(Instr::with_flags(Op::IterClose, close_flag, 0, iter_reg, done_reg));
        let exit_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(exit_jump, exit_pc);

        let lctx = self.cur_mut().loops.pop().unwrap();
        for cp in lctx.continue_patches { self.cur_mut().patch_jump(cp, upd_pc); }
        for bp in lctx.break_patches { self.cur_mut().patch_jump(bp, break_close_pc); }
        if is_lex_decl {
            self.cur_mut().end_scope();
        }
        if let (Some(res), Some((lv, _))) = (script_result, loop_res) {
            self.cur_mut().emit(Instr::new(Op::Move, res, lv, 0));
        }
        self.cur_mut().end_scope();
        Ok(())
    }

    fn bind_for_lhs(&mut self, lhs: &ForLhs, val_reg: u16) -> Result<(), CompileError> {
        match lhs {
            ForLhs::VarDecl(kind, pat) => {
                let is_using = matches!(kind, VarKind::Using | VarKind::AwaitUsing);
                let is_const = matches!(kind, VarKind::Const | VarKind::Using | VarKind::AwaitUsing);
                let is_var = *kind == VarKind::Var;
                let is_global = !is_using && self.cur().is_script && is_var;
                self.compile_bind_pattern(pat, val_reg, is_global, is_const, is_var)?;
                if is_using {
                    if let Some(&list_reg) = self.cur().dispose_list_stack.last() {
                        let is_await_u = u16::from(*kind == VarKind::AwaitUsing);
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            25,
                            list_reg,
                            val_reg,
                            is_await_u,
                        ));
                    }
                }
                Ok(())
            }
            ForLhs::Target(expr) => self.compile_assign_target(expr, val_reg),
        }
    }

    fn compile_switch(
        &mut self,
        discriminant: &Expr,
        cases: &[SwitchCase],
        script_result: Option<u16>,
    ) -> Result<(), CompileError> {
        let disc_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(discriminant, disc_reg)?;
        let sw_res = script_result.map(|_| {
            self.cur_mut().chunk.skip_jit = true;
            let r = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, r, 0, 0));
            r
        });
        let scope_depth = self.cur().scope_depth;
        let with_depth = self.cur().with_depth;
        let cslen = self.cur().completion_stack.len();
        self.cur_mut().loops.push(LoopCtx {
            label: None,
            extra_labels: Vec::new(),
            continue_target: None,
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            scope_depth,
            with_depth,
            is_switch: true,
            completion_target: sw_res,
            completion_stack_len: cslen,
        });
        if let Some(r) = sw_res {
            self.cur_mut().completion_stack.push((r, true));
        }
        self.cur_mut().begin_scope();

        // ECMA-262 §14.12.2: All cases in a `switch` share one lexical environment; pre-declare
        // top-level `let`/`const`/`class` across all cases as TDZ so jumping directly to a later
        // case throws ReferenceError on reads/typeof of uninitialized earlier bindings!
        {
            let mut sw_lex: Vec<(Atom, u8)> = Vec::new();
            for c in cases {
                for s in &c.consequent {
                    match &s.kind {
                        StmtKind::VarDecl {
                            kind: k @ (VarKind::Let | VarKind::Const),
                            decls,
                        } => {
                            let ck = u8::from(*k == VarKind::Const);
                            for d in decls {
                                let mut ns = Vec::new();
                                Self::collect_binding_names(&d.pattern, &mut ns);
                                for n in ns {
                                    if !sw_lex.iter().any(|&(a, _)| a == n) {
                                        sw_lex.push((n, ck));
                                    }
                                }
                            }
                        }
                        StmtKind::ClassDecl(cls) => {
                            if let Some(n) = cls.name {
                                if !sw_lex.iter().any(|&(a, _)| a == n) {
                                    sw_lex.push((n, 0));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !sw_lex.is_empty() {
                self.predeclare_lex_tdz_names(&sw_lex);
            }
        }

        let mut sw_has_using = false;
        let mut sw_has_await_using = false;
        for c in cases {
            let (u, au) = stmts_using_info(&c.consequent);
            sw_has_using |= u;
            sw_has_await_using |= au;
        }
        let sw_dispose = if sw_has_using {
            let f = self.begin_dispose_scope(sw_has_await_using);
            for c in cases {
                self.predeclare_using_tdz(&c.consequent);
            }
            Some(f)
        } else {
            None
        };
        // ECMA-262 §14.12.2: Hoist block-level function declarations across all switch cases.
        for c in cases {
            self.hoist_block_functions(&c.consequent)?;
        }

        let mut case_jumps = Vec::with_capacity(cases.len());
        let mut default_idx = None;
        for (i, c) in cases.iter().enumerate() {
            if let Some(test) = &c.test {
                let test_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(test, test_reg)?;
                let eq_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::StrictEq, eq_reg, disc_reg, test_reg));
                let j = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, eq_reg, 0));
                case_jumps.push((i, j));
                self.cur_mut().free_temps_to(test_reg);
            } else {
                default_idx = Some(i);
            }
        }
        let default_jump = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));

        let mut case_pcs = vec![0usize; cases.len()];
        for (i, c) in cases.iter().enumerate() {
            case_pcs[i] = self.cur().current_pc();
            for s in &c.consequent {
                self.compile_stmt(s, sw_res)?;
            }
        }
        let cases_end_pc = self.cur().current_pc();

        for (i, j) in case_jumps {
            self.cur_mut().patch_jump(j, case_pcs[i]);
        }
        if let Some(di) = default_idx {
            self.cur_mut().patch_jump(default_jump, case_pcs[di]);
        } else {
            self.cur_mut().patch_jump(default_jump, cases_end_pc);
        }
        if let Some(df) = sw_dispose {
            self.end_dispose_scope(df)?;
        }
        self.cur_mut().end_scope();
        let exit_pc = self.cur().current_pc();
        if sw_res.is_some() {
            self.cur_mut().completion_stack.pop();
        }
        let lctx = self.cur_mut().loops.pop().unwrap();
        for bp in lctx.break_patches {
            self.cur_mut().patch_jump(bp, exit_pc);
        }
        if let (Some(res), Some(r)) = (script_result, sw_res) {
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 20, res, r, 0));
        }
        Ok(())
    }

    fn compile_try(
        &mut self,
        block: &[Stmt],
        catch: Option<&CatchClause>,
        finally: Option<&[Stmt]>,
        script_result: Option<u16>,
    ) -> Result<(), CompileError> {
        let has_finally = finally.is_some();
        // Pin `err_reg`, `ret_val_reg`, and `ret_flag_reg` in a lexical scope so
        // `free_temps_to` inside `try`/`catch`/`finally` never reclaims or clobbers them!
        self.cur_mut().begin_scope();
        let err_reg = self.cur_mut().declare_local(atoms::EMPTY, false);
        let try_res = script_result.map(|_| {
            self.cur_mut().chunk.skip_jit = true;
            let r = self.cur_mut().declare_local(atoms::EMPTY, false);
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, r, 0, 0));
            r
        });
        let (ret_val_reg, exit_kind_reg) = if has_finally {
            let rv = self.cur_mut().declare_local(atoms::EMPTY, false);
            let ek = self.cur_mut().declare_local(atoms::EMPTY, false);
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, rv, 0, 0));
            self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, ek, 0));
            let sd = self.cur().scope_depth;
            let wd = self.cur().with_depth;
            let ld = self.cur().loops.len();
            let hd = self.cur().handler_loop_depths.len();
            self.cur_mut().finally_stack.push(FinallyCtx {
                ret_val_reg: rv,
                exit_kind_reg: ek,
                exit_targets: Vec::new(),
                return_jumps: Vec::new(),
                handler_depth: hd,
                scope_depth: sd,
                with_depth: wd,
                loop_depth: ld,
            });
            (rv, ek)
        } else {
            (0, 0)
        };
        let try_body_first_reg = self.cur().max_local_end;

        let push_idx = self.cur_mut().emit(Instr::new(Op::PushHandler, err_reg, 0xFFFF, 0xFFFF));
        let try_loop_depth = self.cur().loops.len();
        self.cur_mut().handler_loop_depths.push(try_loop_depth);

        if let Some(tr) = try_res {
            self.cur_mut().completion_stack.push((tr, true));
        }
        self.cur_mut().begin_scope();
        let (blk_u, blk_au) = stmts_using_info(block);
        let blk_df = if blk_u {
            let f = self.begin_dispose_scope(blk_au);
            self.predeclare_using_tdz(block);
            Some(f)
        } else {
            None
        };
        self.predeclare_block_lex_tdz(block);
        self.hoist_block_functions(block)?;
        for s in block {
            self.compile_stmt(s, try_res)?;
        }
        if let Some(f) = blk_df {
            self.end_dispose_scope(f)?;
        }
        self.cur_mut().end_scope();

        self.cur_mut().handler_loop_depths.pop();
        self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
        let jump_after_catch = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));

        let mut catch_pc: Option<usize> = None;
        if let Some(c) = catch {
            let cur_pc = self.cur().current_pc();
            catch_pc = Some(cur_pc);
            self.cur_mut()
                .emit(Instr::new(Op::CloseUpvalues, 0, try_body_first_reg, 0));
            if has_finally {
                self.cur_mut().handler_loop_depths.push(try_loop_depth);
            }
            if let Some(tr) = try_res {
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, tr, 0, 0));
            }
            self.cur_mut().begin_scope();
            if let Some(pat) = &c.param {
                self.compile_bind_pattern(pat, err_reg, false, false, false)?;
            }
            let (c_u, c_au) = stmts_using_info(&c.body);
            let c_df = if c_u {
                let f = self.begin_dispose_scope(c_au);
                self.predeclare_using_tdz(&c.body);
                Some(f)
            } else {
                None
            };
            self.predeclare_block_lex_tdz(&c.body);
            self.hoist_block_functions(&c.body)?;
            for s in &c.body {
                self.compile_stmt(s, try_res)?;
            }
            if let Some(f) = c_df {
                self.end_dispose_scope(f)?;
            }
            self.cur_mut().end_scope();
            if has_finally {
                self.cur_mut().handler_loop_depths.pop();
                // Pop the finally-only handler pushed by unwind_local upon entering catch
                self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
            }
        }
        if try_res.is_some() {
            self.cur_mut().completion_stack.pop();
        }

        let finally_pc_usize = self.cur().current_pc();
        self.cur_mut().patch_jump(jump_after_catch, finally_pc_usize);

        let finally_pc = if let Some(fin) = finally {
            self.cur_mut()
                .emit(Instr::new(Op::CloseUpvalues, 0, try_body_first_reg, 0));
            let fctx = self.cur_mut().finally_stack.pop().unwrap();
            for rj in fctx.return_jumps {
                self.cur_mut().patch_jump(rj, finally_pc_usize);
            }
            let fin_ld = self.cur().loops.len();
            let fin_fsl = self.cur().finally_stack.len();
            self.cur_mut().in_finally_bodies.push(ActiveFinallyBody {
                loop_depth: fin_ld,
                finally_stack_len: fin_fsl,
            });
            self.cur_mut().begin_scope();
            let (f_u, f_au) = stmts_using_info(fin);
            let f_df = if f_u {
                let f = self.begin_dispose_scope(f_au);
                self.predeclare_using_tdz(fin);
                Some(f)
            } else {
                None
            };
            self.predeclare_block_lex_tdz(fin);
            self.hoist_block_functions(fin)?;
            for s in fin {
                self.compile_stmt(s, None)?;
            }
            if let Some(f) = f_df {
                self.end_dispose_scope(f)?;
            }
            self.cur_mut().end_scope();
            self.cur_mut().in_finally_bodies.pop();
            self.cur_mut().emit(Instr::new(Op::EndFinally, 0, 0, 0));

            // If we entered finally via `return`, `break`, or `continue`, complete it now!
            let skip_abrupt = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, exit_kind_reg, 0));
            // Check exit_kind_reg === 1 (return)
            let one_r = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, one_r, 1));
            let is_ret = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::StrictEq, is_ret, exit_kind_reg, one_r));
            let skip_ret = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, is_ret, 0));
            self.emit_complete_pending_return(ret_val_reg);
            let after_ret = self.cur().current_pc();
            self.cur_mut().patch_jump(skip_ret, after_ret);
            for (k, &(target_idx, is_break)) in fctx.exit_targets.iter().enumerate() {
                let kr = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, kr, (2 + k) as i32));
                let eqr = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::StrictEq, eqr, exit_kind_reg, kr));
                let skip_k = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, eqr, 0));
                self.emit_break_or_continue(target_idx, is_break);
                let after_k = self.cur().current_pc();
                self.cur_mut().patch_jump(skip_k, after_k);
                self.cur_mut().free_temps_to(kr);
            }
            self.cur_mut().free_temps_to(one_r);
            let after_abrupt = self.cur().current_pc();
            self.cur_mut().patch_jump(skip_abrupt, after_abrupt);
            Some(finally_pc_usize)
        } else {
            None
        };

        self.cur_mut().patch_handler(push_idx, catch_pc, finally_pc)?;
        if let (Some(res), Some(tr)) = (script_result, try_res) {
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 20, res, tr, 0));
        }
        self.cur_mut().end_scope();
        Ok(())
    }

    fn compile_var_declarator(
        &mut self,
        d: &VarDeclarator,
        kind: VarKind,
        is_global: bool,
        is_const: bool,
    ) -> Result<(), CompileError> {
        match &d.pattern {
            BindingPattern::Ident(name, _) => {
                if matches!(kind, VarKind::Using | VarKind::AwaitUsing) {
                    let reg = if let Some(loc) = self
                        .cur()
                        .locals
                        .iter()
                        .rev()
                        .find(|l| l.depth == self.cur().scope_depth && l.name == *name)
                    {
                        loc.reg
                    } else {
                        self.cur_mut().declare_local(*name, true)
                    };
                    let tmp = self.cur_mut().alloc_reg();
                    if let Some(init) = &d.init {
                        self.compile_expr_with_name(init, tmp, Some(*name))?;
                    } else {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, tmp, 0, 0));
                    }
                    self.cur_mut().emit(Instr::new(Op::Move, reg, tmp, 0));
                    self.cur_mut().free_temps_to(tmp);
                    if let Some(&list_reg) = self.cur().dispose_list_stack.last() {
                        let is_await_u = u16::from(kind == VarKind::AwaitUsing);
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            25,
                            list_reg,
                            reg,
                            is_await_u,
                        ));
                    }
                    return Ok(());
                }
                if kind == VarKind::Var && d.init.is_some() && self.cur().should_check_with(*name) {
                    let init = d.init.as_ref().unwrap();
                    self.cur_mut().chunk.skip_jit = true;
                    let wobj = self.cur_mut().alloc_reg();
                    let mut wr = Instr::imm_u32(Op::LoadSuperCtor, wobj, name.0);
                    wr.flags = 14;
                    self.cur_mut().emit(wr);
                    let val = self.cur_mut().alloc_reg();
                    self.compile_expr_with_name(init, val, Some(*name))?;
                    let found = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, wobj, 0));
                    let j_normal = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, found, 0));
                    let ic = self.cur_mut().add_prop_ic(*name);
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 15, wobj, val, ic));
                    let j_done = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let normal_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_normal, normal_pc);
                    if is_global {
                        self.cur_mut().emit(Instr::imm_u32(Op::DefineGlobal, val, name.0));
                    } else {
                        let reg = if let Some(idx) = self.cur().resolve_local(*name) {
                            self.cur().locals[idx].reg
                        } else {
                            self.cur_mut().declare_local(*name, false)
                        };
                        if reg != val {
                            self.cur_mut().emit(Instr::new(Op::Move, reg, val, 0));
                        }
                    }
                    let done_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_done, done_pc);
                    self.cur_mut().free_temps_to(wobj);
                    return Ok(());
                }
                if is_global {
                    let def_flag = if kind == VarKind::Var {
                        0
                    } else if is_const {
                        3
                    } else {
                        2
                    };
                    if let Some(init) = &d.init {
                        let tmp = self.cur_mut().alloc_reg();
                        self.compile_expr_with_name(init, tmp, Some(*name))?;
                        let mut ins = Instr::imm_u32(Op::DefineGlobal, tmp, name.0);
                        ins.flags = def_flag;
                        self.cur_mut().emit(ins);
                        self.cur_mut().free_temps_to(tmp);
                    } else if kind != VarKind::Var {
                        let tmp = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, tmp, 0, 0));
                        let mut ins = Instr::imm_u32(Op::DefineGlobal, tmp, name.0);
                        ins.flags = def_flag;
                        self.cur_mut().emit(ins);
                        self.cur_mut().free_temps_to(tmp);
                    } else {
                        let mut ins = Instr::imm_u32(Op::DefineGlobal, 0, name.0);
                        ins.flags = 1; // hoist: do not overwrite existing global
                        self.cur_mut().emit(ins);
                    }
                } else {
                    let (reg, is_tdz) = if kind == VarKind::Var {
                        if let Some(idx) = self.cur().resolve_local(*name) {
                            (self.cur().locals[idx].reg, false)
                        } else {
                            (self.cur_mut().declare_local(*name, false), false)
                        }
                    } else {
                        let cur_depth = self.cur().scope_depth;
                        if let Some(loc) = self
                            .cur()
                            .locals
                            .iter()
                            .rev()
                            .find(|l| l.depth == cur_depth && l.name == *name)
                        {
                            (loc.reg, loc.is_tdz_checked)
                        } else {
                            (self.cur_mut().declare_local(*name, is_const), false)
                        }
                    };
                    if let Some(init) = &d.init {
                        if is_tdz {
                            let tmp = self.cur_mut().alloc_reg();
                            self.compile_expr_with_name(init, tmp, Some(*name))?;
                            self.cur_mut().emit(Instr::new(Op::Move, reg, tmp, 0));
                            self.cur_mut().free_temps_to(tmp);
                            self.clear_local_tdz_if_linear(reg);
                        } else {
                            self.compile_expr_with_name(init, reg, Some(*name))?;
                        }
                    } else if kind != VarKind::Var {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, reg, 0, 0));
                        if is_tdz {
                            self.clear_local_tdz_if_linear(reg);
                        }
                    }
                }
            }
            pat => {
                let val_reg = self.cur_mut().alloc_reg();
                if let Some(init) = &d.init {
                    self.compile_expr_into(init, val_reg)?;
                } else {
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, val_reg, 0, 0));
                }
                self.compile_bind_pattern(pat, val_reg, is_global, is_const, kind == VarKind::Var)?;
            }
        }
        Ok(())
    }

    fn compile_bind_pattern(
        &mut self,
        pat: &BindingPattern,
        src_reg: u16,
        is_global: bool,
        is_const: bool,
        is_var: bool,
    ) -> Result<(), CompileError> {
        match pat {
            BindingPattern::Ident(name, _) => {
                if is_var && self.cur().should_check_with(*name) {
                    self.cur_mut().chunk.skip_jit = true;
                    let wobj = self.cur_mut().alloc_reg();
                    let mut wr = Instr::imm_u32(Op::LoadSuperCtor, wobj, name.0);
                    wr.flags = 14;
                    self.cur_mut().emit(wr);
                    let found = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, wobj, 0));
                    let j_normal = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, found, 0));
                    let ic = self.cur_mut().add_prop_ic(*name);
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 15, wobj, src_reg, ic));
                    let j_done = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let normal_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_normal, normal_pc);
                    if is_global {
                        self.cur_mut().emit(Instr::imm_u32(Op::DefineGlobal, src_reg, name.0));
                    } else {
                        let reg = if let Some(idx) = self.cur().resolve_local(*name) {
                            self.cur().locals[idx].reg
                        } else {
                            self.cur_mut().declare_local(*name, false)
                        };
                        if reg != src_reg {
                            self.cur_mut().emit(Instr::new(Op::Move, reg, src_reg, 0));
                        }
                    }
                    let done_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_done, done_pc);
                    self.cur_mut().free_temps_to(wobj);
                    return Ok(());
                }
                if is_global {
                    let mut ins = Instr::imm_u32(Op::DefineGlobal, src_reg, name.0);
                    if !is_var {
                        ins.flags = if is_const { 3 } else { 2 };
                    }
                    self.cur_mut().emit(ins);
                } else if is_var {
                    let reg = if let Some(idx) = self.cur().resolve_local(*name) {
                        self.cur().locals[idx].reg
                    } else {
                        self.cur_mut().declare_local(*name, false)
                    };
                    if reg != src_reg {
                        self.cur_mut().emit(Instr::new(Op::Move, reg, src_reg, 0));
                    }
                    self.clear_local_tdz_if_linear(reg);
                } else {
                    let cur_depth = self.cur().scope_depth;
                    let reg = if let Some(loc) = self
                        .cur()
                        .locals
                        .iter()
                        .rev()
                        .find(|l| l.depth == cur_depth && l.name == *name)
                    {
                        loc.reg
                    } else {
                        self.cur_mut().declare_local(*name, is_const)
                    };
                    if reg != src_reg {
                        self.cur_mut().emit(Instr::new(Op::Move, reg, src_reg, 0));
                    }
                    self.clear_local_tdz_if_linear(reg);
                }
            }
            BindingPattern::Array { elems, rest, .. } => {
                let prev_floor = self.cur().temp_floor;
                let iter_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::IterInit, iter_reg, src_reg, 0));
                let done_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 0, done_reg, 0, 0));
                let err_reg = self.cur_mut().alloc_reg();
                self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);

                let push_idx = self.cur_mut().emit(Instr::new(Op::PushHandler, err_reg, 0xFFFF, 0xFFFF));

                for elem in elems {
                    if let Some(be) = elem {
                        let elem_reg = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, elem_reg, 0, 0));
                        let skip_step = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));
                        self.cur_mut().emit(Instr::new(Op::IterNext, elem_reg, iter_reg, done_reg));
                        let after_step = self.cur().current_pc();
                        self.cur_mut().patch_jump(skip_step, after_step);
                        if let Some(def) = &be.default {
                            let inferred = match &be.pattern {
                                BindingPattern::Ident(a, _) => Some(*a),
                                _ => None,
                            };
                            self.emit_default_if_undef_named(elem_reg, def, inferred)?;
                        }
                        self.compile_bind_pattern(&be.pattern, elem_reg, is_global, is_const, is_var)?;
                    } else {
                        let skip_step = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));
                        let tmp = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::IterNext, tmp, iter_reg, done_reg));
                        self.cur_mut().free_temps_to(tmp);
                        let after_step = self.cur().current_pc();
                        self.cur_mut().patch_jump(skip_step, after_step);
                    }
                }
                if let Some(rest_pat) = rest {
                    let rest_arr = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::NewArray, rest_arr, 0, 0));
                    let skip_rest = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));
                    let loop_pc = self.cur().current_pc();
                    let next_val = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::IterNext, next_val, iter_reg, done_reg));
                    let exit = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));
                    self.cur_mut().emit(Instr::new(Op::ArrayPush, rest_arr, next_val, 0));
                    self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, loop_pc as u32));
                    let exit_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(skip_rest, exit_pc);
                    self.cur_mut().patch_jump(exit, exit_pc);
                    self.compile_bind_pattern(rest_pat, rest_arr, is_global, is_const, is_var)?;
                }

                let region_end = self.cur().current_pc() as u32;
                self.cur_mut().chunk.iter_close_regions.push(IterCloseRegion {
                    start_pc: (push_idx + 1) as u32,
                    end_pc: region_end,
                    iter_reg,
                    done_reg,
                    is_async: false,
                });
                self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
                self.cur_mut().emit(Instr::with_flags(Op::IterClose, 0, 0, iter_reg, done_reg));
                let jump_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));

                let catch_pc = self.cur().current_pc();
                self.cur_mut().patch_handler(push_idx, Some(catch_pc), None)?;
                self.cur_mut().emit(Instr::with_flags(Op::IterClose, 1, 0, iter_reg, done_reg));
                self.cur_mut().emit(Instr::new(Op::Throw, 0, err_reg, 0));

                let end_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(jump_end, end_pc);
                self.cur_mut().temp_floor = prev_floor;
            }
            BindingPattern::Object { props, rest, .. } => {
                self.cur_mut().emit(Instr::new(Op::RequireObjectCoercible, 0, src_reg, 0));
                enum BindExtractedKey {
                    Static(Atom),
                    Dynamic(u16),
                }
                let prev_floor = self.cur().temp_floor;
                let has_rest = rest.is_some();
                let mut extracted: Vec<BindExtractedKey> = Vec::new();
                for p in props {
                    let prop_reg = self.cur_mut().alloc_reg();
                    match &p.key {
                        PropKey::Ident(atom) => {
                            if has_rest {
                                extracted.push(BindExtractedKey::Static(*atom));
                            }
                            let ic = self.cur_mut().add_prop_ic(*atom);
                            self.cur_mut().emit(Instr::new(Op::GetProp, prop_reg, src_reg, ic));
                        }
                        PropKey::Str(s) => {
                            let atom = self.interner.intern(s);
                            if has_rest {
                                extracted.push(BindExtractedKey::Static(atom));
                            }
                            let ic = self.cur_mut().add_prop_ic(atom);
                            self.cur_mut().emit(Instr::new(Op::GetProp, prop_reg, src_reg, ic));
                        }
                        PropKey::Int(i) => {
                            let k = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, k, *i));
                            if has_rest {
                                extracted.push(BindExtractedKey::Dynamic(k));
                                self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);
                            }
                            self.cur_mut().emit(Instr::new(Op::GetElem, prop_reg, src_reg, k));
                        }
                        PropKey::Float(f) => {
                            let k = self.cur_mut().alloc_reg();
                            let ci = self.cur_mut().add_const(Constant::Float(*f));
                            self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
                            if has_rest {
                                extracted.push(BindExtractedKey::Dynamic(k));
                                self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);
                            }
                            self.cur_mut().emit(Instr::new(Op::GetElem, prop_reg, src_reg, k));
                        }
                        PropKey::Computed(e) => {
                            let k = self.cur_mut().alloc_reg();
                            self.compile_expr_into(e, k)?;
                            if has_rest {
                                self.cur_mut().chunk.skip_jit = true;
                                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 21, k, k, 0));
                                extracted.push(BindExtractedKey::Dynamic(k));
                                self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);
                            }
                            self.cur_mut().emit(Instr::new(Op::GetElem, prop_reg, src_reg, k));
                        }
                        PropKey::Private(_) => {
                            self.cur_mut().temp_floor = prev_floor;
                            return Err(CompileError::new(
                                "Private identifier cannot be used in destructuring pattern",
                                self.cur().current_span,
                            ));
                        }
                    }
                    if let Some(def) = &p.default {
                        let inferred = match &p.pattern {
                            BindingPattern::Ident(a, _) => Some(*a),
                            _ => None,
                        };
                        self.emit_default_if_undef_named(prop_reg, def, inferred)?;
                    }
                    self.compile_bind_pattern(&p.pattern, prop_reg, is_global, is_const, is_var)?;
                }
                if let Some(rest_name) = rest {
                    let rest_obj = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::NewObject, rest_obj, 0, 0));
                    if extracted.is_empty() {
                        self.cur_mut().emit(Instr::new(Op::ObjectSpread, rest_obj, src_reg, 0));
                    } else {
                        let excl_arr = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::NewArray, excl_arr, 0, 0));
                        for ek in extracted {
                            match ek {
                                BindExtractedKey::Static(atom) => {
                                    let ks: Box<str> = self.interner.resolve(atom).into();
                                    let tmp = self.cur_mut().alloc_reg();
                                    let ci = self.cur_mut().add_const(Constant::Str(ks));
                                    self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, tmp, ci));
                                    self.cur_mut().emit(Instr::new(Op::ArrayPush, excl_arr, tmp, 0));
                                    self.cur_mut().free_temps_to(tmp);
                                }
                                BindExtractedKey::Dynamic(k) => {
                                    self.cur_mut().emit(Instr::new(Op::ArrayPush, excl_arr, k, 0));
                                }
                            }
                        }
                        self.cur_mut().chunk.skip_jit = true;
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            33,
                            rest_obj,
                            src_reg,
                            excl_arr,
                        ));
                    }
                    self.compile_bind_pattern(
                        &BindingPattern::Ident(*rest_name, Span::default()),
                        rest_obj,
                        is_global,
                        is_const,
                        is_var,
                    )?;
                }
                self.cur_mut().temp_floor = prev_floor;
            }
        }
        Ok(())
    }

    /// Fused conditional jump-if-false for hot loops (`i < n`, `a === b`, etc.).
    fn compile_cond_jump_false(&mut self, expr: &Expr) -> Result<(usize, bool), CompileError> {
        let saved = self.cur().next_reg;
        // Avoid 16-bit fused compare-and-jump targets once a function approaches 65,535 instructions.
        if self.cur().current_pc() < 60_000 {
            if let ExprKind::Binary { op, lhs, rhs } = &expr.kind {
                let fused = match op {
                    BinaryOp::Lt => Some(Op::LtJumpFalse),
                    BinaryOp::Lte => Some(Op::LteJumpFalse),
                    BinaryOp::Gt => Some(Op::GtJumpFalse),
                    BinaryOp::Gte => Some(Op::GteJumpFalse),
                    BinaryOp::StrictEq => Some(Op::StrictEqJumpFalse),
                    BinaryOp::StrictNeq => Some(Op::StrictNeqJumpFalse),
                    _ => None,
                };
                if let Some(fused_op) = fused {
                    let latch_lhs = !self.expr_cannot_mutate_locals(rhs);
                    let l_reg = self.compile_expr_ref_latched(lhs, latch_lhs)?;
                    let r_reg = self.compile_expr_ref(rhs)?;
                    let idx = self.cur_mut().emit(Instr::new(fused_op, l_reg, r_reg, 0));
                    self.cur_mut().free_temps_to(saved);
                    return Ok((idx, true));
                }
            }
        }
        let cond_reg = self.compile_expr_ref(expr)?;
        let idx = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, cond_reg, 0));
        self.cur_mut().free_temps_to(saved);
        Ok((idx, false))
    }

    fn patch_cond_jump(&mut self, (idx, is_fused): (usize, bool), target: usize) -> Result<(), CompileError> {
        if is_fused {
            if target > u16::MAX as usize {
                return Err(CompileError::new(
                    "Branch target exceeded 16-bit fused jump limit",
                    self.cur().current_span,
                )
                .with_code(codes::E5002_BYTECODE_LIMIT)
                .with_hint("Split this large function into smaller helper functions."));
            }
            self.cur_mut().chunk.code[idx].b = target as u16;
        } else {
            self.cur_mut().patch_jump(idx, target);
        }
        Ok(())
    }

    /// Returns true if `reg` holds an active local variable (parameter or `let`/`var`/`const`
    /// binding) that may still be read while compiling subexpressions targeting `dst`.
    #[inline]
    fn is_local_reg(&self, reg: u16) -> bool {
        reg < self.cur().max_local_end && self.cur().locals.iter().any(|l| l.reg == reg)
    }

    /// True when evaluating `expr` is guaranteed not to mutate any local variable
    /// (literals, non-with/non-TDZ locals, `this`, function/arrow literals).
    fn expr_cannot_mutate_locals(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Null
            | ExprKind::Bool(_)
            | ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::BigInt(_)
            | ExprKind::Str(_)
            | ExprKind::RegExp { .. }
            | ExprKind::This
            | ExprKind::FnExpr(_)
            | ExprKind::Arrow(_) => true,
            ExprKind::Ident(a) => {
                !self.cur().should_check_with(*a)
                    && self
                        .cur()
                        .resolve_local(*a)
                        .is_some_and(|idx| !self.cur().locals[idx].is_tdz_checked)
            }
            ExprKind::Paren(inner) => self.expr_cannot_mutate_locals(inner),
            ExprKind::Unary { op: UnaryOp::Void, arg } => self.expr_cannot_mutate_locals(arg),
            ExprKind::Unary { op: UnaryOp::Typeof, arg } => {
                if let ExprKind::Ident(a) = arg.kind {
                    !self.cur().should_check_with(a)
                        && self
                            .cur()
                            .resolve_local(a)
                            .is_some_and(|idx| !self.cur().locals[idx].is_tdz_checked)
                } else {
                    self.expr_cannot_mutate_locals(arg)
                }
            }
            _ => false,
        }
    }

    /// Compile an expression returning its register without copying if it's already a local!
    fn compile_expr_ref(&mut self, expr: &Expr) -> Result<u16, CompileError> {
        if let ExprKind::Ident(atom) = expr.kind {
            if !self.cur().should_check_with(atom) {
                if let Some(loc_idx) = self.cur().resolve_local(atom) {
                    let loc = self.cur().locals[loc_idx];
                    if !loc.is_tdz_checked {
                        return Ok(loc.reg);
                    }
                }
            }
        }
        let dst = self.cur_mut().alloc_reg();
        self.compile_expr_into(expr, dst)?;
        Ok(dst)
    }

    /// Compile `expr`, copying out of a local register into a fresh temp when
    /// `may_be_mutated_later` is true so later subexpressions cannot overwrite it.
    fn compile_expr_ref_latched(
        &mut self,
        expr: &Expr,
        may_be_mutated_later: bool,
    ) -> Result<u16, CompileError> {
        let r = self.compile_expr_ref(expr)?;
        if may_be_mutated_later && self.is_local_reg(r) {
            let tmp = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::Move, tmp, r, 0));
            Ok(tmp)
        } else {
            Ok(r)
        }
    }

    fn compile_expr_with_name(
        &mut self,
        expr: &Expr,
        dst: u16,
        inferred_name: Option<Atom>,
    ) -> Result<(), CompileError> {
        if let Some(name) = inferred_name {
            let mut cur = expr;
            while let ExprKind::Paren(inner) = &cur.kind {
                cur = inner;
            }
            match &cur.kind {
                ExprKind::FnExpr(func) | ExprKind::Arrow(func) if func.name.is_none() => {
                    let ci = self.compile_function_full(func, false, Some(name))?;
                    self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, dst, ci));
                    return Ok(());
                }
                ExprKind::ClassExpr(cls) if cls.name.is_none() => {
                    return self.compile_class_with_name(cls, dst, Some(name));
                }
                _ => {}
            }
        }
        self.compile_expr_into(expr, dst)
    }

    fn compile_expr_into(&mut self, expr: &Expr, dst: u16) -> Result<(), CompileError> {
        let prev_span = self.cur().current_span;
        if expr.span.is_valid() {
            self.cur_mut().current_span = expr.span;
        }
        let res = self.compile_expr_into_inner(expr, dst);
        self.cur_mut().current_span = prev_span;
        res
    }

    fn compile_expr_into_inner(&mut self, expr: &Expr, dst: u16) -> Result<(), CompileError> {
        let saved = self.cur().next_reg;
        match &expr.kind {
            ExprKind::Null => {
                self.cur_mut().emit(Instr::new(Op::LoadNull, dst, 0, 0));
            }
            ExprKind::Bool(b) => {
                self.cur_mut().emit(Instr::with_flags(Op::LoadBool, u8::from(*b), dst, 0, 0));
            }
            ExprKind::Int(i) => {
                self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, dst, *i));
            }
            ExprKind::Float(f) => {
                let ci = self.cur_mut().add_const(Constant::Float(*f));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, dst, ci));
            }
            ExprKind::BigInt(dec) => {
                let ci = self.cur_mut().add_const(Constant::BigInt(dec.clone()));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, dst, ci));
            }
            ExprKind::Str(s) => {
                let ci = self.cur_mut().add_const(Constant::Str(s.clone()));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, dst, ci));
            }
            ExprKind::RegExp { pattern, flags } => {
                let ci = self.cur_mut().add_const(Constant::RegExp(pattern.clone(), flags.clone()));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, dst, ci));
            }
            ExprKind::This => {
                self.emit_load_this(dst);
            }
            ExprKind::Super => {
                self.emit_load_super_proto(dst);
            }
            ExprKind::NewTarget => {
                if self.cur().chunk.is_arrow {
                    let nt_atom = self.interner.intern("\x01new_target");
                    let fn_idx = self.stack.len() - 1;
                    if let Some(uv) = self.resolve_upvalue(fn_idx, nt_atom) {
                        self.cur_mut().emit(Instr::new(Op::GetUpvalue, dst, uv, 0));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                    }
                } else {
                    self.cur_mut().chunk.skip_jit = true;
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 1, dst, 0, 0));
                }
            }
            ExprKind::Paren(inner) => {
                self.compile_expr_into(inner, dst)?;
            }
            ExprKind::Ident(atom) => {
                let with_done = if self.cur().should_check_with(*atom) {
                    self.cur_mut().chunk.skip_jit = true;
                    let mut wr = Instr::imm_u32(Op::LoadSuperCtor, dst, atom.0);
                    wr.flags = 12;
                    self.cur_mut().emit(wr);
                    let found = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, dst, 0));
                    let j_done = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, found, 0));
                    self.cur_mut().free_temps_to(found);
                    Some(j_done)
                } else {
                    None
                };
                if let Some(loc_idx) = self.cur().resolve_local(*atom) {
                    let loc = self.cur().locals[loc_idx];
                    if loc.is_tdz_checked {
                        self.cur_mut().chunk.skip_jit = true;
                        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, dst, loc.reg, 0));
                    } else if loc.reg != dst {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, loc.reg, 0));
                    }
                } else {
                    let fn_idx = self.stack.len() - 1;
                    if let Some((uv, _, is_tdz)) = self.resolve_upvalue_meta(fn_idx, *atom) {
                        self.cur_mut().emit(Instr::new(Op::GetUpvalue, dst, uv, 0));
                        if is_tdz {
                            self.cur_mut().chunk.skip_jit = true;
                            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, dst, dst, 0));
                        }
                    } else if *atom == atoms::UNDEFINED {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                    } else {
                        self.cur_mut().emit(Instr::imm_u32(Op::GetGlobal, dst, atom.0));
                    }
                }
                if let Some(j_done) = with_done {
                    let done_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_done, done_pc);
                }
            }
            ExprKind::Template { quasis, exprs } => {
                let count = quasis.len() + exprs.len();
                let base = self.cur_mut().alloc_regs(count as u16);
                let mut slot = base;
                for (i, q) in quasis.iter().enumerate() {
                    let ci = self.cur_mut().add_const(Constant::Str(q.clone()));
                    self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, slot, ci));
                    slot += 1;
                    if i < exprs.len() {
                        self.compile_expr_into(&exprs[i], slot)?;
                        // ECMA-262 §13.2.8.6: ToString(exprs[i]) runs BEFORE evaluating exprs[i + 1].
                        if i + 1 < exprs.len()
                            && !matches!(
                                exprs[i].kind,
                                ExprKind::Str(_)
                                    | ExprKind::Int(_)
                                    | ExprKind::Float(_)
                                    | ExprKind::Bool(_)
                                    | ExprKind::Null
                            )
                        {
                            self.cur_mut().emit(Instr::new(Op::ConcatStr, slot, slot, 1));
                        }
                        slot += 1;
                    }
                }
                self.cur_mut().emit(Instr::new(Op::ConcatStr, dst, base, count as u16));
            }
            ExprKind::TemplateObject { cooked, raw } => {
                let site_idx = self.cur().chunk.template_sites.len() as u16;
                self.cur_mut().chunk.template_sites.push((
                    cooked.clone().into_boxed_slice(),
                    raw.clone().into_boxed_slice(),
                ));
                self.cur_mut().chunk.skip_jit = true;
                self.cur_mut()
                    .emit(Instr::with_flags(Op::LoadSuperCtor, 31, dst, site_idx, 0));
            }
            ExprKind::Array(elems) => {
                let has_spread_or_hole = elems.iter().any(|e| !matches!(e, ArrayElem::Expr(_)));
                if !has_spread_or_hole && elems.len() <= 255 {
                    let base = self.cur_mut().alloc_regs(elems.len() as u16);
                    for (i, e) in elems.iter().enumerate() {
                        if let ArrayElem::Expr(ex) = e {
                            self.compile_expr_into(ex, base + i as u16)?;
                        }
                    }
                    self.cur_mut().emit(Instr::new(Op::NewArray, dst, base, elems.len() as u16));
                } else {
                    // Guard against clobbering `dst` when it is a live local read inside an
                    // element or spread expression (e.g. `arr = [...arr, x]`).
                    let out = if self.is_local_reg(dst) {
                        self.cur_mut().alloc_reg()
                    } else {
                        dst
                    };
                    self.cur_mut().emit(Instr::new(Op::NewArray, out, 0, 0));
                    for e in elems {
                        match e {
                            ArrayElem::Hole => {
                                let u = self.cur_mut().alloc_reg();
                                self.cur_mut().chunk.skip_jit = true;
                                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, u, 0, 0));
                                self.cur_mut().emit(Instr::new(Op::ArrayPush, out, u, 0));
                                self.cur_mut().free_temps_to(u);
                            }
                            ArrayElem::Expr(ex) => {
                                let v = self.compile_expr_ref(ex)?;
                                self.cur_mut().emit(Instr::new(Op::ArrayPush, out, v, 0));
                            }
                            ArrayElem::Spread(ex, _) => {
                                let v = self.compile_expr_ref(ex)?;
                                self.cur_mut().emit(Instr::new(Op::ArraySpread, out, v, 0));
                            }
                        }
                    }
                    if out != dst {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
                    }
                }
            }
            ExprKind::Object(props) => {
                // Reject CoverInitializedName `{ x = default }` outside destructuring assignment
                // and duplicate explicit `__proto__: val` properties in object literals.
                let mut proto_kv_count = 0u32;
                for p in props {
                    match p {
                        ObjProp::CoverInit { span, .. } => {
                            return Err(CompileError::new(
                                "Invalid shorthand property initializer",
                                *span,
                            ));
                        }
                        ObjProp::KeyValue { key, shorthand, .. } if !*shorthand => {
                            let is_proto = match key {
                                PropKey::Ident(a) => *a == atoms::PROTO,
                                PropKey::Str(s) => &**s == "__proto__",
                                _ => false,
                            };
                            if is_proto {
                                proto_kv_count += 1;
                                if proto_kv_count > 1 {
                                    return Err(CompileError::new(
                                        "Duplicate __proto__ fields are not allowed in object literals",
                                        expr.span,
                                    ));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // Fast path: static-key plain object literal -> single shape-cached allocation!
                let all_static_kv = !props.is_empty()
                    && props.len() <= 64
                    && proto_kv_count == 0
                    && props.iter().all(|p| {
                        matches!(
                            p,
                            ObjProp::KeyValue {
                                key: PropKey::Ident(_) | PropKey::Str(_),
                                ..
                            }
                        )
                    });
                if all_static_kv {
                    let prev_floor = self.cur().temp_floor;
                    let mut keys = Vec::with_capacity(props.len());
                    let base = self.cur_mut().alloc_regs(props.len() as u16);
                    self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);
                    let mut has_dup = false;
                    for (i, p) in props.iter().enumerate() {
                        if let ObjProp::KeyValue { key, value, .. } = p {
                            let atom = match key {
                                PropKey::Ident(a) => *a,
                                PropKey::Str(s) => self.interner.intern(s),
                                _ => unreachable!(),
                            };
                            if keys.contains(&atom) {
                                has_dup = true;
                            }
                            keys.push(atom);
                            let inferred = if atom == atoms::PROTO { None } else { Some(atom) };
                            self.compile_expr_with_name(value, base + i as u16, inferred)?;
                        }
                    }
                    self.cur_mut().temp_floor = prev_floor;
                    if !has_dup {
                        let site_idx = self.cur().chunk.obj_site_keys.len() as u16;
                        self.cur_mut()
                            .chunk
                            .obj_site_keys
                            .push(keys.into_boxed_slice());
                        self.cur_mut().emit(Instr::with_flags(
                            Op::NewObjectLiteral,
                            props.len() as u8,
                            dst,
                            site_idx,
                            base,
                        ));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::NewObject, dst, 0, 0));
                        for (i, (p, atom)) in props.iter().zip(keys.into_iter()).enumerate() {
                            let is_proto_setter = matches!(
                                p,
                                ObjProp::KeyValue { shorthand: false, .. }
                            ) && atom == atoms::PROTO;
                            let ic = self.cur_mut().add_prop_ic(atom);
                            if is_proto_setter {
                                self.cur_mut().chunk.skip_jit = true;
                                self.cur_mut().emit(Instr::with_flags(
                                    Op::LoadSuperCtor,
                                    41,
                                    dst,
                                    base + i as u16,
                                    0,
                                ));
                            } else {
                                self.cur_mut().emit(Instr::new(Op::DefineProp, dst, base + i as u16, ic));
                            }
                        }
                    }
                } else {
                    // Guard against clobbering `dst` when it is a live local read inside a
                    // spread, computed key, or property value (e.g. `args = { ...args, k: v }`).
                    let prev_floor = self.cur().temp_floor;
                    let out = if self.is_local_reg(dst) {
                        self.cur_mut().alloc_reg()
                    } else {
                        dst
                    };
                    self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);
                    self.cur_mut().emit(Instr::new(Op::NewObject, out, 0, 0));
                    for p in props {
                        match p {
                            ObjProp::KeyValue { key, value, shorthand } => {
                                if let PropKey::Computed(key_expr) = key {
                                    // ECMA-262 §13.2.5.5: Evaluate computed key AND ToPropertyKey BEFORE property value!
                                    let k = self.cur_mut().alloc_reg();
                                    self.compile_expr_into(key_expr, k)?;
                                    self.cur_mut().emit(Instr::with_flags(
                                        Op::LoadSuperCtor,
                                        21,
                                        k,
                                        k,
                                        0,
                                    ));
                                    let v = self.compile_expr_ref(value)?;
                                    let flags = if expr_is_anon_fn_def(value) { 16 } else { 0 };
                                    self.cur_mut().emit(Instr::with_flags(
                                        Op::DefineComputedProp,
                                        flags,
                                        out,
                                        k,
                                        v,
                                    ));
                                } else {
                                    let is_proto_setter = !*shorthand
                                        && match key {
                                            PropKey::Ident(a) => *a == atoms::PROTO,
                                            PropKey::Str(s) => &**s == "__proto__",
                                            _ => false,
                                        };
                                    let inferred = match key {
                                        PropKey::Ident(a) if *a != atoms::PROTO => Some(*a),
                                        PropKey::Str(s) if &**s != "__proto__" => {
                                            Some(self.interner.intern(s))
                                        }
                                        _ => None,
                                    };
                                    let v = if let Some(name) = inferred {
                                        let r = self.cur_mut().alloc_reg();
                                        self.compile_expr_with_name(value, r, Some(name))?;
                                        r
                                    } else {
                                        self.compile_expr_ref(value)?
                                    };
                                    if is_proto_setter {
                                        self.cur_mut().chunk.skip_jit = true;
                                        self.cur_mut().emit(Instr::with_flags(
                                            Op::LoadSuperCtor,
                                            41,
                                            out,
                                            v,
                                            0,
                                        ));
                                    } else {
                                        self.emit_define_prop(
                                            out,
                                            key,
                                            v,
                                            expr_is_anon_fn_def(value),
                                        )?;
                                    }
                                }
                            }
                            ObjProp::CoverInit { span, .. } => {
                                self.cur_mut().temp_floor = prev_floor;
                                return Err(CompileError::new(
                                    "Invalid shorthand property initializer",
                                    *span,
                                ));
                            }
                            ObjProp::Method { key, func, kind } => {
                                let ci = self.compile_function_ex(func, !func.is_generator)?;
                                let f = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, f, ci));
                                let kind_bits: u8 = match kind {
                                    MethodKind::Method => 0,
                                    MethodKind::Getter => 1,
                                    MethodKind::Setter => 2,
                                };
                                if let Some(a) = self.prop_key_static_atom(key) {
                                    let ic = self.cur_mut().add_prop_ic(a);
                                    self.cur_mut().emit(Instr::with_flags(
                                        Op::DefineMethod,
                                        kind_bits,
                                        out,
                                        f,
                                        ic,
                                    ));
                                } else {
                                    let k = self.compile_prop_key_to_reg(key)?;
                                    self.cur_mut().emit(Instr::with_flags(
                                        Op::DefineComputedProp,
                                        kind_bits | 8,
                                        out,
                                        k,
                                        f,
                                    ));
                                }
                            }
                            ObjProp::Spread(ex, _) => {
                                let s = self.compile_expr_ref(ex)?;
                                self.cur_mut().emit(Instr::new(Op::ObjectSpread, out, s, 0));
                            }
                        }
                    }
                    self.cur_mut().temp_floor = prev_floor;
                    if out != dst {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
                    }
                }
            }
            ExprKind::FnExpr(func) => {
                let ci = self.compile_function_opts(
                    func,
                    FnCompileOpts {
                        bind_self_name: func.name.is_some(),
                        ..FnCompileOpts::default()
                    },
                )?;
                self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, dst, ci));
            }
            ExprKind::Arrow(func) => {
                let ci = self.compile_function(func)?;
                self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, dst, ci));
            }
            ExprKind::ClassExpr(cls) => {
                self.compile_class(cls, dst)?;
            }
            ExprKind::Unary { op, arg } => match op {
                UnaryOp::Void => {
                    let is_pure_lit = matches!(
                        arg.kind,
                        ExprKind::Int(_)
                            | ExprKind::Float(_)
                            | ExprKind::Str(_)
                            | ExprKind::Bool(_)
                            | ExprKind::Null
                            | ExprKind::BigInt(_)
                    );
                    if !is_pure_lit {
                        let t = self.cur_mut().alloc_reg();
                        self.compile_expr_into(arg, t)?;
                    }
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                }
                UnaryOp::Typeof => {
                    let mut inner_arg: &Expr = arg;
                    while let ExprKind::Paren(p) = &inner_arg.kind {
                        inner_arg = p;
                    }
                    if let ExprKind::Ident(atom) = inner_arg.kind {
                        let with_done = if self.cur().should_check_with(atom) {
                            self.cur_mut().chunk.skip_jit = true;
                            let wt = self.cur_mut().alloc_reg();
                            let mut wr = Instr::imm_u32(Op::LoadSuperCtor, wt, atom.0);
                            wr.flags = 12;
                            self.cur_mut().emit(wr);
                            let found = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, wt, 0));
                            let j_fallback = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, found, 0));
                            self.cur_mut().emit(Instr::new(Op::Typeof, dst, wt, 0));
                            let j_done = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                            let fb_pc = self.cur().current_pc();
                            self.cur_mut().patch_jump(j_fallback, fb_pc);
                            self.cur_mut().free_temps_to(wt);
                            Some(j_done)
                        } else {
                            None
                        };
                        if let Some(loc_idx) = self.cur().resolve_local(atom) {
                            let loc = self.cur().locals[loc_idx];
                            if loc.is_tdz_checked {
                                let t = self.cur_mut().alloc_reg();
                                self.cur_mut().chunk.skip_jit = true;
                                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, t, loc.reg, 0));
                                self.cur_mut().emit(Instr::new(Op::Typeof, dst, t, 0));
                            } else {
                                self.cur_mut().emit(Instr::new(Op::Typeof, dst, loc.reg, 0));
                            }
                        } else {
                            let fn_idx = self.stack.len() - 1;
                            if let Some((uv, _, is_tdz)) = self.resolve_upvalue_meta(fn_idx, atom) {
                                let t = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::new(Op::GetUpvalue, t, uv, 0));
                                if is_tdz {
                                    self.cur_mut().chunk.skip_jit = true;
                                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, t, t, 0));
                                }
                                self.cur_mut().emit(Instr::new(Op::Typeof, dst, t, 0));
                            } else {
                                self.cur_mut().emit(Instr::imm_u32(Op::TypeofGlobal, dst, atom.0));
                            }
                        }
                        if let Some(j_done) = with_done {
                            let done_pc = self.cur().current_pc();
                            self.cur_mut().patch_jump(j_done, done_pc);
                        }
                    } else {
                        let src = self.compile_expr_ref(arg)?;
                        self.cur_mut().emit(Instr::new(Op::Typeof, dst, src, 0));
                    }
                }
                UnaryOp::Delete => {
                    let mut inner_arg: &Expr = arg;
                    while let ExprKind::Paren(p) = &inner_arg.kind {
                        inner_arg = p;
                    }
                    if is_optional_chain(inner_arg) {
                        match &inner_arg.kind {
                            ExprKind::PrivateMember { .. } => {
                                return Err(CompileError::new(
                                    "Private fields can not be deleted",
                                    expr.span,
                                ));
                            }
                            ExprKind::Member { object, prop, optional } => {
                                let mut short_jumps = Vec::new();
                                let obj_reg = self.cur_mut().alloc_reg();
                                if is_optional_chain(object) {
                                    self.compile_opt_step(object, obj_reg, &mut short_jumps)?;
                                } else {
                                    self.compile_expr_into(object, obj_reg)?;
                                }
                                if *optional {
                                    short_jumps.push(
                                        self.cur_mut()
                                            .emit(Instr::imm_u32(Op::JumpIfNullish, obj_reg, 0)),
                                    );
                                }
                                let ic = self.cur_mut().add_prop_ic(*prop);
                                self.cur_mut().emit(Instr::new(Op::DeleteProp, dst, obj_reg, ic));
                                let j_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                                let null_pc = self.cur().current_pc();
                                for j in short_jumps {
                                    self.cur_mut().patch_jump(j, null_pc);
                                }
                                self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, dst, 0, 0));
                                let end_pc = self.cur().current_pc();
                                self.cur_mut().patch_jump(j_end, end_pc);
                            }
                            ExprKind::Index { object, index, optional } => {
                                let mut short_jumps = Vec::new();
                                let obj_reg = self.cur_mut().alloc_reg();
                                if is_optional_chain(object) {
                                    self.compile_opt_step(object, obj_reg, &mut short_jumps)?;
                                } else {
                                    self.compile_expr_into(object, obj_reg)?;
                                }
                                if *optional {
                                    short_jumps.push(
                                        self.cur_mut()
                                            .emit(Instr::imm_u32(Op::JumpIfNullish, obj_reg, 0)),
                                    );
                                }
                                let k = self.compile_expr_ref(index)?;
                                self.cur_mut().emit(Instr::new(Op::DeleteElem, dst, obj_reg, k));
                                let j_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                                let null_pc = self.cur().current_pc();
                                for j in short_jumps {
                                    self.cur_mut().patch_jump(j, null_pc);
                                }
                                self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, dst, 0, 0));
                                let end_pc = self.cur().current_pc();
                                self.cur_mut().patch_jump(j_end, end_pc);
                            }
                            _ => {
                                let tmp = self.cur_mut().alloc_reg();
                                self.compile_optional_chain(inner_arg, tmp)?;
                                self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, dst, 0, 0));
                            }
                        }
                    } else {
                    match &inner_arg.kind {
                        ExprKind::PrivateMember { .. } => {
                            return Err(CompileError::new(
                                "Private fields can not be deleted",
                                expr.span,
                            ));
                        }
                        ExprKind::Member { object, prop, .. } => {
                            if matches!(object.kind, ExprKind::Super) {
                                self.cur_mut().chunk.skip_jit = true;
                                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 19, 0, 0, 0));
                            } else {
                                let o = self.compile_expr_ref(object)?;
                                let ic = self.cur_mut().add_prop_ic(*prop);
                                self.cur_mut().emit(Instr::new(Op::DeleteProp, dst, o, ic));
                            }
                        }
                        ExprKind::Index { object, index, .. } => {
                            if matches!(object.kind, ExprKind::Super) {
                                let _k = self.compile_expr_ref(index)?;
                                self.cur_mut().chunk.skip_jit = true;
                                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 19, 0, 0, 0));
                            } else {
                                let o = self.compile_expr_ref(object)?;
                                let k = self.compile_expr_ref(index)?;
                                self.cur_mut().emit(Instr::new(Op::DeleteElem, dst, o, k));
                            }
                        }
                        ExprKind::Ident(atom) => {
                            let with_done = if self.cur().should_check_with(*atom) {
                                self.cur_mut().chunk.skip_jit = true;
                                let mut wd = Instr::imm_u32(Op::LoadSuperCtor, dst, atom.0);
                                wd.flags = 17;
                                self.cur_mut().emit(wd);
                                let found = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, dst, 0));
                                let j_done = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, found, 0));
                                self.cur_mut().free_temps_to(found);
                                Some(j_done)
                            } else {
                                None
                            };
                            let fn_idx = self.stack.len() - 1;
                            if self.cur().resolve_local(*atom).is_some()
                                || self.resolve_upvalue(fn_idx, *atom).is_some()
                            {
                                self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 0, dst, 0, 0));
                            } else {
                                self.cur_mut().chunk.skip_jit = true;
                                let mut dg = Instr::imm_u32(Op::LoadSuperCtor, dst, atom.0);
                                dg.flags = 18;
                                self.cur_mut().emit(dg);
                            }
                            if let Some(j_done) = with_done {
                                let done_pc = self.cur().current_pc();
                                self.cur_mut().patch_jump(j_done, done_pc);
                            }
                        }
                        _ => {
                            let t = self.cur_mut().alloc_reg();
                            self.compile_expr_into(arg, t)?;
                            self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, dst, 0, 0));
                        }
                    }
                    }
                }
                UnaryOp::Neg => {
                    // Constant fold negative literals `-1`
                    if let ExprKind::Int(i) = arg.kind {
                        if let Some(neg) = i.checked_neg() {
                            if neg != 0 {
                                self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, dst, neg));
                                self.cur_mut().free_temps_to(saved);
                                return Ok(());
                            }
                        }
                    }
                    let src = self.compile_expr_ref(arg)?;
                    self.cur_mut().emit(Instr::new(Op::Neg, dst, src, 0));
                }
                UnaryOp::Plus => {
                    let src = self.compile_expr_ref(arg)?;
                    self.cur_mut().emit(Instr::new(Op::ToNumber, dst, src, 0));
                }
                UnaryOp::Not => {
                    match &arg.kind {
                        ExprKind::Int(n) => {
                            self.cur_mut().emit(Instr::with_flags(
                                Op::LoadBool,
                                u8::from(*n == 0),
                                dst,
                                0,
                                0,
                            ));
                            self.cur_mut().free_temps_to(saved);
                            return Ok(());
                        }
                        ExprKind::Bool(b) => {
                            self.cur_mut().emit(Instr::with_flags(
                                Op::LoadBool,
                                u8::from(!*b),
                                dst,
                                0,
                                0,
                            ));
                            self.cur_mut().free_temps_to(saved);
                            return Ok(());
                        }
                        ExprKind::Null => {
                            self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, dst, 0, 0));
                            self.cur_mut().free_temps_to(saved);
                            return Ok(());
                        }
                        ExprKind::Str(s) => {
                            self.cur_mut().emit(Instr::with_flags(
                                Op::LoadBool,
                                u8::from(s.is_empty()),
                                dst,
                                0,
                                0,
                            ));
                            self.cur_mut().free_temps_to(saved);
                            return Ok(());
                        }
                        _ => {}
                    }
                    let src = self.compile_expr_ref(arg)?;
                    self.cur_mut().emit(Instr::new(Op::Not, dst, src, 0));
                }
                UnaryOp::BitNot => {
                    if let ExprKind::Int(n) = arg.kind {
                        self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, dst, !n));
                        self.cur_mut().free_temps_to(saved);
                        return Ok(());
                    }
                    let src = self.compile_expr_ref(arg)?;
                    self.cur_mut().emit(Instr::new(Op::BitNot, dst, src, 0));
                }
            },
            ExprKind::Update { op, prefix, arg } => {
                self.compile_update(*op, *prefix, arg, dst)?;
            }
            ExprKind::Binary { op, lhs, rhs } => {
                // Generic compile-time constant folding for pure literal binary trees
                // (e.g. bitflags `(1 << 4) | (1 << 5)`, numeric literals, and static string concats).
                fn eval_const_int(expr: &Expr, depth: u8) -> Option<i32> {
                    if depth == 0 {
                        return None;
                    }
                    match &expr.kind {
                        ExprKind::Int(n) => Some(*n),
                        ExprKind::Unary {
                            op: UnaryOp::BitNot,
                            arg,
                        } => eval_const_int(arg, depth - 1).map(|n| !n),
                        ExprKind::Unary {
                            op: UnaryOp::Neg,
                            arg,
                        } => {
                            let n = eval_const_int(arg, depth - 1)?;
                            if n != 0 {
                                n.checked_neg()
                            } else {
                                None // preserve `-0.0`
                            }
                        }
                        ExprKind::Binary { op, lhs, rhs } => {
                            let a = eval_const_int(lhs, depth - 1)?;
                            let b = eval_const_int(rhs, depth - 1)?;
                            match op {
                                BinaryOp::BitOr => Some(a | b),
                                BinaryOp::BitAnd => Some(a & b),
                                BinaryOp::BitXor => Some(a ^ b),
                                BinaryOp::Shl => Some(a.wrapping_shl((b as u32) & 31)),
                                BinaryOp::Shr => Some(a.wrapping_shr((b as u32) & 31)),
                                BinaryOp::Add => a.checked_add(b),
                                BinaryOp::Sub => a.checked_sub(b),
                                BinaryOp::Mul if a != 0 && b != 0 => a.checked_mul(b),
                                _ => None,
                            }
                        }
                        _ => None,
                    }
                }
                fn eval_const_str(expr: &Expr, out: &mut String, depth: u8) -> bool {
                    if depth == 0 {
                        return false;
                    }
                    match &expr.kind {
                        ExprKind::Str(s) => {
                            if out.len().saturating_add(s.len()) > 1024 {
                                return false;
                            }
                            kodra_ast::wtf16::push_str_fused(out, s);
                            true
                        }
                        ExprKind::Binary {
                            op: BinaryOp::Add,
                            lhs,
                            rhs,
                        } => eval_const_str(lhs, out, depth - 1) && eval_const_str(rhs, out, depth - 1),
                        _ => false,
                    }
                }
                if let Some(val) = eval_const_int(expr, 16) {
                    self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, dst, val));
                    self.cur_mut().free_temps_to(saved);
                    return Ok(());
                }
                if *op == BinaryOp::Add {
                    let mut folded_str = String::new();
                    if eval_const_str(lhs, &mut folded_str, 16)
                        && eval_const_str(rhs, &mut folded_str, 16)
                    {
                        let ci = self
                            .cur_mut()
                            .add_const(Constant::Str(folded_str.into_boxed_str()));
                        self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, dst, ci));
                        self.cur_mut().free_temps_to(saved);
                        return Ok(());
                    }
                }
                // Fast peephole: `x + small_int` -> `AddIntImm` (only for `+`, so `"10" - 3` never string-concats!)
                if *op == BinaryOp::Add {
                    if let ExprKind::Int(imm) = rhs.kind {
                        if imm >= i16::MIN as i32 && imm <= i16::MAX as i32 {
                            let l = self.compile_expr_ref(lhs)?;
                            self.cur_mut().emit(Instr::new(Op::AddIntImm, dst, l, imm as i16 as u16));
                            self.cur_mut().free_temps_to(saved);
                            return Ok(());
                        }
                    }
                }
                let latch_lhs = !self.expr_cannot_mutate_locals(rhs);
                let l = self.compile_expr_ref_latched(lhs, latch_lhs)?;
                let r = self.compile_expr_ref(rhs)?;
                let bin_op = match op {
                    BinaryOp::Add => Op::Add,
                    BinaryOp::Sub => Op::Sub,
                    BinaryOp::Mul => Op::Mul,
                    BinaryOp::Div => Op::Div,
                    BinaryOp::Mod => Op::Mod,
                    BinaryOp::Pow => Op::Pow,
                    BinaryOp::BitAnd => Op::BitAnd,
                    BinaryOp::BitOr => Op::BitOr,
                    BinaryOp::BitXor => Op::BitXor,
                    BinaryOp::Shl => Op::Shl,
                    BinaryOp::Shr => Op::Shr,
                    BinaryOp::Ushr => Op::Ushr,
                    BinaryOp::Eq => Op::Eq,
                    BinaryOp::Neq => Op::Neq,
                    BinaryOp::StrictEq => Op::StrictEq,
                    BinaryOp::StrictNeq => Op::StrictNeq,
                    BinaryOp::Lt => Op::Lt,
                    BinaryOp::Lte => Op::Lte,
                    BinaryOp::Gt => Op::Gt,
                    BinaryOp::Gte => Op::Gte,
                    BinaryOp::In => Op::In,
                    BinaryOp::Instanceof => Op::Instanceof,
                };
                self.cur_mut().emit(Instr::new(bin_op, dst, l, r));
            }
            ExprKind::Logical { op, lhs, rhs } => {
                // Guard against register clobber when `dst` is a local variable read inside `rhs`
                // (e.g. `t = h ?? t`, `t = cond || t`, `t = flag && t`).
                let out = if self.is_local_reg(dst) {
                    self.cur_mut().alloc_reg()
                } else {
                    dst
                };
                self.compile_expr_into(lhs, out)?;
                let jump = match op {
                    LogicalOp::And => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0)),
                    LogicalOp::Or => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0)),
                    LogicalOp::Nullish => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0)),
                };
                self.compile_expr_into(rhs, out)?;
                let end = self.cur().current_pc();
                self.cur_mut().patch_jump(jump, end);
                if out != dst {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
                }
            }
            ExprKind::Conditional { test, consequent, alternate } => {
                let jump_false = self.compile_cond_jump_false(test)?;
                self.compile_expr_into(consequent, dst)?;
                let jump_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                let alt_pc = self.cur().current_pc();
                self.patch_cond_jump(jump_false, alt_pc)?;
                self.compile_expr_into(alternate, dst)?;
                let end_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(jump_end, end_pc);
            }
            ExprKind::Sequence(exprs) => {
                for (i, e) in exprs.iter().enumerate() {
                    if i + 1 == exprs.len() {
                        self.compile_expr_into(e, dst)?;
                    } else {
                        let t = self.cur_mut().alloc_reg();
                        self.compile_expr_into(e, t)?;
                        self.cur_mut().free_temps_to(t);
                    }
                }
            }
            ExprKind::Assign { op, lhs, rhs } => {
                self.compile_assign(*op, lhs, rhs, dst)?;
            }
            ExprKind::Member { object, prop, optional } => {
                if *optional || is_optional_chain(object) {
                    self.compile_optional_chain(expr, dst)?;
                } else if matches!(object.kind, ExprKind::Super) {
                    let recv = self.cur_mut().alloc_reg();
                    self.emit_load_this(recv);
                    self.emit_load_super_proto(dst);
                    let ic = self.cur_mut().add_prop_ic(*prop);
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        22,
                        dst,
                        recv,
                        ic,
                    ));
                } else {
                    let obj = self.compile_expr_ref(object)?;
                    if *prop == atoms::LENGTH {
                        self.cur_mut().emit(Instr::new(Op::GetLength, dst, obj, 0));
                    } else {
                        let ic = self.cur_mut().add_prop_ic(*prop);
                        self.cur_mut().emit(Instr::new(Op::GetProp, dst, obj, ic));
                    }
                }
            }
            ExprKind::PrivateMember { object, prop, optional } => {
                if *optional || is_optional_chain(object) {
                    self.compile_optional_chain(expr, dst)?;
                } else {
                    let (brand_atom, slot) = self.resolve_private_slot(*prop, expr.span)?;
                    let obj = self.compile_expr_ref(object)?;
                    self.emit_get_private(obj, brand_atom, slot, dst);
                }
            }
            ExprKind::PrivateIn { prop, rhs } => {
                let (brand_atom, slot) = self.resolve_private_slot(*prop, expr.span)?;
                let r = self.compile_expr_ref(rhs)?;
                self.emit_has_private(r, brand_atom, slot, dst);
            }
            ExprKind::Index { object, index, optional } => {
                if *optional || is_optional_chain(object) {
                    self.compile_optional_chain(expr, dst)?;
                } else if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let recv = self.cur_mut().alloc_reg();
                    self.emit_load_this(recv);
                    let raw_idx = self.compile_expr_ref(index)?;
                    let idx = if raw_idx == dst {
                        let t = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::Move, t, raw_idx, 0));
                        t
                    } else {
                        raw_idx
                    };
                    self.emit_load_super_proto(dst);
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        23,
                        dst,
                        recv,
                        idx,
                    ));
                } else if let Some(prop) = self.static_prop_index_atom(index) {
                    let obj = self.compile_expr_ref(object)?;
                    if prop == atoms::LENGTH {
                        self.cur_mut().emit(Instr::new(Op::GetLength, dst, obj, 0));
                    } else {
                        let ic = self.cur_mut().add_prop_ic(prop);
                        self.cur_mut().emit(Instr::new(Op::GetProp, dst, obj, ic));
                    }
                } else {
                    let latch_obj = !self.expr_cannot_mutate_locals(index);
                    let obj = self.compile_expr_ref_latched(object, latch_obj)?;
                    let idx = self.compile_expr_ref(index)?;
                    self.cur_mut().emit(Instr::new(Op::GetElem, dst, obj, idx));
                }
            }
            ExprKind::Call { callee, args, optional } => {
                if *optional || is_optional_chain(callee) {
                    self.compile_optional_chain(expr, dst)?;
                } else {
                    self.compile_call(callee, args, false, dst)?;
                }
            }
            ExprKind::New { callee, args } => {
                self.compile_new(callee, args, dst)?;
            }
            ExprKind::Await(inner) => {
                let v = self.compile_expr_ref(inner)?;
                self.cur_mut().emit(Instr::new(Op::Await, dst, v, 0));
            }
            ExprKind::Yield { arg, delegate } => {
                if self.cur().chunk.is_generator {
                    let v = if let Some(a) = arg {
                        self.compile_expr_ref(a)?
                    } else {
                        let u = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, u, 0, 0));
                        u
                    };
                    if *delegate {
                        self.cur_mut().emit(Instr::new(Op::YieldStar, dst, v, 0));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::Yield, dst, v, 0));
                    }
                } else if let Some(a) = arg {
                    self.compile_expr_into(a, dst)?;
                } else {
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                }
            }
            ExprKind::DynamicImport { specifier, options, phase } => {
                let spec_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(specifier, spec_reg)?;
                let phase_bits: u8 = match phase {
                    ImportPhase::Eval => 0,
                    ImportPhase::Source => 1,
                    ImportPhase::Defer => 2,
                };
                let (flags, opt_reg) = if let Some(opts) = options {
                    let r = self.cur_mut().alloc_reg();
                    self.compile_expr_into(opts, r)?;
                    (phase_bits | 4, r)
                } else {
                    (phase_bits, 0)
                };
                if flags != 0 {
                    self.cur_mut().chunk.skip_jit = true;
                }
                self.cur_mut().emit(Instr::with_flags(
                    Op::DynamicImport,
                    flags,
                    dst,
                    spec_reg,
                    opt_reg,
                ));
            }
            ExprKind::ImportMeta => {
                self.cur_mut().emit(Instr::new(Op::LoadImportMeta, dst, 0, 0));
            }
        }
        self.cur_mut().free_temps_to(saved);
        Ok(())
    }

    fn prop_key_static_atom(&mut self, key: &PropKey) -> Option<Atom> {
        match key {
            PropKey::Ident(a) => Some(*a),
            PropKey::Str(s) => Some(self.interner.intern(s)),
            _ => None,
        }
    }

    fn compile_prop_key_to_reg(&mut self, key: &PropKey) -> Result<u16, CompileError> {
        let k = self.cur_mut().alloc_reg();
        match key {
            PropKey::Int(i) => {
                self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, k, *i));
            }
            PropKey::Float(f) => {
                let ci = self.cur_mut().add_const(Constant::Float(*f));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
            }
            PropKey::Computed(e) => {
                self.compile_expr_into(e, k)?;
            }
            PropKey::Ident(a) => {
                let s: Box<str> = self.interner.resolve(*a).into();
                let ci = self.cur_mut().add_const(Constant::Str(s));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
            }
            PropKey::Private(_) => {
                return Err(CompileError::new(
                    "Private identifier cannot be used as an object property key",
                    self.cur().current_span,
                ));
            }
            PropKey::Str(s) => {
                let ci = self.cur_mut().add_const(Constant::Str(s.clone()));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
            }
        }
        Ok(k)
    }

    fn emit_define_prop(
        &mut self,
        obj_reg: u16,
        key: &PropKey,
        val_reg: u16,
        is_anon_fn: bool,
    ) -> Result<(), CompileError> {
        let comp_flags = if is_anon_fn { 16 } else { 0 };
        match key {
            PropKey::Ident(atom) => {
                let ic = self.cur_mut().add_prop_ic(*atom);
                self.cur_mut().emit(Instr::new(Op::DefineProp, obj_reg, val_reg, ic));
            }
            PropKey::Private(_) => {
                return Err(CompileError::new(
                    "Private identifier cannot be used as an object property key",
                    self.cur().current_span,
                ));
            }
            PropKey::Str(s) => {
                let atom = self.interner.intern(s);
                let ic = self.cur_mut().add_prop_ic(atom);
                self.cur_mut().emit(Instr::new(Op::DefineProp, obj_reg, val_reg, ic));
            }
            PropKey::Int(i) => {
                let k = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, k, *i));
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineComputedProp,
                    comp_flags,
                    obj_reg,
                    k,
                    val_reg,
                ));
            }
            PropKey::Float(f) => {
                let k = self.cur_mut().alloc_reg();
                let ci = self.cur_mut().add_const(Constant::Float(*f));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineComputedProp,
                    comp_flags,
                    obj_reg,
                    k,
                    val_reg,
                ));
            }
            PropKey::Computed(e) => {
                let k = self.cur_mut().alloc_reg();
                self.compile_expr_into(e, k)?;
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineComputedProp,
                    comp_flags,
                    obj_reg,
                    k,
                    val_reg,
                ));
            }
        }
        Ok(())
    }

    fn compile_expr_discard(&mut self, expr: &Expr) -> Result<(), CompileError> {
        match &expr.kind {
            ExprKind::Sequence(items) => {
                for item in items {
                    self.compile_expr_discard(item)?;
                }
                Ok(())
            }
            ExprKind::Update { op, prefix: _, arg } => {
                if let ExprKind::Ident(atom) = &arg.kind {
                    if !self.cur().should_check_with(*atom) {
                        if let Some(loc_idx) = self.cur().resolve_local(*atom) {
                            let loc = self.cur().locals[loc_idx];
                            if loc.const_kind == 0 && !loc.is_tdz_checked {
                                let delta_op = match op {
                                    UpdateOp::Inc => Op::Inc,
                                    UpdateOp::Dec => Op::Dec,
                                };
                                self.cur_mut().emit(Instr::new(delta_op, loc.reg, 0, 0));
                                return Ok(());
                            }
                        }
                    }
                }
                let tmp = self.cur_mut().alloc_reg();
                self.compile_update(*op, true, arg, tmp)?;
                self.cur_mut().free_temps_to(tmp);
                Ok(())
            }
            ExprKind::Assign { op, lhs, rhs } => {
                if let ExprKind::Ident(atom) = &lhs.kind {
                    if !self.cur().should_check_with(*atom) {
                        if let Some(loc_idx) = self.cur().resolve_local(*atom) {
                            let loc = self.cur().locals[loc_idx];
                            if loc.const_kind == 0 && !loc.is_tdz_checked {
                                self.compile_assign(*op, lhs, rhs, loc.reg)?;
                                return Ok(());
                            }
                        }
                    }
                }
                let tmp = self.cur_mut().alloc_reg();
                self.compile_expr_into(expr, tmp)?;
                self.cur_mut().free_temps_to(tmp);
                Ok(())
            }
            _ => {
                let tmp = self.cur_mut().alloc_reg();
                self.compile_expr_into(expr, tmp)?;
                self.cur_mut().free_temps_to(tmp);
                Ok(())
            }
        }
    }

    fn compile_update(&mut self, op: UpdateOp, prefix: bool, arg: &Expr, dst: u16) -> Result<(), CompileError> {
        let mut arg = arg;
        while let ExprKind::Paren(inner) = &arg.kind {
            arg = inner;
        }
        let delta_op = if op == UpdateOp::Inc { Op::Inc } else { Op::Dec };
        match &arg.kind {
            ExprKind::Ident(atom) => {
                if self.cur().should_check_with(*atom) {
                    self.cur_mut().chunk.skip_jit = true;
                    let wobj = self.cur_mut().alloc_reg();
                    let mut wr = Instr::imm_u32(Op::LoadSuperCtor, wobj, atom.0);
                    wr.flags = 14;
                    self.cur_mut().emit(wr);
                    let found = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, wobj, 0));
                    let j_normal = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, found, 0));
                    let get_ic = self.cur_mut().add_prop_ic(*atom);
                    let set_ic = self.cur_mut().add_prop_ic(*atom);
                    let wtmp = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::GetProp, wtmp, wobj, get_ic));
                    if !prefix {
                        self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, dst, wtmp, 0));
                    }
                    self.cur_mut().emit(Instr::new(delta_op, wtmp, 0, 0));
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 15, wobj, wtmp, set_ic));
                    if prefix {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, wtmp, 0));
                    }
                    let j_done = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let normal_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_normal, normal_pc);
                    self.compile_update_ident_normal(*atom, delta_op, prefix, dst);
                    let done_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_done, done_pc);
                    return Ok(());
                }
                self.compile_update_ident_normal(*atom, delta_op, prefix, dst);
                Ok(())
            }
            ExprKind::Member { object, prop, .. } => {
                if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let sp_recv = self.cur_mut().alloc_regs(2);
                    self.emit_load_super_proto(sp_recv);
                    self.emit_load_this(sp_recv + 1);
                    let get_ic = self.cur_mut().add_prop_ic(*prop);
                    let set_ic = self.cur_mut().add_prop_ic(*prop);
                    let tmp = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::Move, tmp, sp_recv, 0));
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        22,
                        tmp,
                        sp_recv + 1,
                        get_ic,
                    ));
                    let old = if !prefix {
                        let r = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, r, tmp, 0));
                        Some(r)
                    } else {
                        None
                    };
                    self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        29,
                        sp_recv,
                        tmp,
                        set_ic,
                    ));
                    if let Some(old_r) = old {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, old_r, 0));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                    }
                    return Ok(());
                }
                let obj = self.compile_expr_ref_latched(object, true)?;
                let get_ic = self.cur_mut().add_prop_ic(*prop);
                let set_ic = self.cur_mut().add_prop_ic(*prop);
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::GetProp, tmp, obj, get_ic));
                let old = if !prefix {
                    let r = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, r, tmp, 0));
                    Some(r)
                } else {
                    None
                };
                self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                self.cur_mut().emit(Instr::new(Op::SetProp, obj, tmp, set_ic));
                if let Some(old_r) = old {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, old_r, 0));
                } else {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                Ok(())
            }
            ExprKind::PrivateMember { object, prop, .. } => {
                let (brand_atom, slot) = self.resolve_private_slot(*prop, arg.span)?;
                let obj = self.compile_expr_ref_latched(object, true)?;
                let tmp = self.cur_mut().alloc_reg();
                self.emit_get_private(obj, brand_atom, slot, tmp);
                let old = if !prefix {
                    let r = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, r, tmp, 0));
                    Some(r)
                } else {
                    None
                };
                self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                self.emit_set_private(obj, brand_atom, slot, tmp);
                if let Some(old_r) = old {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, old_r, 0));
                } else {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                Ok(())
            }
            ExprKind::Index { object, index, .. } => {
                if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let sp_recv = self.cur_mut().alloc_regs(2);
                    self.emit_load_super_proto(sp_recv);
                    self.emit_load_this(sp_recv + 1);
                    let raw = self.compile_expr_ref(index)?;
                    let pk = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 21, pk, raw, 0));
                    let tmp = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::Move, tmp, sp_recv, 0));
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        23,
                        tmp,
                        sp_recv + 1,
                        pk,
                    ));
                    let old = if !prefix {
                        let r = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, r, tmp, 0));
                        Some(r)
                    } else {
                        None
                    };
                    self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        30,
                        sp_recv,
                        pk,
                        tmp,
                    ));
                    if let Some(old_r) = old {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, old_r, 0));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                    }
                    return Ok(());
                }
                if let Some(prop) = self.static_prop_index_atom(index) {
                    let obj = self.compile_expr_ref_latched(object, true)?;
                    let get_ic = self.cur_mut().add_prop_ic(prop);
                    let set_ic = self.cur_mut().add_prop_ic(prop);
                    let tmp = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::GetProp, tmp, obj, get_ic));
                    let old = if !prefix {
                        let r = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, r, tmp, 0));
                        Some(r)
                    } else {
                        None
                    };
                    self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                    self.cur_mut().emit(Instr::new(Op::SetProp, obj, tmp, set_ic));
                    if let Some(old_r) = old {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, old_r, 0));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                    }
                    return Ok(());
                }
                let obj = self.compile_expr_ref_latched(object, true)?;
                let idx = if matches!(index.kind, ExprKind::Int(_) | ExprKind::Str(_)) {
                    self.compile_expr_ref_latched(index, true)?
                } else {
                    let raw = self.compile_expr_ref(index)?;
                    self.cur_mut().emit(Instr::new(Op::RequireObjectCoercible, 0, obj, 0));
                    let pk = self.cur_mut().alloc_reg();
                    self.cur_mut().chunk.skip_jit = true;
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 21, pk, raw, 0));
                    pk
                };
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::GetElem, tmp, obj, idx));
                let old = if !prefix {
                    let r = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, r, tmp, 0));
                    Some(r)
                } else {
                    None
                };
                self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                self.cur_mut().emit(Instr::new(Op::SetElem, obj, idx, tmp));
                if let Some(old_r) = old {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, old_r, 0));
                } else {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                Ok(())
            }
            _ => Err(CompileError::new(
                "Invalid left-hand side expression in update",
                arg.span,
            )),
        }
    }

    fn compile_update_ident_normal(&mut self, atom: Atom, delta_op: Op, prefix: bool, dst: u16) {
        if let Some(loc_idx) = self.cur().resolve_local(atom) {
            let loc = self.cur().locals[loc_idx];
            if loc.is_tdz_checked {
                self.cur_mut().chunk.skip_jit = true;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, loc.reg, loc.reg, 0));
            }
            if loc.const_kind != 0 {
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::ToNumber, tmp, loc.reg, 0));
                if !prefix {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                if prefix {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                if loc.const_kind == 1 || self.cur().chunk.is_strict {
                    self.cur_mut().chunk.skip_jit = true;
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 6, 0, 0, 0));
                }
                return;
            }
            let loc_reg = loc.reg;
            if !prefix && dst == loc_reg {
                // `x = x++`: preserve numeric old value across increment before assigning back.
                let old = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, old, loc_reg, 0));
                self.cur_mut().emit(Instr::new(delta_op, loc_reg, 0, 0));
                self.cur_mut().emit(Instr::new(Op::Move, dst, old, 0));
                self.cur_mut().free_temps_to(old);
                return;
            }
            if !prefix && dst != loc_reg {
                self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, dst, loc_reg, 0));
            }
            self.cur_mut().emit(Instr::new(delta_op, loc_reg, 0, 0));
            if prefix && dst != loc_reg {
                self.cur_mut().emit(Instr::new(Op::Move, dst, loc_reg, 0));
            }
            return;
        }
        let fn_idx = self.stack.len() - 1;
        if let Some((uv, ck, is_tdz)) = self.resolve_upvalue_meta(fn_idx, atom) {
            let tmp = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::GetUpvalue, tmp, uv, 0));
            if is_tdz {
                self.cur_mut().chunk.skip_jit = true;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, tmp, tmp, 0));
            }
            if !prefix {
                self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, dst, tmp, 0));
            }
            self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
            if ck == 1 || (ck == 2 && self.cur().chunk.is_strict) {
                self.cur_mut().chunk.skip_jit = true;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 6, 0, 0, 0));
            } else if ck == 0 {
                self.cur_mut().emit(Instr::new(Op::SetUpvalue, uv, tmp, 0));
            }
            if prefix {
                self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
            }
            return;
        }
        let tmp = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::imm_u32(Op::GetGlobal, tmp, atom.0));
        if !prefix {
            self.cur_mut().emit(Instr::with_flags(Op::ToNumber, 1, dst, tmp, 0));
        }
        self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
        self.cur_mut().emit(Instr::imm_u32(Op::SetGlobal, tmp, atom.0));
        if prefix {
            self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
        }
    }

    fn compile_assign(&mut self, op: AssignOp, lhs: &Expr, rhs: &Expr, dst: u16) -> Result<(), CompileError> {
        if op == AssignOp::Assign {
            // Fast path: local variable direct assignment `x = expr`
            if let ExprKind::Ident(atom) = lhs.kind {
                if self.cur().should_check_with(atom) {
                    self.cur_mut().chunk.skip_jit = true;
                    let wobj = self.cur_mut().alloc_reg();
                    let mut wr = Instr::imm_u32(Op::LoadSuperCtor, wobj, atom.0);
                    wr.flags = 14;
                    self.cur_mut().emit(wr);
                    self.compile_expr_with_name(rhs, dst, Some(atom))?;
                    let found = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, wobj, 0));
                    let j_normal = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, found, 0));
                    let ic = self.cur_mut().add_prop_ic(atom);
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 15, wobj, dst, ic));
                    let j_done = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let normal_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_normal, normal_pc);
                    self.compile_assign_ident(atom, dst);
                    let done_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_done, done_pc);
                    return Ok(());
                }
                if let Some(loc_idx) = self.cur().resolve_local(atom) {
                    let loc = self.cur().locals[loc_idx];
                    if loc.const_kind == 0 && !loc.is_tdz_checked {
                        self.compile_expr_with_name(rhs, loc.reg, Some(atom))?;
                        if dst != loc.reg {
                            self.cur_mut().emit(Instr::new(Op::Move, dst, loc.reg, 0));
                        }
                        return Ok(());
                    }
                    // Evaluate RHS first, then check TDZ / const before storing
                    self.compile_expr_with_name(rhs, dst, Some(atom))?;
                    if loc.is_tdz_checked {
                        self.cur_mut().chunk.skip_jit = true;
                        let chk = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, chk, loc.reg, 0));
                    }
                    if loc.const_kind == 0 {
                        if dst != loc.reg {
                            self.cur_mut().emit(Instr::new(Op::Move, loc.reg, dst, 0));
                        }
                    } else if loc.const_kind == 1 || self.cur().chunk.is_strict {
                        self.cur_mut().chunk.skip_jit = true;
                        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 6, 0, 0, 0));
                    }
                    return Ok(());
                }
                self.compile_expr_with_name(rhs, dst, Some(atom))?;
                self.compile_assign_target(lhs, dst)?;
                return Ok(());
            }
            if matches!(
                lhs.kind,
                ExprKind::Member { .. } | ExprKind::PrivateMember { .. } | ExprKind::Index { .. }
            ) {
                // Evaluate LHS reference (object and computed key) BEFORE RHS per ECMA-262!
                // When ESM lowering rewrote a module binding assignment `f = function() {}` into
                // `\x01mod_{env,live,init,imp}.f = function() {}`, pass the binding name through
                // `compile_expr_with_name` (name_override only, NO lexical self-binding!).
                let esm_inferred = match &lhs.kind {
                    ExprKind::Member { object, prop, .. } => match &object.kind {
                        ExprKind::Ident(obj_atom)
                            if matches!(
                                self.interner.resolve(*obj_atom),
                                "\x01mod_env" | "\x01mod_live" | "\x01mod_init" | "\x01mod_imp"
                            ) =>
                        {
                            Some(if self.interner.resolve(*prop) == "\x01default" {
                                atoms::DEFAULT
                            } else {
                                *prop
                            })
                        }
                        _ => None,
                    },
                    _ => None,
                };
                let prep = self.prepare_assign_target(lhs)?;
                if let Some(name) = esm_inferred {
                    self.compile_expr_with_name(rhs, dst, Some(name))?;
                } else {
                    self.compile_expr_into(rhs, dst)?;
                }
                self.store_prepared_target(prep, dst)?;
                return Ok(());
            }
            let out = if self.is_local_reg(dst) {
                self.cur_mut().alloc_reg()
            } else {
                dst
            };
            self.compile_expr_into(rhs, out)?;
            self.compile_assign_target(lhs, out)?;
            if out != dst {
                self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
            }
            return Ok(());
        }

        // Compound assignment: `lhs op= rhs`
        let bin_op = match op {
            AssignOp::AddAssign => Some(Op::Add),
            AssignOp::SubAssign => Some(Op::Sub),
            AssignOp::MulAssign => Some(Op::Mul),
            AssignOp::DivAssign => Some(Op::Div),
            AssignOp::ModAssign => Some(Op::Mod),
            AssignOp::PowAssign => Some(Op::Pow),
            AssignOp::BitAndAssign => Some(Op::BitAnd),
            AssignOp::BitOrAssign => Some(Op::BitOr),
            AssignOp::BitXorAssign => Some(Op::BitXor),
            AssignOp::ShlAssign => Some(Op::Shl),
            AssignOp::ShrAssign => Some(Op::Shr),
            AssignOp::UshrAssign => Some(Op::Ushr),
            _ => None,
        };

        // Fast path: `local += rhs` (only when mutable, non-with, non-TDZ!)
        if let ExprKind::Ident(atom) = lhs.kind {
            if !self.cur().should_check_with(atom) {
                if let Some(loc_idx) = self.cur().resolve_local(atom) {
                    let loc = self.cur().locals[loc_idx];
                    if loc.const_kind == 0 && !loc.is_tdz_checked {
                        let loc_reg = loc.reg;
                        if let Some(bop) = bin_op {
                            // Peephole `sum += 1` -> `AddIntImm(loc, loc, 1)` (preserves string concat & BigInt TypeError!)
                            if bop == Op::Add {
                                if let ExprKind::Int(imm) = rhs.kind {
                                    if imm >= i16::MIN as i32 && imm <= i16::MAX as i32 {
                                        self.cur_mut().emit(Instr::new(
                                            Op::AddIntImm,
                                            loc_reg,
                                            loc_reg,
                                            imm as i16 as u16,
                                        ));
                                        if dst != loc_reg {
                                            self.cur_mut().emit(Instr::new(Op::Move, dst, loc_reg, 0));
                                        }
                                        return Ok(());
                                    }
                                }
                            }
                            let pure_rhs = self.expr_cannot_mutate_locals(rhs);
                            if pure_rhs {
                                let r = self.compile_expr_ref(rhs)?;
                                self.cur_mut().emit(Instr::new(bop, loc_reg, loc_reg, r));
                            } else {
                                // ECMA-262: evaluate LHS GetValue BEFORE RHS (RHS may mutate `loc` via closure/getter/assignment).
                                let lhs_saved = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::new(Op::Move, lhs_saved, loc_reg, 0));
                                let r = self.compile_expr_ref(rhs)?;
                                self.cur_mut().emit(Instr::new(bop, loc_reg, lhs_saved, r));
                            }
                            if dst != loc_reg {
                                self.cur_mut().emit(Instr::new(Op::Move, dst, loc_reg, 0));
                            }
                            return Ok(());
                        }
                    }
                }
            }
        }

        // General compound / logical assignment (evaluate receiver/index once!).
        // Guard against clobbering `dst` when `dst` is a live local read inside `rhs`
        // (e.g. `x = (obj.p += x)`, `x = (obj.p ??= x)`, `x = (globalVar += x)`).
        let mut lhs = lhs;
        let lhs_was_paren = matches!(lhs.kind, ExprKind::Paren(_));
        while let ExprKind::Paren(inner) = &lhs.kind {
            lhs = inner;
        }
        let out = if self.is_local_reg(dst) {
            self.cur_mut().alloc_reg()
        } else {
            dst
        };
        let _ = lhs_was_paren;
        match &lhs.kind {
            ExprKind::Ident(atom) => {
                if self.cur().should_check_with(*atom) {
                    self.cur_mut().chunk.skip_jit = true;
                    let wobj = self.cur_mut().alloc_reg();
                    let mut wr = Instr::imm_u32(Op::LoadSuperCtor, wobj, atom.0);
                    wr.flags = 14;
                    self.cur_mut().emit(wr);
                    let found = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, wobj, 0));
                    let j_normal = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, found, 0));
                    let get_ic = self.cur_mut().add_prop_ic(*atom);
                    let set_ic = self.cur_mut().add_prop_ic(*atom);
                    self.cur_mut().emit(Instr::new(Op::GetProp, out, wobj, get_ic));
                    let mut j_short = None;
                    if let Some(bop) = bin_op {
                        let r = self.compile_expr_ref(rhs)?;
                        self.cur_mut().emit(Instr::new(bop, out, out, r));
                        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 15, wobj, out, set_ic));
                    } else {
                        let j = match op {
                            AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0)),
                            AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0)),
                            AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0)),
                            _ => unreachable!(),
                        };
                        j_short = Some(j);
                        self.compile_expr_with_name(rhs, out, Some(*atom))?;
                        self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 15, wobj, out, set_ic));
                    }
                    let j_done = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let normal_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_normal, normal_pc);
                    // Normal ident compound/logical path (no with lookup needed since not in with!)
                    self.compile_read_ident_normal(*atom, out);
                    if let Some(bop) = bin_op {
                        let r = self.compile_expr_ref(rhs)?;
                        self.cur_mut().emit(Instr::new(bop, out, out, r));
                        self.compile_assign_ident(*atom, out);
                    } else {
                        let j2 = match op {
                            AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0)),
                            AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0)),
                            AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0)),
                            _ => unreachable!(),
                        };
                        self.compile_expr_with_name(rhs, out, Some(*atom))?;
                        self.compile_assign_ident(*atom, out);
                        let end2 = self.cur().current_pc();
                        self.cur_mut().patch_jump(j2, end2);
                    }
                    let done_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_done, done_pc);
                    if let Some(js) = j_short {
                        self.cur_mut().patch_jump(js, done_pc);
                    }
                    if out != dst {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
                    }
                    return Ok(());
                }
                self.compile_expr_into(lhs, out)?;
                if let Some(bop) = bin_op {
                    let r = self.compile_expr_ref(rhs)?;
                    self.cur_mut().emit(Instr::new(bop, out, out, r));
                    self.compile_assign_ident(*atom, out);
                } else {
                    let j = match op {
                        AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0)),
                        AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0)),
                        AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0)),
                        _ => unreachable!(),
                    };
                    self.compile_expr_with_name(rhs, out, Some(*atom))?;
                    self.compile_assign_ident(*atom, out);
                    let end = self.cur().current_pc();
                    self.cur_mut().patch_jump(j, end);
                }
            }
            ExprKind::Member { object, prop, .. } => {
                if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let sp_recv = self.cur_mut().alloc_regs(2);
                    self.emit_load_super_proto(sp_recv);
                    self.emit_load_this(sp_recv + 1);
                    let get_ic = self.cur_mut().add_prop_ic(*prop);
                    let set_ic = self.cur_mut().add_prop_ic(*prop);
                    self.cur_mut().emit(Instr::new(Op::Move, out, sp_recv, 0));
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        22,
                        out,
                        sp_recv + 1,
                        get_ic,
                    ));
                    if let Some(bop) = bin_op {
                        let r = self.compile_expr_ref(rhs)?;
                        self.cur_mut().emit(Instr::new(bop, out, out, r));
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            29,
                            sp_recv,
                            out,
                            set_ic,
                        ));
                    } else {
                        let j = match op {
                            AssignOp::AndAssign => {
                                self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0))
                            }
                            AssignOp::OrAssign => {
                                self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0))
                            }
                            AssignOp::NullishAssign => {
                                self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0))
                            }
                            _ => unreachable!(),
                        };
                        self.compile_expr_into(rhs, out)?;
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            29,
                            sp_recv,
                            out,
                            set_ic,
                        ));
                        let end = self.cur().current_pc();
                        self.cur_mut().patch_jump(j, end);
                    }
                    if out != dst {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
                    }
                    return Ok(());
                }
                let esm_inferred = match &object.kind {
                    ExprKind::Ident(obj_atom)
                        if matches!(
                            self.interner.resolve(*obj_atom),
                            "\x01mod_env" | "\x01mod_live" | "\x01mod_init" | "\x01mod_imp"
                        ) =>
                    {
                        Some(if self.interner.resolve(*prop) == "\x01default" {
                            atoms::DEFAULT
                        } else {
                            *prop
                        })
                    }
                    _ => None,
                };
                // Latch receiver into a fresh temp if it's a local so RHS mutations (`o.v ??= ((o = o2), 42)`)
                // cannot redirect the store to the reassigned variable!
                let obj = {
                    let r = self.compile_expr_ref(object)?;
                    if self.is_local_reg(r) {
                        let tmp = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::Move, tmp, r, 0));
                        tmp
                    } else {
                        r
                    }
                };
                let get_ic = self.cur_mut().add_prop_ic(*prop);
                let set_ic = self.cur_mut().add_prop_ic(*prop);
                self.cur_mut().emit(Instr::new(Op::GetProp, out, obj, get_ic));
                if let Some(bop) = bin_op {
                    let r = self.compile_expr_ref(rhs)?;
                    self.cur_mut().emit(Instr::new(bop, out, out, r));
                    self.cur_mut().emit(Instr::new(Op::SetProp, obj, out, set_ic));
                } else {
                    let j = match op {
                        AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0)),
                        AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0)),
                        AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0)),
                        _ => unreachable!(),
                    };
                    if let Some(name) = esm_inferred {
                        self.compile_expr_with_name(rhs, out, Some(name))?;
                    } else {
                        self.compile_expr_into(rhs, out)?;
                    }
                    self.cur_mut().emit(Instr::new(Op::SetProp, obj, out, set_ic));
                    let end = self.cur().current_pc();
                    self.cur_mut().patch_jump(j, end);
                }
            }
            ExprKind::PrivateMember { object, prop, .. } => {
                let (brand_atom, slot) = self.resolve_private_slot(*prop, lhs.span)?;
                let obj = {
                    let r = self.compile_expr_ref(object)?;
                    if self.is_local_reg(r) {
                        let tmp = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::Move, tmp, r, 0));
                        tmp
                    } else {
                        r
                    }
                };
                self.emit_get_private(obj, brand_atom, slot, out);
                if let Some(bop) = bin_op {
                    let r = self.compile_expr_ref(rhs)?;
                    self.cur_mut().emit(Instr::new(bop, out, out, r));
                    self.emit_set_private(obj, brand_atom, slot, out);
                } else {
                    let j = match op {
                        AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0)),
                        AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0)),
                        AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0)),
                        _ => unreachable!(),
                    };
                    self.compile_expr_into(rhs, out)?;
                    self.emit_set_private(obj, brand_atom, slot, out);
                    let end = self.cur().current_pc();
                    self.cur_mut().patch_jump(j, end);
                }
            }
            ExprKind::Index { object, index, .. } => {
                if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let sp_recv = self.cur_mut().alloc_regs(2);
                    self.emit_load_super_proto(sp_recv);
                    self.emit_load_this(sp_recv + 1);
                    let raw = self.compile_expr_ref(index)?;
                    let pk = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 21, pk, raw, 0));
                    self.cur_mut().emit(Instr::new(Op::Move, out, sp_recv, 0));
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        23,
                        out,
                        sp_recv + 1,
                        pk,
                    ));
                    if let Some(bop) = bin_op {
                        let r = self.compile_expr_ref(rhs)?;
                        self.cur_mut().emit(Instr::new(bop, out, out, r));
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            30,
                            sp_recv,
                            pk,
                            out,
                        ));
                    } else {
                        let j = match op {
                            AssignOp::AndAssign => {
                                self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0))
                            }
                            AssignOp::OrAssign => {
                                self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0))
                            }
                            AssignOp::NullishAssign => {
                                self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0))
                            }
                            _ => unreachable!(),
                        };
                        self.compile_expr_into(rhs, out)?;
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            30,
                            sp_recv,
                            pk,
                            out,
                        ));
                        let end = self.cur().current_pc();
                        self.cur_mut().patch_jump(j, end);
                    }
                    if out != dst {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
                    }
                    return Ok(());
                }
                if let Some(prop) = self.static_prop_index_atom(index) {
                    let obj = {
                        let r = self.compile_expr_ref(object)?;
                        if self.is_local_reg(r) {
                            let tmp = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::new(Op::Move, tmp, r, 0));
                            tmp
                        } else {
                            r
                        }
                    };
                    let get_ic = self.cur_mut().add_prop_ic(prop);
                    let set_ic = self.cur_mut().add_prop_ic(prop);
                    self.cur_mut().emit(Instr::new(Op::GetProp, out, obj, get_ic));
                    if let Some(bop) = bin_op {
                        let r = self.compile_expr_ref(rhs)?;
                        self.cur_mut().emit(Instr::new(bop, out, out, r));
                        self.cur_mut().emit(Instr::new(Op::SetProp, obj, out, set_ic));
                    } else {
                        let j = match op {
                            AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0)),
                            AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0)),
                            AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0)),
                            _ => unreachable!(),
                        };
                        self.compile_expr_into(rhs, out)?;
                        self.cur_mut().emit(Instr::new(Op::SetProp, obj, out, set_ic));
                        let end = self.cur().current_pc();
                        self.cur_mut().patch_jump(j, end);
                    }
                    if out != dst {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
                    }
                    return Ok(());
                }
                let obj = {
                    let r = self.compile_expr_ref(object)?;
                    if self.is_local_reg(r) {
                        let tmp = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::Move, tmp, r, 0));
                        tmp
                    } else {
                        r
                    }
                };
                let idx = if matches!(index.kind, ExprKind::Int(_) | ExprKind::Str(_)) {
                    self.compile_expr_ref(index)?
                } else {
                    let raw = self.compile_expr_ref(index)?;
                    self.cur_mut().emit(Instr::new(Op::RequireObjectCoercible, 0, obj, 0));
                    let pk = self.cur_mut().alloc_reg();
                    self.cur_mut().chunk.skip_jit = true;
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 21, pk, raw, 0));
                    pk
                };
                self.cur_mut().emit(Instr::new(Op::GetElem, out, obj, idx));
                if let Some(bop) = bin_op {
                    let r = self.compile_expr_ref(rhs)?;
                    self.cur_mut().emit(Instr::new(bop, out, out, r));
                    self.cur_mut().emit(Instr::new(Op::SetElem, obj, idx, out));
                } else {
                    let j = match op {
                        AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, out, 0)),
                        AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, out, 0)),
                        AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, out, 0)),
                        _ => unreachable!(),
                    };
                    self.compile_expr_into(rhs, out)?;
                    self.cur_mut().emit(Instr::new(Op::SetElem, obj, idx, out));
                    let end = self.cur().current_pc();
                    self.cur_mut().patch_jump(j, end);
                }
            }
            _ => {
                return Err(CompileError::new(
                    "Invalid left-hand side in assignment",
                    lhs.span,
                ));
            }
        }
        if out != dst {
            self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
        }
        Ok(())
    }

    fn compile_read_ident_normal(&mut self, atom: Atom, dst: u16) {
        if let Some(loc_idx) = self.cur().resolve_local(atom) {
            let loc = self.cur().locals[loc_idx];
            if loc.is_tdz_checked {
                self.cur_mut().chunk.skip_jit = true;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, dst, loc.reg, 0));
            } else if loc.reg != dst {
                self.cur_mut().emit(Instr::new(Op::Move, dst, loc.reg, 0));
            }
        } else {
            let fn_idx = self.stack.len() - 1;
            if let Some((uv, _, is_tdz)) = self.resolve_upvalue_meta(fn_idx, atom) {
                self.cur_mut().emit(Instr::new(Op::GetUpvalue, dst, uv, 0));
                if is_tdz {
                    self.cur_mut().chunk.skip_jit = true;
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, dst, dst, 0));
                }
            } else if atom == atoms::UNDEFINED {
                self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
            } else {
                self.cur_mut().emit(Instr::imm_u32(Op::GetGlobal, dst, atom.0));
            }
        }
    }

    fn compile_assign_ident(&mut self, atom: Atom, val_reg: u16) {
        if let Some(loc_idx) = self.cur().resolve_local(atom) {
            let loc = self.cur().locals[loc_idx];
            if loc.is_tdz_checked {
                self.cur_mut().chunk.skip_jit = true;
                let chk = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, chk, loc.reg, 0));
            }
            if loc.const_kind == 1 || (loc.const_kind == 2 && self.cur().chunk.is_strict) {
                self.cur_mut().chunk.skip_jit = true;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 6, 0, 0, 0));
                return;
            }
            if loc.const_kind == 2 {
                return;
            }
            if loc.reg != val_reg {
                self.cur_mut().emit(Instr::new(Op::Move, loc.reg, val_reg, 0));
            }
            return;
        }
        let fn_idx = self.stack.len() - 1;
        if let Some((uv, ck, is_tdz)) = self.resolve_upvalue_meta(fn_idx, atom) {
            if is_tdz {
                self.cur_mut().chunk.skip_jit = true;
                let chk = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::GetUpvalue, chk, uv, 0));
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 9, chk, chk, 0));
            }
            if ck == 1 || (ck == 2 && self.cur().chunk.is_strict) {
                self.cur_mut().chunk.skip_jit = true;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 6, 0, 0, 0));
                return;
            }
            if ck == 2 {
                return;
            }
            self.cur_mut().emit(Instr::new(Op::SetUpvalue, uv, val_reg, 0));
            return;
        }
        self.cur_mut().emit(Instr::imm_u32(Op::SetGlobal, val_reg, atom.0));
    }

    fn prepare_assign_target<'b>(&mut self, target: &'b Expr) -> Result<PreparedTarget<'b>, CompileError> {
        let mut target = target;
        while let ExprKind::Paren(inner) = &target.kind {
            target = inner;
        }
        match &target.kind {
            ExprKind::Ident(atom) => {
                if self.cur().should_check_with(*atom) {
                    self.cur_mut().chunk.skip_jit = true;
                    let wobj_reg = self.cur_mut().alloc_reg();
                    let mut wr = Instr::imm_u32(Op::LoadSuperCtor, wobj_reg, atom.0);
                    wr.flags = 14;
                    self.cur_mut().emit(wr);
                    Ok(PreparedTarget::WithIdent { wobj_reg, atom: *atom })
                } else {
                    Ok(PreparedTarget::Ident(*atom))
                }
            }
            ExprKind::Member { object, prop, .. } => {
                if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let sp_recv_base = self.cur_mut().alloc_regs(2);
                    self.emit_load_super_proto(sp_recv_base);
                    self.emit_load_this(sp_recv_base + 1);
                    Ok(PreparedTarget::SuperMember {
                        sp_recv_base,
                        prop: *prop,
                    })
                } else {
                    let obj_reg = self.cur_mut().alloc_reg();
                    self.compile_expr_into(object, obj_reg)?;
                    Ok(PreparedTarget::Member {
                        obj_reg,
                        prop: *prop,
                    })
                }
            }
            ExprKind::PrivateMember { object, prop, .. } => {
                let (brand_atom, slot) = self.resolve_private_slot(*prop, target.span)?;
                let obj_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(object, obj_reg)?;
                Ok(PreparedTarget::PrivateMember {
                    obj_reg,
                    brand_atom,
                    slot,
                })
            }
            ExprKind::Index { object, index, .. } => {
                if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let sp_recv_base = self.cur_mut().alloc_regs(2);
                    self.emit_load_super_proto(sp_recv_base);
                    self.emit_load_this(sp_recv_base + 1);
                    if let Some(prop) = self.static_prop_index_atom(index) {
                        Ok(PreparedTarget::SuperMember { sp_recv_base, prop })
                    } else {
                        let idx_reg = self.cur_mut().alloc_reg();
                        self.compile_expr_into(index, idx_reg)?;
                        Ok(PreparedTarget::SuperIndex {
                            sp_recv_base,
                            idx_reg,
                        })
                    }
                } else {
                    let obj_reg = self.cur_mut().alloc_reg();
                    self.compile_expr_into(object, obj_reg)?;
                    if let Some(prop) = self.static_prop_index_atom(index) {
                        Ok(PreparedTarget::Member { obj_reg, prop })
                    } else {
                        let idx_reg = self.cur_mut().alloc_reg();
                        self.compile_expr_into(index, idx_reg)?;
                        Ok(PreparedTarget::Index { obj_reg, idx_reg })
                    }
                }
            }
            ExprKind::Array(_) | ExprKind::Object(_) => Ok(PreparedTarget::Nested(target)),
            _ => Err(CompileError::new("Invalid assignment target", target.span)),
        }
    }

    fn store_prepared_target(&mut self, prepared: PreparedTarget<'_>, val_reg: u16) -> Result<(), CompileError> {
        match prepared {
            PreparedTarget::Ident(atom) => {
                self.compile_assign_ident(atom, val_reg);
                Ok(())
            }
            PreparedTarget::WithIdent { wobj_reg, atom } => {
                let found = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, wobj_reg, 0));
                let j_normal = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, found, 0));
                let ic = self.cur_mut().add_prop_ic(atom);
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 15, wobj_reg, val_reg, ic));
                let j_done = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                let normal_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(j_normal, normal_pc);
                self.compile_assign_ident(atom, val_reg);
                let done_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(j_done, done_pc);
                Ok(())
            }
            PreparedTarget::Member { obj_reg, prop } => {
                let ic = self.cur_mut().add_prop_ic(prop);
                self.cur_mut().emit(Instr::new(Op::SetProp, obj_reg, val_reg, ic));
                Ok(())
            }
            PreparedTarget::PrivateMember {
                obj_reg,
                brand_atom,
                slot,
            } => {
                self.emit_set_private(obj_reg, brand_atom, slot, val_reg);
                Ok(())
            }
            PreparedTarget::Index { obj_reg, idx_reg } => {
                self.cur_mut().emit(Instr::new(Op::SetElem, obj_reg, idx_reg, val_reg));
                Ok(())
            }
            PreparedTarget::SuperMember { sp_recv_base, prop } => {
                let ic = self.cur_mut().add_prop_ic(prop);
                self.cur_mut().emit(Instr::with_flags(
                    Op::LoadSuperCtor,
                    29,
                    sp_recv_base,
                    val_reg,
                    ic,
                ));
                Ok(())
            }
            PreparedTarget::SuperIndex {
                sp_recv_base,
                idx_reg,
            } => {
                self.cur_mut().emit(Instr::with_flags(
                    Op::LoadSuperCtor,
                    30,
                    sp_recv_base,
                    idx_reg,
                    val_reg,
                ));
                Ok(())
            }
            PreparedTarget::Nested(expr) => self.compile_assign_target(expr, val_reg),
        }
    }

    fn emit_default_if_undef_named(
        &mut self,
        reg: u16,
        def: &Expr,
        inferred_name: Option<Atom>,
    ) -> Result<(), CompileError> {
        let undef = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::LoadUndefined, undef, 0, 0));
        let eq = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::StrictEq, eq, reg, undef));
        let skip = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, eq, 0));
        self.compile_expr_with_name(def, reg, inferred_name)?;
        let end = self.cur().current_pc();
        self.cur_mut().patch_jump(skip, end);
        self.cur_mut().free_temps_to(undef);
        Ok(())
    }

    /// If `idx` is a constant non-numeric-index string literal (e.g. `obj["eventId"]` in Zod v4
    /// `new Function` validators), intern it as an `Atom` so bytecode lowers to `Op::GetProp`/`SetProp`
    /// (unlocking `BB-ShapeCSE`, `MicroInline`, and inline shape-transition ICs).
    ///
    /// Rejects empty strings, internal `\x01` store keys, `"__proto__"`, and any canonical-numeric-like
    /// string (`0..9`, `-`, `NaN`, `Infinity`) so `Array`/`String`/`TypedArray` integer-index semantics
    /// stay 100% ECMA-262 compliant.
    fn static_prop_index_atom(&mut self, idx: &Expr) -> Option<Atom> {
        let ExprKind::Str(s) = &idx.kind else {
            return None;
        };
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return None;
        }
        let b0 = bytes[0];
        if b0 == 0x01 || b0.is_ascii_digit() || b0 == b'-' || b0 == b'+' {
            return None;
        }
        if s.as_ref() == "__proto__" || s.as_ref() == "NaN" || s.as_ref() == "Infinity" {
            return None;
        }
        Some(self.interner.intern(s))
    }

    fn compile_assign_target(&mut self, lhs: &Expr, val_reg: u16) -> Result<(), CompileError> {
        let mut lhs = lhs;
        while let ExprKind::Paren(inner) = &lhs.kind {
            lhs = inner;
        }
        match &lhs.kind {
            ExprKind::Ident(atom) => {
                if self.cur().should_check_with(*atom) {
                    self.cur_mut().chunk.skip_jit = true;
                    let wobj = self.cur_mut().alloc_reg();
                    let mut wr = Instr::imm_u32(Op::LoadSuperCtor, wobj, atom.0);
                    wr.flags = 14;
                    self.cur_mut().emit(wr);
                    let found = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, wobj, 0));
                    let j_normal = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, found, 0));
                    let ic = self.cur_mut().add_prop_ic(*atom);
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 15, wobj, val_reg, ic));
                    let j_done = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let normal_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_normal, normal_pc);
                    self.compile_assign_ident(*atom, val_reg);
                    let done_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_done, done_pc);
                    self.cur_mut().free_temps_to(wobj);
                } else {
                    self.compile_assign_ident(*atom, val_reg);
                }
                Ok(())
            }
            ExprKind::Member { object, prop, .. } => {
                if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let sp_recv = self.cur_mut().alloc_regs(2);
                    self.emit_load_super_proto(sp_recv);
                    self.emit_load_this(sp_recv + 1);
                    let ic = self.cur_mut().add_prop_ic(*prop);
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        29,
                        sp_recv,
                        val_reg,
                        ic,
                    ));
                    return Ok(());
                }
                let obj = self.compile_expr_ref(object)?;
                let ic = self.cur_mut().add_prop_ic(*prop);
                self.cur_mut().emit(Instr::new(Op::SetProp, obj, val_reg, ic));
                Ok(())
            }
            ExprKind::PrivateMember { object, prop, .. } => {
                let (brand_atom, slot) = self.resolve_private_slot(*prop, lhs.span)?;
                let obj = self.compile_expr_ref(object)?;
                self.emit_set_private(obj, brand_atom, slot, val_reg);
                Ok(())
            }
            ExprKind::Index { object, index, .. } => {
                if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let sp_recv = self.cur_mut().alloc_regs(2);
                    self.emit_load_super_proto(sp_recv);
                    self.emit_load_this(sp_recv + 1);
                    if let Some(prop) = self.static_prop_index_atom(index) {
                        let ic = self.cur_mut().add_prop_ic(prop);
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            29,
                            sp_recv,
                            val_reg,
                            ic,
                        ));
                    } else {
                        let idx = self.compile_expr_ref(index)?;
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            30,
                            sp_recv,
                            idx,
                            val_reg,
                        ));
                    }
                    return Ok(());
                }
                let obj = self.compile_expr_ref(object)?;
                if let Some(prop) = self.static_prop_index_atom(index) {
                    let ic = self.cur_mut().add_prop_ic(prop);
                    self.cur_mut().emit(Instr::new(Op::SetProp, obj, val_reg, ic));
                } else {
                    let idx = self.compile_expr_ref(index)?;
                    self.cur_mut().emit(Instr::new(Op::SetElem, obj, idx, val_reg));
                }
                Ok(())
            }
            ExprKind::Array(elems) => {
                // Destructuring assignment `[a, obj.b = 1, ...obj.rest] = iterable`
                let prev_floor = self.cur().temp_floor;
                let iter_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::IterInit, iter_reg, val_reg, 0));
                let done_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 0, done_reg, 0, 0));
                let err_reg = self.cur_mut().alloc_reg();
                self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);

                let push_idx = self.cur_mut().emit(Instr::new(Op::PushHandler, err_reg, 0xFFFF, 0xFFFF));

                for e in elems {
                    let elem_saved = self.cur().next_reg;
                    match e {
                        ArrayElem::Hole => {
                            let skip_step = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));
                            let elem_reg = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::new(Op::IterNext, elem_reg, iter_reg, done_reg));
                            let after_step = self.cur().current_pc();
                            self.cur_mut().patch_jump(skip_step, after_step);
                        }
                        ArrayElem::Expr(target_or_def) => {
                            let (target, default_opt) = match &target_or_def.kind {
                                ExprKind::Assign { op: AssignOp::Assign, lhs: t, rhs: d } => {
                                    (t.as_ref(), Some(d.as_ref()))
                                }
                                _ => (target_or_def, None),
                            };
                            let prepared = self.prepare_assign_target(target)?;
                            let elem_reg = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::new(Op::LoadUndefined, elem_reg, 0, 0));
                            let skip_step = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));
                            self.cur_mut().emit(Instr::new(Op::IterNext, elem_reg, iter_reg, done_reg));
                            let after_step = self.cur().current_pc();
                            self.cur_mut().patch_jump(skip_step, after_step);
                            if let Some(def) = default_opt {
                                let inferred = match &target.kind {
                                    ExprKind::Ident(a) => Some(*a),
                                    _ => None,
                                };
                                self.emit_default_if_undef_named(elem_reg, def, inferred)?;
                            }
                            self.store_prepared_target(prepared, elem_reg)?;
                        }
                        ArrayElem::Spread(target, _) => {
                            let prepared = self.prepare_assign_target(target)?;
                            let rest_arr = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::new(Op::NewArray, rest_arr, 0, 0));
                            let skip_rest = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));
                            let loop_pc = self.cur().current_pc();
                            let elem_reg = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::new(Op::IterNext, elem_reg, iter_reg, done_reg));
                            let exit = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));
                            self.cur_mut().emit(Instr::new(Op::ArrayPush, rest_arr, elem_reg, 0));
                            self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, loop_pc as u32));
                            let exit_pc = self.cur().current_pc();
                            self.cur_mut().patch_jump(skip_rest, exit_pc);
                            self.cur_mut().patch_jump(exit, exit_pc);
                            self.store_prepared_target(prepared, rest_arr)?;
                        }
                    }
                    self.cur_mut().free_temps_to(elem_saved);
                }

                let region_end = self.cur().current_pc() as u32;
                self.cur_mut().chunk.iter_close_regions.push(IterCloseRegion {
                    start_pc: (push_idx + 1) as u32,
                    end_pc: region_end,
                    iter_reg,
                    done_reg,
                    is_async: false,
                });
                self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
                self.cur_mut().emit(Instr::with_flags(Op::IterClose, 0, 0, iter_reg, done_reg));
                let jump_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));

                let catch_pc = self.cur().current_pc();
                self.cur_mut().patch_handler(push_idx, Some(catch_pc), None)?;
                self.cur_mut().emit(Instr::with_flags(Op::IterClose, 1, 0, iter_reg, done_reg));
                self.cur_mut().emit(Instr::new(Op::Throw, 0, err_reg, 0));

                let end_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(jump_end, end_pc);
                self.cur_mut().temp_floor = prev_floor;
                Ok(())
            }
            ExprKind::Object(props) => {
                // Destructuring assignment `({ a: obj.x, b = 1, [k]: arr[0], ...obj.rest } = src)`
                self.cur_mut().emit(Instr::new(Op::RequireObjectCoercible, 0, val_reg, 0));
                let prev_floor = self.cur().temp_floor;
                let has_rest = props.iter().any(|p| matches!(p, ObjProp::Spread(_, _)));
                enum ExtractedKey {
                    Static(Atom),
                    Dynamic(u16),
                }
                let mut extracted_keys: Vec<ExtractedKey> = Vec::new();
                for p in props {
                    match p {
                        ObjProp::KeyValue { key, value, .. } => {
                            let (target, default_opt) = match &value.kind {
                                ExprKind::Assign { op: AssignOp::Assign, lhs: t, rhs: d } => {
                                    (t.as_ref(), Some(d.as_ref()))
                                }
                                _ => (value, None),
                            };
                            // 1. Evaluate computed property key FIRST (ES6 evaluation order!)
                            let dynamic_key_reg = match key {
                                PropKey::Ident(atom) => {
                                    if has_rest {
                                        extracted_keys.push(ExtractedKey::Static(*atom));
                                    }
                                    None
                                }
                                PropKey::Str(s) => {
                                    let atom = self.interner.intern(s);
                                    if has_rest {
                                        extracted_keys.push(ExtractedKey::Static(atom));
                                    }
                                    None
                                }
                                PropKey::Int(i) => {
                                    let k = self.cur_mut().alloc_reg();
                                    self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, k, *i));
                                    if has_rest {
                                        extracted_keys.push(ExtractedKey::Dynamic(k));
                                        self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);
                                    }
                                    Some(k)
                                }
                                PropKey::Float(f) => {
                                    let k = self.cur_mut().alloc_reg();
                                    let ci = self.cur_mut().add_const(Constant::Float(*f));
                                    self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
                                    if has_rest {
                                        extracted_keys.push(ExtractedKey::Dynamic(k));
                                        self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);
                                    }
                                    Some(k)
                                }
                                PropKey::Computed(e) => {
                                    let k = self.cur_mut().alloc_reg();
                                    self.compile_expr_into(e, k)?;
                                    self.cur_mut().chunk.skip_jit = true;
                                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 21, k, k, 0));
                                    if has_rest {
                                        extracted_keys.push(ExtractedKey::Dynamic(k));
                                        self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);
                                    }
                                    Some(k)
                                }
                                PropKey::Private(_) => {
                                    self.cur_mut().temp_floor = prev_floor;
                                    return Err(CompileError::new(
                                        "Private identifier cannot be used in destructuring",
                                        lhs.span,
                                    ));
                                }
                            };
                            let elem_saved = self.cur().next_reg;
                            // 2. Evaluate target reference BEFORE reading source property!
                            let prepared = self.prepare_assign_target(target)?;
                            // 3. Read source property
                            let prop_reg = self.cur_mut().alloc_reg();
                            if let Some(k) = dynamic_key_reg {
                                self.cur_mut().emit(Instr::new(Op::GetElem, prop_reg, val_reg, k));
                            } else {
                                let atom = match key {
                                    PropKey::Ident(a) => *a,
                                    PropKey::Str(s) => self.interner.intern(s),
                                    _ => unreachable!(),
                                };
                                let ic = self.cur_mut().add_prop_ic(atom);
                                self.cur_mut().emit(Instr::new(Op::GetProp, prop_reg, val_reg, ic));
                            }
                            // 4. Evaluate default if undefined
                            if let Some(def) = default_opt {
                                let inferred = match &target.kind {
                                    ExprKind::Ident(a) => Some(*a),
                                    _ => None,
                                };
                                self.emit_default_if_undef_named(prop_reg, def, inferred)?;
                            }
                            // 5. Store into target
                            self.store_prepared_target(prepared, prop_reg)?;
                            self.cur_mut().free_temps_to(elem_saved);
                        }
                        ObjProp::CoverInit { key, default, span } => {
                            if has_rest {
                                extracted_keys.push(ExtractedKey::Static(*key));
                            }
                            let elem_saved = self.cur().next_reg;
                            let target_expr = Expr { kind: ExprKind::Ident(*key), span: *span };
                            let prepared = self.prepare_assign_target(&target_expr)?;
                            let prop_reg = self.cur_mut().alloc_reg();
                            let ic = self.cur_mut().add_prop_ic(*key);
                            self.cur_mut().emit(Instr::new(Op::GetProp, prop_reg, val_reg, ic));
                            self.emit_default_if_undef_named(prop_reg, default, Some(*key))?;
                            self.store_prepared_target(prepared, prop_reg)?;
                            self.cur_mut().free_temps_to(elem_saved);
                        }
                        ObjProp::Spread(rest_target, _) => {
                            let elem_saved = self.cur().next_reg;
                            let prepared = self.prepare_assign_target(rest_target)?;
                            let rest_obj = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::new(Op::NewObject, rest_obj, 0, 0));
                            if extracted_keys.is_empty() {
                                self.cur_mut().emit(Instr::new(Op::ObjectSpread, rest_obj, val_reg, 0));
                            } else {
                                let excl_arr = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::new(Op::NewArray, excl_arr, 0, 0));
                                for ek in &extracted_keys {
                                    match ek {
                                        ExtractedKey::Static(atom) => {
                                            let ks: Box<str> = self.interner.resolve(*atom).into();
                                            let tmp = self.cur_mut().alloc_reg();
                                            let ci = self.cur_mut().add_const(Constant::Str(ks));
                                            self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, tmp, ci));
                                            self.cur_mut().emit(Instr::new(Op::ArrayPush, excl_arr, tmp, 0));
                                            self.cur_mut().free_temps_to(tmp);
                                        }
                                        ExtractedKey::Dynamic(k) => {
                                            self.cur_mut().emit(Instr::new(Op::ArrayPush, excl_arr, *k, 0));
                                        }
                                    }
                                }
                                self.cur_mut().chunk.skip_jit = true;
                                self.cur_mut().emit(Instr::with_flags(
                                    Op::LoadSuperCtor,
                                    33,
                                    rest_obj,
                                    val_reg,
                                    excl_arr,
                                ));
                            }
                            self.store_prepared_target(prepared, rest_obj)?;
                            self.cur_mut().free_temps_to(elem_saved);
                        }
                        ObjProp::Method { .. } => {
                            self.cur_mut().temp_floor = prev_floor;
                            return Err(CompileError::new("Invalid assignment target", lhs.span));
                        }
                    }
                }
                self.cur_mut().temp_floor = prev_floor;
                Ok(())
            }
            _ => Err(CompileError::new("Invalid assignment target", lhs.span)),
        }
    }

    fn compile_call(&mut self, callee: &Expr, args: &[CallArg], optional: bool, dst: u16) -> Result<(), CompileError> {
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        // ES2020: `(obj?.method)(args)` preserves `this = obj` when non-nullish, while
        // short-circuiting ONLY the parenthesized optional chain (so `(nil?.method)(args)`
        // evaluates `callee` to `undefined` and throws `TypeError` instead of returning `undefined`!).
        if matches!(callee.kind, ExprKind::Paren(_)) {
            let mut inner = callee;
            while let ExprKind::Paren(p) = &inner.kind {
                inner = p;
            }
            if matches!(
                inner.kind,
                ExprKind::Member { .. } | ExprKind::PrivateMember { .. } | ExprKind::Index { .. }
            ) && is_optional_chain(inner)
            {
                let callee_reg = self.cur_mut().alloc_reg();
                let mut short_jumps = Vec::new();
                let (_, recv_opt) = self.compile_opt_step(inner, callee_reg, &mut short_jumps)?;
                let recv_reg = recv_opt.unwrap_or_else(|| {
                    let r = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, r, 0, 0));
                    r
                });
                let j_have = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                let null_pc = self.cur().current_pc();
                for j in short_jumps {
                    self.cur_mut().patch_jump(j, null_pc);
                }
                self.cur_mut().emit(Instr::new(Op::LoadUndefined, callee_reg, 0, 0));
                self.cur_mut().emit(Instr::new(Op::LoadUndefined, recv_reg, 0, 0));
                let call_start_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(j_have, call_start_pc);

                let opt_call_jump = if optional {
                    Some(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, callee_reg, 0)))
                } else {
                    None
                };
                if !has_spread && args.len() <= 250 {
                    let base = self.cur_mut().alloc_regs(1 + args.len() as u16);
                    self.cur_mut().emit(Instr::new(Op::Move, base, recv_reg, 0));
                    for (i, a) in args.iter().enumerate() {
                        if let CallArg::Expr(e) = a {
                            self.compile_expr_into(e, base + 1 + i as u16)?;
                        }
                    }
                    self.cur_mut().emit(Instr::with_flags(
                        Op::CallThis,
                        args.len() as u8,
                        dst,
                        callee_reg,
                        base,
                    ));
                } else {
                    let args_arr = self.compile_spread_args(args)?;
                    self.cur_mut().emit(Instr::new(Op::Move, dst, recv_reg, 0));
                    self.cur_mut().emit(Instr::with_flags(
                        Op::CallSpread,
                        1,
                        dst,
                        callee_reg,
                        args_arr,
                    ));
                }
                if let Some(oj) = opt_call_jump {
                    let j_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let skip_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(oj, skip_pc);
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                    let end_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_end, end_pc);
                }
                return Ok(());
            }
        }
        let is_method = matches!(
            callee.kind,
            ExprKind::Member { .. } | ExprKind::PrivateMember { .. } | ExprKind::Index { .. }
        );

        if is_method {
            let (recv_expr, method_prop, method_private, method_index, member_opt) = match &callee.kind {
                ExprKind::Member { object, prop, optional: mo } => {
                    (object.as_ref(), Some(*prop), None, None, *mo)
                }
                ExprKind::PrivateMember { object, prop, optional: mo } => {
                    let priv_slot = self.resolve_private_slot(*prop, callee.span)?;
                    (object.as_ref(), None, Some(priv_slot), None, *mo)
                }
                ExprKind::Index { object, index, optional: mo } => {
                    if let Some(prop) = self.static_prop_index_atom(index) {
                        (object.as_ref(), Some(prop), None, None, *mo)
                    } else {
                        (object.as_ref(), None, None, Some(index.as_ref()), *mo)
                    }
                }
                _ => unreachable!(),
            };
            let is_super_method = matches!(recv_expr.kind, ExprKind::Super);
            if !has_spread && args.len() <= 250 {
                let callee_reg = self.cur_mut().alloc_reg();
                // Contiguous block: `base` = `this`, `base+1..base+1+argc` = args!
                let base = self.cur_mut().alloc_regs(1 + args.len() as u16);
                let mut null_jumps = Vec::new();
                if is_super_method {
                    self.emit_load_this(base);
                    if let Some(prop) = method_prop {
                        self.emit_load_super_proto(callee_reg);
                        let ic = self.cur_mut().add_prop_ic(prop);
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            22,
                            callee_reg,
                            base,
                            ic,
                        ));
                    } else if let Some(idx_expr) = method_index {
                        self.cur_mut().chunk.skip_jit = true;
                        let idx = self.compile_expr_ref(idx_expr)?;
                        self.emit_load_super_proto(callee_reg);
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            23,
                            callee_reg,
                            base,
                            idx,
                        ));
                    }
                } else {
                    self.compile_expr_into(recv_expr, base)?;
                    if member_opt {
                        null_jumps.push(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, base, 0)));
                    }
                    if let Some((brand_atom, slot)) = method_private {
                        self.emit_get_private(base, brand_atom, slot, callee_reg);
                    } else if let Some(prop) = method_prop {
                        let ic = self.cur_mut().add_prop_ic(prop);
                        self.cur_mut().emit(Instr::new(Op::GetProp, callee_reg, base, ic));
                    } else if let Some(idx_expr) = method_index {
                        let idx = self.compile_expr_ref(idx_expr)?;
                        self.cur_mut().emit(Instr::new(Op::GetElem, callee_reg, base, idx));
                    }
                }
                if optional {
                    null_jumps.push(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, callee_reg, 0)));
                }
                for (i, a) in args.iter().enumerate() {
                    if let CallArg::Expr(e) = a {
                        self.compile_expr_into(e, base + 1 + i as u16)?;
                    }
                }
                let call_pc = self.cur_mut().emit(Instr::with_flags(
                    Op::CallThis,
                    args.len() as u8,
                    dst,
                    callee_reg,
                    base,
                ));
                if let Some(prop) = method_prop {
                    self.cur_mut().chunk.call_sites.push(CallSiteInfo {
                        call_pc: call_pc as u32,
                        prop,
                        prop_span: callee.span,
                    });
                }
                if !null_jumps.is_empty() {
                    let j_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let null_pc = self.cur().current_pc();
                    for j in null_jumps {
                        self.cur_mut().patch_jump(j, null_pc);
                    }
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                    let end_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_end, end_pc);
                }
            } else {
                let recv = self.cur_mut().alloc_reg();
                let callee_reg = self.cur_mut().alloc_reg();
                if is_super_method {
                    self.emit_load_this(recv);
                    if let Some(prop) = method_prop {
                        self.emit_load_super_proto(callee_reg);
                        let ic = self.cur_mut().add_prop_ic(prop);
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            22,
                            callee_reg,
                            recv,
                            ic,
                        ));
                    } else if let Some(idx_expr) = method_index {
                        self.cur_mut().chunk.skip_jit = true;
                        let idx = self.compile_expr_ref(idx_expr)?;
                        self.emit_load_super_proto(callee_reg);
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            23,
                            callee_reg,
                            recv,
                            idx,
                        ));
                    }
                } else {
                    self.compile_expr_into(recv_expr, recv)?;
                    if let Some((brand_atom, slot)) = method_private {
                        self.emit_get_private(recv, brand_atom, slot, callee_reg);
                    } else if let Some(prop) = method_prop {
                        let ic = self.cur_mut().add_prop_ic(prop);
                        self.cur_mut().emit(Instr::new(Op::GetProp, callee_reg, recv, ic));
                    } else if let Some(idx_expr) = method_index {
                        let idx = self.compile_expr_ref(idx_expr)?;
                        self.cur_mut().emit(Instr::new(Op::GetElem, callee_reg, recv, idx));
                    }
                }
                let args_arr = self.compile_spread_args(args)?;
                self.cur_mut().emit(Instr::new(Op::Move, dst, recv, 0));
                let call_pc = self.cur_mut().emit(Instr::with_flags(
                    Op::CallSpread,
                    1,
                    dst,
                    callee_reg,
                    args_arr,
                ));
                if let Some(prop) = method_prop {
                    self.cur_mut().chunk.call_sites.push(CallSiteInfo {
                        call_pc: call_pc as u32,
                        prop,
                        prop_span: callee.span,
                    });
                }
            }
            return Ok(());
        }

        // Special `super(args...)` (with or without spread, inside derived ctor or nested arrow!):
        if matches!(callee.kind, ExprKind::Super) {
            if self.cur().chunk.is_arrow {
                self.cur_mut().chunk.skip_jit = true;
            }
            let super_ctor = self.cur_mut().alloc_reg();
            if self.cur().chunk.is_arrow {
                let cf_atom = self.interner.intern("\x01ctor_fn");
                let fn_idx = self.stack.len() - 1;
                if let Some(uv) = self.resolve_upvalue(fn_idx, cf_atom) {
                    self.cur_mut().emit(Instr::new(Op::GetUpvalue, super_ctor, uv, 0));
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        35,
                        super_ctor,
                        super_ctor,
                        0,
                    ));
                } else {
                    self.cur_mut().emit(Instr::new(Op::LoadSuperCtor, super_ctor, 0, 0));
                }
            } else {
                self.cur_mut().emit(Instr::new(Op::LoadSuperCtor, super_ctor, 0, 0));
            }
            let args_arr = self.compile_spread_args(args)?;
            // If inside an arrow function, pass captured lexical `new.target` to SuperConstruct
            if self.cur().chunk.is_arrow {
                let nt_atom = self.interner.intern("\x01new_target");
                let fn_idx = self.stack.len() - 1;
                if let Some(uv) = self.resolve_upvalue(fn_idx, nt_atom) {
                    let nt_reg = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::GetUpvalue, nt_reg, uv, 0));
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 8, 0, nt_reg, 0));
                }
            }
            self.cur_mut().emit(Instr::with_flags(
                Op::ConstructSpread,
                1, // flags=1: SuperConstruct (constructs with current/pending new.target)
                dst,
                super_ctor,
                args_arr,
            ));
            // Check that `this` was not already initialized, then bind `\x01this = dst`
            let this_atom = self.interner.intern("\x01this");
            if let Some(loc_idx) = self.cur().resolve_local(this_atom) {
                let treg = self.cur().locals[loc_idx].reg;
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 4, 0, treg, 0));
                self.cur_mut().emit(Instr::new(Op::Move, treg, dst, 0));
            } else {
                let fn_idx = self.stack.len() - 1;
                if let Some(uv) = self.resolve_upvalue(fn_idx, this_atom) {
                    let cur_t = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::GetUpvalue, cur_t, uv, 0));
                    self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 4, 0, cur_t, 0));
                    self.cur_mut().emit(Instr::new(Op::SetUpvalue, uv, dst, 0));
                }
            }
            // If THIS derived class has own instance fields, run `\x01init_fields.call(dst)`
            // right after `super()` (never steal an enclosing class's `\x01init_fields`!).
            let nearest_has_own_fields = self
                .stack
                .iter()
                .rev()
                .find(|f| !f.chunk.is_arrow)
                .is_some_and(|f| f.has_own_inst_fields);
            if nearest_has_own_fields {
                let init_atom = self.interner.intern("\x01init_fields");
                let fn_idx = self.stack.len() - 1;
                if let Some(uv) = self.resolve_upvalue(fn_idx, init_atom) {
                    let init_fn = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::GetUpvalue, init_fn, uv, 0));
                    let this_slot = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::Move, this_slot, dst, 0));
                    let ign = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::with_flags(Op::CallThis, 0, ign, init_fn, this_slot));
                }
            }
            return Ok(());
        }

        // Plain function call (check `with` binding first when inside `with`!)
        let mut inner_callee = callee;
        while let ExprKind::Paren(p) = &inner_callee.kind {
            inner_callee = p;
        }
        if let ExprKind::Ident(atom) = inner_callee.kind {
            if self.cur().should_check_with(atom) {
                self.cur_mut().chunk.skip_jit = true;
                let fn_reg = self.cur_mut().alloc_reg();
                let this_reg = self.cur_mut().alloc_reg();
                let ic = self.cur_mut().add_prop_ic(atom);
                self.cur_mut().emit(Instr::with_flags(
                    Op::LoadSuperCtor,
                    16,
                    fn_reg,
                    this_reg,
                    ic,
                ));
                let found = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 13, found, fn_reg, 0));
                let j_normal = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, found, 0));
                let opt_jump = if optional {
                    Some(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, fn_reg, 0)))
                } else {
                    None
                };
                if !has_spread && args.len() <= 250 {
                    let base = self.cur_mut().alloc_regs(1 + args.len() as u16);
                    self.cur_mut().emit(Instr::new(Op::Move, base, this_reg, 0));
                    for (i, a) in args.iter().enumerate() {
                        if let CallArg::Expr(e) = a {
                            self.compile_expr_into(e, base + 1 + i as u16)?;
                        }
                    }
                    self.cur_mut().emit(Instr::with_flags(
                        Op::CallThis,
                        args.len() as u8,
                        dst,
                        fn_reg,
                        base,
                    ));
                } else {
                    let args_arr = self.compile_spread_args(args)?;
                    self.cur_mut().emit(Instr::new(Op::Move, dst, this_reg, 0));
                    self.cur_mut().emit(Instr::with_flags(
                        Op::CallSpread,
                        1,
                        dst,
                        fn_reg,
                        args_arr,
                    ));
                }
                let j_done = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                if let Some(oj) = opt_jump {
                    let null_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(oj, null_pc);
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                    let j_done2 = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let normal_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_normal, normal_pc);
                    let callee_reg = self.cur_mut().alloc_reg();
                    self.compile_read_ident_normal(atom, callee_reg);
                    let oj2 = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, callee_reg, 0));
                    if !has_spread && args.len() <= 250 {
                        let base = self.cur_mut().alloc_regs(args.len() as u16);
                        for (i, a) in args.iter().enumerate() {
                            if let CallArg::Expr(e) = a {
                                self.compile_expr_into(e, base + i as u16)?;
                            }
                        }
                        self.cur_mut().emit(Instr::with_flags(
                            Op::Call,
                            args.len() as u8,
                            dst,
                            callee_reg,
                            base,
                        ));
                    } else {
                        let args_arr = self.compile_spread_args(args)?;
                        self.cur_mut().emit(Instr::with_flags(Op::CallSpread, 0, dst, callee_reg, args_arr));
                    }
                    let j_done3 = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let null_pc2 = self.cur().current_pc();
                    self.cur_mut().patch_jump(oj2, null_pc2);
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                    let done_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(j_done, done_pc);
                    self.cur_mut().patch_jump(j_done2, done_pc);
                    self.cur_mut().patch_jump(j_done3, done_pc);
                    return Ok(());
                }
                let normal_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(j_normal, normal_pc);
                let callee_reg = self.cur_mut().alloc_reg();
                self.compile_read_ident_normal(atom, callee_reg);
                if !has_spread && args.len() <= 250 {
                    let base = self.cur_mut().alloc_regs(args.len() as u16);
                    for (i, a) in args.iter().enumerate() {
                        if let CallArg::Expr(e) = a {
                            self.compile_expr_into(e, base + i as u16)?;
                        }
                    }
                    self.cur_mut().emit(Instr::with_flags(
                        Op::Call,
                        args.len() as u8,
                        dst,
                        callee_reg,
                        base,
                    ));
                } else {
                    let args_arr = self.compile_spread_args(args)?;
                    self.cur_mut().emit(Instr::with_flags(Op::CallSpread, 0, dst, callee_reg, args_arr));
                }
                let done_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(j_done, done_pc);
                return Ok(());
            }
        }
        let args_may_mutate = args.iter().any(|a| match a {
            CallArg::Expr(e) | CallArg::Spread(e) => !self.expr_cannot_mutate_locals(e),
        });
        let callee_reg = self.compile_expr_ref_latched(callee, args_may_mutate)?;
        let null_jump = if optional {
            Some(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, callee_reg, 0)))
        } else {
            None
        };
        if !has_spread && args.len() <= 250 {
            let base = self.cur_mut().alloc_regs(args.len() as u16);
            for (i, a) in args.iter().enumerate() {
                if let CallArg::Expr(e) = a {
                    self.compile_expr_into(e, base + i as u16)?;
                }
            }
            self.cur_mut().emit(Instr::with_flags(
                Op::Call,
                args.len() as u8,
                dst,
                callee_reg,
                base,
            ));
        } else {
            let args_arr = self.compile_spread_args(args)?;
            self.cur_mut().emit(Instr::with_flags(Op::CallSpread, 0, dst, callee_reg, args_arr));
        }
        if let Some(j) = null_jump {
            let j_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
            let null_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(j, null_pc);
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
            let end_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(j_end, end_pc);
        }
        Ok(())
    }

    fn compile_new(&mut self, callee: &Expr, args: &[CallArg], dst: u16) -> Result<(), CompileError> {
        let args_may_mutate = args.iter().any(|a| match a {
            CallArg::Expr(e) | CallArg::Spread(e) => !self.expr_cannot_mutate_locals(e),
        });
        let callee_reg = self.compile_expr_ref_latched(callee, args_may_mutate)?;
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        if !has_spread && args.len() <= 250 {
            let base = self.cur_mut().alloc_regs(args.len() as u16);
            for (i, a) in args.iter().enumerate() {
                if let CallArg::Expr(e) = a {
                    self.compile_expr_into(e, base + i as u16)?;
                }
            }
            self.cur_mut().emit(Instr::with_flags(
                Op::Construct,
                args.len() as u8,
                dst,
                callee_reg,
                base,
            ));
        } else {
            let args_arr = self.compile_spread_args(args)?;
            self.cur_mut().emit(Instr::new(Op::ConstructSpread, dst, callee_reg, args_arr));
        }
        Ok(())
    }

    fn compile_spread_args(&mut self, args: &[CallArg]) -> Result<u16, CompileError> {
        let arr = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::NewArray, arr, 0, 0));
        for a in args {
            match a {
                CallArg::Expr(e) => {
                    let v = self.compile_expr_ref(e)?;
                    self.cur_mut().emit(Instr::new(Op::ArrayPush, arr, v, 0));
                }
                CallArg::Spread(e) => {
                    let v = self.compile_expr_ref(e)?;
                    self.cur_mut().emit(Instr::new(Op::ArraySpread, arr, v, 0));
                }
            }
        }
        Ok(arr)
    }

    fn compile_class(&mut self, cls: &Class, dst: u16) -> Result<(), CompileError> {
        self.compile_class_with_name(cls, dst, None)
    }

    fn compile_class_with_name(
        &mut self,
        cls: &Class,
        dst: u16,
        name_override: Option<Atom>,
    ) -> Result<(), CompileError> {
        let uid = GLOBAL_CLASS_UID.fetch_add(1, Ordering::Relaxed);
        let mut entries: Vec<(Atom, u16)> = Vec::new();
        for f in &cls.fields {
            if let PropKey::Private(raw) = f.key {
                if !entries.iter().any(|(k, _)| *k == raw) {
                    let slot = entries.len() as u16;
                    entries.push((raw, slot));
                }
            }
        }
        for m in &cls.methods {
            if let PropKey::Private(raw) = m.key {
                if !entries.iter().any(|(k, _)| *k == raw) {
                    let slot = entries.len() as u16;
                    entries.push((raw, slot));
                }
            }
        }
        let brand_atom = self.interner.intern(&format!("\x01priv_brand_{uid}"));
        let prev_floor = self.cur().temp_floor;
        self.class_priv_stack.push(ClassPrivTable { brand_atom, entries });
        let res = self.compile_class_inner(cls, uid, dst, name_override);
        self.class_priv_stack.pop();
        self.cur_mut().temp_floor = prev_floor;
        res
    }

    fn emit_define_class_field(
        &mut self,
        obj_reg: u16,
        key: &PropKey,
        val_reg: u16,
        is_anon_fn: bool,
    ) -> Result<(), CompileError> {
        let comp_flags = if is_anon_fn { 16 } else { 0 };
        match key {
            PropKey::Ident(atom) => {
                let ic = self.cur_mut().add_prop_ic(*atom);
                self.cur_mut().emit(Instr::with_flags(Op::DefineProp, 1, obj_reg, val_reg, ic));
            }
            PropKey::Private(raw) => {
                let (brand_atom, slot) = self.resolve_private_slot(*raw, Span::default())?;
                self.emit_define_private(obj_reg, brand_atom, slot, 0, val_reg);
            }
            PropKey::Str(s) => {
                let atom = self.interner.intern(s);
                let ic = self.cur_mut().add_prop_ic(atom);
                self.cur_mut().emit(Instr::with_flags(Op::DefineProp, 1, obj_reg, val_reg, ic));
            }
            PropKey::Int(i) => {
                let k = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, k, *i));
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineComputedProp,
                    comp_flags,
                    obj_reg,
                    k,
                    val_reg,
                ));
            }
            PropKey::Float(f) => {
                let k = self.cur_mut().alloc_reg();
                let ci = self.cur_mut().add_const(Constant::Float(*f));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineComputedProp,
                    comp_flags,
                    obj_reg,
                    k,
                    val_reg,
                ));
            }
            PropKey::Computed(e) => {
                let k = self.cur_mut().alloc_reg();
                self.compile_expr_into(e, k)?;
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineComputedProp,
                    comp_flags,
                    obj_reg,
                    k,
                    val_reg,
                ));
            }
        }
        Ok(())
    }

    fn compile_instance_field_inits(
        &mut self,
        fields: &[ClassField],
        key_atoms: &[Option<Atom>],
    ) -> Result<(), CompileError> {
        let this_reg = self.cur_mut().alloc_reg();
        self.emit_load_this(this_reg);
        for (i, f) in fields.iter().enumerate() {
            if f.is_static {
                continue;
            }
            let saved = self.cur().next_reg;
            let v = self.cur_mut().alloc_reg();
            let is_anon_fn = f.init.as_ref().is_some_and(expr_is_anon_fn_def);
            if let Some(init) = &f.init {
                let inferred = match &f.key {
                    PropKey::Ident(a) => Some(*a),
                    PropKey::Str(s) => Some(self.interner.intern(s)),
                    PropKey::Private(raw) => Some(*raw),
                    _ => None,
                };
                self.compile_expr_with_name(init, v, inferred)?;
            } else {
                self.cur_mut().emit(Instr::new(Op::LoadUndefined, v, 0, 0));
            }
            if let Some(fk_atom) = key_atoms.get(i).copied().flatten() {
                let k = self.cur_mut().alloc_reg();
                let fn_idx = self.stack.len() - 1;
                if let Some(uv) = self.resolve_upvalue(fn_idx, fk_atom) {
                    self.cur_mut().emit(Instr::new(Op::GetUpvalue, k, uv, 0));
                } else {
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, k, 0, 0));
                }
                let flags = if is_anon_fn { 16 } else { 0 };
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineComputedProp,
                    flags,
                    this_reg,
                    k,
                    v,
                ));
            } else {
                self.emit_define_class_field(this_reg, &f.key, v, is_anon_fn)?;
            }
            self.cur_mut().free_temps_to(saved);
        }
        self.cur_mut().free_temps_to(this_reg);
        Ok(())
    }

    fn compile_class_inner(
        &mut self,
        cls: &Class,
        uid: u64,
        dst: u16,
        name_override: Option<Atom>,
    ) -> Result<(), CompileError> {
        // Guard against clobbering `dst` AND caller temporaries when `end_scope()` runs inside
        // a class expression (e.g. `{ a: 1, b: class extends Base { x = 1 }, c: ... }` or `with`).
        let prev_floor = self.cur().temp_floor;
        let out = if self.is_local_reg(dst) {
            self.cur_mut().alloc_reg()
        } else {
            dst
        };
        self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);
        let has_inst_fields = cls.fields.iter().any(|f| !f.is_static);
        let has_computed_field = cls.fields.iter().any(|f| matches!(f.key, PropKey::Computed(_)));
        let is_derived = cls.super_class.is_some();
        let has_priv = !self.class_priv_stack.last().unwrap().entries.is_empty();
        let has_inst_priv_methods = cls
            .methods
            .iter()
            .any(|m| !m.is_static && matches!(m.key, PropKey::Private(_)));
        let has_inst_inits = has_inst_fields || has_inst_priv_methods;
        let has_inner_scope = cls.name.is_some() || has_inst_inits || has_computed_field || has_priv;
        if has_inner_scope {
            self.cur_mut().begin_scope();
        }
        // Mint fresh per-evaluation private brand ID (ECMA-262 §15.7.14 PrivateBrand)
        if has_priv {
            let brand_atom = self.class_priv_stack.last().unwrap().brand_atom;
            let brand_reg = self.cur_mut().declare_local(brand_atom, true);
            self.cur_mut().chunk.skip_jit = true;
            self.cur_mut()
                .emit(Instr::with_flags(Op::LoadSuperCtor, 36, brand_reg, 0, 0));
        }
        // Pre-declare synthetic locals for computed field keys so constructors/init_fields
        // capture them by upvalue while the expressions evaluate at class definition time!
        let mut field_key_atoms: Vec<Option<Atom>> = Vec::with_capacity(cls.fields.len());
        let mut field_key_regs: Vec<Option<u16>> = Vec::with_capacity(cls.fields.len());
        for (i, f) in cls.fields.iter().enumerate() {
            if matches!(f.key, PropKey::Computed(_)) {
                let fk_atom = self.interner.intern(&format!("\x01fk_{uid}_{i}"));
                let fk_reg = self.cur_mut().declare_local(fk_atom, false);
                self.cur_mut().emit(Instr::new(Op::LoadUndefined, fk_reg, 0, 0));
                field_key_atoms.push(Some(fk_atom));
                field_key_regs.push(Some(fk_reg));
            } else {
                field_key_atoms.push(None);
                field_key_regs.push(None);
            }
        }
        // Pre-declare synthetic locals for instance private methods/accessors so `\x01init_fields`
        // can brand each instance in declaration order before instance fields execute!
        let mut inst_priv_method_entries: Vec<(u16, u16, Atom)> = Vec::new();
        let mut inst_priv_method_regs: Vec<Option<u16>> = vec![None; cls.methods.len()];
        for (mi, m) in cls.methods.iter().enumerate() {
            if !m.is_static {
                if let PropKey::Private(raw) = m.key {
                    let (_, slot) = self.resolve_private_slot(raw, m.func.span)?;
                    let kind = match m.kind {
                        MethodKind::Method => 1u16,
                        MethodKind::Getter => 2u16,
                        MethodKind::Setter => 3u16,
                    };
                    let pm_atom = self.interner.intern(&format!("\x01pm_{uid}_{mi}"));
                    let pm_reg = self.cur_mut().declare_local(pm_atom, false);
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, pm_reg, 0, 0));
                    inst_priv_method_entries.push((slot, kind, pm_atom));
                    inst_priv_method_regs[mi] = Some(pm_reg);
                }
            }
        }
        // Inner immutable class name binding (`var C = class Inner { static make() { return new Inner(); } }`)
        let inner_cls_reg = if let Some(cls_name) = cls.name {
            let r = self.cur_mut().declare_local_kind(cls_name, 1);
            if let Some(loc) = self.cur_mut().locals.last_mut() {
                loc.is_tdz_checked = true;
            }
            self.cur_mut().chunk.skip_jit = true;
            self.cur_mut().emit(Instr::with_flags(Op::LoadSuperCtor, 5, r, 0, 0));
            Some(r)
        } else {
            None
        };
        // `init_fields` and `ctor_fn` can never be invoked until AFTER `inner_cls_reg` is
        // bound to `out` in Phase 2, so temporarily clear `is_tdz_checked` while compiling
        // them to keep class constructors & field initializers eligible for Baseline/Tier-2 JIT!
        if let Some(ir) = inner_cls_reg {
            if let Some(loc) = self.cur_mut().locals.iter_mut().rev().find(|l| l.reg == ir) {
                loc.is_tdz_checked = false;
            }
        }
        // Compile `\x01init_fields` helper closure for BOTH base and derived classes whenever
        // there are instance fields or instance private methods/accessors (ECMA-262 §7.3.30).
        // Running it via `CallThis` guarantees outer-scope resolution + `new.target === undefined`
        // + execution BEFORE base-class constructor parameter defaults!
        let init_fields_reg = if has_inst_inits {
            let init_fn = Function {
                name: None,
                params: Vec::new(),
                body: Vec::new(),
                is_async: false,
                is_generator: false,
                is_arrow: false,
                is_strict: true,
                span: cls.span,
            };
            let init_ci = self.compile_function_opts(
                &init_fn,
                FnCompileOpts {
                    instance_fields: if has_inst_fields {
                        Some((&cls.fields, &field_key_atoms))
                    } else {
                        None
                    },
                    inst_priv_methods: if inst_priv_method_entries.is_empty() {
                        None
                    } else {
                        Some(&inst_priv_method_entries)
                    },
                    ..FnCompileOpts::default()
                },
            )?;
            let init_atom = self.interner.intern("\x01init_fields");
            let init_reg = self.cur_mut().declare_local(init_atom, true);
            self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, init_reg, init_ci));
            Some(init_reg)
        } else {
            None
        };

        let ctor_name = cls.name.or(name_override);
        let ctor_fn = if let Some(c) = &cls.constructor {
            Function {
                name: ctor_name,
                params: c.params.clone(),
                body: c.body.clone(),
                is_async: false,
                is_generator: false,
                is_arrow: false,
                is_strict: true,
                span: c.span,
            }
        } else if is_derived {
            // Default derived constructor: `constructor(...__args) { super(...__args); }`
            let args_atom = self.interner.intern("\x01super_args");
            Function {
                name: ctor_name,
                params: vec![Param {
                    pattern: BindingPattern::Ident(args_atom, cls.span),
                    default: None,
                    is_rest: true,
                }],
                body: vec![Stmt {
                    kind: StmtKind::Expr(Expr {
                        kind: ExprKind::Call {
                            callee: Box::new(Expr { kind: ExprKind::Super, span: cls.span }),
                            args: vec![CallArg::Spread(Expr {
                                kind: ExprKind::Ident(args_atom),
                                span: cls.span,
                            })],
                            optional: false,
                        },
                        span: cls.span,
                    }),
                    span: cls.span,
                }],
                is_async: false,
                is_generator: false,
                is_arrow: false,
                is_strict: true,
                span: cls.span,
            }
        } else {
            Function {
                name: ctor_name,
                params: Vec::new(),
                body: Vec::new(),
                is_async: false,
                is_generator: false,
                is_arrow: false,
                is_strict: true,
                span: cls.span,
            }
        };

        let ctor_ci = self.compile_function_opts(
            &ctor_fn,
            FnCompileOpts {
                is_class_ctor: true,
                is_derived_ctor: is_derived,
                has_own_inst_fields: has_inst_inits,
                instance_fields: None,
                ..FnCompileOpts::default()
            },
        )?;
        let ctor_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, ctor_reg, ctor_ci));

        // Restore `is_tdz_checked = true` across `extends` and Phase 1 computed element keys!
        if let Some(ir) = inner_cls_reg {
            if let Some(loc) = self.cur_mut().locals.iter_mut().rev().find(|l| l.reg == ir) {
                loc.is_tdz_checked = true;
            }
        }

        let super_reg = if let Some(sc) = &cls.super_class {
            self.compile_expr_ref(sc)?
        } else {
            0xFFFF
        };
        self.cur_mut().emit(Instr::new(Op::CreateClass, out, ctor_reg, super_reg));

        let proto_reg = self.cur_mut().alloc_reg();
        let proto_ic = self.cur_mut().add_prop_ic(atoms::PROTOTYPE);
        self.cur_mut().emit(Instr::new(Op::GetProp, proto_reg, out, proto_ic));

        if let Some(init_reg) = init_fields_reg {
            let mut inst_uses = InnerArrowUses::default();
            for f in &cls.fields {
                if !f.is_static {
                    if let Some(init) = &f.init {
                        scan_expr_meta(init, true, false, &mut inst_uses);
                    }
                }
            }
            if inst_uses.uses_super_prop {
                self.cur_mut().emit(Instr::with_flags(
                    Op::LoadSuperCtor,
                    32,
                    0,
                    init_reg,
                    proto_reg,
                ));
            }
        }

        // Allocate registers for pre-evaluated computed method keys and protect them below `temp_floor`.
        let mut method_key_regs: Vec<Option<u16>> = Vec::with_capacity(cls.methods.len());
        for m in &cls.methods {
            if matches!(m.key, PropKey::Computed(_)) {
                let r = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::LoadUndefined, r, 0, 0));
                method_key_regs.push(Some(r));
            } else {
                method_key_regs.push(None);
            }
        }
        self.cur_mut().temp_floor = self.cur().next_reg.max(prev_floor);

        // Phase 1 (ECMA-262 §15.7.14): evaluate ALL computed element keys (methods + fields)
        // in exact source order while `inner_cls_reg` is STILL in TDZ!
        let default_order: Vec<ClassElemRef>;
        let elem_order: &[ClassElemRef] = if cls.elements_order.is_empty() {
            default_order = (0..cls.methods.len())
                .map(ClassElemRef::Method)
                .chain((0..cls.fields.len()).map(ClassElemRef::Field))
                .chain((0..cls.static_blocks.len()).map(ClassElemRef::StaticBlock))
                .collect();
            &default_order
        } else {
            &cls.elements_order
        };
        for &eref in elem_order {
            match eref {
                ClassElemRef::Method(mi) => {
                    if let (PropKey::Computed(e), Some(mk_reg)) =
                        (&cls.methods[mi].key, method_key_regs[mi])
                    {
                        let saved_k = self.cur().next_reg;
                        let raw = self.cur_mut().alloc_reg();
                        self.compile_expr_into(e, raw)?;
                        self.cur_mut().chunk.skip_jit = true;
                        self.cur_mut()
                            .emit(Instr::with_flags(Op::LoadSuperCtor, 21, mk_reg, raw, 0));
                        self.cur_mut().free_temps_to(saved_k);
                    }
                }
                ClassElemRef::Field(fi) => {
                    if let (PropKey::Computed(e), Some(fk_reg)) =
                        (&cls.fields[fi].key, field_key_regs[fi])
                    {
                        let saved_k = self.cur().next_reg;
                        let raw = self.cur_mut().alloc_reg();
                        self.compile_expr_into(e, raw)?;
                        self.cur_mut().chunk.skip_jit = true;
                        self.cur_mut()
                            .emit(Instr::with_flags(Op::LoadSuperCtor, 21, fk_reg, raw, 0));
                        self.cur_mut().free_temps_to(saved_k);
                    }
                }
                ClassElemRef::StaticBlock(_) => {}
            }
        }

        // Phase 2: bind inner class name AFTER all computed keys have finished evaluating,
        // and clear `is_tdz_checked` so class methods / static initializers stay JIT-eligible!
        if let Some(ir) = inner_cls_reg {
            self.cur_mut().emit(Instr::new(Op::Move, ir, out, 0));
            if let Some(loc) = self.cur_mut().locals.iter_mut().rev().find(|l| l.reg == ir) {
                loc.is_tdz_checked = false;
            }
        }

        // Phase 3: compile & install ALL methods (public + static private + instance private)
        for (mi, m) in cls.methods.iter().enumerate() {
            let m_saved = self.cur().next_reg;
            if let PropKey::Private(raw) = m.key {
                let (brand_atom, slot) = self.resolve_private_slot(raw, m.func.span)?;
                let raw_s = self.interner.resolve(raw).to_owned();
                let fn_name = match m.kind {
                    MethodKind::Method => raw,
                    MethodKind::Getter => self.interner.intern(&format!("get {raw_s}")),
                    MethodKind::Setter => self.interner.intern(&format!("set {raw_s}")),
                };
                let ci = self.compile_function_full(&m.func, !m.func.is_generator, Some(fn_name))?;
                let fn_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, fn_reg, ci));
                let home = if m.is_static { out } else { proto_reg };
                self.cur_mut()
                    .emit(Instr::with_flags(Op::LoadSuperCtor, 32, 0, fn_reg, home));
                if m.is_static {
                    let kind = match m.kind {
                        MethodKind::Method => 1u16,
                        MethodKind::Getter => 2u16,
                        MethodKind::Setter => 3u16,
                    };
                    self.emit_define_private(out, brand_atom, slot, kind, fn_reg);
                } else if let Some(pm_reg) = inst_priv_method_regs[mi] {
                    self.cur_mut().emit(Instr::new(Op::Move, pm_reg, fn_reg, 0));
                }
                self.cur_mut().free_temps_to(m_saved);
                continue;
            }
            let ci = self.compile_function_ex(&m.func, !m.func.is_generator)?;
            let fn_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, fn_reg, ci));
            let target = if m.is_static { out } else { proto_reg };
            let kind_bits: u8 = match m.kind {
                MethodKind::Method => 0,
                MethodKind::Getter => 1,
                MethodKind::Setter => 2,
            };
            if let Some(mk_reg) = method_key_regs[mi] {
                // Bit 2 (4) = non-enumerable, bit 3 (8) = method/accessor (home_proto + name)
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineComputedProp,
                    kind_bits | 4 | 8,
                    target,
                    mk_reg,
                    fn_reg,
                ));
            } else if let Some(atom) = self.prop_key_static_atom(&m.key) {
                let ic = self.cur_mut().add_prop_ic(atom);
                // Bit 2 (4) marks class methods/accessors as non-enumerable!
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineMethod,
                    kind_bits | 4,
                    target,
                    fn_reg,
                    ic,
                ));
            } else {
                let k = self.compile_prop_key_to_reg(&m.key)?;
                self.cur_mut().emit(Instr::with_flags(
                    Op::DefineComputedProp,
                    kind_bits | 4 | 8,
                    target,
                    k,
                    fn_reg,
                ));
            }
            self.cur_mut().free_temps_to(m_saved);
        }

        // Phase 4: run static fields and `static {}` blocks interleaved in exact source order!
        for &eref in elem_order {
            match eref {
                ClassElemRef::Field(i) => {
                    let f = &cls.fields[i];
                    if !f.is_static {
                        continue;
                    }
                    let sf_saved = self.cur().next_reg;
                    let v = self.cur_mut().alloc_reg();
                    let is_anon_fn = f.init.as_ref().is_some_and(expr_is_anon_fn_def);
                    if let Some(init) = &f.init {
                        let init_fn = Function {
                            name: None,
                            params: Vec::new(),
                            body: vec![Stmt {
                                kind: StmtKind::Return(Some(init.clone())),
                                span: init.span,
                            }],
                            is_async: false,
                            is_generator: false,
                            is_arrow: false,
                            is_strict: true,
                            span: init.span,
                        };
                        let static_inferred = match &f.key {
                            PropKey::Ident(a) => Some(*a),
                            PropKey::Str(s) => Some(self.interner.intern(s)),
                            PropKey::Private(raw) => Some(*raw),
                            _ => None,
                        };
                        let ci = self.compile_function_opts(
                            &init_fn,
                            FnCompileOpts {
                                return_inferred_name: static_inferred,
                                ..FnCompileOpts::default()
                            },
                        )?;
                        let fn_reg = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, fn_reg, ci));
                        let mut sf_uses = InnerArrowUses::default();
                        scan_expr_meta(init, true, false, &mut sf_uses);
                        if sf_uses.uses_super_prop {
                            self.cur_mut().emit(Instr::with_flags(
                                Op::LoadSuperCtor,
                                32,
                                0,
                                fn_reg,
                                out,
                            ));
                        }
                        let this_reg = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::Move, this_reg, out, 0));
                        self.cur_mut()
                            .emit(Instr::with_flags(Op::CallThis, 0, v, fn_reg, this_reg));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, v, 0, 0));
                    }
                    if let Some(fk_reg) = field_key_regs[i] {
                        let flags = if is_anon_fn { 16 } else { 0 };
                        self.cur_mut().emit(Instr::with_flags(
                            Op::DefineComputedProp,
                            flags,
                            out,
                            fk_reg,
                            v,
                        ));
                    } else {
                        self.emit_define_class_field(out, &f.key, v, is_anon_fn)?;
                    }
                    self.cur_mut().free_temps_to(sf_saved);
                }
                ClassElemRef::StaticBlock(si) => {
                    let blk = &cls.static_blocks[si];
                    let blk_fn = Function {
                        name: None,
                        params: Vec::new(),
                        body: blk.clone(),
                        is_async: false,
                        is_generator: false,
                        is_arrow: false,
                        is_strict: true,
                        span: cls.span,
                    };
                    let ci = self.compile_function(&blk_fn)?;
                    let fn_reg = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, fn_reg, ci));
                    let mut blk_uses = InnerArrowUses::default();
                    for s in blk {
                        scan_stmt_meta(s, true, false, &mut blk_uses);
                    }
                    if blk_uses.uses_super_prop {
                        self.cur_mut().emit(Instr::with_flags(
                            Op::LoadSuperCtor,
                            32,
                            0,
                            fn_reg,
                            out,
                        ));
                    }
                    let this_reg = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::Move, this_reg, out, 0));
                    let res_reg = self.cur_mut().alloc_reg();
                    self.cur_mut()
                        .emit(Instr::with_flags(Op::CallThis, 0, res_reg, fn_reg, this_reg));
                    self.cur_mut().free_temps_to(fn_reg);
                }
                ClassElemRef::Method(_) => {}
            }
        }
        if has_inner_scope {
            self.cur_mut().end_scope();
        }
        self.cur_mut().temp_floor = prev_floor;
        if out != dst {
            self.cur_mut().emit(Instr::new(Op::Move, dst, out, 0));
            self.cur_mut().free_temps_to(out);
        }
        Ok(())
    }

    fn compile_optional_chain(&mut self, expr: &Expr, dst: u16) -> Result<(), CompileError> {
        let mut short_jumps = Vec::new();
        let (_, _) = self.compile_opt_step(expr, dst, &mut short_jumps)?;
        let j_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
        let null_pc = self.cur().current_pc();
        for j in short_jumps {
            self.cur_mut().patch_jump(j, null_pc);
        }
        self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
        let end_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(j_end, end_pc);
        Ok(())
    }

    /// Recursively emits an optional-chaining expression, returning `(value_reg, receiver_reg_opt)`
    /// while collecting all short-circuit `JumpIfNullish` instructions into `short_jumps`.
    fn compile_opt_step(
        &mut self,
        expr: &Expr,
        dst: u16,
        short_jumps: &mut Vec<usize>,
    ) -> Result<(u16, Option<u16>), CompileError> {
        match &expr.kind {
            ExprKind::Member { object, prop, optional } => {
                if matches!(object.kind, ExprKind::Super) {
                    let recv = self.cur_mut().alloc_reg();
                    self.emit_load_this(recv);
                    self.emit_load_super_proto(dst);
                    let ic = self.cur_mut().add_prop_ic(*prop);
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        22,
                        dst,
                        recv,
                        ic,
                    ));
                    return Ok((dst, Some(recv)));
                }
                let obj_reg = self.cur_mut().alloc_reg();
                if is_optional_chain(object) {
                    self.compile_opt_step(object, obj_reg, short_jumps)?;
                } else {
                    self.compile_expr_into(object, obj_reg)?;
                }
                if *optional {
                    short_jumps.push(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, obj_reg, 0)));
                }
                if *prop == atoms::LENGTH {
                    self.cur_mut().emit(Instr::new(Op::GetLength, dst, obj_reg, 0));
                } else {
                    let ic = self.cur_mut().add_prop_ic(*prop);
                    self.cur_mut().emit(Instr::new(Op::GetProp, dst, obj_reg, ic));
                }
                Ok((dst, Some(obj_reg)))
            }
            ExprKind::PrivateMember { object, prop, optional } => {
                let (brand_atom, slot) = self.resolve_private_slot(*prop, expr.span)?;
                let obj_reg = self.cur_mut().alloc_reg();
                if is_optional_chain(object) {
                    self.compile_opt_step(object, obj_reg, short_jumps)?;
                } else {
                    self.compile_expr_into(object, obj_reg)?;
                }
                if *optional {
                    short_jumps.push(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, obj_reg, 0)));
                }
                self.emit_get_private(obj_reg, brand_atom, slot, dst);
                Ok((dst, Some(obj_reg)))
            }
            ExprKind::Index { object, index, optional } => {
                if matches!(object.kind, ExprKind::Super) {
                    self.cur_mut().chunk.skip_jit = true;
                    let recv = self.cur_mut().alloc_reg();
                    self.emit_load_this(recv);
                    let raw_idx = self.compile_expr_ref(index)?;
                    let idx_reg = if raw_idx == dst {
                        let t = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::new(Op::Move, t, raw_idx, 0));
                        t
                    } else {
                        raw_idx
                    };
                    self.emit_load_super_proto(dst);
                    self.cur_mut().emit(Instr::with_flags(
                        Op::LoadSuperCtor,
                        23,
                        dst,
                        recv,
                        idx_reg,
                    ));
                    return Ok((dst, Some(recv)));
                }
                let obj_reg = self.cur_mut().alloc_reg();
                if is_optional_chain(object) {
                    self.compile_opt_step(object, obj_reg, short_jumps)?;
                } else {
                    self.compile_expr_into(object, obj_reg)?;
                }
                if *optional {
                    short_jumps.push(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, obj_reg, 0)));
                }
                let idx_reg = self.compile_expr_ref(index)?;
                self.cur_mut().emit(Instr::new(Op::GetElem, dst, obj_reg, idx_reg));
                Ok((dst, Some(obj_reg)))
            }
            ExprKind::Call { callee, args, optional } => {
                let callee_reg = self.cur_mut().alloc_reg();
                let recv_opt = match &callee.kind {
                    ExprKind::Member { .. } | ExprKind::PrivateMember { .. } | ExprKind::Index { .. } => {
                        self.compile_opt_step(callee, callee_reg, short_jumps)?.1
                    }
                    _ => {
                        if is_optional_chain(callee) {
                            self.compile_opt_step(callee, callee_reg, short_jumps)?;
                        } else {
                            self.compile_expr_into(callee, callee_reg)?;
                        }
                        None
                    }
                };
                if *optional {
                    short_jumps.push(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, callee_reg, 0)));
                }
                let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
                if !has_spread && args.len() <= 250 {
                    if let Some(recv) = recv_opt {
                        let base = self.cur_mut().alloc_regs(1 + args.len() as u16);
                        self.cur_mut().emit(Instr::new(Op::Move, base, recv, 0));
                        for (i, a) in args.iter().enumerate() {
                            if let CallArg::Expr(e) = a {
                                self.compile_expr_into(e, base + 1 + i as u16)?;
                            }
                        }
                        self.cur_mut().emit(Instr::with_flags(
                            Op::CallThis,
                            args.len() as u8,
                            dst,
                            callee_reg,
                            base,
                        ));
                    } else {
                        let base = self.cur_mut().alloc_regs(args.len() as u16);
                        for (i, a) in args.iter().enumerate() {
                            if let CallArg::Expr(e) = a {
                                self.compile_expr_into(e, base + i as u16)?;
                            }
                        }
                        self.cur_mut().emit(Instr::with_flags(
                            Op::Call,
                            args.len() as u8,
                            dst,
                            callee_reg,
                            base,
                        ));
                    }
                } else {
                    let args_arr = self.compile_spread_args(args)?;
                    if let Some(recv) = recv_opt {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, recv, 0));
                        self.cur_mut().emit(Instr::with_flags(Op::CallSpread, 1, dst, callee_reg, args_arr));
                    } else {
                        self.cur_mut().emit(Instr::with_flags(Op::CallSpread, 0, dst, callee_reg, args_arr));
                    }
                }
                Ok((dst, None))
            }
            _ => {
                self.compile_expr_into(expr, dst)?;
                Ok((dst, None))
            }
        }
    }
}

fn expr_is_anon_fn_def(expr: &Expr) -> bool {
    let mut cur = expr;
    while let ExprKind::Paren(inner) = &cur.kind {
        cur = inner;
    }
    match &cur.kind {
        ExprKind::FnExpr(f) | ExprKind::Arrow(f) => f.name.is_none(),
        ExprKind::ClassExpr(c) => c.name.is_none(),
        _ => false,
    }
}

fn is_optional_chain(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Member { object, optional, .. }
        | ExprKind::PrivateMember { object, optional, .. }
        | ExprKind::Index { object, optional, .. } => *optional || is_optional_chain(object),
        ExprKind::Call { callee, optional, .. } => *optional || is_optional_chain(callee),
        _ => false,
    }
}

enum PreparedTarget<'a> {
    Ident(Atom),
    WithIdent { wobj_reg: u16, atom: Atom },
    Member { obj_reg: u16, prop: Atom },
    PrivateMember { obj_reg: u16, brand_atom: Atom, slot: u16 },
    Index { obj_reg: u16, idx_reg: u16 },
    SuperMember { sp_recv_base: u16, prop: Atom },
    SuperIndex { sp_recv_base: u16, idx_reg: u16 },
    Nested(&'a Expr),
}

fn params_have_any_expr(params: &[Param]) -> bool {
    params
        .iter()
        .any(|p| p.default.is_some() || pattern_has_expr(&p.pattern))
}

fn collect_var_names_in_stmts(stmts: &[Stmt], out: &mut Vec<Atom>) {
    for s in stmts {
        collect_var_names_in_stmt(s, out);
    }
}

fn collect_var_names_in_stmt(s: &Stmt, out: &mut Vec<Atom>) {
    match &s.kind {
        StmtKind::VarDecl {
            kind: VarKind::Var,
            decls,
        } => {
            for d in decls {
                collect_pattern_names(&d.pattern, out);
            }
        }
        StmtKind::Block(ss) => collect_var_names_in_stmts(ss, out),
        StmtKind::If {
            consequent,
            alternate,
            ..
        } => {
            collect_var_names_in_stmt(consequent, out);
            if let Some(a) = alternate {
                collect_var_names_in_stmt(a, out);
            }
        }
        StmtKind::While { body, .. }
        | StmtKind::DoWhile { body, .. }
        | StmtKind::Labeled { body, .. }
        | StmtKind::With { body, .. } => collect_var_names_in_stmt(body, out),
        StmtKind::For { init, body, .. } => {
            if let Some(ForInit::VarDecl(VarKind::Var, ds)) = init {
                for d in ds {
                    collect_pattern_names(&d.pattern, out);
                }
            }
            collect_var_names_in_stmt(body, out);
        }
        StmtKind::ForIn { lhs, body, .. } | StmtKind::ForOf { lhs, body, .. } => {
            if let ForLhs::VarDecl(VarKind::Var, pat) = lhs {
                collect_pattern_names(pat, out);
            }
            collect_var_names_in_stmt(body, out);
        }
        StmtKind::Switch { cases, .. } => {
            for c in cases {
                collect_var_names_in_stmts(&c.consequent, out);
            }
        }
        StmtKind::Try {
            block,
            catch,
            finally,
        } => {
            collect_var_names_in_stmts(block, out);
            if let Some(c) = catch {
                collect_var_names_in_stmts(&c.body, out);
            }
            if let Some(f) = finally {
                collect_var_names_in_stmts(f, out);
            }
        }
        _ => {}
    }
}

fn collect_top_lex_names(stmts: &[Stmt], out: &mut Vec<Atom>) {
    for s in stmts {
        match &s.kind {
            StmtKind::VarDecl {
                kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                decls,
            } => {
                for d in decls {
                    collect_pattern_names(&d.pattern, out);
                }
            }
            StmtKind::ClassDecl(c) => {
                if let Some(n) = c.name {
                    if !out.contains(&n) {
                        out.push(n);
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_annex_b_block_fns(
    stmts: &[Stmt],
    blocked: &[Atom],
    out: &mut Vec<Atom>,
    in_block: bool,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::FnDecl(f) if in_block && !f.is_async && !f.is_generator => {
                if let Some(n) = f.name {
                    if !blocked.contains(&n) && !out.contains(&n) {
                        out.push(n);
                    }
                }
            }
            StmtKind::Block(ss) => {
                let mut inner_blocked = blocked.to_vec();
                collect_top_lex_names(ss, &mut inner_blocked);
                collect_annex_b_block_fns(ss, &inner_blocked, out, true);
            }
            StmtKind::If {
                consequent,
                alternate,
                ..
            } => {
                collect_annex_b_block_fns_stmt(consequent, blocked, out);
                if let Some(a) = alternate {
                    collect_annex_b_block_fns_stmt(a, blocked, out);
                }
            }
            StmtKind::While { body, .. }
            | StmtKind::DoWhile { body, .. }
            | StmtKind::Labeled { body, .. }
            | StmtKind::With { body, .. } => {
                collect_annex_b_block_fns_stmt(body, blocked, out);
            }
            StmtKind::For { init, body, .. } => {
                let mut inner_blocked = blocked.to_vec();
                if let Some(ForInit::VarDecl(
                    VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                    ds,
                )) = init
                {
                    for d in ds {
                        collect_pattern_names(&d.pattern, &mut inner_blocked);
                    }
                }
                collect_annex_b_block_fns_stmt(body, &inner_blocked, out);
            }
            StmtKind::ForIn { lhs, body, .. } | StmtKind::ForOf { lhs, body, .. } => {
                let mut inner_blocked = blocked.to_vec();
                if let ForLhs::VarDecl(
                    VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                    pat,
                ) = lhs
                {
                    collect_pattern_names(pat, &mut inner_blocked);
                }
                collect_annex_b_block_fns_stmt(body, &inner_blocked, out);
            }
            StmtKind::Switch { cases, .. } => {
                let mut inner_blocked = blocked.to_vec();
                for c in cases {
                    collect_top_lex_names(&c.consequent, &mut inner_blocked);
                }
                for c in cases {
                    collect_annex_b_block_fns(&c.consequent, &inner_blocked, out, true);
                }
            }
            StmtKind::Try {
                block,
                catch,
                finally,
            } => {
                let mut b_blocked = blocked.to_vec();
                collect_top_lex_names(block, &mut b_blocked);
                collect_annex_b_block_fns(block, &b_blocked, out, true);
                if let Some(c) = catch {
                    let mut c_blocked = blocked.to_vec();
                    if let Some(pat) = &c.param {
                        collect_pattern_names(pat, &mut c_blocked);
                    }
                    collect_top_lex_names(&c.body, &mut c_blocked);
                    collect_annex_b_block_fns(&c.body, &c_blocked, out, true);
                }
                if let Some(f) = finally {
                    let mut f_blocked = blocked.to_vec();
                    collect_top_lex_names(f, &mut f_blocked);
                    collect_annex_b_block_fns(f, &f_blocked, out, true);
                }
            }
            _ => {}
        }
    }
}

fn collect_annex_b_block_fns_stmt(s: &Stmt, blocked: &[Atom], out: &mut Vec<Atom>) {
    match &s.kind {
        StmtKind::FnDecl(f) => {
            if !f.is_async && !f.is_generator {
                if let Some(n) = f.name {
                    if !blocked.contains(&n) && !out.contains(&n) {
                        out.push(n);
                    }
                }
            }
        }
        StmtKind::Block(ss) => {
            let mut inner_blocked = blocked.to_vec();
            collect_top_lex_names(ss, &mut inner_blocked);
            collect_annex_b_block_fns(ss, &inner_blocked, out, true);
        }
        _ => collect_annex_b_block_fns(std::slice::from_ref(s), blocked, out, true),
    }
}

fn params_need_tdz(params: &[Param]) -> bool {
    // Collect all parameter names declared at or after each parameter index so we can
    // skip the heavy TDZ + skip_jit path for simple defaults like `function f(a, b = 10)`.
    let mut names_per_param: Vec<Vec<Atom>> = Vec::with_capacity(params.len());
    for p in params {
        let mut names = Vec::new();
        collect_pattern_names(&p.pattern, &mut names);
        names_per_param.push(names);
    }
    for (i, p) in params.iter().enumerate() {
        if pattern_has_expr(&p.pattern) {
            return true;
        }
        if let Some(def) = &p.default {
            if !matches!(&p.pattern, BindingPattern::Ident(_, _)) {
                return true;
            }
            let mut uninit: Vec<Atom> = Vec::new();
            for group in &names_per_param[i..] {
                uninit.extend(group.iter().copied());
            }
            if !expr_is_tdz_safe_default(def, &uninit) {
                return true;
            }
        }
    }
    false
}

fn expr_is_tdz_safe_default(expr: &Expr, uninit: &[Atom]) -> bool {
    match &expr.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Str(_)
        | ExprKind::Bool(_)
        | ExprKind::Null
        | ExprKind::BigInt(_)
        | ExprKind::RegExp { .. }
        | ExprKind::This => true,
        ExprKind::Ident(a) => !uninit.contains(a),
        ExprKind::Paren(inner) => expr_is_tdz_safe_default(inner, uninit),
        ExprKind::Unary { arg, .. } => expr_is_tdz_safe_default(arg, uninit),
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
            expr_is_tdz_safe_default(lhs, uninit) && expr_is_tdz_safe_default(rhs, uninit)
        }
        ExprKind::Conditional { test, consequent, alternate } => {
            expr_is_tdz_safe_default(test, uninit)
                && expr_is_tdz_safe_default(consequent, uninit)
                && expr_is_tdz_safe_default(alternate, uninit)
        }
        ExprKind::Array(elems) => elems.iter().all(|e| match e {
            ArrayElem::Hole => true,
            ArrayElem::Expr(x) | ArrayElem::Spread(x, _) => expr_is_tdz_safe_default(x, uninit),
        }),
        ExprKind::Object(props) => props.iter().all(|p| match p {
            ObjProp::KeyValue { key, value, .. } => {
                let key_ok = match key {
                    PropKey::Ident(_) | PropKey::Str(_) | PropKey::Int(_) | PropKey::Float(_) => true,
                    PropKey::Computed(k) => expr_is_tdz_safe_default(k, uninit),
                    PropKey::Private(_) => false,
                };
                key_ok && expr_is_tdz_safe_default(value, uninit)
            }
            ObjProp::Spread(e, _) => expr_is_tdz_safe_default(e, uninit),
            _ => false,
        }),
        ExprKind::Member { object, .. } => expr_is_tdz_safe_default(object, uninit),
        ExprKind::Index { object, index, .. } => {
            expr_is_tdz_safe_default(object, uninit) && expr_is_tdz_safe_default(index, uninit)
        }
        ExprKind::Template { exprs, .. } => {
            exprs.iter().all(|e| expr_is_tdz_safe_default(e, uninit))
        }
        ExprKind::TemplateObject { .. } => true,
        _ => false,
    }
}

fn pattern_has_expr(pat: &BindingPattern) -> bool {
    match pat {
        BindingPattern::Ident(_, _) => false,
        BindingPattern::Array { elems, rest, .. } => {
            elems.iter().flatten().any(|e| e.default.is_some() || pattern_has_expr(&e.pattern))
                || rest.as_deref().is_some_and(pattern_has_expr)
        }
        BindingPattern::Object { props, .. } => props.iter().any(|p| {
            matches!(p.key, PropKey::Computed(_))
                || p.default.is_some()
                || pattern_has_expr(&p.pattern)
        }),
    }
}

fn collect_pattern_names(pat: &BindingPattern, out: &mut Vec<Atom>) {
    match pat {
        BindingPattern::Ident(a, _) => out.push(*a),
        BindingPattern::Array { elems, rest, .. } => {
            for e in elems.iter().flatten() {
                collect_pattern_names(&e.pattern, out);
            }
            if let Some(r) = rest {
                collect_pattern_names(r, out);
            }
        }
        BindingPattern::Object { props, rest, .. } => {
            for p in props {
                collect_pattern_names(&p.pattern, out);
            }
            if let Some(r) = rest {
                out.push(*r);
            }
        }
    }
}

fn pattern_binds_atom(pat: &BindingPattern, target: Atom) -> bool {
    match pat {
        BindingPattern::Ident(a, _) => *a == target,
        BindingPattern::Array { elems, rest, .. } => {
            elems.iter().flatten().any(|e| pattern_binds_atom(&e.pattern, target))
                || rest.as_ref().is_some_and(|r| pattern_binds_atom(r, target))
        }
        BindingPattern::Object { props, rest, .. } => {
            props.iter().any(|p| pattern_binds_atom(&p.pattern, target))
                || rest.is_some_and(|r| r == target)
        }
    }
}

fn params_bind_atom(params: &[Param], target: Atom) -> bool {
    params.iter().any(|p| pattern_binds_atom(&p.pattern, target))
}

/// Single-pass AST scan for a non-arrow function body & parameters, simultaneously detecting
/// implicit `arguments` usage (including inside lexically nested arrow functions that don't
/// shadow `arguments`) and inner-arrow captures (`this`, `new.target`, `super.prop`, `super()`),
/// with immediate early exit once all needed flags are found.
fn scan_fn_non_arrow_meta(stmts: &[Stmt], params: &[Param], check_args: bool) -> InnerArrowUses {
    let mut out = InnerArrowUses::default();
    for p in params {
        scan_pat_meta(&p.pattern, false, check_args, &mut out);
        if out.is_saturated(check_args) {
            return out;
        }
        if let Some(d) = &p.default {
            scan_expr_meta(d, false, check_args, &mut out);
            if out.is_saturated(check_args) {
                return out;
            }
        }
    }
    for s in stmts {
        scan_stmt_meta(s, false, check_args, &mut out);
        if out.is_saturated(check_args) {
            return out;
        }
    }
    out
}

fn scan_stmt_meta(stmt: &Stmt, in_arrow: bool, check_args: bool, out: &mut InnerArrowUses) {
    if out.is_saturated(check_args) {
        return;
    }
    match &stmt.kind {
        StmtKind::Empty
        | StmtKind::Break(_)
        | StmtKind::Continue(_)
        | StmtKind::Import(_)
        | StmtKind::ExportNamed(_)
        | StmtKind::ExportAll(_)
        | StmtKind::FnDecl(_) => {}
        StmtKind::ExportDecl(inner) => scan_stmt_meta(inner, in_arrow, check_args, out),
        StmtKind::ExportDefault(k) => match k {
            ExportDefaultKind::Expr(e) => scan_expr_meta(e, in_arrow, check_args, out),
            ExportDefaultKind::ClassDecl(c) => scan_class_outer_meta(c, in_arrow, check_args, out),
            ExportDefaultKind::FnDecl(_) => {}
        },
        StmtKind::Expr(e) | StmtKind::Throw(e) => scan_expr_meta(e, in_arrow, check_args, out),
        StmtKind::Return(opt) => {
            if let Some(e) = opt {
                scan_expr_meta(e, in_arrow, check_args, out);
            }
        }
        StmtKind::Block(ss) => {
            for s in ss {
                scan_stmt_meta(s, in_arrow, check_args, out);
                if out.is_saturated(check_args) {
                    return;
                }
            }
        }
        StmtKind::VarDecl { decls, .. } => {
            for d in decls {
                scan_pat_meta(&d.pattern, in_arrow, check_args, out);
                if let Some(i) = &d.init {
                    scan_expr_meta(i, in_arrow, check_args, out);
                }
                if out.is_saturated(check_args) {
                    return;
                }
            }
        }
        StmtKind::If { test, consequent, alternate } => {
            scan_expr_meta(test, in_arrow, check_args, out);
            scan_stmt_meta(consequent, in_arrow, check_args, out);
            if let Some(a) = alternate {
                scan_stmt_meta(a, in_arrow, check_args, out);
            }
        }
        StmtKind::While { test, body } | StmtKind::DoWhile { body, test } => {
            scan_expr_meta(test, in_arrow, check_args, out);
            scan_stmt_meta(body, in_arrow, check_args, out);
        }
        StmtKind::For { init, test, update, body } => {
            match init {
                Some(ForInit::VarDecl(_, ds)) => {
                    for d in ds {
                        scan_pat_meta(&d.pattern, in_arrow, check_args, out);
                        if let Some(i) = &d.init {
                            scan_expr_meta(i, in_arrow, check_args, out);
                        }
                    }
                }
                Some(ForInit::Expr(e)) => scan_expr_meta(e, in_arrow, check_args, out),
                None => {}
            }
            if let Some(t) = test {
                scan_expr_meta(t, in_arrow, check_args, out);
            }
            if let Some(u) = update {
                scan_expr_meta(u, in_arrow, check_args, out);
            }
            scan_stmt_meta(body, in_arrow, check_args, out);
        }
        StmtKind::ForIn { lhs, rhs, body } | StmtKind::ForOf { lhs, rhs, body, .. } => {
            match lhs {
                ForLhs::VarDecl(_, p) => scan_pat_meta(p, in_arrow, check_args, out),
                ForLhs::Target(e) => scan_expr_meta(e, in_arrow, check_args, out),
            }
            scan_expr_meta(rhs, in_arrow, check_args, out);
            scan_stmt_meta(body, in_arrow, check_args, out);
        }
        StmtKind::Switch { discriminant, cases } => {
            scan_expr_meta(discriminant, in_arrow, check_args, out);
            for c in cases {
                if let Some(t) = &c.test {
                    scan_expr_meta(t, in_arrow, check_args, out);
                }
                for s in &c.consequent {
                    scan_stmt_meta(s, in_arrow, check_args, out);
                    if out.is_saturated(check_args) {
                        return;
                    }
                }
            }
        }
        StmtKind::Try { block, catch, finally } => {
            for s in block {
                scan_stmt_meta(s, in_arrow, check_args, out);
                if out.is_saturated(check_args) {
                    return;
                }
            }
            if let Some(c) = catch {
                if let Some(p) = &c.param {
                    scan_pat_meta(p, in_arrow, check_args, out);
                }
                for s in &c.body {
                    scan_stmt_meta(s, in_arrow, check_args, out);
                    if out.is_saturated(check_args) {
                        return;
                    }
                }
            }
            if let Some(f) = finally {
                for s in f {
                    scan_stmt_meta(s, in_arrow, check_args, out);
                    if out.is_saturated(check_args) {
                        return;
                    }
                }
            }
        }
        StmtKind::Labeled { body, .. } => scan_stmt_meta(body, in_arrow, check_args, out),
        StmtKind::With { obj, body } => {
            scan_expr_meta(obj, in_arrow, check_args, out);
            scan_stmt_meta(body, in_arrow, check_args, out);
        }
        StmtKind::ClassDecl(c) => scan_class_outer_meta(c, in_arrow, check_args, out),
    }
}

fn scan_class_outer_meta(c: &Class, in_arrow: bool, check_args: bool, out: &mut InnerArrowUses) {
    if let Some(sc) = &c.super_class {
        scan_expr_meta(sc, in_arrow, check_args, out);
    }
    for m in &c.methods {
        if let PropKey::Computed(e) = &m.key {
            scan_expr_meta(e, in_arrow, check_args, out);
        }
    }
    for f in &c.fields {
        if let PropKey::Computed(e) = &f.key {
            scan_expr_meta(e, in_arrow, check_args, out);
        }
        if f.is_static {
            if let Some(i) = &f.init {
                scan_expr_meta(i, in_arrow, check_args, out);
            }
        }
    }
}

fn scan_pat_meta(pat: &BindingPattern, in_arrow: bool, check_args: bool, out: &mut InnerArrowUses) {
    match pat {
        BindingPattern::Ident(_, _) => {}
        BindingPattern::Array { elems, rest, .. } => {
            for e in elems.iter().flatten() {
                scan_pat_meta(&e.pattern, in_arrow, check_args, out);
                if let Some(d) = &e.default {
                    scan_expr_meta(d, in_arrow, check_args, out);
                }
            }
            if let Some(r) = rest {
                scan_pat_meta(r, in_arrow, check_args, out);
            }
        }
        BindingPattern::Object { props, .. } => {
            for p in props {
                if let PropKey::Computed(e) = &p.key {
                    scan_expr_meta(e, in_arrow, check_args, out);
                }
                scan_pat_meta(&p.pattern, in_arrow, check_args, out);
                if let Some(d) = &p.default {
                    scan_expr_meta(d, in_arrow, check_args, out);
                }
            }
        }
    }
}

fn scan_expr_meta(expr: &Expr, in_arrow: bool, check_args: bool, out: &mut InnerArrowUses) {
    if out.is_saturated(check_args) {
        return;
    }
    match &expr.kind {
        ExprKind::Ident(atom) => {
            if check_args && *atom == atoms::ARGUMENTS {
                out.uses_arguments = true;
            }
        }
        ExprKind::This => {
            if in_arrow {
                out.uses_this = true;
            }
        }
        ExprKind::NewTarget => {
            if in_arrow {
                out.uses_new_target = true;
            }
        }
        ExprKind::Super => {
            if in_arrow {
                out.uses_super_prop = true;
                out.uses_this = true;
            }
        }
        ExprKind::Arrow(func) => {
            let sub_check_args =
                check_args && !out.uses_arguments && !params_bind_atom(&func.params, atoms::ARGUMENTS);
            for p in &func.params {
                scan_pat_meta(&p.pattern, true, sub_check_args, out);
                if let Some(d) = &p.default {
                    scan_expr_meta(d, true, sub_check_args, out);
                }
                if out.is_saturated(check_args) {
                    return;
                }
            }
            for s in &func.body {
                scan_stmt_meta(s, true, sub_check_args, out);
                if out.is_saturated(check_args) {
                    return;
                }
            }
        }
        ExprKind::FnExpr(_) => {}
        ExprKind::ClassExpr(c) => scan_class_outer_meta(c, in_arrow, check_args, out),
        ExprKind::Null
        | ExprKind::Bool(_)
        | ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::BigInt(_)
        | ExprKind::Str(_)
        | ExprKind::RegExp { .. }
        | ExprKind::ImportMeta => {}
        ExprKind::Paren(e)
        | ExprKind::Unary { arg: e, .. }
        | ExprKind::Update { arg: e, .. }
        | ExprKind::Await(e)
        | ExprKind::PrivateMember { object: e, .. }
        | ExprKind::PrivateIn { rhs: e, .. } => scan_expr_meta(e, in_arrow, check_args, out),
        ExprKind::Member { object, .. } => {
            if in_arrow && matches!(object.kind, ExprKind::Super) {
                out.uses_super_prop = true;
                out.uses_this = true;
            } else {
                scan_expr_meta(object, in_arrow, check_args, out);
            }
        }
        ExprKind::Yield { arg, .. } => {
            if let Some(e) = arg {
                scan_expr_meta(e, in_arrow, check_args, out);
            }
        }
        ExprKind::DynamicImport { specifier, options, .. } => {
            scan_expr_meta(specifier, in_arrow, check_args, out);
            if let Some(o) = options {
                scan_expr_meta(o, in_arrow, check_args, out);
            }
        }
        ExprKind::Array(elems) => {
            for e in elems {
                match e {
                    ArrayElem::Hole => {}
                    ArrayElem::Expr(ex) | ArrayElem::Spread(ex, _) => {
                        scan_expr_meta(ex, in_arrow, check_args, out);
                        if out.is_saturated(check_args) {
                            return;
                        }
                    }
                }
            }
        }
        ExprKind::Object(props) => {
            for p in props {
                match p {
                    ObjProp::KeyValue { key, value, .. } => {
                        if let PropKey::Computed(e) = key {
                            scan_expr_meta(e, in_arrow, check_args, out);
                        }
                        scan_expr_meta(value, in_arrow, check_args, out);
                    }
                    ObjProp::CoverInit { default, .. } => {
                        scan_expr_meta(default, in_arrow, check_args, out);
                    }
                    ObjProp::Method { key, .. } => {
                        if let PropKey::Computed(e) = key {
                            scan_expr_meta(e, in_arrow, check_args, out);
                        }
                    }
                    ObjProp::Spread(ex, _) => scan_expr_meta(ex, in_arrow, check_args, out),
                }
                if out.is_saturated(check_args) {
                    return;
                }
            }
        }
        ExprKind::Template { exprs, .. } | ExprKind::Sequence(exprs) => {
            for e in exprs {
                scan_expr_meta(e, in_arrow, check_args, out);
                if out.is_saturated(check_args) {
                    return;
                }
            }
        }
        ExprKind::TemplateObject { .. } => {}
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Logical { lhs, rhs, .. }
        | ExprKind::Assign { lhs, rhs, .. }
        | ExprKind::Index { object: lhs, index: rhs, .. } => {
            scan_expr_meta(lhs, in_arrow, check_args, out);
            scan_expr_meta(rhs, in_arrow, check_args, out);
        }
        ExprKind::Conditional { test, consequent, alternate } => {
            scan_expr_meta(test, in_arrow, check_args, out);
            scan_expr_meta(consequent, in_arrow, check_args, out);
            scan_expr_meta(alternate, in_arrow, check_args, out);
        }
        ExprKind::Call { callee, args, .. } => {
            if in_arrow && matches!(callee.kind, ExprKind::Super) {
                out.uses_super_call = true;
                out.uses_this = true;
                out.uses_new_target = true;
            } else {
                scan_expr_meta(callee, in_arrow, check_args, out);
            }
            for a in args {
                match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => {
                        scan_expr_meta(e, in_arrow, check_args, out);
                        if out.is_saturated(check_args) {
                            return;
                        }
                    }
                }
            }
        }
        ExprKind::New { callee, args } => {
            scan_expr_meta(callee, in_arrow, check_args, out);
            for a in args {
                match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => {
                        scan_expr_meta(e, in_arrow, check_args, out);
                        if out.is_saturated(check_args) {
                            return;
                        }
                    }
                }
            }
        }
    }
}

fn stmts_using_info(stmts: &[Stmt]) -> (bool, bool) {
    let mut any = false;
    let mut has_await = false;
    for s in stmts {
        if let StmtKind::VarDecl { kind, .. } = &s.kind {
            match kind {
                VarKind::Using => any = true,
                VarKind::AwaitUsing => {
                    any = true;
                    has_await = true;
                }
                _ => {}
            }
        }
    }
    (any, has_await)
}

fn stmts_declare_top_lex(stmts: &[Stmt], target: Atom) -> bool {
    for s in stmts {
        match &s.kind {
            StmtKind::VarDecl {
                kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                decls,
            } => {
                if decls.iter().any(|d| pattern_binds_atom(&d.pattern, target)) {
                    return true;
                }
            }
            StmtKind::ClassDecl(c) if c.name == Some(target) => return true,
            _ => {}
        }
    }
    false
}

fn stmts_declare_var_or_fn(stmts: &[Stmt], target: Atom) -> bool {
    for s in stmts {
        if stmt_declares_var_or_fn(s, target) {
            return true;
        }
    }
    false
}

fn stmt_declares_var_or_fn(s: &Stmt, target: Atom) -> bool {
    match &s.kind {
        StmtKind::FnDecl(f) => f.name == Some(target),
        StmtKind::VarDecl { kind: VarKind::Var, decls } => {
            decls.iter().any(|d| pattern_binds_atom(&d.pattern, target))
        }
        StmtKind::Block(ss) => stmts_declare_var_or_fn(ss, target),
        StmtKind::If { consequent, alternate, .. } => {
            stmt_declares_var_or_fn(consequent, target)
                || alternate.as_deref().is_some_and(|a| stmt_declares_var_or_fn(a, target))
        }
        StmtKind::While { body, .. }
        | StmtKind::DoWhile { body, .. }
        | StmtKind::Labeled { body, .. }
        | StmtKind::With { body, .. } => stmt_declares_var_or_fn(body, target),
        StmtKind::For { init, body, .. } => {
            matches!(init, Some(ForInit::VarDecl(VarKind::Var, ds)) if ds.iter().any(|d| pattern_binds_atom(&d.pattern, target)))
                || stmt_declares_var_or_fn(body, target)
        }
        StmtKind::ForIn { lhs, body, .. } | StmtKind::ForOf { lhs, body, .. } => {
            matches!(lhs, ForLhs::VarDecl(VarKind::Var, p) if pattern_binds_atom(p, target))
                || stmt_declares_var_or_fn(body, target)
        }
        StmtKind::Switch { cases, .. } => {
            cases.iter().any(|c| stmts_declare_var_or_fn(&c.consequent, target))
        }
        StmtKind::Try { block, catch, finally } => {
            stmts_declare_var_or_fn(block, target)
                || catch.as_ref().is_some_and(|c| stmts_declare_var_or_fn(&c.body, target))
                || finally.as_deref().is_some_and(|f| stmts_declare_var_or_fn(f, target))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_with_hints_attaches_to_function_method_ctor_and_arrow() {
        let src = concat!(
            "function add(a, b) { return a + b; }\n",
            "function untyped(x) { return x; }\n",
            "class Box {\n",
            "  constructor(v) { this.v = v; }\n",
            "  scale(k) { return this.v * k; }\n",
            "}\n",
            "const inc = (n) => n + 1;\n",
        );
        let add_off = src.find("function add").unwrap() as u32;
        let ctor_off = src.find("constructor(v)").unwrap() as u32;
        let scale_off = src.find("scale(k)").unwrap() as u32;
        let arrow_off = src.find("(n) =>").unwrap() as u32;

        let mut interner = Interner::new();
        let ast = kodra_parser::parse(src, &mut interner).unwrap();

        let plain = compile(&ast, &mut interner).unwrap();
        assert!(
            plain.chunks.iter().all(|c| c.type_hints.is_none()),
            "compile() without hints must leave all Chunk::type_hints as None"
        );

        let v_atom = interner.intern("v");
        let mut hints = ProgramTypeHints {
            functions: vec![
                (
                    add_off,
                    ChunkTypeHints {
                        param_types: vec![TsTypeHint::Number, TsTypeHint::Number],
                        return_type: TsTypeHint::Number,
                        this_fields: Vec::new(),
                    },
                ),
                (
                    ctor_off,
                    ChunkTypeHints {
                        param_types: vec![TsTypeHint::Number],
                        return_type: TsTypeHint::Unknown,
                        this_fields: vec![TsFieldHint {
                            name: v_atom,
                            ty: TsTypeHint::Number,
                        }],
                    },
                ),
                (
                    scale_off,
                    ChunkTypeHints {
                        param_types: vec![TsTypeHint::Number],
                        return_type: TsTypeHint::Number,
                        this_fields: vec![TsFieldHint {
                            name: v_atom,
                            ty: TsTypeHint::Number,
                        }],
                    },
                ),
                (
                    arrow_off,
                    ChunkTypeHints {
                        param_types: vec![TsTypeHint::Int32],
                        return_type: TsTypeHint::Int32,
                        this_fields: Vec::new(),
                    },
                ),
            ],
        };
        hints.functions.sort_by_key(|&(o, _)| o);

        let compiled = compile_with_hints(&ast, &mut interner, Some(&hints)).unwrap();
        assert!(compiled.chunks[0].type_hints.is_none());

        let find_chunk = |name: &str| {
            compiled
                .chunks
                .iter()
                .find(|c| c.name.is_some_and(|a| interner.resolve(a) == name))
                .unwrap_or_else(|| panic!("missing chunk '{name}'"))
        };

        let add_ch = find_chunk("add");
        assert_eq!(add_ch.span.start, add_off);
        let add_h = add_ch.type_hints.as_deref().expect("add should have type_hints");
        assert_eq!(add_h.param_types, vec![TsTypeHint::Number, TsTypeHint::Number]);
        assert_eq!(add_h.return_type, TsTypeHint::Number);

        let untyped_ch = find_chunk("untyped");
        assert!(untyped_ch.type_hints.is_none(), "untyped function must stay None");

        let ctor_ch = find_chunk("Box");
        assert_eq!(ctor_ch.span.start, ctor_off);
        let ctor_h = ctor_ch.type_hints.as_deref().expect("constructor should have type_hints");
        assert_eq!(ctor_h.param_types, vec![TsTypeHint::Number]);
        assert_eq!(ctor_h.this_fields.len(), 1);

        let scale_ch = find_chunk("scale");
        assert_eq!(scale_ch.span.start, scale_off);
        let scale_h = scale_ch.type_hints.as_deref().expect("method should have type_hints");
        assert_eq!(scale_h.return_type, TsTypeHint::Number);

        let arrow_ch = compiled
            .chunks
            .iter()
            .find(|c| c.is_arrow)
            .expect("missing arrow chunk");
        assert_eq!(arrow_ch.span.start, arrow_off);
        let arrow_h = arrow_ch.type_hints.as_deref().expect("arrow should have type_hints");
        assert_eq!(arrow_h.param_types, vec![TsTypeHint::Int32]);
        assert_eq!(arrow_h.return_type, TsTypeHint::Int32);
    }
}

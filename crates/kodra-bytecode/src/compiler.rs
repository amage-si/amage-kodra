use crate::op::*;
use kodra_ast::*;
use kodra_diag::codes;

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
    is_const: bool,
    captured: bool,
}

#[allow(dead_code)]
struct LoopCtx {
    label: Option<Atom>,
    continue_target: Option<usize>,
    continue_patches: Vec<usize>,
    break_patches: Vec<usize>,
    scope_depth: u32,
    is_switch: bool,
}

struct FinallyCtx {
    ret_val_reg: u16,
    ret_flag_reg: u16,
    return_jumps: Vec<usize>,
    has_active_handler: bool,
}

struct FnCompiler {
    chunk: Chunk,
    locals: Vec<Local>,
    scope_depth: u32,
    next_reg: u16,
    temp_floor: u16,
    loops: Vec<LoopCtx>,
    finally_stack: Vec<FinallyCtx>,
    is_script: bool,
    current_span: Span,
    prop_ic_overflow: bool,
}

impl FnCompiler {
    fn new(name: Option<Atom>, is_script: bool) -> Self {
        let mut chunk = Chunk::new(name);
        chunk.kind = if is_script {
            ChunkKind::Script
        } else {
            ChunkKind::Function
        };
        Self {
            chunk,
            locals: Vec::new(),
            scope_depth: 0,
            next_reg: 0,
            temp_floor: 0,
            loops: Vec::new(),
            finally_stack: Vec::new(),
            is_script,
            current_span: Span::NONE,
            prop_ic_overflow: false,
        }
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

    #[inline]
    fn add_const(&mut self, c: Constant) -> u32 {
        let idx = self.chunk.consts.len() as u32;
        self.chunk.consts.push(c);
        idx
    }

    #[inline]
    fn add_prop_ic(&mut self, atom: Atom) -> u16 {
        let len = self.chunk.prop_ics.len();
        if len >= u16::MAX as usize {
            self.prop_ic_overflow = true;
            return u16::MAX;
        }
        let idx = len as u16;
        self.chunk.prop_ics.push(PropIc::new(atom));
        idx
    }

    fn record_local_name(&mut self, name: Atom) {
        if name != atoms::EMPTY
            && self.chunk.local_names.len() < 256
            && !self.chunk.local_names.contains(&name)
        {
            self.chunk.local_names.push(name);
        }
    }

    fn declare_local(&mut self, name: Atom, is_const: bool) -> u16 {
        self.record_local_name(name);
        // Check if already declared at same scope depth (for `var` re-declarations)
        if self.scope_depth == 0 {
            if let Some(loc) = self.locals.iter().rev().find(|l| l.depth == 0 && l.name == name) {
                return loc.reg;
            }
        }
        let reg = self.alloc_reg();
        self.locals.push(Local {
            name,
            reg,
            depth: self.scope_depth,
            is_const,
            captured: false,
        });
        reg
    }

    fn resolve_local(&self, name: Atom) -> Option<usize> {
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
        if let Some(from_reg) = lowest_captured {
            self.emit(Instr::new(Op::CloseUpvalues, 0, from_reg, 0));
        }
        // Reclaim temporary/scoped registers above highest active local!
        let min_live = self
            .locals
            .iter()
            .map(|l| l.reg + 1)
            .max()
            .unwrap_or(0)
            .max(self.temp_floor);
        self.next_reg = min_live;
    }

    /// Reclaim any temporary registers allocated since `saved_reg`, preserving locals.
    #[inline]
    fn free_temps_to(&mut self, saved_reg: u16) {
        let min_live = self
            .locals
            .iter()
            .map(|l| l.reg + 1)
            .max()
            .unwrap_or(0)
            .max(self.temp_floor);
        self.next_reg = saved_reg.max(min_live);
    }
}

struct ClassPrivTable {
    entries: Vec<(Atom, Atom)>,
}

pub fn compile(program: &Program, interner: &mut Interner) -> Result<CompiledProgram, CompileError> {
    let mut compiler = Compiler {
        chunks: vec![Chunk::new(None)],
        stack: vec![FnCompiler::new(None, true)],
        interner,
        next_class_uid: 0,
        class_priv_stack: Vec::new(),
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
    compiler.chunks[0] = main_fn.chunk;
    Ok(CompiledProgram {
        chunks: compiler.chunks,
    })
}

struct Compiler<'a> {
    chunks: Vec<Chunk>,
    stack: Vec<FnCompiler>,
    interner: &'a mut Interner,
    next_class_uid: u32,
    class_priv_stack: Vec<ClassPrivTable>,
}

impl<'a> Compiler<'a> {
    fn resolve_private_atom(&self, raw: Atom, span: Span) -> Result<Atom, CompileError> {
        for table in self.class_priv_stack.iter().rev() {
            for &(k, mangled) in &table.entries {
                if k == raw {
                    return Ok(mangled);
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
    #[inline]
    fn cur(&self) -> &FnCompiler {
        self.stack.last().unwrap()
    }

    #[inline]
    fn cur_mut(&mut self) -> &mut FnCompiler {
        self.stack.last_mut().unwrap()
    }

    fn resolve_upvalue(&mut self, fn_idx: usize, name: Atom) -> Option<u16> {
        if fn_idx == 0 {
            return None;
        }
        let parent_idx = fn_idx - 1;
        // Scripts store top-level variables in globals, unless inside a block scope!
        if let Some(loc_idx) = self.stack[parent_idx].resolve_local(name) {
            self.stack[parent_idx].locals[loc_idx].captured = true;
            let reg = self.stack[parent_idx].locals[loc_idx].reg;
            return Some(self.stack[fn_idx].add_upvalue(true, reg));
        }
        if let Some(parent_uv) = self.resolve_upvalue(parent_idx, name) {
            return Some(self.stack[fn_idx].add_upvalue(false, parent_uv));
        }
        None
    }

    fn compile_script(&mut self, stmts: &[Stmt]) -> Result<(), CompileError> {
        if let (Some(first), Some(last)) = (stmts.first(), stmts.last()) {
            self.cur_mut().chunk.span = first.span.merge(last.span);
        }
        // Hoist top-level function declarations so mutual recursion works cleanly.
        self.hoist_functions(stmts, true)?;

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
        // Hoist `var` declarations AND pre-declare top-level lexical bindings so hoisted
        // nested closures (even 3 levels deep) can resolve outer `let`/`const` upvalues!
        if !is_global {
            self.hoist_vars_in_stmts(stmts);
            for stmt in stmts {
                if let StmtKind::VarDecl { kind: VarKind::Let | VarKind::Const, decls } = &stmt.kind {
                    for d in decls {
                        self.hoist_pattern(&d.pattern);
                    }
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

    fn hoist_pattern(&mut self, pat: &BindingPattern) {
        match pat {
            BindingPattern::Ident(name, _) => {
                if self.cur().resolve_local(*name).is_none() {
                    let reg = self.cur_mut().declare_local(*name, false);
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, reg, 0, 0));
                }
            }
            BindingPattern::Array { elems, rest, .. } => {
                for e in elems.iter().flatten() {
                    self.hoist_pattern(&e.pattern);
                }
                if let Some(r) = rest {
                    self.hoist_pattern(r);
                }
            }
            BindingPattern::Object { props, rest, .. } => {
                for p in props {
                    self.hoist_pattern(&p.pattern);
                }
                if let Some(r) = rest {
                    if self.cur().resolve_local(*r).is_none() {
                        let reg = self.cur_mut().declare_local(*r, false);
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, reg, 0, 0));
                    }
                }
            }
        }
    }

    fn compile_function(&mut self, func: &Function) -> Result<u32, CompileError> {
        self.compile_function_full(func, false, None)
    }

    fn compile_function_ex(&mut self, func: &Function, is_method: bool) -> Result<u32, CompileError> {
        self.compile_function_full(func, is_method, None)
    }

    fn compile_function_full(
        &mut self,
        func: &Function,
        is_method: bool,
        name_override: Option<Atom>,
    ) -> Result<u32, CompileError> {
        let effective_name = func.name.or(name_override);
        let chunk_idx = self.chunks.len() as u32;
        self.chunks.push(Chunk::new(effective_name));

        let mut fc = FnCompiler::new(effective_name, false);
        fc.chunk.span = func.span;
        fc.current_span = func.span;
        fc.chunk.is_async = func.is_async;
        fc.chunk.is_generator = func.is_generator;
        fc.chunk.is_arrow = func.is_arrow;
        fc.chunk.is_method = is_method && !func.is_generator;

        // Allocate parameter registers `r0 .. r(param_count - 1)` directly so calls
        // copy args right into `r0..` with zero shuffling!
        let mut non_rest_count = 0u16;
        let mut fn_length = 0u16;
        let mut seen_default = false;
        let mut complex_params: Vec<(u16, &Param)> = Vec::new();
        for p in &func.params {
            if p.is_rest {
                seen_default = true;
                fc.chunk.has_rest_param = true;
                let reg = match &p.pattern {
                    BindingPattern::Ident(name, _) => fc.declare_local(*name, false),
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
                        fc.declare_local(*name, false);
                    }
                    (BindingPattern::Ident(name, _), Some(_)) => {
                        let r = fc.declare_local(*name, false);
                        complex_params.push((r, p));
                    }
                    _ => {
                        let r = fc.alloc_reg();
                        complex_params.push((r, p));
                    }
                }
            }
        }
        fc.chunk.param_count = non_rest_count;
        fc.chunk.fn_length = fn_length;

        // Implicit `arguments` binding for non-arrow functions that reference `arguments`
        // (and don't explicitly bind a parameter named `arguments`).
        if !func.is_arrow
            && !params_bind_atom(&func.params, atoms::ARGUMENTS)
            && uses_arguments_ident(&func.body, &func.params)
        {
            fc.chunk.uses_arguments = true;
            let args_reg = fc.declare_local(atoms::ARGUMENTS, false);
            fc.emit(Instr::new(Op::LoadArguments, args_reg, 0, 0));
        }

        self.stack.push(fc);

        // Emit default parameter evaluation and destructuring prologue
        for (param_reg, param) in complex_params {
            if let Some(def_expr) = &param.default {
                let inferred = match &param.pattern {
                    BindingPattern::Ident(a, _) => Some(*a),
                    _ => None,
                };
                self.emit_default_if_undef_named(param_reg, def_expr, inferred)?;
            }
            if !matches!(&param.pattern, BindingPattern::Ident(_, _)) {
                self.compile_bind_pattern(&param.pattern, param_reg, false, false)?;
            }
        }

        // Hoist nested functions and `var` declarations
        self.hoist_functions(&func.body, false)?;

        // For generators (both sync & async), suspend at SuspendedStart right after
        // FunctionDeclarationInstantiation (params, defaults, destructuring, hoisting).
        if func.is_generator {
            self.cur_mut().emit(Instr::with_flags(Op::Yield, 1, 0, 0, 0));
        }

        for stmt in &func.body {
            self.compile_stmt(stmt, None)?;
        }

        // Implicit return undefined (or Promise.resolve(undefined) for non-generator async)
        if func.is_async && !func.is_generator {
            let r = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, r, 0, 0));
            self.cur_mut().emit(Instr::new(Op::WrapPromise, r, r, 0));
            self.cur_mut().emit(Instr::new(Op::Return, 0, r, 0));
        } else {
            self.cur_mut().emit(Instr::new(Op::ReturnUndefined, 0, 0, 0));
        }

        let finished = self.stack.pop().unwrap();
        if finished.prop_ic_overflow {
            return Err(CompileError::new(
                "Function exceeded 65,535 property inline caches",
                func.span,
            )
            .with_code(codes::E5002_BYTECODE_LIMIT)
            .with_hint("Split this function into smaller helper functions."));
        }
        self.chunks[chunk_idx as usize] = finished.chunk;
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
            StmtKind::FnDecl(_) => {
                // Already hoisted!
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
                self.cur_mut().begin_scope();
                self.hoist_block_functions(stmts)?;
                for s in stmts {
                    self.compile_stmt(s, None)?;
                }
                self.cur_mut().end_scope();
            }
            StmtKind::Expr(expr) => {
                if let Some(res) = script_result {
                    self.compile_expr_into(expr, res)?;
                } else {
                    let tmp = self.cur_mut().alloc_reg();
                    self.compile_expr_into(expr, tmp)?;
                }
            }
            StmtKind::VarDecl { kind, decls } => {
                let is_global = self.cur().is_script && self.cur().scope_depth == 0;
                let is_const = *kind == VarKind::Const;
                for d in decls {
                    self.compile_var_declarator(d, *kind, is_global, is_const)?;
                }
            }
            StmtKind::If { test, consequent, alternate } => {
                let jump_false = self.compile_cond_jump_false(test)?;
                self.compile_stmt(consequent, None)?;
                if let Some(alt) = alternate {
                    let jump_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    let else_pc = self.cur().current_pc();
                    self.patch_cond_jump(jump_false, else_pc)?;
                    self.compile_stmt(alt, None)?;
                    let end_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(jump_end, end_pc);
                } else {
                    let end_pc = self.cur().current_pc();
                    self.patch_cond_jump(jump_false, end_pc)?;
                }
            }
            StmtKind::While { test, body } => {
                let loop_start = self.cur().current_pc();
                let scope_depth = self.cur().scope_depth;
                self.cur_mut().loops.push(LoopCtx {
                    label: None,
                    continue_target: Some(loop_start),
                    continue_patches: Vec::new(),
                    break_patches: Vec::new(),
                    scope_depth,
                    is_switch: false,
                });
                let jump_exit = self.compile_cond_jump_false(test)?;
                self.compile_stmt(body, None)?;
                self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, loop_start as u32));
                let exit_pc = self.cur().current_pc();
                self.patch_cond_jump(jump_exit, exit_pc)?;
                let lctx = self.cur_mut().loops.pop().unwrap();
                for bp in lctx.break_patches {
                    self.cur_mut().patch_jump(bp, exit_pc);
                }
            }
            StmtKind::DoWhile { body, test } => {
                let loop_start = self.cur().current_pc();
                let scope_depth = self.cur().scope_depth;
                self.cur_mut().loops.push(LoopCtx {
                    label: None,
                    continue_target: None,
                    continue_patches: Vec::new(),
                    break_patches: Vec::new(),
                    scope_depth,
                    is_switch: false,
                });
                self.compile_stmt(body, None)?;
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
            }
            StmtKind::For { init, test, update, body } => {
                let has_lex_scope = matches!(init, Some(ForInit::VarDecl(VarKind::Let | VarKind::Const, _)));
                let locals_mark = self.cur().locals.len();
                if has_lex_scope {
                    self.cur_mut().begin_scope();
                }
                if let Some(init) = init {
                    match init {
                        ForInit::VarDecl(kind, decls) => {
                            let is_global = self.cur().is_script && self.cur().scope_depth == 0;
                            let is_const = *kind == VarKind::Const;
                            for d in decls {
                                self.compile_var_declarator(d, *kind, is_global, is_const)?;
                            }
                        }
                        ForInit::Expr(e) => {
                            let tmp = self.cur_mut().alloc_reg();
                            self.compile_expr_into(e, tmp)?;
                            self.cur_mut().free_temps_to(tmp);
                        }
                    }
                }
                let header_locals_end = self.cur().locals.len();
                let cond_pc = self.cur().current_pc();
                let scope_depth = self.cur().scope_depth;
                self.cur_mut().loops.push(LoopCtx {
                    label: None,
                    continue_target: None,
                    continue_patches: Vec::new(),
                    break_patches: Vec::new(),
                    scope_depth,
                    is_switch: false,
                });
                let jump_exit = if let Some(test_expr) = test {
                    Some(self.compile_cond_jump_false(test_expr)?)
                } else {
                    None
                };
                self.compile_stmt(body, None)?;
                let update_pc = self.cur().current_pc();
                // Per-iteration binding for `for (let i = ...)`: if any loop-header `let`
                // variable was captured by a closure inside the body, close its open upvalue
                // BEFORE `update` mutates the register so each iteration keeps its own snapshot!
                if has_lex_scope {
                    let lowest_cap = self.cur().locals[locals_mark..header_locals_end]
                        .iter()
                        .filter(|l| l.captured)
                        .map(|l| l.reg)
                        .min();
                    if let Some(from_reg) = lowest_cap {
                        self.cur_mut().emit(Instr::new(Op::CloseUpvalues, 0, from_reg, 0));
                    }
                }
                if let Some(upd) = update {
                    let tmp = self.cur_mut().alloc_reg();
                    self.compile_expr_into(upd, tmp)?;
                    self.cur_mut().free_temps_to(tmp);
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
                if has_lex_scope {
                    self.cur_mut().end_scope();
                }
            }
            StmtKind::ForIn { lhs, rhs, body } => {
                self.compile_for_in(lhs, rhs, body)?;
            }
            StmtKind::ForOf { lhs, rhs, body, is_await } => {
                self.compile_for_of(lhs, rhs, body, *is_await)?;
            }
            StmtKind::Switch { discriminant, cases } => {
                self.compile_switch(discriminant, cases)?;
            }
            StmtKind::Return(opt_expr) => {
                let is_async = self.cur().chunk.is_async;
                let is_generator = self.cur().chunk.is_generator;
                if let Some(fctx) = self.cur().finally_stack.last().map(|f| (f.ret_val_reg, f.ret_flag_reg, f.has_active_handler)) {
                    let (ret_val_reg, ret_flag_reg, has_handler) = fctx;
                    if let Some(e) = opt_expr {
                        self.compile_expr_into(e, ret_val_reg)?;
                        if is_async && is_generator {
                            self.cur_mut().emit(Instr::new(Op::Await, ret_val_reg, ret_val_reg, 0));
                        }
                    } else {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, ret_val_reg, 0, 0));
                    }
                    if is_async && !is_generator {
                        self.cur_mut().emit(Instr::new(Op::WrapPromise, ret_val_reg, ret_val_reg, 0));
                    }
                    self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, ret_flag_reg, 0, 0));
                    // Clear any pending finally throw/return from an inner finally before jumping
                    self.cur_mut().emit(Instr::with_flags(Op::EndFinally, 1, 0, 0, 0));
                    if has_handler {
                        self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
                    }
                    let j = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    self.cur_mut().finally_stack.last_mut().unwrap().return_jumps.push(j);
                } else if let Some(e) = opt_expr {
                    let r = self.cur_mut().alloc_reg();
                    self.compile_expr_into(e, r)?;
                    if is_async && is_generator {
                        self.cur_mut().emit(Instr::new(Op::Await, r, r, 0));
                    } else if is_async {
                        self.cur_mut().emit(Instr::new(Op::WrapPromise, r, r, 0));
                    }
                    self.cur_mut().emit(Instr::new(Op::Return, 0, r, 0));
                } else if is_async && !is_generator {
                    let r = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, r, 0, 0));
                    self.cur_mut().emit(Instr::new(Op::WrapPromise, r, r, 0));
                    self.cur_mut().emit(Instr::new(Op::Return, 0, r, 0));
                } else {
                    self.cur_mut().emit(Instr::new(Op::ReturnUndefined, 0, 0, 0));
                }
            }
            StmtKind::Break(label) => {
                let target_idx = self
                    .find_loop(*label, true)
                    .ok_or_else(|| CompileError::new("Illegal break statement", stmt.span))?;
                let jump = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                self.cur_mut().loops[target_idx].break_patches.push(jump);
            }
            StmtKind::Continue(label) => {
                let target_idx = self
                    .find_loop(*label, false)
                    .ok_or_else(|| CompileError::new("Illegal continue statement", stmt.span))?;
                if let Some(pc) = self.cur().loops[target_idx].continue_target {
                    self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, pc as u32));
                } else {
                    let jump = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                    self.cur_mut().loops[target_idx].continue_patches.push(jump);
                }
            }
            StmtKind::Throw(expr) => {
                let r = self.cur_mut().alloc_reg();
                self.compile_expr_into(expr, r)?;
                self.cur_mut().emit(Instr::new(Op::Throw, 0, r, 0));
            }
            StmtKind::Try { block, catch, finally } => {
                self.compile_try(block, catch.as_ref(), finally.as_deref())?;
            }
            StmtKind::Labeled { label, body } => {
                let is_loop = matches!(
                    body.kind,
                    StmtKind::While { .. }
                        | StmtKind::DoWhile { .. }
                        | StmtKind::For { .. }
                        | StmtKind::ForIn { .. }
                        | StmtKind::ForOf { .. }
                );
                if is_loop {
                    let loop_len_before = self.cur().loops.len();
                    // Compile loop with label attached
                    self.compile_labeled_loop(*label, body)?;
                    let _ = loop_len_before;
                } else {
                    let scope_depth = self.cur().scope_depth;
                    self.cur_mut().loops.push(LoopCtx {
                        label: Some(*label),
                        continue_target: None,
                        continue_patches: Vec::new(),
                        break_patches: Vec::new(),
                        scope_depth,
                        is_switch: true,
                    });
                    self.compile_stmt(body, None)?;
                    let exit_pc = self.cur().current_pc();
                    let lctx = self.cur_mut().loops.pop().unwrap();
                    for bp in lctx.break_patches {
                        self.cur_mut().patch_jump(bp, exit_pc);
                    }
                }
            }
            StmtKind::With { obj, body } => {
                let obj_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(obj, obj_reg)?;
                self.cur_mut().free_temps_to(obj_reg);
                self.compile_stmt(body, script_result)?;
            }
            StmtKind::ClassDecl(cls) => {
                let is_global = self.cur().is_script && self.cur().scope_depth == 0;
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
                        self.cur_mut().emit(Instr::imm_u32(Op::DefineGlobal, dst, name.0));
                    }
                }
            }
        }
        self.cur_mut().free_temps_to(saved);
        Ok(())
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

    fn compile_labeled_loop(&mut self, label: Atom, body: &Stmt) -> Result<(), CompileError> {
        match &body.kind {
            StmtKind::For { init, test, update, body: inner } => {
                let has_lex = matches!(init, Some(ForInit::VarDecl(VarKind::Let | VarKind::Const, _)));
                if has_lex { self.cur_mut().begin_scope(); }
                if let Some(init) = init {
                    match init {
                        ForInit::VarDecl(kind, decls) => {
                            let is_global = self.cur().is_script && self.cur().scope_depth == 0;
                            for d in decls {
                                self.compile_var_declarator(d, *kind, is_global, *kind == VarKind::Const)?;
                            }
                        }
                        ForInit::Expr(e) => {
                            let t = self.cur_mut().alloc_reg();
                            self.compile_expr_into(e, t)?;
                            self.cur_mut().free_temps_to(t);
                        }
                    }
                }
                let cond_pc = self.cur().current_pc();
                let scope_depth = self.cur().scope_depth;
                self.cur_mut().loops.push(LoopCtx {
                    label: Some(label),
                    continue_target: None,
                    continue_patches: Vec::new(),
                    break_patches: Vec::new(),
                    scope_depth,
                    is_switch: false,
                });
                let je = if let Some(t) = test { Some(self.compile_cond_jump_false(t)?) } else { None };
                self.compile_stmt(inner, None)?;
                let upd_pc = self.cur().current_pc();
                if let Some(u) = update {
                    let t = self.cur_mut().alloc_reg();
                    self.compile_expr_into(u, t)?;
                    self.cur_mut().free_temps_to(t);
                }
                self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, cond_pc as u32));
                let exit_pc = self.cur().current_pc();
                if let Some(je) = je { self.patch_cond_jump(je, exit_pc)?; }
                let lctx = self.cur_mut().loops.pop().unwrap();
                for cp in lctx.continue_patches { self.cur_mut().patch_jump(cp, upd_pc); }
                for bp in lctx.break_patches { self.cur_mut().patch_jump(bp, exit_pc); }
                if has_lex { self.cur_mut().end_scope(); }
                Ok(())
            }
            StmtKind::While { test, body: inner } => {
                let loop_start = self.cur().current_pc();
                let scope_depth = self.cur().scope_depth;
                self.cur_mut().loops.push(LoopCtx {
                    label: Some(label),
                    continue_target: Some(loop_start),
                    continue_patches: Vec::new(),
                    break_patches: Vec::new(),
                    scope_depth,
                    is_switch: false,
                });
                let je = self.compile_cond_jump_false(test)?;
                self.compile_stmt(inner, None)?;
                self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, loop_start as u32));
                let exit_pc = self.cur().current_pc();
                self.patch_cond_jump(je, exit_pc)?;
                let lctx = self.cur_mut().loops.pop().unwrap();
                for bp in lctx.break_patches { self.cur_mut().patch_jump(bp, exit_pc); }
                Ok(())
            }
            _ => self.compile_stmt(body, None),
        }
    }

    fn find_loop(&self, label: Option<Atom>, allow_switch: bool) -> Option<usize> {
        for (i, l) in self.cur().loops.iter().enumerate().rev() {
            if let Some(want) = label {
                if l.label == Some(want) && (allow_switch || !l.is_switch) {
                    return Some(i);
                }
            } else if allow_switch || !l.is_switch {
                return Some(i);
            }
        }
        None
    }

    fn compile_for_in(&mut self, lhs: &ForLhs, rhs: &Expr, body: &Stmt) -> Result<(), CompileError> {
        self.cur_mut().begin_scope();
        let obj_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(rhs, obj_reg)?;
        let keys_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::ForInKeys, keys_reg, obj_reg, 0));
        let idx_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, idx_reg, 0));
        let len_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::GetLength, len_reg, keys_reg, 0));
        let key_reg = self.cur_mut().alloc_reg();

        let cond_pc = self.cur().current_pc();
        let scope_depth = self.cur().scope_depth;
        self.cur_mut().loops.push(LoopCtx {
            label: None,
            continue_target: None,
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            scope_depth,
            is_switch: false,
        });

        let cmp_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::new(Op::Lt, cmp_reg, idx_reg, len_reg));
        let exit_jump = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, cmp_reg, 0));
        self.cur_mut().emit(Instr::new(Op::GetElem, key_reg, keys_reg, idx_reg));

        self.bind_for_lhs(lhs, key_reg)?;
        self.compile_stmt(body, None)?;

        let upd_pc = self.cur().current_pc();
        self.cur_mut().emit(Instr::new(Op::Inc, idx_reg, 0, 0));
        self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, cond_pc as u32));
        let exit_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(exit_jump, exit_pc);

        let lctx = self.cur_mut().loops.pop().unwrap();
        for cp in lctx.continue_patches { self.cur_mut().patch_jump(cp, upd_pc); }
        for bp in lctx.break_patches { self.cur_mut().patch_jump(bp, exit_pc); }
        self.cur_mut().end_scope();
        Ok(())
    }

    fn compile_for_of(&mut self, lhs: &ForLhs, rhs: &Expr, body: &Stmt, is_await: bool) -> Result<(), CompileError> {
        self.cur_mut().begin_scope();
        let iterable_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(rhs, iterable_reg)?;
        let iter_reg = self.cur_mut().alloc_reg();
        let async_flag = u8::from(is_await);
        self.cur_mut().emit(Instr::with_flags(Op::IterInit, async_flag, iter_reg, iterable_reg, 0));
        let val_reg = self.cur_mut().alloc_reg();
        let done_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 0, done_reg, 0, 0));

        let loop_pc = self.cur().current_pc();
        let scope_depth = self.cur().scope_depth;
        self.cur_mut().loops.push(LoopCtx {
            label: None,
            continue_target: Some(loop_pc),
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            scope_depth,
            is_switch: false,
        });

        self.cur_mut().emit(Instr::with_flags(Op::IterNext, async_flag, val_reg, iter_reg, done_reg));
        let exit_jump = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, done_reg, 0));

        self.bind_for_lhs(lhs, val_reg)?;
        self.compile_stmt(body, None)?;

        self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, loop_pc as u32));
        let break_close_pc = self.cur().current_pc();
        let close_flag = if is_await { 2 } else { 0 };
        self.cur_mut().emit(Instr::with_flags(Op::IterClose, close_flag, 0, iter_reg, done_reg));
        let exit_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(exit_jump, exit_pc);

        let lctx = self.cur_mut().loops.pop().unwrap();
        for bp in lctx.break_patches { self.cur_mut().patch_jump(bp, break_close_pc); }
        self.cur_mut().end_scope();
        Ok(())
    }

    fn bind_for_lhs(&mut self, lhs: &ForLhs, val_reg: u16) -> Result<(), CompileError> {
        match lhs {
            ForLhs::VarDecl(kind, pat) => {
                let is_const = *kind == VarKind::Const;
                let is_global = self.cur().is_script && *kind == VarKind::Var;
                self.compile_bind_pattern(pat, val_reg, is_global, is_const)
            }
            ForLhs::Target(expr) => self.compile_assign_target(expr, val_reg),
        }
    }

    fn compile_switch(&mut self, discriminant: &Expr, cases: &[SwitchCase]) -> Result<(), CompileError> {
        let disc_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(discriminant, disc_reg)?;
        let scope_depth = self.cur().scope_depth;
        self.cur_mut().loops.push(LoopCtx {
            label: None,
            continue_target: None,
            continue_patches: Vec::new(),
            break_patches: Vec::new(),
            scope_depth,
            is_switch: true,
        });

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
                self.compile_stmt(s, None)?;
            }
        }
        let exit_pc = self.cur().current_pc();

        for (i, j) in case_jumps {
            self.cur_mut().patch_jump(j, case_pcs[i]);
        }
        if let Some(di) = default_idx {
            self.cur_mut().patch_jump(default_jump, case_pcs[di]);
        } else {
            self.cur_mut().patch_jump(default_jump, exit_pc);
        }
        let lctx = self.cur_mut().loops.pop().unwrap();
        for bp in lctx.break_patches {
            self.cur_mut().patch_jump(bp, exit_pc);
        }
        Ok(())
    }

    fn compile_try(
        &mut self,
        block: &[Stmt],
        catch: Option<&CatchClause>,
        finally: Option<&[Stmt]>,
    ) -> Result<(), CompileError> {
        let has_finally = finally.is_some();
        // Pin `err_reg`, `ret_val_reg`, and `ret_flag_reg` in a lexical scope so
        // `free_temps_to` inside `try`/`catch`/`finally` never reclaims or clobbers them!
        self.cur_mut().begin_scope();
        let err_reg = self.cur_mut().declare_local(atoms::EMPTY, false);
        let (ret_val_reg, ret_flag_reg) = if has_finally {
            let rv = self.cur_mut().declare_local(atoms::EMPTY, false);
            let rf = self.cur_mut().declare_local(atoms::EMPTY, false);
            self.cur_mut().emit(Instr::new(Op::LoadUndefined, rv, 0, 0));
            self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 0, rf, 0, 0));
            self.cur_mut().finally_stack.push(FinallyCtx {
                ret_val_reg: rv,
                ret_flag_reg: rf,
                return_jumps: Vec::new(),
                has_active_handler: true,
            });
            (rv, rf)
        } else {
            (0, 0)
        };

        let push_idx = self.cur_mut().emit(Instr::new(Op::PushHandler, err_reg, 0xFFFF, 0xFFFF));

        self.cur_mut().begin_scope();
        for s in block {
            self.compile_stmt(s, None)?;
        }
        self.cur_mut().end_scope();

        self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
        let jump_after_catch = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));

        let mut catch_pc = 0xFFFFu16;
        if let Some(c) = catch {
            let cur_pc = self.cur().current_pc();
            if cur_pc >= 0xFFFF {
                return Err(CompileError::new(
                    "Exception handler catch offset exceeded 16-bit bytecode limit",
                    self.cur().current_span,
                )
                .with_code(codes::E5002_BYTECODE_LIMIT)
                .with_hint("Split this function into smaller helper functions."));
            }
            catch_pc = cur_pc as u16;
            self.cur_mut().begin_scope();
            if let Some(pat) = &c.param {
                self.compile_bind_pattern(pat, err_reg, false, false)?;
            }
            for s in &c.body {
                self.compile_stmt(s, None)?;
            }
            self.cur_mut().end_scope();
            if has_finally {
                // Pop the finally-only handler pushed by unwind_local upon entering catch
                self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
            }
        }

        let finally_pc_usize = self.cur().current_pc();
        self.cur_mut().patch_jump(jump_after_catch, finally_pc_usize);

        let finally_pc = if let Some(fin) = finally {
            let fctx = self.cur_mut().finally_stack.pop().unwrap();
            for rj in fctx.return_jumps {
                self.cur_mut().patch_jump(rj, finally_pc_usize);
            }
            self.cur_mut().begin_scope();
            for s in fin {
                self.compile_stmt(s, None)?;
            }
            self.cur_mut().end_scope();
            self.cur_mut().emit(Instr::new(Op::EndFinally, 0, 0, 0));

            // If we entered finally via `return`, complete the pending return now!
            let skip_ret = self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, ret_flag_reg, 0));
            if let Some(outer) = self.cur().finally_stack.last().map(|f| (f.ret_val_reg, f.ret_flag_reg, f.has_active_handler)) {
                let (o_rv, o_rf, o_has_h) = outer;
                self.cur_mut().emit(Instr::new(Op::Move, o_rv, ret_val_reg, 0));
                self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, o_rf, 0, 0));
                if o_has_h {
                    self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
                }
                let oj = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));
                self.cur_mut().finally_stack.last_mut().unwrap().return_jumps.push(oj);
            } else {
                self.cur_mut().emit(Instr::new(Op::Return, 0, ret_val_reg, 0));
            }
            let after_ret = self.cur().current_pc();
            self.cur_mut().patch_jump(skip_ret, after_ret);
            if finally_pc_usize >= 0xFFFF {
                return Err(CompileError::new(
                    "Exception handler finally offset exceeded 16-bit bytecode limit",
                    self.cur().current_span,
                )
                .with_code(codes::E5002_BYTECODE_LIMIT)
                .with_hint("Split this function into smaller helper functions."));
            }
            finally_pc_usize as u16
        } else {
            0xFFFFu16
        };

        self.cur_mut().chunk.code[push_idx].a = catch_pc;
        self.cur_mut().chunk.code[push_idx].b = finally_pc;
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
                if is_global {
                    let tmp = self.cur_mut().alloc_reg();
                    if let Some(init) = &d.init {
                        self.compile_expr_with_name(init, tmp, Some(*name))?;
                    } else if kind != VarKind::Var {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, tmp, 0, 0));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, tmp, 0, 0));
                    }
                    self.cur_mut().emit(Instr::imm_u32(Op::DefineGlobal, tmp, name.0));
                    self.cur_mut().free_temps_to(tmp);
                } else {
                    let reg = if kind == VarKind::Var {
                        if let Some(idx) = self.cur().resolve_local(*name) {
                            self.cur().locals[idx].reg
                        } else {
                            self.cur_mut().declare_local(*name, false)
                        }
                    } else {
                        self.cur_mut().declare_local(*name, is_const)
                    };
                    if let Some(init) = &d.init {
                        self.compile_expr_with_name(init, reg, Some(*name))?;
                    } else if kind != VarKind::Var {
                        self.cur_mut().emit(Instr::new(Op::LoadUndefined, reg, 0, 0));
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
                self.compile_bind_pattern(pat, val_reg, is_global, is_const)?;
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
    ) -> Result<(), CompileError> {
        match pat {
            BindingPattern::Ident(name, _) => {
                if is_global {
                    self.cur_mut().emit(Instr::imm_u32(Op::DefineGlobal, src_reg, name.0));
                } else {
                    let reg = self.cur_mut().declare_local(*name, is_const);
                    if reg != src_reg {
                        self.cur_mut().emit(Instr::new(Op::Move, reg, src_reg, 0));
                    }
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
                        self.compile_bind_pattern(&be.pattern, elem_reg, is_global, is_const)?;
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
                    self.compile_bind_pattern(rest_pat, rest_arr, is_global, is_const)?;
                }

                self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
                self.cur_mut().emit(Instr::with_flags(Op::IterClose, 0, 0, iter_reg, done_reg));
                let jump_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));

                let catch_pc = self.cur().current_pc() as u16;
                self.cur_mut().chunk.code[push_idx].a = catch_pc;
                self.cur_mut().emit(Instr::with_flags(Op::IterClose, 1, 0, iter_reg, done_reg));
                self.cur_mut().emit(Instr::new(Op::Throw, 0, err_reg, 0));

                let end_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(jump_end, end_pc);
                self.cur_mut().temp_floor = prev_floor;
            }
            BindingPattern::Object { props, rest, .. } => {
                self.cur_mut().emit(Instr::new(Op::RequireObjectCoercible, 0, src_reg, 0));
                for p in props {
                    let prop_reg = self.cur_mut().alloc_reg();
                    match &p.key {
                        PropKey::Ident(atom) => {
                            let ic = self.cur_mut().add_prop_ic(*atom);
                            self.cur_mut().emit(Instr::new(Op::GetProp, prop_reg, src_reg, ic));
                        }
                        PropKey::Str(s) => {
                            let atom = self.interner.intern(s);
                            let ic = self.cur_mut().add_prop_ic(atom);
                            self.cur_mut().emit(Instr::new(Op::GetProp, prop_reg, src_reg, ic));
                        }
                        PropKey::Int(i) => {
                            let k = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, k, *i));
                            self.cur_mut().emit(Instr::new(Op::GetElem, prop_reg, src_reg, k));
                        }
                        PropKey::Float(f) => {
                            let k = self.cur_mut().alloc_reg();
                            let ci = self.cur_mut().add_const(Constant::Float(*f));
                            self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
                            self.cur_mut().emit(Instr::new(Op::GetElem, prop_reg, src_reg, k));
                        }
                        PropKey::Computed(e) => {
                            let k = self.cur_mut().alloc_reg();
                            self.compile_expr_into(e, k)?;
                            self.cur_mut().emit(Instr::new(Op::GetElem, prop_reg, src_reg, k));
                        }
                        PropKey::Private(_) => {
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
                    self.compile_bind_pattern(&p.pattern, prop_reg, is_global, is_const)?;
                }
                if let Some(rest_name) = rest {
                    let rest_obj = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::NewObject, rest_obj, 0, 0));
                    self.cur_mut().emit(Instr::new(Op::ObjectSpread, rest_obj, src_reg, 0));
                    // Delete extracted static keys from rest object
                    for p in props {
                        match &p.key {
                            PropKey::Ident(atom) => {
                                let ic = self.cur_mut().add_prop_ic(*atom);
                                let tmp = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::new(Op::DeleteProp, tmp, rest_obj, ic));
                            }
                            PropKey::Str(s) => {
                                let atom = self.interner.intern(s);
                                let ic = self.cur_mut().add_prop_ic(atom);
                                let tmp = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::new(Op::DeleteProp, tmp, rest_obj, ic));
                            }
                            _ => {}
                        }
                    }
                    self.compile_bind_pattern(
                        &BindingPattern::Ident(*rest_name, Span::default()),
                        rest_obj,
                        is_global,
                        is_const,
                    )?;
                }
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
                    let l_reg = self.compile_expr_ref(lhs)?;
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

    /// Compile an expression returning its register without copying if it's already a local!
    fn compile_expr_ref(&mut self, expr: &Expr) -> Result<u16, CompileError> {
        if let ExprKind::Ident(atom) = expr.kind {
            if let Some(loc_idx) = self.cur().resolve_local(atom) {
                return Ok(self.cur().locals[loc_idx].reg);
            }
        }
        let dst = self.cur_mut().alloc_reg();
        self.compile_expr_into(expr, dst)?;
        Ok(dst)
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
                self.cur_mut().emit(Instr::new(Op::LoadThis, dst, 0, 0));
            }
            ExprKind::Super => {
                self.cur_mut().emit(Instr::new(Op::LoadSuperProto, dst, 0, 0));
            }
            ExprKind::NewTarget => {
                self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
            }
            ExprKind::Paren(inner) => {
                self.compile_expr_into(inner, dst)?;
            }
            ExprKind::Ident(atom) => {
                if *atom == atoms::UNDEFINED && self.cur().resolve_local(*atom).is_none() {
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                } else if let Some(loc_idx) = self.cur().resolve_local(*atom) {
                    let src = self.cur().locals[loc_idx].reg;
                    if src != dst {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, src, 0));
                    }
                } else {
                    let fn_idx = self.stack.len() - 1;
                    if let Some(uv) = self.resolve_upvalue(fn_idx, *atom) {
                        self.cur_mut().emit(Instr::new(Op::GetUpvalue, dst, uv, 0));
                    } else {
                        self.cur_mut().emit(Instr::imm_u32(Op::GetGlobal, dst, atom.0));
                    }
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
                        slot += 1;
                    }
                }
                self.cur_mut().emit(Instr::new(Op::ConcatStr, dst, base, count as u16));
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
                    self.cur_mut().emit(Instr::new(Op::NewArray, dst, 0, 0));
                    for e in elems {
                        match e {
                            ArrayElem::Hole => {
                                let u = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::new(Op::LoadUndefined, u, 0, 0));
                                self.cur_mut().emit(Instr::new(Op::ArrayPush, dst, u, 0));
                                self.cur_mut().free_temps_to(u);
                            }
                            ArrayElem::Expr(ex) => {
                                let v = self.compile_expr_ref(ex)?;
                                self.cur_mut().emit(Instr::new(Op::ArrayPush, dst, v, 0));
                            }
                            ArrayElem::Spread(ex, _) => {
                                let v = self.compile_expr_ref(ex)?;
                                self.cur_mut().emit(Instr::new(Op::ArraySpread, dst, v, 0));
                            }
                        }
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
                    let mut keys = Vec::with_capacity(props.len());
                    let base = self.cur_mut().alloc_regs(props.len() as u16);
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
                            self.compile_expr_with_name(value, base + i as u16, Some(atom))?;
                        }
                    }
                    if !has_dup {
                        let site_idx = self.cur().chunk.obj_sites.len() as u16;
                        self.cur_mut().chunk.obj_sites.push(ObjectLiteralSite {
                            keys,
                            cached_shape_id: u32::MAX,
                        });
                        self.cur_mut().emit(Instr::with_flags(
                            Op::NewObjectLiteral,
                            props.len() as u8,
                            dst,
                            site_idx,
                            base,
                        ));
                    } else {
                        self.cur_mut().emit(Instr::new(Op::NewObject, dst, 0, 0));
                        for (i, atom) in keys.into_iter().enumerate() {
                            let ic = self.cur_mut().add_prop_ic(atom);
                            self.cur_mut().emit(Instr::new(Op::DefineProp, dst, base + i as u16, ic));
                        }
                    }
                } else {
                    self.cur_mut().emit(Instr::new(Op::NewObject, dst, 0, 0));
                    for p in props {
                        match p {
                            ObjProp::KeyValue { key, value, .. } => {
                                let v = self.compile_expr_ref(value)?;
                                self.emit_define_prop(dst, key, v)?;
                            }
                            ObjProp::CoverInit { span, .. } => {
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
                                        dst,
                                        f,
                                        ic,
                                    ));
                                } else {
                                    let k = self.compile_prop_key_to_reg(key)?;
                                    self.cur_mut().emit(Instr::with_flags(
                                        Op::DefineComputedProp,
                                        kind_bits | 8,
                                        dst,
                                        k,
                                        f,
                                    ));
                                }
                            }
                            ObjProp::Spread(ex, _) => {
                                let s = self.compile_expr_ref(ex)?;
                                self.cur_mut().emit(Instr::new(Op::ObjectSpread, dst, s, 0));
                            }
                        }
                    }
                }
            }
            ExprKind::FnExpr(func) | ExprKind::Arrow(func) => {
                let ci = self.compile_function(func)?;
                self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, dst, ci));
            }
            ExprKind::ClassExpr(cls) => {
                self.compile_class(cls, dst)?;
            }
            ExprKind::Unary { op, arg } => match op {
                UnaryOp::Void => {
                    let t = self.cur_mut().alloc_reg();
                    self.compile_expr_into(arg, t)?;
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, dst, 0, 0));
                }
                UnaryOp::Typeof => {
                    if let ExprKind::Ident(atom) = arg.kind {
                        if self.cur().resolve_local(atom).is_none() {
                            let fn_idx = self.stack.len() - 1;
                            if let Some(uv) = self.resolve_upvalue(fn_idx, atom) {
                                let t = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::new(Op::GetUpvalue, t, uv, 0));
                                self.cur_mut().emit(Instr::new(Op::Typeof, dst, t, 0));
                            } else {
                                self.cur_mut().emit(Instr::imm_u32(Op::TypeofGlobal, dst, atom.0));
                            }
                        } else {
                            let src = self.compile_expr_ref(arg)?;
                            self.cur_mut().emit(Instr::new(Op::Typeof, dst, src, 0));
                        }
                    } else {
                        let src = self.compile_expr_ref(arg)?;
                        self.cur_mut().emit(Instr::new(Op::Typeof, dst, src, 0));
                    }
                }
                UnaryOp::Delete => match &arg.kind {
                    ExprKind::PrivateMember { .. } => {
                        return Err(CompileError::new(
                            "Private fields can not be deleted",
                            expr.span,
                        ));
                    }
                    ExprKind::Member { object, prop, .. } => {
                        let o = self.compile_expr_ref(object)?;
                        let ic = self.cur_mut().add_prop_ic(*prop);
                        self.cur_mut().emit(Instr::new(Op::DeleteProp, dst, o, ic));
                    }
                    ExprKind::Index { object, index, .. } => {
                        let o = self.compile_expr_ref(object)?;
                        let k = self.compile_expr_ref(index)?;
                        self.cur_mut().emit(Instr::new(Op::DeleteElem, dst, o, k));
                    }
                    _ => {
                        let t = self.cur_mut().alloc_reg();
                        self.compile_expr_into(arg, t)?;
                        self.cur_mut().emit(Instr::with_flags(Op::LoadBool, 1, dst, 0, 0));
                    }
                },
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
                    let src = self.compile_expr_ref(arg)?;
                    self.cur_mut().emit(Instr::new(Op::Not, dst, src, 0));
                }
                UnaryOp::BitNot => {
                    let src = self.compile_expr_ref(arg)?;
                    self.cur_mut().emit(Instr::new(Op::BitNot, dst, src, 0));
                }
            },
            ExprKind::Update { op, prefix, arg } => {
                self.compile_update(*op, *prefix, arg, dst)?;
            }
            ExprKind::Binary { op, lhs, rhs } => {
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
                let l = self.compile_expr_ref(lhs)?;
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
                self.compile_expr_into(lhs, dst)?;
                let jump = match op {
                    LogicalOp::And => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, dst, 0)),
                    LogicalOp::Or => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, dst, 0)),
                    LogicalOp::Nullish => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, dst, 0)),
                };
                self.compile_expr_into(rhs, dst)?;
                let end = self.cur().current_pc();
                self.cur_mut().patch_jump(jump, end);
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
                    let mangled = self.resolve_private_atom(*prop, expr.span)?;
                    let obj = self.compile_expr_ref(object)?;
                    let ic = self.cur_mut().add_prop_ic(mangled);
                    self.cur_mut().emit(Instr::new(Op::GetProp, dst, obj, ic));
                }
            }
            ExprKind::PrivateIn { prop, rhs } => {
                let mangled = self.resolve_private_atom(*prop, expr.span)?;
                let key_str: Box<str> = self.interner.resolve(mangled).into();
                let k = self.cur_mut().alloc_reg();
                let ci = self.cur_mut().add_const(Constant::Str(key_str));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
                let r = self.compile_expr_ref(rhs)?;
                self.cur_mut().emit(Instr::new(Op::In, dst, k, r));
            }
            ExprKind::Index { object, index, optional } => {
                if *optional || is_optional_chain(object) {
                    self.compile_optional_chain(expr, dst)?;
                } else {
                    let obj = self.compile_expr_ref(object)?;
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
            ExprKind::DynamicImport { specifier, options } => {
                let spec_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(specifier, spec_reg)?;
                if let Some(opts) = options {
                    let opt_reg = self.cur_mut().alloc_reg();
                    self.compile_expr_into(opts, opt_reg)?;
                    self.cur_mut().free_temps_to(opt_reg);
                }
                self.cur_mut().emit(Instr::new(Op::DynamicImport, dst, spec_reg, 0));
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
            PropKey::Private(raw) => self.resolve_private_atom(*raw, Span::default()).ok(),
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
            PropKey::Private(raw) => {
                let mangled = self.resolve_private_atom(*raw, Span::default())?;
                let s: Box<str> = self.interner.resolve(mangled).into();
                let ci = self.cur_mut().add_const(Constant::Str(s));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
            }
            PropKey::Str(s) => {
                let ci = self.cur_mut().add_const(Constant::Str(s.clone()));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
            }
        }
        Ok(k)
    }

    fn emit_define_prop(&mut self, obj_reg: u16, key: &PropKey, val_reg: u16) -> Result<(), CompileError> {
        match key {
            PropKey::Ident(atom) => {
                let ic = self.cur_mut().add_prop_ic(*atom);
                self.cur_mut().emit(Instr::new(Op::DefineProp, obj_reg, val_reg, ic));
            }
            PropKey::Private(raw) => {
                let mangled = self.resolve_private_atom(*raw, Span::default())?;
                let ic = self.cur_mut().add_prop_ic(mangled);
                self.cur_mut().emit(Instr::new(Op::DefineProp, obj_reg, val_reg, ic));
            }
            PropKey::Str(s) => {
                let atom = self.interner.intern(s);
                let ic = self.cur_mut().add_prop_ic(atom);
                self.cur_mut().emit(Instr::new(Op::DefineProp, obj_reg, val_reg, ic));
            }
            PropKey::Int(i) => {
                let k = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::imm_i32(Op::LoadInt, k, *i));
                self.cur_mut().emit(Instr::new(Op::DefineComputedProp, obj_reg, k, val_reg));
            }
            PropKey::Float(f) => {
                let k = self.cur_mut().alloc_reg();
                let ci = self.cur_mut().add_const(Constant::Float(*f));
                self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
                self.cur_mut().emit(Instr::new(Op::DefineComputedProp, obj_reg, k, val_reg));
            }
            PropKey::Computed(e) => {
                let k = self.cur_mut().alloc_reg();
                self.compile_expr_into(e, k)?;
                self.cur_mut().emit(Instr::new(Op::DefineComputedProp, obj_reg, k, val_reg));
            }
        }
        Ok(())
    }

    fn compile_update(&mut self, op: UpdateOp, prefix: bool, arg: &Expr, dst: u16) -> Result<(), CompileError> {
        let delta_op = if op == UpdateOp::Inc { Op::Inc } else { Op::Dec };
        match &arg.kind {
            ExprKind::Ident(atom) => {
                if let Some(loc_idx) = self.cur().resolve_local(*atom) {
                    let loc_reg = self.cur().locals[loc_idx].reg;
                    if !prefix && dst != loc_reg {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, loc_reg, 0));
                    }
                    self.cur_mut().emit(Instr::new(delta_op, loc_reg, 0, 0));
                    if prefix && dst != loc_reg {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, loc_reg, 0));
                    }
                    return Ok(());
                }
                let fn_idx = self.stack.len() - 1;
                if let Some(uv) = self.resolve_upvalue(fn_idx, *atom) {
                    let tmp = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::GetUpvalue, tmp, uv, 0));
                    if !prefix {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                    }
                    self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                    self.cur_mut().emit(Instr::new(Op::SetUpvalue, uv, tmp, 0));
                    if prefix {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                    }
                    return Ok(());
                }
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::imm_u32(Op::GetGlobal, tmp, atom.0));
                if !prefix {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                self.cur_mut().emit(Instr::imm_u32(Op::SetGlobal, tmp, atom.0));
                if prefix {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                Ok(())
            }
            ExprKind::Member { object, prop, .. } => {
                let obj = self.compile_expr_ref(object)?;
                let get_ic = self.cur_mut().add_prop_ic(*prop);
                let set_ic = self.cur_mut().add_prop_ic(*prop);
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::GetProp, tmp, obj, get_ic));
                if !prefix {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                self.cur_mut().emit(Instr::new(Op::SetProp, obj, tmp, set_ic));
                if prefix {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                Ok(())
            }
            ExprKind::PrivateMember { object, prop, .. } => {
                let mangled = self.resolve_private_atom(*prop, arg.span)?;
                let obj = self.compile_expr_ref(object)?;
                let get_ic = self.cur_mut().add_prop_ic(mangled);
                let set_ic = self.cur_mut().add_prop_ic(mangled);
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::GetProp, tmp, obj, get_ic));
                if !prefix {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                self.cur_mut().emit(Instr::new(Op::SetProp, obj, tmp, set_ic));
                if prefix {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                Ok(())
            }
            ExprKind::Index { object, index, .. } => {
                let obj = self.compile_expr_ref(object)?;
                let idx = self.compile_expr_ref(index)?;
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::new(Op::GetElem, tmp, obj, idx));
                if !prefix {
                    self.cur_mut().emit(Instr::new(Op::Move, dst, tmp, 0));
                }
                self.cur_mut().emit(Instr::new(delta_op, tmp, 0, 0));
                self.cur_mut().emit(Instr::new(Op::SetElem, obj, idx, tmp));
                if prefix {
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

    fn compile_assign(&mut self, op: AssignOp, lhs: &Expr, rhs: &Expr, dst: u16) -> Result<(), CompileError> {
        if op == AssignOp::Assign {
            // Fast path: local variable direct assignment `x = expr`
            if let ExprKind::Ident(atom) = lhs.kind {
                if let Some(loc_idx) = self.cur().resolve_local(atom) {
                    let loc_reg = self.cur().locals[loc_idx].reg;
                    self.compile_expr_with_name(rhs, loc_reg, Some(atom))?;
                    if dst != loc_reg {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, loc_reg, 0));
                    }
                    return Ok(());
                }
                self.compile_expr_with_name(rhs, dst, Some(atom))?;
                self.compile_assign_target(lhs, dst)?;
                return Ok(());
            }
            self.compile_expr_into(rhs, dst)?;
            self.compile_assign_target(lhs, dst)?;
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

        // Fast path: `local += rhs`
        if let ExprKind::Ident(atom) = lhs.kind {
            if let Some(loc_idx) = self.cur().resolve_local(atom) {
                let loc_reg = self.cur().locals[loc_idx].reg;
                if let Some(bop) = bin_op {
                    // Peephole `sum += 1` -> `Inc`
                    if bop == Op::Add {
                        if let ExprKind::Int(1) = rhs.kind {
                            self.cur_mut().emit(Instr::new(Op::Inc, loc_reg, 0, 0));
                            if dst != loc_reg {
                                self.cur_mut().emit(Instr::new(Op::Move, dst, loc_reg, 0));
                            }
                            return Ok(());
                        }
                    }
                    let r = self.compile_expr_ref(rhs)?;
                    self.cur_mut().emit(Instr::new(bop, loc_reg, loc_reg, r));
                    if dst != loc_reg {
                        self.cur_mut().emit(Instr::new(Op::Move, dst, loc_reg, 0));
                    }
                    return Ok(());
                }
            }
        }

        // General compound / logical assignment (evaluate receiver/index once!)
        match &lhs.kind {
            ExprKind::Ident(atom) => {
                self.compile_expr_into(lhs, dst)?;
                if let Some(bop) = bin_op {
                    let r = self.compile_expr_ref(rhs)?;
                    self.cur_mut().emit(Instr::new(bop, dst, dst, r));
                    self.compile_assign_ident(*atom, dst);
                } else {
                    let j = match op {
                        AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, dst, 0)),
                        AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, dst, 0)),
                        AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, dst, 0)),
                        _ => unreachable!(),
                    };
                    self.compile_expr_into(rhs, dst)?;
                    self.compile_assign_ident(*atom, dst);
                    let end = self.cur().current_pc();
                    self.cur_mut().patch_jump(j, end);
                }
            }
            ExprKind::Member { object, prop, .. } => {
                let obj = self.compile_expr_ref(object)?;
                let get_ic = self.cur_mut().add_prop_ic(*prop);
                let set_ic = self.cur_mut().add_prop_ic(*prop);
                self.cur_mut().emit(Instr::new(Op::GetProp, dst, obj, get_ic));
                if let Some(bop) = bin_op {
                    let r = self.compile_expr_ref(rhs)?;
                    self.cur_mut().emit(Instr::new(bop, dst, dst, r));
                    self.cur_mut().emit(Instr::new(Op::SetProp, obj, dst, set_ic));
                } else {
                    let j = match op {
                        AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, dst, 0)),
                        AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, dst, 0)),
                        AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, dst, 0)),
                        _ => unreachable!(),
                    };
                    self.compile_expr_into(rhs, dst)?;
                    self.cur_mut().emit(Instr::new(Op::SetProp, obj, dst, set_ic));
                    let end = self.cur().current_pc();
                    self.cur_mut().patch_jump(j, end);
                }
            }
            ExprKind::PrivateMember { object, prop, .. } => {
                let mangled = self.resolve_private_atom(*prop, lhs.span)?;
                let obj = self.compile_expr_ref(object)?;
                let get_ic = self.cur_mut().add_prop_ic(mangled);
                let set_ic = self.cur_mut().add_prop_ic(mangled);
                self.cur_mut().emit(Instr::new(Op::GetProp, dst, obj, get_ic));
                if let Some(bop) = bin_op {
                    let r = self.compile_expr_ref(rhs)?;
                    self.cur_mut().emit(Instr::new(bop, dst, dst, r));
                    self.cur_mut().emit(Instr::new(Op::SetProp, obj, dst, set_ic));
                } else {
                    let j = match op {
                        AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, dst, 0)),
                        AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, dst, 0)),
                        AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, dst, 0)),
                        _ => unreachable!(),
                    };
                    self.compile_expr_into(rhs, dst)?;
                    self.cur_mut().emit(Instr::new(Op::SetProp, obj, dst, set_ic));
                    let end = self.cur().current_pc();
                    self.cur_mut().patch_jump(j, end);
                }
            }
            ExprKind::Index { object, index, .. } => {
                let obj = self.compile_expr_ref(object)?;
                let idx = self.compile_expr_ref(index)?;
                self.cur_mut().emit(Instr::new(Op::GetElem, dst, obj, idx));
                if let Some(bop) = bin_op {
                    let r = self.compile_expr_ref(rhs)?;
                    self.cur_mut().emit(Instr::new(bop, dst, dst, r));
                    self.cur_mut().emit(Instr::new(Op::SetElem, obj, idx, dst));
                } else {
                    let j = match op {
                        AssignOp::AndAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfFalse, dst, 0)),
                        AssignOp::OrAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfTrue, dst, 0)),
                        AssignOp::NullishAssign => self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNotNullish, dst, 0)),
                        _ => unreachable!(),
                    };
                    self.compile_expr_into(rhs, dst)?;
                    self.cur_mut().emit(Instr::new(Op::SetElem, obj, idx, dst));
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
        Ok(())
    }

    fn compile_assign_ident(&mut self, atom: Atom, val_reg: u16) {
        if let Some(loc_idx) = self.cur().resolve_local(atom) {
            let loc_reg = self.cur().locals[loc_idx].reg;
            if loc_reg != val_reg {
                self.cur_mut().emit(Instr::new(Op::Move, loc_reg, val_reg, 0));
            }
            return;
        }
        let fn_idx = self.stack.len() - 1;
        if let Some(uv) = self.resolve_upvalue(fn_idx, atom) {
            self.cur_mut().emit(Instr::new(Op::SetUpvalue, uv, val_reg, 0));
            return;
        }
        self.cur_mut().emit(Instr::imm_u32(Op::SetGlobal, val_reg, atom.0));
    }

    fn prepare_assign_target<'b>(&mut self, target: &'b Expr) -> Result<PreparedTarget<'b>, CompileError> {
        match &target.kind {
            ExprKind::Ident(atom) => Ok(PreparedTarget::Ident(*atom)),
            ExprKind::Member { object, prop, .. } => {
                let obj_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(object, obj_reg)?;
                Ok(PreparedTarget::Member { obj_reg, prop: *prop })
            }
            ExprKind::PrivateMember { object, prop, .. } => {
                let mangled = self.resolve_private_atom(*prop, target.span)?;
                let obj_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(object, obj_reg)?;
                Ok(PreparedTarget::Member { obj_reg, prop: mangled })
            }
            ExprKind::Index { object, index, .. } => {
                let obj_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(object, obj_reg)?;
                let idx_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(index, idx_reg)?;
                Ok(PreparedTarget::Index { obj_reg, idx_reg })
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
            PreparedTarget::Member { obj_reg, prop } => {
                let ic = self.cur_mut().add_prop_ic(prop);
                self.cur_mut().emit(Instr::new(Op::SetProp, obj_reg, val_reg, ic));
                Ok(())
            }
            PreparedTarget::Index { obj_reg, idx_reg } => {
                self.cur_mut().emit(Instr::new(Op::SetElem, obj_reg, idx_reg, val_reg));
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

    fn compile_assign_target(&mut self, lhs: &Expr, val_reg: u16) -> Result<(), CompileError> {
        match &lhs.kind {
            ExprKind::Ident(atom) => {
                self.compile_assign_ident(*atom, val_reg);
                Ok(())
            }
            ExprKind::Member { object, prop, .. } => {
                let obj = self.compile_expr_ref(object)?;
                let ic = self.cur_mut().add_prop_ic(*prop);
                self.cur_mut().emit(Instr::new(Op::SetProp, obj, val_reg, ic));
                Ok(())
            }
            ExprKind::PrivateMember { object, prop, .. } => {
                let mangled = self.resolve_private_atom(*prop, lhs.span)?;
                let obj = self.compile_expr_ref(object)?;
                let ic = self.cur_mut().add_prop_ic(mangled);
                self.cur_mut().emit(Instr::new(Op::SetProp, obj, val_reg, ic));
                Ok(())
            }
            ExprKind::Index { object, index, .. } => {
                let obj = self.compile_expr_ref(object)?;
                let idx = self.compile_expr_ref(index)?;
                self.cur_mut().emit(Instr::new(Op::SetElem, obj, idx, val_reg));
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

                self.cur_mut().emit(Instr::new(Op::PopHandler, 0, 0, 0));
                self.cur_mut().emit(Instr::with_flags(Op::IterClose, 0, 0, iter_reg, done_reg));
                let jump_end = self.cur_mut().emit(Instr::imm_u32(Op::Jump, 0, 0));

                let catch_pc = self.cur().current_pc() as u16;
                self.cur_mut().chunk.code[push_idx].a = catch_pc;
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
                                    }
                                    Some(k)
                                }
                                PropKey::Float(f) => {
                                    let k = self.cur_mut().alloc_reg();
                                    let ci = self.cur_mut().add_const(Constant::Float(*f));
                                    self.cur_mut().emit(Instr::imm_u32(Op::LoadConst, k, ci));
                                    if has_rest {
                                        extracted_keys.push(ExtractedKey::Dynamic(k));
                                    }
                                    Some(k)
                                }
                                PropKey::Computed(e) => {
                                    let k = self.cur_mut().alloc_reg();
                                    self.compile_expr_into(e, k)?;
                                    if has_rest {
                                        extracted_keys.push(ExtractedKey::Dynamic(k));
                                    }
                                    Some(k)
                                }
                                PropKey::Private(_) => {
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
                        ObjProp::CoverInit { key, default, .. } => {
                            if has_rest {
                                extracted_keys.push(ExtractedKey::Static(*key));
                            }
                            let elem_saved = self.cur().next_reg;
                            let prop_reg = self.cur_mut().alloc_reg();
                            let ic = self.cur_mut().add_prop_ic(*key);
                            self.cur_mut().emit(Instr::new(Op::GetProp, prop_reg, val_reg, ic));
                            self.emit_default_if_undef_named(prop_reg, default, Some(*key))?;
                            self.compile_assign_ident(*key, prop_reg);
                            self.cur_mut().free_temps_to(elem_saved);
                        }
                        ObjProp::Spread(rest_target, _) => {
                            let elem_saved = self.cur().next_reg;
                            let prepared = self.prepare_assign_target(rest_target)?;
                            let rest_obj = self.cur_mut().alloc_reg();
                            self.cur_mut().emit(Instr::new(Op::NewObject, rest_obj, 0, 0));
                            self.cur_mut().emit(Instr::new(Op::ObjectSpread, rest_obj, val_reg, 0));
                            for ek in &extracted_keys {
                                let tmp = self.cur_mut().alloc_reg();
                                match ek {
                                    ExtractedKey::Static(atom) => {
                                        let ic = self.cur_mut().add_prop_ic(*atom);
                                        self.cur_mut().emit(Instr::new(Op::DeleteProp, tmp, rest_obj, ic));
                                    }
                                    ExtractedKey::Dynamic(k) => {
                                        self.cur_mut().emit(Instr::new(Op::DeleteElem, tmp, rest_obj, *k));
                                    }
                                }
                                self.cur_mut().free_temps_to(tmp);
                            }
                            self.store_prepared_target(prepared, rest_obj)?;
                            self.cur_mut().free_temps_to(elem_saved);
                        }
                        ObjProp::Method { .. } => {
                            return Err(CompileError::new("Invalid assignment target", lhs.span));
                        }
                    }
                }
                Ok(())
            }
            _ => Err(CompileError::new("Invalid assignment target", lhs.span)),
        }
    }

    fn compile_call(&mut self, callee: &Expr, args: &[CallArg], optional: bool, dst: u16) -> Result<(), CompileError> {
        let has_spread = args.iter().any(|a| matches!(a, CallArg::Spread(_)));
        let is_method = matches!(
            callee.kind,
            ExprKind::Member { .. } | ExprKind::PrivateMember { .. } | ExprKind::Index { .. }
        );

        if is_method {
            let (recv_expr, method_prop, method_index, member_opt) = match &callee.kind {
                ExprKind::Member { object, prop, optional: mo } => (object.as_ref(), Some(*prop), None, *mo),
                ExprKind::PrivateMember { object, prop, optional: mo } => {
                    let mangled = self.resolve_private_atom(*prop, callee.span)?;
                    (object.as_ref(), Some(mangled), None, *mo)
                }
                ExprKind::Index { object, index, optional: mo } => (object.as_ref(), None, Some(index.as_ref()), *mo),
                _ => unreachable!(),
            };
            let is_super_method = matches!(recv_expr.kind, ExprKind::Super);
            if !has_spread && args.len() <= 250 {
                let callee_reg = self.cur_mut().alloc_reg();
                // Contiguous block: `base` = `this`, `base+1..base+1+argc` = args!
                let base = self.cur_mut().alloc_regs(1 + args.len() as u16);
                let lookup_obj = if is_super_method {
                    self.cur_mut().emit(Instr::new(Op::LoadThis, base, 0, 0));
                    let sp = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::new(Op::LoadSuperProto, sp, 0, 0));
                    sp
                } else {
                    self.compile_expr_into(recv_expr, base)?;
                    base
                };
                let mut null_jumps = Vec::new();
                if member_opt {
                    null_jumps.push(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, lookup_obj, 0)));
                }
                if let Some(prop) = method_prop {
                    let ic = self.cur_mut().add_prop_ic(prop);
                    self.cur_mut().emit(Instr::new(Op::GetProp, callee_reg, lookup_obj, ic));
                } else if let Some(idx_expr) = method_index {
                    let idx = self.compile_expr_ref(idx_expr)?;
                    self.cur_mut().emit(Instr::new(Op::GetElem, callee_reg, lookup_obj, idx));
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
                if let ExprKind::Member { prop, .. } = &callee.kind {
                    self.cur_mut().chunk.call_sites.push(CallSiteInfo {
                        call_pc: call_pc as u32,
                        prop: *prop,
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
                self.compile_expr_into(recv_expr, recv)?;
                let callee_reg = self.cur_mut().alloc_reg();
                if let Some(prop) = method_prop {
                    let ic = self.cur_mut().add_prop_ic(prop);
                    self.cur_mut().emit(Instr::new(Op::GetProp, callee_reg, recv, ic));
                } else if let Some(idx_expr) = method_index {
                    let idx = self.compile_expr_ref(idx_expr)?;
                    self.cur_mut().emit(Instr::new(Op::GetElem, callee_reg, recv, idx));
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
                if let ExprKind::Member { prop, .. } = &callee.kind {
                    self.cur_mut().chunk.call_sites.push(CallSiteInfo {
                        call_pc: call_pc as u32,
                        prop: *prop,
                        prop_span: callee.span,
                    });
                }
            }
            return Ok(());
        }

        // Special `super(args...)`: invoke parent constructor bound to current `this`
        if matches!(callee.kind, ExprKind::Super) && !has_spread && args.len() <= 250 {
            let super_ctor = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::LoadSuperCtor, super_ctor, 0, 0));
            let base = self.cur_mut().alloc_regs(1 + args.len() as u16);
            self.cur_mut().emit(Instr::new(Op::LoadThis, base, 0, 0));
            for (i, a) in args.iter().enumerate() {
                if let CallArg::Expr(e) = a {
                    self.compile_expr_into(e, base + 1 + i as u16)?;
                }
            }
            self.cur_mut().emit(Instr::with_flags(
                Op::CallThis,
                args.len() as u8,
                dst,
                super_ctor,
                base,
            ));
            return Ok(());
        }

        // Plain function call
        let callee_reg = self.compile_expr_ref(callee)?;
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
        let callee_reg = self.compile_expr_ref(callee)?;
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
        let uid = self.next_class_uid;
        self.next_class_uid += 1;
        let mut entries: Vec<(Atom, Atom)> = Vec::new();
        for f in &cls.fields {
            if let PropKey::Private(raw) = f.key {
                if !entries.iter().any(|(k, _)| *k == raw) {
                    let raw_name = self.interner.resolve(raw);
                    let stripped = raw_name.strip_prefix('#').unwrap_or(raw_name);
                    let mangled_str = format!("__kodra_priv_{uid}_{stripped}");
                    let mangled = self.interner.intern(&mangled_str);
                    entries.push((raw, mangled));
                }
            }
        }
        for m in &cls.methods {
            if let PropKey::Private(raw) = m.key {
                if !entries.iter().any(|(k, _)| *k == raw) {
                    let raw_name = self.interner.resolve(raw);
                    let stripped = raw_name.strip_prefix('#').unwrap_or(raw_name);
                    let mangled_str = format!("__kodra_priv_{uid}_{stripped}");
                    let mangled = self.interner.intern(&mangled_str);
                    entries.push((raw, mangled));
                }
            }
        }
        self.class_priv_stack.push(ClassPrivTable { entries });
        let res = self.compile_class_inner(cls, dst, name_override);
        self.class_priv_stack.pop();
        res
    }

    fn compile_class_inner(
        &mut self,
        cls: &Class,
        dst: u16,
        name_override: Option<Atom>,
    ) -> Result<(), CompileError> {
        // Synthesize constructor (injecting instance field initializers at start)
        let mut ctor_body = Vec::new();
        for f in &cls.fields {
            if !f.is_static {
                let init = f.init.clone().unwrap_or(Expr {
                    kind: ExprKind::Ident(atoms::UNDEFINED),
                    span: cls.span,
                });
                let lhs = match &f.key {
                    PropKey::Ident(atom) => Expr {
                        kind: ExprKind::Member {
                            object: Box::new(Expr { kind: ExprKind::This, span: cls.span }),
                            prop: *atom,
                            optional: false,
                        },
                        span: cls.span,
                    },
                    PropKey::Private(raw) => Expr {
                        kind: ExprKind::PrivateMember {
                            object: Box::new(Expr { kind: ExprKind::This, span: cls.span }),
                            prop: *raw,
                            optional: false,
                        },
                        span: cls.span,
                    },
                    PropKey::Str(s) => {
                        let a = self.interner.intern(s);
                        Expr {
                            kind: ExprKind::Member {
                                object: Box::new(Expr { kind: ExprKind::This, span: cls.span }),
                                prop: a,
                                optional: false,
                            },
                            span: cls.span,
                        }
                    }
                    PropKey::Computed(e) => Expr {
                        kind: ExprKind::Index {
                            object: Box::new(Expr { kind: ExprKind::This, span: cls.span }),
                            index: e.clone(),
                            optional: false,
                        },
                        span: cls.span,
                    },
                    PropKey::Int(i) => Expr {
                        kind: ExprKind::Index {
                            object: Box::new(Expr { kind: ExprKind::This, span: cls.span }),
                            index: Box::new(Expr { kind: ExprKind::Int(*i), span: cls.span }),
                            optional: false,
                        },
                        span: cls.span,
                    },
                    PropKey::Float(fl) => Expr {
                        kind: ExprKind::Index {
                            object: Box::new(Expr { kind: ExprKind::This, span: cls.span }),
                            index: Box::new(Expr { kind: ExprKind::Float(*fl), span: cls.span }),
                            optional: false,
                        },
                        span: cls.span,
                    },
                };
                ctor_body.push(Stmt {
                    kind: StmtKind::Expr(Expr {
                        kind: ExprKind::Assign {
                            op: AssignOp::Assign,
                            lhs: Box::new(lhs),
                            rhs: Box::new(init),
                        },
                        span: cls.span,
                    }),
                    span: cls.span,
                });
            }
        }
        let ctor_name = cls.name.or(name_override);
        let ctor_fn = if let Some(c) = &cls.constructor {
            let mut body = ctor_body;
            body.extend(c.body.clone());
            Function {
                name: ctor_name,
                params: c.params.clone(),
                body,
                is_async: false,
                is_generator: false,
                is_arrow: false,
                span: c.span,
            }
        } else {
            Function {
                name: ctor_name,
                params: Vec::new(),
                body: ctor_body,
                is_async: false,
                is_generator: false,
                is_arrow: false,
                span: cls.span,
            }
        };

        let ctor_ci = self.compile_function(&ctor_fn)?;
        let ctor_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, ctor_reg, ctor_ci));

        let super_reg = if let Some(sc) = &cls.super_class {
            self.compile_expr_ref(sc)?
        } else {
            0xFFFF
        };
        self.cur_mut().emit(Instr::new(Op::CreateClass, dst, ctor_reg, super_reg));

        let proto_reg = self.cur_mut().alloc_reg();
        let proto_ic = self.cur_mut().add_prop_ic(atoms::PROTOTYPE);
        self.cur_mut().emit(Instr::new(Op::GetProp, proto_reg, dst, proto_ic));

        for m in &cls.methods {
            let m_saved = self.cur().next_reg;
            let ci = self.compile_function_ex(&m.func, !m.func.is_generator)?;
            let fn_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, fn_reg, ci));
            let target = if m.is_static { dst } else { proto_reg };
            let kind_bits: u8 = match m.kind {
                MethodKind::Method => 0,
                MethodKind::Getter => 1,
                MethodKind::Setter => 2,
            };
            if let Some(atom) = self.prop_key_static_atom(&m.key) {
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
                // Bit 2 (4) = non-enumerable, bit 3 (8) = method/accessor (home_proto + name)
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
        for f in &cls.fields {
            if f.is_static {
                let v = self.cur_mut().alloc_reg();
                if let Some(init) = &f.init {
                    self.compile_expr_into(init, v)?;
                } else {
                    self.cur_mut().emit(Instr::new(Op::LoadUndefined, v, 0, 0));
                }
                self.emit_define_prop(dst, &f.key, v)?;
            }
        }
        for blk in &cls.static_blocks {
            let blk_fn = Function {
                name: None,
                params: Vec::new(),
                body: blk.clone(),
                is_async: false,
                is_generator: false,
                is_arrow: false,
                span: cls.span,
            };
            let ci = self.compile_function(&blk_fn)?;
            let fn_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::imm_u32(Op::CreateClosure, fn_reg, ci));
            let this_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::new(Op::Move, this_reg, dst, 0));
            let res_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::with_flags(Op::CallThis, 0, res_reg, fn_reg, this_reg));
            self.cur_mut().free_temps_to(fn_reg);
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
                let mangled = self.resolve_private_atom(*prop, expr.span)?;
                let obj_reg = self.cur_mut().alloc_reg();
                if is_optional_chain(object) {
                    self.compile_opt_step(object, obj_reg, short_jumps)?;
                } else {
                    self.compile_expr_into(object, obj_reg)?;
                }
                if *optional {
                    short_jumps.push(self.cur_mut().emit(Instr::imm_u32(Op::JumpIfNullish, obj_reg, 0)));
                }
                let ic = self.cur_mut().add_prop_ic(mangled);
                self.cur_mut().emit(Instr::new(Op::GetProp, dst, obj_reg, ic));
                Ok((dst, Some(obj_reg)))
            }
            ExprKind::Index { object, index, optional } => {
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
    Member { obj_reg: u16, prop: Atom },
    Index { obj_reg: u16, idx_reg: u16 },
    Nested(&'a Expr),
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

fn uses_arguments_ident(body: &[Stmt], params: &[Param]) -> bool {
    for p in params {
        if let Some(def) = &p.default {
            if expr_uses_arguments(def) {
                return true;
            }
        }
        if pattern_exprs_use_arguments(&p.pattern) {
            return true;
        }
    }
    stmts_use_arguments(body)
}

fn stmts_use_arguments(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_uses_arguments)
}

fn stmt_uses_arguments(stmt: &Stmt) -> bool {
    match &stmt.kind {
        StmtKind::Empty
        | StmtKind::Import(_)
        | StmtKind::ExportNamed(_)
        | StmtKind::ExportAll(_)
        | StmtKind::Break(_)
        | StmtKind::Continue(_) => false,
        StmtKind::FnDecl(_) => false, // Nested non-arrow function has its own `arguments`
        StmtKind::Block(ss) => stmts_use_arguments(ss),
        StmtKind::Expr(e) | StmtKind::Throw(e) => expr_uses_arguments(e),
        StmtKind::ExportDefault(kind) => match kind {
            ExportDefaultKind::Expr(e) => expr_uses_arguments(e),
            ExportDefaultKind::FnDecl(_) => false,
            ExportDefaultKind::ClassDecl(cls) => class_outer_uses_arguments(cls),
        },
        StmtKind::ExportDecl(inner) => stmt_uses_arguments(inner),
        StmtKind::Return(opt) => opt.as_ref().is_some_and(expr_uses_arguments),
        StmtKind::VarDecl { decls, .. } => decls.iter().any(|d| {
            pattern_exprs_use_arguments(&d.pattern)
                || d.init.as_ref().is_some_and(expr_uses_arguments)
        }),
        StmtKind::If { test, consequent, alternate } => {
            expr_uses_arguments(test)
                || stmt_uses_arguments(consequent)
                || alternate.as_deref().is_some_and(stmt_uses_arguments)
        }
        StmtKind::While { test, body } | StmtKind::DoWhile { body, test } => {
            expr_uses_arguments(test) || stmt_uses_arguments(body)
        }
        StmtKind::For { init, test, update, body } => {
            let init_uses = match init {
                Some(ForInit::VarDecl(_, decls)) => decls.iter().any(|d| {
                    pattern_exprs_use_arguments(&d.pattern)
                        || d.init.as_ref().is_some_and(expr_uses_arguments)
                }),
                Some(ForInit::Expr(e)) => expr_uses_arguments(e),
                None => false,
            };
            init_uses
                || test.as_ref().is_some_and(expr_uses_arguments)
                || update.as_ref().is_some_and(expr_uses_arguments)
                || stmt_uses_arguments(body)
        }
        StmtKind::ForIn { lhs, rhs, body } | StmtKind::ForOf { lhs, rhs, body, .. } => {
            let lhs_uses = match lhs {
                ForLhs::VarDecl(_, pat) => pattern_exprs_use_arguments(pat),
                ForLhs::Target(e) => expr_uses_arguments(e),
            };
            lhs_uses || expr_uses_arguments(rhs) || stmt_uses_arguments(body)
        }
        StmtKind::Switch { discriminant, cases } => {
            expr_uses_arguments(discriminant)
                || cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_uses_arguments)
                        || stmts_use_arguments(&c.consequent)
                })
        }
        StmtKind::Try { block, catch, finally } => {
            stmts_use_arguments(block)
                || catch.as_ref().is_some_and(|c| {
                    c.param.as_ref().is_some_and(pattern_exprs_use_arguments)
                        || stmts_use_arguments(&c.body)
                })
                || finally.as_deref().is_some_and(stmts_use_arguments)
        }
        StmtKind::Labeled { body, .. } => stmt_uses_arguments(body),
        StmtKind::With { obj, body } => expr_uses_arguments(obj) || stmt_uses_arguments(body),
        StmtKind::ClassDecl(cls) => class_outer_uses_arguments(cls),
    }
}

fn class_outer_uses_arguments(cls: &Class) -> bool {
    if cls.super_class.as_deref().is_some_and(expr_uses_arguments) {
        return true;
    }
    for m in &cls.methods {
        if prop_key_uses_arguments(&m.key) {
            return true;
        }
    }
    for f in &cls.fields {
        if prop_key_uses_arguments(&f.key) {
            return true;
        }
        if f.is_static && f.init.as_ref().is_some_and(expr_uses_arguments) {
            return true;
        }
    }
    false
}

fn prop_key_uses_arguments(key: &PropKey) -> bool {
    match key {
        PropKey::Computed(e) => expr_uses_arguments(e),
        _ => false,
    }
}

fn pattern_exprs_use_arguments(pat: &BindingPattern) -> bool {
    match pat {
        BindingPattern::Ident(_, _) => false,
        BindingPattern::Array { elems, rest, .. } => {
            elems.iter().flatten().any(|e| {
                pattern_exprs_use_arguments(&e.pattern)
                    || e.default.as_ref().is_some_and(expr_uses_arguments)
            }) || rest.as_deref().is_some_and(pattern_exprs_use_arguments)
        }
        BindingPattern::Object { props, .. } => props.iter().any(|p| {
            prop_key_uses_arguments(&p.key)
                || pattern_exprs_use_arguments(&p.pattern)
                || p.default.as_ref().is_some_and(expr_uses_arguments)
        }),
    }
}

fn expr_uses_arguments(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Ident(atom) => *atom == atoms::ARGUMENTS,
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
        | ExprKind::ImportMeta
        | ExprKind::FnExpr(_) => false, // Nested non-arrow function has its own `arguments`
        ExprKind::DynamicImport { specifier, options } => {
            expr_uses_arguments(specifier)
                || options.as_deref().is_some_and(expr_uses_arguments)
        }
        ExprKind::Paren(inner) => expr_uses_arguments(inner),
        ExprKind::Arrow(func) => {
            // Arrow functions capture enclosing `arguments` lexically unless their own params bind it
            !params_bind_atom(&func.params, atoms::ARGUMENTS)
                && uses_arguments_ident(&func.body, &func.params)
        }
        ExprKind::ClassExpr(cls) => class_outer_uses_arguments(cls),
        ExprKind::Array(elems) => elems.iter().any(|e| match e {
            ArrayElem::Hole => false,
            ArrayElem::Expr(ex) | ArrayElem::Spread(ex, _) => expr_uses_arguments(ex),
        }),
        ExprKind::Object(props) => props.iter().any(|p| match p {
            ObjProp::KeyValue { key, value, .. } => {
                prop_key_uses_arguments(key) || expr_uses_arguments(value)
            }
            ObjProp::CoverInit { default, .. } => expr_uses_arguments(default),
            ObjProp::Method { key, .. } => prop_key_uses_arguments(key),
            ObjProp::Spread(ex, _) => expr_uses_arguments(ex),
        }),
        ExprKind::Template { exprs, .. } | ExprKind::Sequence(exprs) => {
            exprs.iter().any(expr_uses_arguments)
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Update { arg, .. }
        | ExprKind::Await(arg)
        | ExprKind::Member { object: arg, .. }
        | ExprKind::PrivateMember { object: arg, .. }
        | ExprKind::PrivateIn { rhs: arg, .. } => expr_uses_arguments(arg),
        ExprKind::Yield { arg, .. } => arg.as_deref().is_some_and(expr_uses_arguments),
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Logical { lhs, rhs, .. }
        | ExprKind::Assign { lhs, rhs, .. }
        | ExprKind::Index { object: lhs, index: rhs, .. } => {
            expr_uses_arguments(lhs) || expr_uses_arguments(rhs)
        }
        ExprKind::Conditional { test, consequent, alternate } => {
            expr_uses_arguments(test)
                || expr_uses_arguments(consequent)
                || expr_uses_arguments(alternate)
        }
        ExprKind::Call { callee, args, .. } | ExprKind::New { callee, args } => {
            expr_uses_arguments(callee)
                || args.iter().any(|a| match a {
                    CallArg::Expr(e) | CallArg::Spread(e) => expr_uses_arguments(e),
                })
        }
    }
}

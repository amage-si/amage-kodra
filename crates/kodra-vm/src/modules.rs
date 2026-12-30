//! ES Modules (`import`, `export`, live bindings, circular graphs, `import.meta`, dynamic `import()`).

use crate::builtins;
use crate::heap::{
    Accessor, BoundFnData, ModuleNamespaceData, ObjKind, PromiseData, PromiseState,
    FLAG_HAS_OWN_META, FLAG_NON_EXTENSIBLE, NO_EXTRA,
};
use crate::shape::{
    INVALID_OBJ, SHAPE_ATTR_DEFAULT, SHAPE_ATTR_ENUMERABLE, SHAPE_ATTR_WRITABLE,
};
use crate::value::Value;
use crate::vm::{Microtask, RuntimeError, Vm};
use kodra_ast::*;
use kodra_bytecode::{ChunkKind, CompiledProgram};
use kodra_diag::codes;
use kodra_diag::suggest::find_best_match;
use kodra_diag::{OffsetMap, Phase, SourceKind, SourceSpan};
use rustc_hash::{FxHashMap, FxHashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

/// Transformation applied to a module's source before JS parsing.
///
/// Encoding the transform as an enum makes invalid combinations (such as an `OffsetMap`
/// without transformed executable JS) unrepresentable by construction.
#[derive(Debug, Clone)]
pub enum SourceTransform {
    /// Original source is executed as-is (zero copy, zero overhead for `.js`/`.mjs`).
    Identity,
    /// 1:1 byte-preserving erasure (e.g., erasable TypeScript -> ASCII spaces preserving `\n`).
    Erased { executable: String },
    /// Non-1:1 lowering (e.g., `enum` or parameter properties) with explicit `OffsetMap`.
    Lowered { executable: String, map: OffsetMap },
}

/// Module payload returned by [`ModuleLoader::load_module`].
#[derive(Debug, Clone)]
pub struct LoadedModule {
    /// Original source text displayed in diagnostic snippets & stack traces (e.g. `.ts`).
    /// Backed by `Arc<str>` so pooled VMs share bundle source text with zero per-VM copies.
    pub original_source: Arc<str>,
    pub transform: SourceTransform,
    /// Optional TypeScript type hints extracted by `kodra-ts` for guarded Tier-2 specialization.
    pub type_hints: Option<kodra_bytecode::ProgramTypeHints>,
}

impl LoadedModule {
    pub fn js(source: impl Into<Arc<str>>) -> Self {
        Self {
            original_source: source.into(),
            transform: SourceTransform::Identity,
            type_hints: None,
        }
    }

    pub fn erased(original_source: impl Into<Arc<str>>, executable: String) -> Self {
        Self {
            original_source: original_source.into(),
            transform: SourceTransform::Erased { executable },
            type_hints: None,
        }
    }

    pub fn lowered(
        original_source: impl Into<Arc<str>>,
        executable: String,
        map: OffsetMap,
    ) -> Self {
        Self {
            original_source: original_source.into(),
            transform: SourceTransform::Lowered { executable, map },
            type_hints: None,
        }
    }

    pub fn with_type_hints(mut self, hints: kodra_bytecode::ProgramTypeHints) -> Self {
        if !hints.is_empty() {
            self.type_hints = Some(hints);
        }
        self
    }

    #[inline]
    pub fn executable_str(&self) -> &str {
        match &self.transform {
            SourceTransform::Identity => &self.original_source,
            SourceTransform::Erased { executable }
            | SourceTransform::Lowered { executable, .. } => executable,
        }
    }

    #[inline]
    pub fn offset_map(&self) -> Option<OffsetMap> {
        match &self.transform {
            SourceTransform::Lowered { map, .. } if !map.is_empty() => Some(map.clone()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleLoadErrorKind {
    Resolve,
    Io,
    Syntax,
    TypeScript,
}

/// Structured module resolution / loading / transform error with optional original source & span.
#[derive(Debug, Clone)]
pub struct ModuleLoadError {
    pub message: String,
    pub kind: ModuleLoadErrorKind,
    pub code: Option<&'static str>,
    pub filename: Option<String>,
    pub original_source: Option<String>,
    pub span: Option<Span>,
    pub hint: Option<String>,
}

impl ModuleLoadError {
    pub fn resolve(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: ModuleLoadErrorKind::Resolve,
            code: Some(codes::E4001_MODULE_NOT_FOUND),
            filename: None,
            original_source: None,
            span: None,
            hint: None,
        }
    }

    pub fn io(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: ModuleLoadErrorKind::Io,
            code: Some(codes::E4002_MODULE_IO),
            filename: None,
            original_source: None,
            span: None,
            hint: None,
        }
    }

    pub fn typescript(
        message: impl Into<String>,
        code: &'static str,
        filename: String,
        original_source: String,
        span: Span,
        hint: Option<String>,
    ) -> Self {
        Self {
            message: message.into(),
            kind: ModuleLoadErrorKind::TypeScript,
            code: Some(code),
            filename: Some(filename),
            original_source: Some(original_source),
            span: Some(span),
            hint,
        }
    }
}

impl From<String> for ModuleLoadError {
    fn from(message: String) -> Self {
        Self::io(message)
    }
}

/// Pluggable host module resolver & source loader (filesystem for CLI/Test262, in-memory for Convex W1).
pub trait ModuleLoader {
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> Result<String, String>;
    fn load(&self, resolved_id: &str) -> Result<String, String>;

    /// Structured resolution hook (defaults to [`ModuleLoader::resolve`]).
    fn resolve_module(
        &self,
        specifier: &str,
        referrer: Option<&str>,
    ) -> Result<String, ModuleLoadError> {
        self.resolve(specifier, referrer)
            .map_err(ModuleLoadError::resolve)
    }

    /// Structured load + optional transform hook (defaults to zero-copy [`LoadedModule::js`]).
    fn load_module(&self, resolved_id: &str) -> Result<LoadedModule, ModuleLoadError> {
        self.load(resolved_id)
            .map(LoadedModule::js)
            .map_err(ModuleLoadError::io)
    }
}

/// Normalize `.` and `..` path segments lexically without touching the filesystem.
fn normalize_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Filesystem-backed ES module loader resolving relative paths against the referrer's directory.
#[derive(Debug, Default)]
pub struct FileSystemModuleLoader {
    pub base_dir: PathBuf,
}

impl FileSystemModuleLoader {
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self { base_dir: base_dir.into() }
    }
}

impl ModuleLoader for FileSystemModuleLoader {
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> Result<String, String> {
        let base = referrer
            .and_then(|r| Path::new(r).parent())
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(&self.base_dir);
        let candidate = if Path::new(specifier).is_absolute() {
            PathBuf::from(specifier)
        } else {
            base.join(specifier)
        };
        let canonical = candidate
            .canonicalize()
            .unwrap_or_else(|_| normalize_path(&candidate));
        Ok(canonical.to_string_lossy().into_owned())
    }

    fn load(&self, resolved_id: &str) -> Result<String, String> {
        std::fs::read_to_string(resolved_id)
            .map_err(|e| format!("Cannot load module '{resolved_id}': {e}"))
    }
}

/// In-memory ES module registry (ideal for Convex bundles and embedded/unit tests).
#[derive(Debug, Default)]
pub struct InMemoryModuleLoader {
    pub modules: FxHashMap<String, String>,
}

impl InMemoryModuleLoader {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, id: impl Into<String>, source: impl Into<String>) {
        self.modules.insert(id.into(), source.into());
    }
}

impl ModuleLoader for InMemoryModuleLoader {
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> Result<String, String> {
        if self.modules.contains_key(specifier) {
            return Ok(specifier.to_owned());
        }
        // Try relative resolution against referrer's directory when specifier starts with `./` or `../`.
        if specifier.starts_with("./") || specifier.starts_with("../") {
            if let Some(ref_id) = referrer {
                if let Some(parent) = Path::new(ref_id).parent() {
                    if !parent.as_os_str().is_empty() {
                        let joined = normalize_path(&parent.join(specifier));
                        let joined_str = joined.to_string_lossy().replace('\\', "/");
                        if self.modules.contains_key(&joined_str) {
                            return Ok(joined_str);
                        }
                        let with_dot = format!("./{joined_str}");
                        if self.modules.contains_key(&with_dot) {
                            return Ok(with_dot);
                        }
                    }
                }
            }
        }
        let stripped = specifier.strip_prefix("./").unwrap_or(specifier);
        if self.modules.contains_key(stripped) {
            return Ok(stripped.to_owned());
        }
        let with_dot = format!("./{stripped}");
        if self.modules.contains_key(&with_dot) {
            return Ok(with_dot);
        }
        Err(format!("Cannot find module '{specifier}'"))
    }

    fn load(&self, resolved_id: &str) -> Result<String, String> {
        self.modules
            .get(resolved_id)
            .cloned()
            .ok_or_else(|| format!("Cannot load module '{resolved_id}'"))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModuleEvalState {
    Linked,
    Evaluating,
    Evaluated,
    Errored,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExportResolution {
    Found(usize),
    NotFound,
    Ambiguous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BindingMaterializeMode {
    /// Exported and mutated in deferred code (or module contains direct `eval`): stays live forever.
    Live,
    /// `const` / `using` / anonymous `export default`: materialize read-only immediately in `native_cell_init`.
    ConstOnInit,
    /// Non-exported `var`/`let`/`function`/`class` (`!has_direct_eval`): materialize writable immediately in `native_cell_init`.
    PrivateOnInit,
    /// Exported non-const `var`/`let`/`function`/`class` never mutated in deferred code (`!has_direct_eval`):
    /// stays live through instantiation & evaluation (hoisted `var`, circular imports, TDZ), then
    /// materializes on `env_oid` (writable) and `imp_targets` (read-only) once the SCC finishes evaluation.
    ExportedOnEval,
}

#[derive(Debug, Clone)]
pub(crate) struct BindingCell {
    pub env_oid: u32,
    pub local_atom: Atom,
    pub is_const: bool,
    pub mode: BindingMaterializeMode,
    pub initialized: bool,
    pub materialized: bool,
    pub ns_targets: Vec<(u32, Atom)>,
    /// Importer `(imp_oid, local_atom)` bindings waiting for this `ConstOnInit`/`ExportedOnEval` cell
    /// to materialize into a plain non-writable data property.
    pub imp_targets: Vec<(u32, Atom)>,
}

#[derive(Debug, Clone)]
pub(crate) struct ModuleRecord {
    pub state: ModuleEvalState,
    pub ns_oid: u32,
    pub env_oid: u32,
    pub init_oid: u32,
    pub init_atoms: Vec<Atom>,
    #[allow(dead_code)]
    pub env_has_const: bool,
    pub eval_materialize_cells: Vec<usize>,
    pub deps: Vec<String>,
    pub resolved_exports: FxHashMap<Atom, ExportResolution>,
    pub body_thunk_oid: Option<u32>,
    /// Key atom into `ModuleState::error_holder_oid` when `state == Errored`.
    pub error_key: Option<Atom>,
    /// Cycle root canonical module ID (Tarjan SCC root per ECMA-262 §16.2.1.5.3).
    pub cycle_root: Option<String>,
    /// Pending waiter Promise created on demand if a dynamic `import()` arrives while this
    /// module is still in `ModuleEvalState::Evaluating` (e.g. suspended on top-level `await`).
    pub eval_waiter_oid: Option<u32>,
    /// Async evaluation Promise returned by a top-level `await` module (or dependent of one).
    pub eval_promise_oid: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
struct ModuleNativeHelpers {
    get_fn_oid: u32,
    set_fn_oid: u32,
    init_fn_oid: u32,
    imp_err_fn_oid: u32,
    dyn_import_fn_oid: u32,
    dyn_import_job_fn_oid: u32,
    identity_fn_oid: u32,
    rethrow_fn_oid: u32,
}

/// Per-VM ES module graph cache, loader, and active referrer stack.
#[derive(Default)]
pub struct ModuleState {
    pub loader: Option<Box<dyn ModuleLoader>>,
    /// Maps canonical module ID -> namespace object ID.
    pub cache: FxHashMap<String, u32>,
    /// Active module ID stack (top is current module for `import.meta` and relative `import()`).
    pub active_stack: Vec<String>,
    /// Cached `import.meta` objects per canonical module ID.
    pub meta_cache: FxHashMap<String, u32>,
    /// Extra GC-rooted module environment objects (envs, inits, imports, thunks, native helpers).
    pub env_roots: Vec<u32>,
    pub(crate) records: FxHashMap<String, ModuleRecord>,
    pub(crate) cells: Vec<BindingCell>,
    /// Canonical namespace `BindingCell` per `ns_oid` (so `export * as foo` and `import * as foo; export { foo }` share identity).
    ns_cells: FxHashMap<u32, usize>,
    error_holder_oid: Option<u32>,
    helpers: Option<ModuleNativeHelpers>,
}

/// Everything [`ModuleState`] owns except the embedder's loader. Object ids and cell indices in it
/// are only meaningful next to the heap they were captured with, so `BaseRuntimeImage` and
/// `RequestCheckpoint` always store and restore the whole set together.
#[derive(Clone)]
pub(crate) struct ModuleStateSnapshot {
    cache: FxHashMap<String, u32>,
    active_stack: Box<[String]>,
    meta_cache: FxHashMap<String, u32>,
    env_roots: Box<[u32]>,
    records: FxHashMap<String, ModuleRecord>,
    cells: Box<[BindingCell]>,
    ns_cells: FxHashMap<u32, usize>,
    error_holder_oid: Option<u32>,
    helpers: Option<ModuleNativeHelpers>,
    all_evaluated: bool,
}

impl ModuleStateSnapshot {
    pub(crate) fn approx_bytes(&self) -> usize {
        self.cache.capacity() * 40
            + self.meta_cache.capacity() * 40
            + self.env_roots.len() * 4
            + self.records.capacity() * (std::mem::size_of::<ModuleRecord>() + 32)
            + self.cells.len() * std::mem::size_of::<BindingCell>()
            + self.ns_cells.capacity() * 24
    }
}

impl ModuleState {
    pub fn gc_root_objects(&self) -> impl Iterator<Item = u32> + '_ {
        self.cache
            .values()
            .copied()
            .chain(self.meta_cache.values().copied())
            .chain(self.env_roots.iter().copied())
            .chain(self.error_holder_oid.into_iter())
    }

    pub(crate) fn snapshot(&self) -> ModuleStateSnapshot {
        let mut cache = self.cache.clone();
        cache.shrink_to_fit();
        let mut meta_cache = self.meta_cache.clone();
        meta_cache.shrink_to_fit();
        let mut records = self.records.clone();
        records.shrink_to_fit();
        let mut ns_cells = self.ns_cells.clone();
        ns_cells.shrink_to_fit();
        ModuleStateSnapshot {
            cache,
            active_stack: self.active_stack.clone().into_boxed_slice(),
            meta_cache,
            env_roots: self.env_roots.clone().into_boxed_slice(),
            records,
            cells: self.cells.clone().into_boxed_slice(),
            ns_cells,
            error_holder_oid: self.error_holder_oid,
            helpers: self.helpers,
            all_evaluated: self
                .records
                .values()
                .all(|r| r.state == ModuleEvalState::Evaluated),
        }
    }

    /// Roll back to `snap`, copying only the tables that moved.
    ///
    /// `graph_touched` must be `true` when a module was linked or evaluated since `snap` was last
    /// current (`Vm::module_graph_dirty`), or when `snap` is not the state this VM last captured or
    /// restored: equal lengths prove nothing in either case.
    pub(crate) fn restore(&mut self, snap: &ModuleStateSnapshot, graph_touched: bool) {
        if graph_touched || self.cache.len() != snap.cache.len() {
            self.cache.clone_from(&snap.cache);
        }
        if graph_touched || self.meta_cache.len() != snap.meta_cache.len() {
            self.meta_cache.clone_from(&snap.meta_cache);
        }
        if self.env_roots.as_slice() != &*snap.env_roots {
            self.env_roots.clear();
            self.env_roots.extend_from_slice(&snap.env_roots);
        }
        if graph_touched || !snap.all_evaluated || self.records.len() != snap.records.len() {
            self.records.clone_from(&snap.records);
        }
        if graph_touched || self.ns_cells.len() != snap.ns_cells.len() {
            self.ns_cells.clone_from(&snap.ns_cells);
        }
        if self.active_stack.as_slice() != &*snap.active_stack {
            self.active_stack.clear();
            self.active_stack.extend(snap.active_stack.iter().cloned());
        }
        self.error_holder_oid = snap.error_holder_oid;
        self.helpers = snap.helpers;

        let n = snap.cells.len();
        if graph_touched || self.cells.len() < n {
            self.cells.clear();
            self.cells.extend(snap.cells.iter().cloned());
            return;
        }
        self.cells.truncate(n);
        for (cur, saved) in self.cells.iter_mut().zip(snap.cells.iter()) {
            if cur.initialized != saved.initialized
                || cur.materialized != saved.materialized
                || cur.ns_targets.len() != saved.ns_targets.len()
                || cur.imp_targets.len() != saved.imp_targets.len()
            {
                cur.clone_from(saved);
            }
        }
    }
}

// ---------- Native Binding Accessors & Helpers ----------

fn ensure_native_helpers(vm: &mut Vm) -> ModuleNativeHelpers {
    if let Some(h) = vm.module_state.helpers {
        return h;
    }
    let a_get = vm.interner.intern("\x01mod_get");
    let a_set = vm.interner.intern("\x01mod_set");
    let a_init = vm.interner.intern("\x01mod_init_fn");
    let a_err = vm.interner.intern("\x01mod_imp_err");
    let a_dyn = vm.interner.intern("\x01mod_dyn_import");
    let a_job = vm.interner.intern("\x01mod_dyn_job");
    let a_id = vm.interner.intern("\x01mod_wait_ok");
    let a_rej = vm.interner.intern("\x01mod_wait_err");
    let get_fn_oid = vm.heap.alloc_native_fn(a_get, native_cell_get);
    let set_fn_oid = vm.heap.alloc_native_fn(a_set, native_cell_set);
    let init_fn_oid = vm.heap.alloc_native_fn(a_init, native_cell_init);
    let imp_err_fn_oid = vm.heap.alloc_native_fn(a_err, native_import_set_err);
    let dyn_import_fn_oid = vm.heap.alloc_native_fn(a_dyn, native_module_dynamic_import);
    let dyn_import_job_fn_oid = vm.heap.alloc_native_fn(a_job, native_dynamic_import_job);
    let identity_fn_oid = vm.heap.alloc_native_fn(a_id, native_waiter_identity);
    let rethrow_fn_oid = vm.heap.alloc_native_fn(a_rej, native_waiter_rethrow);
    vm.module_state.env_roots.extend_from_slice(&[
        get_fn_oid,
        set_fn_oid,
        init_fn_oid,
        imp_err_fn_oid,
        dyn_import_fn_oid,
        dyn_import_job_fn_oid,
        identity_fn_oid,
        rethrow_fn_oid,
    ]);
    let h = ModuleNativeHelpers {
        get_fn_oid,
        set_fn_oid,
        init_fn_oid,
        imp_err_fn_oid,
        dyn_import_fn_oid,
        dyn_import_job_fn_oid,
        identity_fn_oid,
        rethrow_fn_oid,
    };
    vm.module_state.helpers = Some(h);
    h
}

fn native_cell_get(vm: &mut Vm, this_val: Value, _args: &[Value]) -> Result<Value, Value> {
    let idx = this_val.as_int().unwrap_or(0) as usize;
    let cell = &vm.module_state.cells[idx];
    if !cell.initialized {
        let name = vm.interner.resolve(cell.local_atom).to_owned();
        return Err(vm.throw_reference_error(format!(
            "Cannot access '{name}' before initialization"
        )));
    }
    let val = vm
        .heap
        .get_own_prop(cell.env_oid, cell.local_atom)
        .unwrap_or(Value::UNDEFINED);
    Ok(val)
}

fn native_cell_set(vm: &mut Vm, this_val: Value, args: &[Value]) -> Result<Value, Value> {
    let idx = this_val.as_int().unwrap_or(0) as usize;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (env_oid, local_atom, is_const, initialized) = {
        let c = &vm.module_state.cells[idx];
        (c.env_oid, c.local_atom, c.is_const, c.initialized)
    };
    if !initialized {
        let name = vm.interner.resolve(local_atom).to_owned();
        return Err(vm.throw_reference_error(format!(
            "Cannot access '{name}' before initialization"
        )));
    }
    if is_const {
        return Err(vm.throw_type_error("Assignment to constant variable."));
    }
    vm.heap.set_own_prop(env_oid, local_atom, val);
    let targets = vm.module_state.cells[idx].ns_targets.clone();
    for (ns_oid, export_atom) in targets {
        vm.heap.set_own_prop(ns_oid, export_atom, val);
    }
    Ok(Value::UNDEFINED)
}

#[inline]
fn materialize_const_binding(vm: &mut Vm, oid: u32, atom: Atom, val: Value) {
    vm.heap.remove_accessor(oid, atom);
    vm.heap.set_own_prop(oid, atom, val);
    builtins::set_prop_attrs(vm, oid, atom, false, true, false);
    vm.heap.maybe_clear_obj_accessor(oid);
}

#[inline]
fn materialize_writable_binding(vm: &mut Vm, oid: u32, atom: Atom, val: Value) {
    vm.heap.remove_accessor(oid, atom);
    vm.heap.set_own_prop(oid, atom, val);
    vm.heap.maybe_clear_obj_accessor(oid);
}

fn native_cell_init(vm: &mut Vm, this_val: Value, args: &[Value]) -> Result<Value, Value> {
    let idx = this_val.as_int().unwrap_or(0) as usize;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (env_oid, local_atom, mode) = {
        let c = &mut vm.module_state.cells[idx];
        c.initialized = true;
        (c.env_oid, c.local_atom, c.mode)
    };
    match mode {
        BindingMaterializeMode::ConstOnInit => {
            materialize_const_binding(vm, env_oid, local_atom, val);
            vm.module_state.cells[idx].materialized = true;
            let imp_targets = std::mem::take(&mut vm.module_state.cells[idx].imp_targets);
            for (imp_oid, imp_local) in imp_targets {
                materialize_const_binding(vm, imp_oid, imp_local, val);
            }
        }
        BindingMaterializeMode::PrivateOnInit => {
            materialize_writable_binding(vm, env_oid, local_atom, val);
            vm.module_state.cells[idx].materialized = true;
        }
        BindingMaterializeMode::ExportedOnEval | BindingMaterializeMode::Live => {
            vm.heap.set_own_prop(env_oid, local_atom, val);
        }
    }
    let targets = vm.module_state.cells[idx].ns_targets.clone();
    for (ns_oid, export_atom) in targets {
        vm.heap.set_own_prop(ns_oid, export_atom, val);
    }
    Ok(Value::UNDEFINED)
}

/// Materialize all `ExportedOnEval` bindings once a module's SCC completes evaluation cleanly,
/// reclaim dead one-shot bootstrap objects (`init_oid`, `init_fn` accessors, `body_thunk_oid`),
/// and clear `FLAG_HAS_OWN_META` on `env_oid` whenever zero own accessors remain
/// (non-writable/non-configurable `const` attributes are already enforced directly from `Shape`).
fn finalize_evaluated_module(vm: &mut Vm, mod_id: &str) {
    let (env_oid, init_oid, init_atoms, body_thunk_oid, cells_to_mat) = {
        let Some(rec) = vm.module_state.records.get_mut(mod_id) else {
            return;
        };
        let init_oid = std::mem::replace(&mut rec.init_oid, INVALID_OBJ);
        let init_atoms = std::mem::take(&mut rec.init_atoms);
        let body_thunk_oid = rec.body_thunk_oid.take();
        (
            rec.env_oid,
            init_oid,
            init_atoms,
            body_thunk_oid,
            std::mem::take(&mut rec.eval_materialize_cells),
        )
    };
    for cell_idx in cells_to_mat {
        let (c_env, local_atom, initialized, materialized) = {
            let c = &vm.module_state.cells[cell_idx];
            (c.env_oid, c.local_atom, c.initialized, c.materialized)
        };
        if !initialized || materialized {
            continue;
        }
        let val = vm
            .heap
            .get_own_prop(c_env, local_atom)
            .unwrap_or(Value::UNDEFINED);
        materialize_writable_binding(vm, c_env, local_atom, val);
        vm.module_state.cells[cell_idx].materialized = true;
        let imp_targets = std::mem::take(&mut vm.module_state.cells[cell_idx].imp_targets);
        for (imp_oid, imp_local) in imp_targets {
            materialize_const_binding(vm, imp_oid, imp_local, val);
        }
        let ns_targets = vm.module_state.cells[cell_idx].ns_targets.clone();
        for (ns_oid, export_atom) in ns_targets {
            vm.heap.set_own_prop(ns_oid, export_atom, val);
        }
    }
    if init_oid != INVALID_OBJ {
        for atom in init_atoms {
            vm.heap.remove_accessor(init_oid, atom);
        }
        vm.heap.maybe_clear_obj_accessor(init_oid);
    }
    if init_oid != INVALID_OBJ || body_thunk_oid.is_some() {
        vm.module_state
            .env_roots
            .retain(|&oid| oid != init_oid && Some(oid) != body_thunk_oid);
    }
    if env_oid != INVALID_OBJ {
        vm.heap.maybe_clear_obj_accessor(env_oid);
        let sh = vm.heap.objects[env_oid as usize].shape;
        if !vm.heap.shapes.get(sh).has_own_accessor {
            vm.heap.objects[env_oid as usize].flags &= !FLAG_HAS_OWN_META;
        }
    }
}

fn native_import_set_err(vm: &mut Vm, _this_val: Value, _args: &[Value]) -> Result<Value, Value> {
    Err(vm.throw_type_error("Assignment to constant variable."))
}

fn native_waiter_identity(_vm: &mut Vm, _this_val: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(args.first().copied().unwrap_or(Value::UNDEFINED))
}

fn native_waiter_rethrow(_vm: &mut Vm, _this_val: Value, args: &[Value]) -> Result<Value, Value> {
    Err(args.first().copied().unwrap_or(Value::UNDEFINED))
}

fn schedule_eval_waiter_settlement(vm: &mut Vm, wait_oid: u32, outcome: Result<Value, Value>) {
    let helpers = ensure_native_helpers(vm);
    let wait_pid = vm.heap.objects[wait_oid as usize].extra;
    let (cb, arg) = match outcome {
        Ok(v) => (helpers.identity_fn_oid, v),
        Err(e) => (helpers.rethrow_fn_oid, e),
    };
    vm.microtasks.push_back(Microtask {
        callback: Value::from_obj_id(cb),
        arg,
        target_promise: wait_pid,
    });
}

fn native_module_dynamic_import(
    vm: &mut Vm,
    this_referrer: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let spec_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let opts_val = args.get(1).copied();
    let phase = args.get(2).and_then(|v| v.as_int()).unwrap_or(0) as u8;
    let referrer = this_referrer
        .as_str_id()
        .map(|sid| vm.heap.str_ref(sid).to_owned());
    dynamic_import_with_referrer(vm, spec_val, opts_val, referrer.as_deref(), phase)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ImportModuleType {
    Js,
    Json,
    Text,
}

impl ImportModuleType {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Json,
            2 => Self::Text,
            _ => Self::Js,
        }
    }

    fn as_u8(self) -> u8 {
        match self {
            Self::Js => 0,
            Self::Json => 1,
            Self::Text => 2,
        }
    }
}

fn typed_module_key(resolved: &str, mod_type: ImportModuleType) -> String {
    match mod_type {
        ImportModuleType::Js => resolved.to_owned(),
        ImportModuleType::Json => format!("{resolved}\x00json"),
        ImportModuleType::Text => format!("{resolved}\x00text"),
    }
}

fn classify_ast_import_attrs_str(attrs: &[ImportAttribute]) -> Result<ImportModuleType, String> {
    let mut mod_type = ImportModuleType::Js;
    for attr in attrs {
        if attr.key.as_ref() == "type" {
            match attr.value.as_ref() {
                "json" => mod_type = ImportModuleType::Json,
                "text" => mod_type = ImportModuleType::Text,
                other => {
                    return Err(format!("Unsupported import attribute type '{other}'"));
                }
            }
        }
    }
    Ok(mod_type)
}

fn classify_ast_import_attrs(
    vm: &mut Vm,
    attrs: &[ImportAttribute],
) -> Result<ImportModuleType, Value> {
    classify_ast_import_attrs_str(attrs).map_err(|msg| vm.throw_type_error(msg))
}

fn load_synthetic_module(
    vm: &mut Vm,
    mod_key: &str,
    resolved_path: &str,
    mod_type: ImportModuleType,
    referrer_span: Option<SourceSpan>,
) -> Result<u32, Value> {
    if let Some(rec) = vm.module_state.records.get(mod_key) {
        return Ok(rec.ns_oid);
    }
    let loaded = load_with_vm_loader(vm, resolved_path)
        .map_err(|err| throw_module_load_error(vm, err, referrer_span))?;
    let default_val = match mod_type {
        ImportModuleType::Json => crate::json::json_parse(
            &loaded.original_source,
            &mut vm.heap,
            &mut vm.interner,
        )
        .map_err(|e| vm.throw_syntax_error(format!("Invalid JSON module: {e}")))?,
        ImportModuleType::Text => {
            Value::from_str_id(vm.heap.alloc_str(&loaded.original_source))
        }
        ImportModuleType::Js => unreachable!(),
    };

    let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
    let env_oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
    vm.module_state.env_roots.push(env_oid);
    vm.heap.set_own_prop(env_oid, atoms::DEFAULT, default_val);

    let cell_idx = vm.module_state.cells.len();
    vm.module_state.cells.push(BindingCell {
        env_oid,
        local_atom: atoms::DEFAULT,
        is_const: true,
        mode: BindingMaterializeMode::ConstOnInit,
        initialized: true,
        materialized: true,
        ns_targets: Vec::new(),
        imp_targets: Vec::new(),
    });

    let ns_oid = vm
        .heap
        .alloc_module_namespace(ModuleNamespaceData {
            live_bindings: vec![(atoms::DEFAULT, env_oid, atoms::DEFAULT)],
        });
    vm.module_state.env_roots.push(ns_oid);
    let tag_atom = builtins::sym_key_atom(vm, builtins::SYM_TO_STRING_TAG);
    let mod_tag_str = Value::from_str_id(vm.heap.alloc_str("Module"));
    let ns_keys = [atoms::DEFAULT, tag_atom];
    let ns_attrs = [SHAPE_ATTR_WRITABLE | SHAPE_ATTR_ENUMERABLE, 0u8];
    let ns_vals = [default_val, mod_tag_str];
    let ns_shape = vm.heap.shapes.create_batch_shape(
        INVALID_OBJ,
        &ns_keys,
        Some(&ns_attrs),
        false,
        0,
    );
    vm.heap.init_obj_with_batch_shape(ns_oid, ns_shape, &ns_vals);
    vm.heap.objects[ns_oid as usize].flags |= FLAG_HAS_OWN_META | FLAG_NON_EXTENSIBLE;

    let mut resolved_exports = FxHashMap::default();
    resolved_exports.insert(atoms::DEFAULT, ExportResolution::Found(cell_idx));

    vm.module_state.cache.insert(mod_key.to_owned(), ns_oid);
    vm.module_state.records.insert(
        mod_key.to_owned(),
        ModuleRecord {
            state: ModuleEvalState::Evaluated,
            ns_oid,
            env_oid,
            init_oid: INVALID_OBJ,
            init_atoms: Vec::new(),
            env_has_const: true,
            eval_materialize_cells: Vec::new(),
            deps: Vec::new(),
            resolved_exports,
            body_thunk_oid: None,
            error_key: None,
            cycle_root: None,
            eval_waiter_oid: None,
            eval_promise_oid: None,
        },
    );
    Ok(ns_oid)
}

fn native_dynamic_import_job(
    vm: &mut Vm,
    _this_val: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let Some(payload_oid) = args.first().and_then(|v| v.as_obj_id()) else {
        return Err(vm.throw_type_error("Internal error: missing dynamic import payload"));
    };
    let a_spec = vm.interner.intern("spec");
    let a_ref = vm.interner.intern("ref");
    let a_phase = vm.interner.intern("phase");
    let a_mtype = vm.interner.intern("mtype");
    let spec_str = vm
        .heap
        .get_own_prop(payload_oid, a_spec)
        .and_then(|v| v.as_str_id())
        .map(|sid| vm.heap.str_ref(sid).to_owned())
        .unwrap_or_default();
    let referrer = vm
        .heap
        .get_own_prop(payload_oid, a_ref)
        .and_then(|v| v.as_str_id())
        .map(|sid| vm.heap.str_ref(sid).to_owned());
    let phase = vm
        .heap
        .get_own_prop(payload_oid, a_phase)
        .and_then(|v| v.as_int())
        .unwrap_or(0) as u8;
    let mod_type = ImportModuleType::from_u8(
        vm.heap
            .get_own_prop(payload_oid, a_mtype)
            .and_then(|v| v.as_int())
            .unwrap_or(0) as u8,
    );

    let resolved = resolve_with_vm_loader(vm, &spec_str, referrer.as_deref())
        .map_err(|err| throw_module_load_error(vm, err, None))?;
    if phase == 1 {
        // ECMA-262 Source Phase Imports §16.2.1.7.2 GetModuleSource on SourceTextModule throws SyntaxError
        return Err(vm.throw_syntax_error(
            "Source phase import is not supported for source text modules",
        ));
    }
    if mod_type != ImportModuleType::Js {
        let mod_key = typed_module_key(&resolved, mod_type);
        let ns_oid = load_synthetic_module(vm, &mod_key, &resolved, mod_type, None)?;
        return Ok(Value::from_obj_id(ns_oid));
    }
    // ECMA-262 §16.2.1.5.2 ContinueDynamicImport: if the target module is still actively
    // evaluating (e.g. suspended on a top-level `await`) and its cycle root has NOT errored,
    // wait for its evaluation to settle instead of resolving this second `import()` ahead of the first.
    if let Some(rec) = vm.module_state.records.get(&resolved) {
        let root_errored = rec.cycle_root.as_ref().is_some_and(|rid| {
            vm.module_state
                .records
                .get(rid)
                .is_some_and(|r| r.state == ModuleEvalState::Errored)
        });
        if rec.state == ModuleEvalState::Evaluating && !root_errored {
            if let Some(wait_oid) = rec.eval_waiter_oid {
                return Ok(Value::from_obj_id(wait_oid));
            }
            let (wait_oid, _) = vm.heap.alloc_promise_data(PromiseData {
                state: PromiseState::Pending,
                result: Value::UNDEFINED,
                reactions: Vec::new(),
            });
            vm.module_state.env_roots.push(wait_oid);
            if let Some(rec_mut) = vm.module_state.records.get_mut(&resolved) {
                rec_mut.eval_waiter_oid = Some(wait_oid);
            }
            return Ok(Value::from_obj_id(wait_oid));
        }
    }
    let ns_oid = load_link_eval_entry(vm, &resolved, None, false)?;
    if let Some(rec) = vm.module_state.records.get(&resolved) {
        if rec.state == ModuleEvalState::Evaluating {
            if let Some(wait_oid) = rec.eval_waiter_oid {
                return Ok(Value::from_obj_id(wait_oid));
            }
            let (wait_oid, _) = vm.heap.alloc_promise_data(PromiseData {
                state: PromiseState::Pending,
                result: Value::UNDEFINED,
                reactions: Vec::new(),
            });
            vm.module_state.env_roots.push(wait_oid);
            if let Some(rec_mut) = vm.module_state.records.get_mut(&resolved) {
                rec_mut.eval_waiter_oid = Some(wait_oid);
            }
            return Ok(Value::from_obj_id(wait_oid));
        }
    }
    Ok(Value::from_obj_id(ns_oid))
}

fn validate_import_options(vm: &mut Vm, opts: Value) -> Result<ImportModuleType, Value> {
    if opts.is_undefined() {
        return Ok(ImportModuleType::Js);
    }
    let Some(opts_oid) = opts.as_obj_id() else {
        return Err(vm.throw_type_error("Import options must be an object"));
    };
    let a_with = vm.interner.intern("with");
    let with_val = builtins::get_prop_atom_checked(vm, opts_oid, a_with)?;
    if with_val.is_undefined() {
        return Ok(ImportModuleType::Js);
    }
    let Some(with_oid) = with_val.as_obj_id() else {
        return Err(vm.throw_type_error("Import options 'with' property must be an object"));
    };

    // ECMA-262 §13.3.10.1.1 EvaluateImportCall: EnumerableOwnProperties(assertionsObj, KEY)
    let mut keys: Vec<(String, Atom)> = Vec::new();
    if vm.heap.objects[with_oid as usize].kind == ObjKind::Proxy {
        let raw_keys = crate::proxy_reflect::proxy_own_keys(vm, with_oid)?;
        let a_enum = vm.interner.intern("enumerable");
        for kv in raw_keys {
            let Some(sid) = kv.as_str_id() else {
                continue;
            };
            let desc = crate::proxy_reflect::proxy_get_own_prop_desc(vm, with_oid, kv)?;
            if let Some(desc_oid) = desc.as_obj_id() {
                let ev = builtins::get_prop_atom_checked(vm, desc_oid, a_enum)?;
                if vm.is_truthy(ev) {
                    let ks = vm.heap.str_ref(sid).to_owned();
                    let atom = vm.interner.intern(&ks);
                    keys.push((ks, atom));
                }
            }
        }
    } else {
        let ordered = builtins::own_property_keys_ordered(vm, with_oid, false);
        for atom in ordered {
            if !builtins::is_own_slot_enumerable(vm, with_oid, atom) {
                continue;
            }
            let ks = vm.interner.resolve(atom).to_owned();
            keys.push((ks, atom));
        }
    }

    let mut mod_type = ImportModuleType::Js;
    for (ks, atom) in keys {
        let val = builtins::get_prop_atom_checked(vm, with_oid, atom)?;
        let Some(vsid) = val.as_str_id() else {
            return Err(vm.throw_type_error("Import attribute value must be a string"));
        };
        if ks == "type" {
            let vstr = vm.heap.str_ref(vsid).to_owned();
            match vstr.as_str() {
                "json" => mod_type = ImportModuleType::Json,
                "text" => mod_type = ImportModuleType::Text,
                other => {
                    return Err(vm.throw_type_error(format!(
                        "Unsupported import attribute type '{other}'"
                    )));
                }
            }
        }
    }
    Ok(mod_type)
}

fn alloc_bound_cell_fn(vm: &mut Vm, target_fn_oid: u32, cell_idx: usize) -> Value {
    let bf = vm.heap.alloc_bound_fn(BoundFnData {
        target: target_fn_oid,
        bound_this: Value::from_int(cell_idx as i32),
        bound_args: Vec::new(),
    });
    Value::from_obj_id(bf)
}

fn record_eval_error(vm: &mut Vm, mod_id: &str, err: Value) {
    let holder = match vm.module_state.error_holder_oid {
        Some(oid) => oid,
        None => {
            let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
            let oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
            vm.module_state.error_holder_oid = Some(oid);
            oid
        }
    };
    let key = vm.interner.intern(&format!("\x01mod_err:{mod_id}"));
    vm.heap.set_own_prop(holder, key, err);
    let waiter = if let Some(rec) = vm.module_state.records.get_mut(mod_id) {
        rec.state = ModuleEvalState::Errored;
        rec.error_key = Some(key);
        rec.eval_waiter_oid.take()
    } else {
        None
    };
    if let Some(wait_oid) = waiter {
        schedule_eval_waiter_settlement(vm, wait_oid, Err(err));
    }
}

fn get_cached_eval_error(vm: &Vm, mod_id: &str) -> Value {
    if let Some(holder) = vm.module_state.error_holder_oid {
        if let Some(key) = vm
            .module_state
            .records
            .get(mod_id)
            .and_then(|r| r.error_key)
        {
            if let Some(v) = vm.heap.get_own_prop(holder, key) {
                return v;
            }
        }
    }
    Value::UNDEFINED
}

// ---------- import.meta & Module Namespace Access ----------

fn format_module_url(id: &str) -> String {
    if id.contains("://") {
        id.to_owned()
    } else if id.starts_with('/') {
        format!("file://{id}")
    } else {
        format!("file:///{id}")
    }
}

fn get_or_create_import_meta(vm: &mut Vm, mod_id: &str) -> u32 {
    if let Some(&oid) = vm.module_state.meta_cache.get(mod_id) {
        return oid;
    }
    let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
    let oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
    let url_str = format_module_url(mod_id);
    let url_atom = vm.interner.intern("url");
    let url_val = Value::from_str_id(vm.heap.alloc_string(url_str));
    vm.heap.set_own_prop(oid, url_atom, url_val);
    vm.module_state.meta_cache.insert(mod_id.to_owned(), oid);
    oid
}

pub(crate) fn load_import_meta(vm: &mut Vm) -> Value {
    let mod_id = vm
        .module_state
        .active_stack
        .last()
        .cloned()
        .unwrap_or_default();
    let oid = get_or_create_import_meta(vm, &mod_id);
    Value::from_obj_id(oid)
}

pub(crate) fn module_ns_has(vm: &Vm, ns_oid: u32, atom: Atom) -> bool {
    let extra = vm.heap.objects[ns_oid as usize].extra as usize;
    vm.heap.module_namespaces[extra]
        .live_bindings
        .iter()
        .any(|&(export_name, _, _)| export_name == atom)
        || vm.heap.get_own_prop(ns_oid, atom).is_some()
}

pub(crate) fn module_ns_get(vm: &mut Vm, ns_oid: u32, atom: Atom) -> Result<Value, Value> {
    let extra = vm.heap.objects[ns_oid as usize].extra as usize;
    let found = {
        let ns = &vm.heap.module_namespaces[extra];
        ns.live_bindings
            .iter()
            .find(|&&(export_name, _, _)| export_name == atom)
            .copied()
    };
    if let Some((export_name, env_oid, local_atom)) = found {
        let val = vm
            .heap
            .get_own_prop(env_oid, local_atom)
            .unwrap_or(Value::EMPTY);
        if val == Value::EMPTY {
            let name = vm.interner.resolve(export_name).to_owned();
            return Err(vm.throw_reference_error(format!(
                "Cannot access '{name}' before initialization"
            )));
        }
        return Ok(val);
    }
    Ok(vm.heap.get_own_prop(ns_oid, atom).unwrap_or(Value::UNDEFINED))
}

// ---------- Dynamic import() ----------

pub(crate) fn dynamic_import_with_phase(
    vm: &mut Vm,
    specifier: Value,
    options: Option<Value>,
    phase: u8,
) -> Result<Value, Value> {
    let referrer = vm.module_state.active_stack.last().cloned();
    dynamic_import_with_referrer(vm, specifier, options, referrer.as_deref(), phase)
}

fn dynamic_import_with_referrer(
    vm: &mut Vm,
    specifier: Value,
    options: Option<Value>,
    referrer: Option<&str>,
    phase: u8,
) -> Result<Value, Value> {
    // ECMA-262 §13.3.10.1 steps 5-6: ToString(specifier), IfAbruptRejectPromise!
    let spec_str = match builtins::to_string_checked(vm, specifier) {
        Ok(s) => s,
        Err(err) => return Ok(builtins::make_rejected_promise(vm, err)),
    };

    let mod_type = if let Some(opts) = options {
        match validate_import_options(vm, opts) {
            Ok(mt) => mt,
            Err(err) => return Ok(builtins::make_rejected_promise(vm, err)),
        }
    } else {
        ImportModuleType::Js
    };

    if phase == 1 {
        // Source phase import of a SourceTextModule always rejects with SyntaxError!
        let err = vm.throw_syntax_error(
            "Source phase import is not supported for source text modules",
        );
        return Ok(builtins::make_rejected_promise(vm, err));
    }

    // Fast path: if already resolved & evaluated cleanly, return a fresh fulfilled Promise directly!
    if let Ok(resolved) = resolve_with_vm_loader(vm, &spec_str, referrer) {
        let mod_key = typed_module_key(&resolved, mod_type);
        if let Some(rec) = vm.module_state.records.get(&mod_key) {
            let root_errored = rec.cycle_root.as_ref().is_some_and(|rid| {
                vm.module_state
                    .records
                    .get(rid)
                    .is_some_and(|r| r.state == ModuleEvalState::Errored)
            });
            if rec.state == ModuleEvalState::Evaluated && !root_errored {
                let ns_oid = rec.ns_oid;
                return Ok(builtins::make_resolved_promise(
                    vm,
                    Value::from_obj_id(ns_oid),
                ));
            }
        }
    }

    // Schedule module load/link/evaluate asynchronously via the Promise microtask queue
    // so dynamic import() never preempts an active DFS module evaluation (ECMA-262 §16.2.1.5.2)!
    let helpers = ensure_native_helpers(vm);
    let (prom_oid, pid) = vm.heap.alloc_promise_data(PromiseData {
        state: PromiseState::Pending,
        result: Value::UNDEFINED,
        reactions: Vec::new(),
    });
    let payload_oid = vm.heap.alloc_plain_obj();
    let a_spec = vm.interner.intern("spec");
    let a_ref = vm.interner.intern("ref");
    let a_phase = vm.interner.intern("phase");
    let a_mtype = vm.interner.intern("mtype");
    let spec_val = Value::from_str_id(vm.heap.alloc_string(spec_str));
    vm.heap.set_own_prop(payload_oid, a_spec, spec_val);
    vm.heap.set_own_prop(payload_oid, a_phase, Value::from_int(phase as i32));
    vm.heap.set_own_prop(payload_oid, a_mtype, Value::from_int(mod_type.as_u8() as i32));
    if let Some(r) = referrer {
        let ref_val = Value::from_str_id(vm.heap.alloc_str(r));
        vm.heap.set_own_prop(payload_oid, a_ref, ref_val);
    }
    vm.microtasks.push_back(Microtask {
        callback: Value::from_obj_id(helpers.dyn_import_job_fn_oid),
        arg: Value::from_obj_id(payload_oid),
        target_promise: pid,
    });
    Ok(Value::from_obj_id(prom_oid))
}

// ---------- Process-Wide Per-Bundle Compiled Module Cache ----------

#[derive(Clone)]
struct CachedSyntheticDep {
    span: Span,
    mod_type: ImportModuleType,
    resolved_path: String,
    dep_key: String,
}

struct CompiledModuleArtifact {
    source_file: Arc<kodra_diag::SourceFile>,
    deps: Vec<String>,
    js_deps: Vec<String>,
    synthetic_deps: Vec<CachedSyntheticDep>,
    meta: ModuleStaticMeta,
    compiled: CompiledProgram,
    /// Prefix length of `canonical_interner` covering every `Atom` in `meta` and `compiled`.
    required_interner_len: usize,
}

struct CanonicalInternerState {
    interner: Interner,
    frozen: Option<Arc<FrozenInterner>>,
}

impl CanonicalInternerState {
    fn get_or_freeze(&mut self) -> Arc<FrozenInterner> {
        if let Some(ref f) = self.frozen {
            if f.len() == self.interner.len() {
                return Arc::clone(f);
            }
        }
        let f = self.interner.freeze();
        self.frozen = Some(Arc::clone(&f));
        f
    }
}

/// Thread-safe per-bundle cache of compiled ES modules (`Arc<ChunkCode>` + `Arc<SourceFile>` +
/// static link metadata) anchored to a `BaseRuntimeImage`'s canonical `Interner` prefix.
///
/// Embedders (such as Convex's per-tenant `ComponentBundle`) create one cache per bundle so
/// pooled VMs share compiled bytecode and source text zero-copy with **zero** cross-tenant
/// sharing. If a VM's interner ever diverges from the canonical prefix, `eval_module_with_cache`
/// transparently falls back to local per-VM compilation.
pub struct CompiledModuleCache {
    base_len: usize,
    canonical_interner: std::sync::Mutex<CanonicalInternerState>,
    entries: std::sync::RwLock<FxHashMap<String, Arc<CompiledModuleArtifact>>>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CompiledModuleCache>();
};

impl CompiledModuleCache {
    /// Create an empty cache anchored to `img`'s bootstrap `Interner`.
    pub fn from_base_image(img: &crate::vm::BaseRuntimeImage) -> Self {
        Self::from_interner(img.interner())
    }

    /// Create an empty cache anchored to `interner`'s current prefix.
    pub fn from_interner(interner: &Interner) -> Self {
        let cloned = interner.clone();
        let base_len = cloned.len();
        Self {
            base_len,
            canonical_interner: std::sync::Mutex::new(CanonicalInternerState {
                interner: cloned,
                frozen: None,
            }),
            entries: std::sync::RwLock::new(FxHashMap::default()),
        }
    }

    /// Swap `vm.interner` onto the shared `Arc<FrozenInterner>` (0 private bytes) if aligned.
    pub(crate) fn attach_vm_frozen(&self, vm: &mut Vm) {
        let target_len = vm.interner.len();
        if target_len < self.base_len {
            return;
        }
        let frozen = {
            let mut state = self.canonical_interner.lock().unwrap();
            if target_len > state.interner.len() {
                return;
            }
            state.get_or_freeze()
        };
        let _ = vm
            .interner
            .attach_frozen_after(self.base_len, &frozen, target_len);
    }

    /// Number of compiled modules currently cached.
    pub fn len(&self) -> usize {
        self.entries.read().map(|e| e.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ---------- Public Entry Points ----------

/// Resolve, load, link, instantiate, and evaluate an ES module by specifier.
/// Returns the module's namespace object (`ObjKind::ModuleNamespace`).
pub fn eval_module(vm: &mut Vm, specifier: &str) -> Result<Value, RuntimeError> {
    eval_module_opt_cache(vm, specifier, None)
}

/// Resolve, load, link, instantiate, and evaluate an ES module by specifier, reusing
/// precompiled `Arc<ChunkCode>` + `Arc<SourceFile>` + static metadata from `cache` whenever
/// `vm.interner` aligns with `cache`'s canonical prefix (eliminating redundant parse/lower/compile
/// and duplicating 0 bytes of bytecode across pooled VMs).
pub fn eval_module_with_cache(
    vm: &mut Vm,
    specifier: &str,
    cache: &CompiledModuleCache,
) -> Result<Value, RuntimeError> {
    eval_module_opt_cache(vm, specifier, Some(cache))
}

fn eval_module_opt_cache(
    vm: &mut Vm,
    specifier: &str,
    cache: Option<&CompiledModuleCache>,
) -> Result<Value, RuntimeError> {
    let referrer = vm.module_state.active_stack.last().cloned();
    let resolved = resolve_with_vm_loader(vm, specifier, referrer.as_deref()).map_err(|err| {
        let thrown = throw_module_load_error(vm, err, None);
        vm.runtime_error_from_thrown(thrown, Phase::Module)
    })?;
    let ns_oid = load_link_eval_entry_cached(vm, &resolved, None, true, cache)
        .map_err(|thrown| vm.runtime_error_from_thrown(thrown, Phase::Runtime))?;
    Ok(Value::from_obj_id(ns_oid))
}

/// Parse, link, instantiate, and evaluate an ES module from an in-memory source string with a canonical ID.
/// Returns the module's namespace object ID (`ns_oid`).
pub fn eval_module_source(
    vm: &mut Vm,
    module_id: &str,
    source: &str,
) -> Result<u32, RuntimeError> {
    eval_module_loaded(vm, module_id, LoadedModule::js(source.to_owned()))
}

/// Parse, link, instantiate, and evaluate an ES module from an already-loaded (and optionally
/// TypeScript-transformed) [`LoadedModule`].
pub fn eval_module_loaded(
    vm: &mut Vm,
    module_id: &str,
    loaded: LoadedModule,
) -> Result<u32, RuntimeError> {
    load_link_eval_entry(vm, module_id, Some(loaded), true)
        .map_err(|thrown| vm.runtime_error_from_thrown(thrown, Phase::Runtime))
}

/// Shared module preparation pipeline (`resolve -> load -> transform -> parse -> link -> lower -> compile`)
/// WITHOUT executing any module body. Used by `kodra check` to validate real module graphs & exports.
pub fn check_module_graph(
    vm: &mut Vm,
    entry_id: &str,
    entry_loaded: Option<LoadedModule>,
) -> Result<Vec<String>, RuntimeError> {
    let mut batch: Vec<CompiledModuleEntry> = Vec::new();
    let mut batch_index: FxHashMap<String, usize> = FxHashMap::default();
    load_graph_dfs(vm, entry_id, entry_loaded, &mut batch, &mut batch_index)
        .map_err(|thrown| vm.runtime_error_from_thrown(thrown, Phase::Module))?;

    let helpers = ensure_native_helpers(vm);
    let cell_mark = vm.module_state.cells.len();
    let env_root_mark = vm.module_state.env_roots.len();
    let _link_infos = link_batch(vm, &batch, helpers).map_err(|thrown| {
        vm.module_state.cells.truncate(cell_mark);
        vm.module_state.env_roots.truncate(env_root_mark);
        vm.runtime_error_from_thrown(thrown, Phase::Module)
    })?;

    let checked_ids: Vec<String> = batch.into_iter().map(|entry| entry.id).collect();
    // Roll back link state so `check_module_graph` has no side effects on cached module evaluation
    for id in &checked_ids {
        vm.module_state.records.remove(id);
        vm.module_state.cache.remove(id);
    }
    vm.module_state.cells.truncate(cell_mark);
    vm.module_state.env_roots.truncate(env_root_mark);
    Ok(checked_ids)
}

/// Prepare and compile the entry module through the exact same lowering pipeline as `eval_module`
/// (returning its lowered [`CompiledProgram`] with `source_id` stamped for `kodra disasm`).
pub fn compile_module_for_disasm(
    vm: &mut Vm,
    entry_id: &str,
    entry_loaded: Option<LoadedModule>,
) -> Result<CompiledProgram, RuntimeError> {
    let mut batch: Vec<CompiledModuleEntry> = Vec::new();
    let mut batch_index: FxHashMap<String, usize> = FxHashMap::default();
    load_graph_dfs(vm, entry_id, entry_loaded, &mut batch, &mut batch_index)
        .map_err(|thrown| vm.runtime_error_from_thrown(thrown, Phase::Module))?;

    let helpers = ensure_native_helpers(vm);
    let cell_mark = vm.module_state.cells.len();
    let env_root_mark = vm.module_state.env_roots.len();
    let link_infos = link_batch(vm, &batch, helpers).map_err(|thrown| {
        vm.module_state.cells.truncate(cell_mark);
        vm.module_state.env_roots.truncate(env_root_mark);
        vm.runtime_error_from_thrown(thrown, Phase::Module)
    })?;

    let mut entry_prog = None;
    let mut ids = Vec::with_capacity(batch.len());
    for (entry, _info) in batch.into_iter().zip(link_infos.into_iter()) {
        let is_entry = entry.id == entry_id;
        ids.push(entry.id);
        if is_entry {
            entry_prog = Some(entry.compiled);
        }
    }
    for id in &ids {
        vm.module_state.records.remove(id);
        vm.module_state.cache.remove(id);
    }
    vm.module_state.cells.truncate(cell_mark);
    vm.module_state.env_roots.truncate(env_root_mark);

    entry_prog.ok_or_else(|| {
        let thrown = vm.throw_syntax_error(format!("Module '{entry_id}' not found"));
        vm.runtime_error_from_thrown(thrown, Phase::Module)
    })
}

fn resolve_with_vm_loader(
    vm: &Vm,
    specifier: &str,
    referrer: Option<&str>,
) -> Result<String, ModuleLoadError> {
    if let Some(loader) = vm.module_state.loader.as_deref() {
        loader.resolve_module(specifier, referrer)
    } else {
        let base = std::env::current_dir().unwrap_or_default();
        FileSystemModuleLoader::new(base).resolve_module(specifier, referrer)
    }
}

fn load_with_vm_loader(vm: &Vm, resolved_id: &str) -> Result<LoadedModule, ModuleLoadError> {
    if let Some(loader) = vm.module_state.loader.as_deref() {
        loader.load_module(resolved_id)
    } else {
        let base = std::env::current_dir().unwrap_or_default();
        FileSystemModuleLoader::new(base).load_module(resolved_id)
    }
}

fn source_kind_for_path(path: &str) -> SourceKind {
    match Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("ts") => SourceKind::Ts,
        Some("mts") => SourceKind::Mts,
        Some("mjs") => SourceKind::Mjs,
        _ => SourceKind::Js,
    }
}

fn throw_module_load_error(
    vm: &mut Vm,
    err: ModuleLoadError,
    referrer_span: Option<SourceSpan>,
) -> Value {
    let explicit_span = if let (Some(orig), Some(sp)) = (err.original_source, err.span) {
        let fname = err.filename.unwrap_or_else(|| "<module>".to_owned());
        let kind = source_kind_for_path(&fname);
        let sid = vm.sources.register(fname, orig, kind, None);
        Some(SourceSpan::new(sid, sp))
    } else {
        referrer_span
    };
    let name = match err.kind {
        ModuleLoadErrorKind::Syntax | ModuleLoadErrorKind::TypeScript => "SyntaxError",
        ModuleLoadErrorKind::Resolve | ModuleLoadErrorKind::Io => "Error",
    };
    vm.alloc_rich_error(name, err.message, err.code, err.hint, None, explicit_span)
}

// ---------- Graph Loading, Linking, Instantiation & Evaluation ----------

/// Pure static AST-extracted metadata for a single ES module (zero AST retained!).
#[derive(Clone)]
struct ModuleStaticMeta {
    local_decl_order: Vec<(Atom, bool)>,
    hoisted_var_set: FxHashSet<Atom>,
    hoisted_fn_set: FxHashSet<Atom>,
    top_lex_decl_idx: FxHashMap<Atom, usize>,
    direct_export_specs: Vec<(Atom, Atom)>,
    indirect_exports: FxHashMap<Atom, (String, Atom)>,
    star_exports: Vec<String>,
    star_as_raw: Vec<(Atom, String)>,
    imports: Vec<RawImportEntry>,
    exported_local_atoms: FxHashSet<Atom>,
    mut_info: ModuleMutationInfo,
    local_env_names: FxHashSet<Atom>,
    live_env_names: FxHashSet<Atom>,
    import_names: FxHashSet<Atom>,
}

struct CompiledModuleEntry {
    id: String,
    source_id: SourceId,
    deps: Vec<String>,
    meta: ModuleStaticMeta,
    compiled: CompiledProgram,
}

#[derive(Clone)]
enum RawImportEntry {
    Default { local: Atom, dep_id: String, span: Span },
    Namespace { local: Atom, dep_id: String, span: Span },
    Named { local: Atom, dep_id: String, imported: Atom, span: Span },
}

struct ModuleLinkInfo {
    id: String,
    source_id: SourceId,
    ns_oid: u32,
    env_oid: u32,
    live_env_oid: u32,
    env_has_const: bool,
    eval_materialize_cells: Vec<usize>,
    init_oid: u32,
    init_atoms: Vec<Atom>,
    imp_oid: u32,
    dyn_import_oid: u32,
    deps: Vec<String>,
    direct_exports: FxHashMap<Atom, usize>,
    indirect_exports: FxHashMap<Atom, (String, Atom)>,
    star_as_exports: FxHashMap<Atom, usize>,
    star_exports: Vec<String>,
    imports: Vec<RawImportEntry>,
}

fn load_link_eval_entry(
    vm: &mut Vm,
    entry_id: &str,
    entry_source: Option<LoadedModule>,
    drain: bool,
) -> Result<u32, Value> {
    load_link_eval_entry_cached(vm, entry_id, entry_source, drain, None)
}

fn load_link_eval_entry_cached(
    vm: &mut Vm,
    entry_id: &str,
    entry_source: Option<LoadedModule>,
    drain: bool,
    cache: Option<&CompiledModuleCache>,
) -> Result<u32, Value> {
    // Fast path: already in graph
    if let Some(rec) = vm.module_state.records.get(entry_id) {
        // Redirect to cycle root if part of an errored SCC (ECMA-262 §16.2.1.5.3)!
        if let Some(root_id) = rec.cycle_root.clone() {
            if let Some(root_rec) = vm.module_state.records.get(&root_id) {
                if root_rec.state == ModuleEvalState::Errored {
                    return Err(get_cached_eval_error(vm, &root_id));
                }
            }
        }
        match rec.state {
            ModuleEvalState::Evaluated | ModuleEvalState::Evaluating => {
                return Ok(rec.ns_oid);
            }
            ModuleEvalState::Errored => {
                return Err(get_cached_eval_error(vm, entry_id));
            }
            ModuleEvalState::Linked => {
                let ns_oid = rec.ns_oid;
                evaluate_module_entry(vm, entry_id)?;
                if drain {
                    vm.drain_microtasks();
                }
                return Ok(ns_oid);
            }
        }
    }

    // Phase 1: Stream-load, parse, analyze, lower, compile (or reuse `CompiledModuleCache`),
    // and immediately DROP each module's AST before recursing into dependencies.
    let mut batch: Vec<CompiledModuleEntry> = Vec::new();
    let mut batch_index: FxHashMap<String, usize> = FxHashMap::default();
    load_graph_dfs_cached(vm, entry_id, entry_source, cache, &mut batch, &mut batch_index)?;
    // If this cold VM compiled cache misses incrementally, swap it onto the single frozen
    // bundle `Arc<FrozenInterner>` now so even VM #0 retains 0 private interner bytes.
    if let Some(c) = cache {
        if vm.interner.approx_bytes() > 0 {
            c.attach_vm_frozen(vm);
        }
    }

    // Phase 2: Link, validate exports & imports, build live namespace objects (batch shapes!)
    let helpers = ensure_native_helpers(vm);
    let cell_mark = vm.module_state.cells.len();
    let env_root_mark = vm.module_state.env_roots.len();
    let link_infos = match link_batch(vm, &batch, helpers) {
        Ok(infos) => infos,
        Err(err) => {
            vm.module_state.cells.truncate(cell_mark);
            vm.module_state.env_roots.truncate(env_root_mark);
            return Err(err);
        }
    };

    // Commit linked module records & namespace cache BEFORE instantiation/evaluation
    let mut committed_ids: Vec<String> = Vec::with_capacity(link_infos.len());
    for (entry, info) in batch.iter().zip(link_infos.iter()) {
        vm.module_state.cache.insert(entry.id.clone(), info.ns_oid);
        committed_ids.push(entry.id.clone());
    }

    // Phase 3: Instantiate (hoist) every pre-compiled module in the batch BEFORE running any body!
    for (entry, info) in batch.into_iter().zip(link_infos.into_iter()) {
        let res = instantiate_module(vm, entry, info, helpers);
        if let Err(err) = res {
            // Rollback if instantiation fails unexpectedly
            for id in &committed_ids {
                vm.module_state.cache.remove(id);
                vm.module_state.records.remove(id);
            }
            return Err(err);
        }
    }

    // Phase 4: Evaluate entry module (post-order DFS over dependencies)
    evaluate_module_entry(vm, entry_id)?;
    let ns_oid = vm.module_state.records[entry_id].ns_oid;
    if drain {
        vm.drain_microtasks();
        if let Some(rec) = vm.module_state.records.get(entry_id) {
            if rec.state == ModuleEvalState::Errored {
                return Err(get_cached_eval_error(vm, entry_id));
            }
            if let Some(ep_oid) = rec.eval_promise_oid {
                let pid = vm.heap.objects[ep_oid as usize].extra;
                let (p_state, p_res) = {
                    let pd = &vm.heap.promises[pid as usize];
                    (pd.state, pd.result)
                };
                match p_state {
                    PromiseState::Rejected => {
                        vm.mark_promise_handled_pid(pid);
                        return Err(p_res);
                    }
                    PromiseState::Pending if vm.fail_on_pending_await => {
                        vm.unsettled_awaits += 1;
                        return Err(vm.alloc_rich_error(
                            "Error",
                            "Top-level await Promise never settled".to_owned(),
                            Some(codes::E3009_UNSETTLED_AWAIT),
                            Some(
                                "Ensure the awaited Promise resolves or rejects on every path."
                                    .to_owned(),
                            ),
                            None,
                            None,
                        ));
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(ns_oid)
}

fn extract_module_static_meta(
    vm: &mut Vm,
    program: &Program,
    dep_map: &FxHashMap<(String, ImportModuleType), String>,
) -> Result<ModuleStaticMeta, Value> {
    extract_module_static_meta_with_interner(&mut vm.interner, program, dep_map)
        .map_err(|msg| vm.throw_type_error(msg))
}

fn extract_module_static_meta_with_interner(
    interner: &mut Interner,
    program: &Program,
    dep_map: &FxHashMap<(String, ImportModuleType), String>,
) -> Result<ModuleStaticMeta, String> {
    let default_slot_atom = interner.intern("\x01default");
    let eval_atom = interner.intern("eval");

    let mut local_decl_order: Vec<(Atom, bool)> = Vec::new();
    let mut local_decl_seen: FxHashSet<Atom> = FxHashSet::default();
    let mut record_local = |name: Atom, is_const: bool| {
        if local_decl_seen.insert(name) {
            local_decl_order.push((name, is_const));
        }
    };

    let mut hoisted_vars: Vec<Atom> = Vec::new();
    let mut hoisted_var_set: FxHashSet<Atom> = FxHashSet::default();
    let mut hoisted_fn_set: FxHashSet<Atom> = FxHashSet::default();
    for stmt in &program.body {
        collect_module_hoisted_vars_stmt(stmt, &mut hoisted_vars);
    }
    for atom in hoisted_vars {
        hoisted_var_set.insert(atom);
        record_local(atom, false);
    }

    let mut import_names: FxHashSet<Atom> = FxHashSet::default();
    let mut top_lex_decl_idx: FxHashMap<Atom, usize> = FxHashMap::default();
    let mut direct_export_specs: Vec<(Atom, Atom)> = Vec::new();
    let mut indirect_exports: FxHashMap<Atom, (String, Atom)> = FxHashMap::default();
    let mut pending_local_exports: Vec<(Atom, Atom)> = Vec::new();
    let mut star_exports: Vec<String> = Vec::new();
    let mut star_as_raw: Vec<(Atom, String)> = Vec::new();
    let mut imports: Vec<RawImportEntry> = Vec::new();

    for (stmt_idx, stmt) in program.body.iter().enumerate() {
        match &stmt.kind {
            StmtKind::Import(decl) => {
                let mt = classify_ast_import_attrs_str(&decl.attributes)?;
                let dep_id = dep_map[&(decl.source.to_string(), mt)].clone();
                for spec in &decl.specifiers {
                    match *spec {
                        ImportSpecifier::Default { local, span } => {
                            import_names.insert(local);
                            imports.push(RawImportEntry::Default {
                                local,
                                dep_id: dep_id.clone(),
                                span,
                            });
                        }
                        ImportSpecifier::Namespace { local, span } => {
                            import_names.insert(local);
                            imports.push(RawImportEntry::Namespace {
                                local,
                                dep_id: dep_id.clone(),
                                span,
                            });
                        }
                        ImportSpecifier::Named { imported, local, span } => {
                            import_names.insert(local);
                            imports.push(RawImportEntry::Named {
                                local,
                                dep_id: dep_id.clone(),
                                imported,
                                span,
                            });
                        }
                    }
                }
            }
            StmtKind::VarDecl {
                kind: kind @ (VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing),
                decls,
            } => {
                let is_const = *kind != VarKind::Let;
                let track_lex = matches!(kind, VarKind::Let | VarKind::Const);
                for d in decls {
                    let mut names = Vec::new();
                    collect_binding_atoms(&d.pattern, &mut names);
                    for a in names {
                        record_local(a, is_const);
                        if track_lex {
                            top_lex_decl_idx.insert(a, stmt_idx);
                        }
                    }
                }
            }
            StmtKind::FnDecl(func) => {
                if let Some(name) = func.name {
                    hoisted_fn_set.insert(name);
                    record_local(name, false);
                }
            }
            StmtKind::ClassDecl(cls) => {
                if let Some(name) = cls.name {
                    record_local(name, false);
                    top_lex_decl_idx.insert(name, stmt_idx);
                }
            }
            StmtKind::ExportDecl(inner) => match &inner.kind {
                StmtKind::VarDecl { kind, decls } => {
                    let is_const = *kind == VarKind::Const;
                    for d in decls {
                        let mut names = Vec::new();
                        collect_binding_atoms(&d.pattern, &mut names);
                        for a in names {
                            record_local(a, is_const);
                            direct_export_specs.push((a, a));
                        }
                    }
                }
                StmtKind::FnDecl(func) => {
                    if let Some(name) = func.name {
                        hoisted_fn_set.insert(name);
                        record_local(name, false);
                        direct_export_specs.push((name, name));
                    }
                }
                StmtKind::ClassDecl(cls) => {
                    if let Some(name) = cls.name {
                        record_local(name, false);
                        direct_export_specs.push((name, name));
                    }
                }
                _ => {}
            },
            StmtKind::ExportDefault(kind) => {
                let slot_atom = match kind {
                    ExportDefaultKind::FnDecl(func) => {
                        if let Some(name) = func.name {
                            hoisted_fn_set.insert(name);
                        }
                        func.name.unwrap_or(default_slot_atom)
                    }
                    ExportDefaultKind::ClassDecl(cls) => cls.name.unwrap_or(default_slot_atom),
                    ExportDefaultKind::Expr(_) => default_slot_atom,
                };
                let is_const = slot_atom == default_slot_atom;
                record_local(slot_atom, is_const);
                direct_export_specs.push((atoms::DEFAULT, slot_atom));
            }
            StmtKind::ExportNamed(decl) => {
                if let Some(src) = &decl.source {
                    let mt = classify_ast_import_attrs_str(&decl.attributes)?;
                    let dep_id = dep_map[&(src.to_string(), mt)].clone();
                    for spec in &decl.specifiers {
                        indirect_exports.insert(spec.exported, (dep_id.clone(), spec.local));
                    }
                } else {
                    for spec in &decl.specifiers {
                        pending_local_exports.push((spec.exported, spec.local));
                    }
                }
            }
            StmtKind::ExportAll(decl) => {
                let mt = classify_ast_import_attrs_str(&decl.attributes)?;
                let dep_id = dep_map[&(decl.source.to_string(), mt)].clone();
                if let Some(exported) = decl.exported {
                    star_as_raw.push((exported, dep_id));
                } else {
                    star_exports.push(dep_id);
                }
            }
            _ => {}
        }
    }

    let mut exported_local_atoms: FxHashSet<Atom> = FxHashSet::default();
    for &(_, local) in &direct_export_specs {
        exported_local_atoms.insert(local);
    }
    for &(exported, local) in &pending_local_exports {
        if local_decl_seen.contains(&local) {
            exported_local_atoms.insert(local);
            direct_export_specs.push((exported, local));
        } else {
            for imp in &imports {
                match imp {
                    RawImportEntry::Default { local: l, dep_id, .. } if *l == local => {
                        indirect_exports.insert(exported, (dep_id.clone(), atoms::DEFAULT));
                        break;
                    }
                    RawImportEntry::Named { local: l, dep_id, imported, .. } if *l == local => {
                        indirect_exports.insert(exported, (dep_id.clone(), *imported));
                        break;
                    }
                    RawImportEntry::Namespace { local: l, dep_id, .. } if *l == local => {
                        star_as_raw.push((exported, dep_id.clone()));
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    for exp_local in &exported_local_atoms {
        top_lex_decl_idx.remove(exp_local);
    }

    let mut_info = scan_module_mutations(
        program,
        &local_decl_seen,
        &top_lex_decl_idx,
        eval_atom,
    );

    let mut local_env_names: FxHashSet<Atom> = FxHashSet::default();
    let mut live_env_names: FxHashSet<Atom> = FxHashSet::default();
    for &(name, is_const) in &local_decl_order {
        let mode = if is_const {
            BindingMaterializeMode::ConstOnInit
        } else if mut_info.has_direct_eval {
            BindingMaterializeMode::Live
        } else if !exported_local_atoms.contains(&name) {
            BindingMaterializeMode::PrivateOnInit
        } else if !mut_info.mutated_in_deferred.contains(&name) {
            BindingMaterializeMode::ExportedOnEval
        } else {
            BindingMaterializeMode::Live
        };
        if mode == BindingMaterializeMode::Live {
            live_env_names.insert(name);
        } else {
            local_env_names.insert(name);
        }
    }

    Ok(ModuleStaticMeta {
        local_decl_order,
        hoisted_var_set,
        hoisted_fn_set,
        top_lex_decl_idx,
        direct_export_specs,
        indirect_exports,
        star_exports,
        star_as_raw,
        imports,
        exported_local_atoms,
        mut_info,
        local_env_names,
        live_env_names,
        import_names,
    })
}

fn load_graph_dfs(
    vm: &mut Vm,
    mod_id: &str,
    inline_loaded: Option<LoadedModule>,
    batch: &mut Vec<CompiledModuleEntry>,
    batch_index: &mut FxHashMap<String, usize>,
) -> Result<(), Value> {
    load_graph_dfs_cached(vm, mod_id, inline_loaded, None, batch, batch_index)
}

enum CacheCompileErr {
    TypeErr(String),
    LoadErr(ModuleLoadError, Option<Span>),
    SyntaxErr {
        message: String,
        code: &'static str,
        hint: Option<String>,
        span: Span,
    },
}

fn try_load_from_compiled_cache(
    vm: &mut Vm,
    mod_id: &str,
    cache: &CompiledModuleCache,
) -> Result<Option<(CompiledModuleEntry, Vec<String>)>, Value> {
    // Fast path: already compiled by an earlier VM in this bundle (zero lock contention on `entries`!).
    if let Some(artifact) = cache
        .entries
        .read()
        .ok()
        .and_then(|e| e.get(mod_id).cloned())
    {
        let frozen = {
            let mut state = cache.canonical_interner.lock().unwrap();
            state.get_or_freeze()
        };
        let req = artifact.required_interner_len.min(frozen.len());
        let synced = vm
            .interner
            .attach_frozen_after(cache.base_len, &frozen, req);
        if !synced {
            return Ok(None);
        }
        let source_id = vm
            .sources
            .register_shared(Arc::clone(&artifact.source_file));
        for sd in &artifact.synthetic_deps {
            load_synthetic_module(
                vm,
                &sd.dep_key,
                &sd.resolved_path,
                sd.mod_type,
                Some(SourceSpan::new(source_id, sd.span)),
            )?;
        }
        let compiled = artifact.compiled.clone_shared(source_id);
        let entry = CompiledModuleEntry {
            id: mod_id.to_owned(),
            source_id,
            deps: artifact.deps.clone(),
            meta: artifact.meta.clone(),
            compiled,
        };
        return Ok(Some((entry, artifact.js_deps.clone())));
    }

    // Cache miss: load source outside the canonical interner lock, then double-check under lock
    // so concurrent cold workers compile each module ONCE instead of N times!
    let loaded = load_with_vm_loader(vm, mod_id)
        .map_err(|err| throw_module_load_error(vm, err, None))?;
    let kind = source_kind_for_path(mod_id);
    let offset_map = loaded.offset_map();
    let source_file = Arc::new(kodra_diag::SourceFile::new(
        SourceId::NONE,
        mod_id.to_owned(),
        Arc::clone(&loaded.original_source),
        kind,
        offset_map,
    ));

    let compile_res: Result<(Arc<CompiledModuleArtifact>, bool), CacheCompileErr> = {
        let mut state = cache.canonical_interner.lock().unwrap();
        if let Some(existing) = cache
            .entries
            .read()
            .ok()
            .and_then(|e| e.get(mod_id).cloned())
        {
            let frozen = state.get_or_freeze();
            let req = existing.required_interner_len.min(frozen.len());
            let synced = vm
                .interner
                .attach_frozen_after(cache.base_len, &frozen, req);
            Ok((existing, synced))
        } else {
            state.frozen = None;
            let mut canon = &mut state.interner;
            let mut compile_inner = || -> Result<Arc<CompiledModuleArtifact>, CacheCompileErr> {
                let program = kodra_parser::parse_module(loaded.executable_str(), &mut canon)
                    .map_err(|e| CacheCompileErr::SyntaxErr {
                        message: e.message,
                        code: e.code,
                        hint: e.hint,
                        span: e.span,
                    })?;

                let mut raw_specs: Vec<(String, Span, ImportModuleType)> = Vec::new();
                for stmt in &program.body {
                    match &stmt.kind {
                        StmtKind::Import(decl) => {
                            let mt = classify_ast_import_attrs_str(&decl.attributes)
                                .map_err(CacheCompileErr::TypeErr)?;
                            raw_specs.push((decl.source.to_string(), decl.span, mt));
                        }
                        StmtKind::ExportNamed(decl) => {
                            if let Some(src) = &decl.source {
                                let mt = classify_ast_import_attrs_str(&decl.attributes)
                                    .map_err(CacheCompileErr::TypeErr)?;
                                raw_specs.push((src.to_string(), decl.span, mt));
                            }
                        }
                        StmtKind::ExportAll(decl) => {
                            let mt = classify_ast_import_attrs_str(&decl.attributes)
                                .map_err(CacheCompileErr::TypeErr)?;
                            raw_specs.push((decl.source.to_string(), decl.span, mt));
                        }
                        _ => {}
                    }
                }

                let mut deps: Vec<String> = Vec::new();
                let mut js_deps: Vec<String> = Vec::new();
                let mut synthetic_deps: Vec<CachedSyntheticDep> = Vec::new();
                let mut dep_map: FxHashMap<(String, ImportModuleType), String> =
                    FxHashMap::default();
                for (spec, spec_span, mod_type) in raw_specs {
                    let dep_id = if let Some(existing) = dep_map.get(&(spec.clone(), mod_type)) {
                        existing.clone()
                    } else {
                        let resolved = resolve_with_vm_loader(vm, &spec, Some(mod_id))
                            .map_err(|err| CacheCompileErr::LoadErr(err, Some(spec_span)))?;
                        let dep_key = typed_module_key(&resolved, mod_type);
                        if mod_type != ImportModuleType::Js {
                            synthetic_deps.push(CachedSyntheticDep {
                                span: spec_span,
                                mod_type,
                                resolved_path: resolved,
                                dep_key: dep_key.clone(),
                            });
                        }
                        dep_map.insert((spec, mod_type), dep_key.clone());
                        dep_key
                    };
                    if !deps.contains(&dep_id) {
                        deps.push(dep_id.clone());
                        if mod_type == ImportModuleType::Js {
                            js_deps.push(dep_id);
                        }
                    }
                }

                let meta = extract_module_static_meta_with_interner(&mut canon, &program, &dep_map)
                    .map_err(CacheCompileErr::TypeErr)?;
                let lowered = lower_module_program(
                    program,
                    &meta.local_env_names,
                    &meta.live_env_names,
                    &meta.import_names,
                    &mut canon,
                );
                let mut compiled = kodra_bytecode::compile_with_hints(
                    &lowered,
                    &mut canon,
                    loaded.type_hints.as_ref(),
                )
                .map_err(|e| CacheCompileErr::SyntaxErr {
                    message: e.message,
                    code: e.code,
                    hint: e.hint,
                    span: e.span,
                })?;
                drop(lowered);
                if let Some(c0) = compiled.chunks.get_mut(0) {
                    c0.kind = ChunkKind::ModuleFactory;
                    c0.clear_type_hints();
                }
                if let Some(c1) = compiled.chunks.get_mut(1) {
                    c1.kind = ChunkKind::ModuleFactory;
                    c1.clear_type_hints();
                }
                let required_interner_len = canon.len();
                Ok(Arc::new(CompiledModuleArtifact {
                    source_file: Arc::clone(&source_file),
                    deps,
                    js_deps,
                    synthetic_deps,
                    meta,
                    compiled,
                    required_interner_len,
                }))
            };
            match compile_inner() {
                Ok(artifact) => {
                    let req = artifact.required_interner_len.min(state.interner.len());
                    let synced = vm.interner.sync_from_interner_after(
                        cache.base_len,
                        &state.interner,
                        req,
                    );
                    if let Ok(mut w) = cache.entries.write() {
                        w.insert(mod_id.to_owned(), Arc::clone(&artifact));
                    }
                    Ok((artifact, synced))
                }
                Err(e) => Err(e),
            }
        }
    };

    drop(loaded);
    match compile_res {
        Ok((artifact, true)) => {
            let source_id = vm
                .sources
                .register_shared(Arc::clone(&artifact.source_file));
            for sd in &artifact.synthetic_deps {
                load_synthetic_module(
                    vm,
                    &sd.dep_key,
                    &sd.resolved_path,
                    sd.mod_type,
                    Some(SourceSpan::new(source_id, sd.span)),
                )?;
            }
            let compiled = artifact.compiled.clone_shared(source_id);
            let entry = CompiledModuleEntry {
                id: mod_id.to_owned(),
                source_id,
                deps: artifact.deps.clone(),
                meta: artifact.meta.clone(),
                compiled,
            };
            Ok(Some((entry, artifact.js_deps.clone())))
        }
        Ok((_artifact, false)) => Ok(None),
        Err(CacheCompileErr::TypeErr(msg)) => Err(vm.throw_type_error(msg)),
        Err(CacheCompileErr::LoadErr(err, sp)) => {
            let source_id = vm.sources.register_shared(source_file);
            Err(throw_module_load_error(
                vm,
                err,
                sp.map(|s| SourceSpan::new(source_id, s)),
            ))
        }
        Err(CacheCompileErr::SyntaxErr {
            message,
            code,
            hint,
            span,
        }) => {
            let source_id = vm.sources.register_shared(source_file);
            Err(vm.alloc_rich_error(
                "SyntaxError",
                message,
                Some(code),
                hint,
                None,
                Some(SourceSpan::new(source_id, span)),
            ))
        }
    }
}

fn load_graph_dfs_cached(
    vm: &mut Vm,
    mod_id: &str,
    inline_loaded: Option<LoadedModule>,
    cache: Option<&CompiledModuleCache>,
    batch: &mut Vec<CompiledModuleEntry>,
    batch_index: &mut FxHashMap<String, usize>,
) -> Result<(), Value> {
    if vm.module_state.records.contains_key(mod_id) || batch_index.contains_key(mod_id) {
        return Ok(());
    }

    if inline_loaded.is_none() {
        if let Some(c) = cache {
            if let Some((entry, js_deps)) = try_load_from_compiled_cache(vm, mod_id, c)? {
                let idx = batch.len();
                batch_index.insert(mod_id.to_owned(), idx);
                batch.push(entry);
                for dep_id in js_deps {
                    load_graph_dfs_cached(vm, &dep_id, None, Some(c), batch, batch_index)?;
                }
                return Ok(());
            }
        }
    }

    let loaded = match inline_loaded {
        Some(l) => l,
        None => load_with_vm_loader(vm, mod_id)
            .map_err(|err| throw_module_load_error(vm, err, None))?,
    };

    let kind = source_kind_for_path(mod_id);
    let offset_map = loaded.offset_map();
    let source_id = vm.sources.register_arc(
        mod_id.to_owned(),
        Arc::clone(&loaded.original_source),
        kind,
        offset_map,
    );

    let program = kodra_parser::parse_module(loaded.executable_str(), &mut vm.interner).map_err(
        |e| {
            vm.alloc_rich_error(
                "SyntaxError",
                e.message,
                Some(e.code),
                e.hint,
                None,
                Some(SourceSpan::new(source_id, e.span)),
            )
        },
    )?;

    // Collect static module requests in source order WITH their original AST spans and attributes!
    let mut raw_specs: Vec<(String, Span, ImportModuleType)> = Vec::new();
    for stmt in &program.body {
        match &stmt.kind {
            StmtKind::Import(decl) => {
                let mt = classify_ast_import_attrs(vm, &decl.attributes)?;
                raw_specs.push((decl.source.to_string(), decl.span, mt));
            }
            StmtKind::ExportNamed(decl) => {
                if let Some(src) = &decl.source {
                    let mt = classify_ast_import_attrs(vm, &decl.attributes)?;
                    raw_specs.push((src.to_string(), decl.span, mt));
                }
            }
            StmtKind::ExportAll(decl) => {
                let mt = classify_ast_import_attrs(vm, &decl.attributes)?;
                raw_specs.push((decl.source.to_string(), decl.span, mt));
            }
            _ => {}
        }
    }

    let mut deps: Vec<String> = Vec::new();
    let mut js_deps: Vec<String> = Vec::new();
    let mut dep_map: FxHashMap<(String, ImportModuleType), String> = FxHashMap::default();
    for (spec, spec_span, mod_type) in raw_specs {
        let dep_id = if let Some(existing) = dep_map.get(&(spec.clone(), mod_type)) {
            existing.clone()
        } else {
            let resolved = resolve_with_vm_loader(vm, &spec, Some(mod_id)).map_err(|err| {
                throw_module_load_error(vm, err, Some(SourceSpan::new(source_id, spec_span)))
            })?;
            let dep_key = typed_module_key(&resolved, mod_type);
            if mod_type != ImportModuleType::Js {
                load_synthetic_module(
                    vm,
                    &dep_key,
                    &resolved,
                    mod_type,
                    Some(SourceSpan::new(source_id, spec_span)),
                )?;
            }
            dep_map.insert((spec, mod_type), dep_key.clone());
            dep_key
        };
        if !deps.contains(&dep_id) {
            deps.push(dep_id.clone());
            if mod_type == ImportModuleType::Js {
                js_deps.push(dep_id);
            }
        }
    }

    // Stream analyze -> lower -> compile -> DROP both ASTs immediately before recursing!
    let meta = extract_module_static_meta(vm, &program, &dep_map)?;
    let lowered = lower_module_program(
        program,
        &meta.local_env_names,
        &meta.live_env_names,
        &meta.import_names,
        &mut vm.interner,
    );
    let mut compiled = kodra_bytecode::compile_with_hints(
        &lowered,
        &mut vm.interner,
        loaded.type_hints.as_ref(),
    )
    .map_err(|e| {
        vm.alloc_rich_error(
            "SyntaxError",
            e.message,
            Some(e.code),
            e.hint,
            None,
            Some(SourceSpan::new(source_id, e.span)),
        )
    })?;
    drop(lowered);
    drop(loaded);

    compiled.set_source_id(source_id);
    if let Some(c0) = compiled.chunks.get_mut(0) {
        c0.kind = ChunkKind::ModuleFactory;
        c0.clear_type_hints();
    }
    if let Some(c1) = compiled.chunks.get_mut(1) {
        c1.kind = ChunkKind::ModuleFactory;
        c1.clear_type_hints();
    }

    let idx = batch.len();
    batch_index.insert(mod_id.to_owned(), idx);
    batch.push(CompiledModuleEntry {
        id: mod_id.to_owned(),
        source_id,
        deps,
        meta,
        compiled,
    });

    for dep_id in js_deps {
        load_graph_dfs_cached(vm, &dep_id, None, cache, batch, batch_index)?;
    }

    Ok(())
}

fn link_batch(
    vm: &mut Vm,
    batch: &[CompiledModuleEntry],
    helpers: ModuleNativeHelpers,
) -> Result<Vec<ModuleLinkInfo>, Value> {
    vm.module_graph_dirty = true;
    let mut infos: Vec<ModuleLinkInfo> = Vec::with_capacity(batch.len());
    let mut info_idx_by_id: FxHashMap<String, usize> = FxHashMap::default();

    // Pre-allocate long-lived per-module `dyn_import_oid` bound fns BEFORE any
    // temporary `init_fn`/`tdz` bound fns so dead bootstrap slots form a clean
    // tail that Major GC truncates to zero tombstones in `heap.bound_fns`.
    let mut dyn_import_oids: Vec<u32> = Vec::with_capacity(batch.len());
    for entry in batch {
        let id_str_val = Value::from_str_id(vm.heap.alloc_str(&entry.id));
        let dyn_import_oid = vm.heap.alloc_bound_fn(BoundFnData {
            target: helpers.dyn_import_fn_oid,
            bound_this: id_str_val,
            bound_args: Vec::new(),
        });
        vm.module_state.env_roots.push(dyn_import_oid);
        dyn_import_oids.push(dyn_import_oid);
    }

    // Pass A: Allocate `env_oid` (+ optional `live_env_oid`), `init_oid`, `imp_oid`, `ns_oid`,
    // and `BindingCell`s using terminal batch shapes (zero O(K^2) intermediate shapes!).
    for (batch_idx, entry) in batch.iter().enumerate() {
        let meta = &entry.meta;
        let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
        let env_oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
        let init_oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
        let imp_oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
        let ns_oid = vm.heap.alloc_module_namespace(ModuleNamespaceData::default());

        vm.heap.objects[init_oid as usize].flags |= FLAG_HAS_OWN_META;
        vm.heap.objects[imp_oid as usize].flags |= FLAG_HAS_OWN_META;
        vm.module_state
            .env_roots
            .extend_from_slice(&[env_oid, init_oid, imp_oid, ns_oid]);

        let mut live_env_oid = INVALID_OBJ;
        let mut env_has_const = false;
        let mut env_has_tdz_accessor = false;
        let mut eval_materialize_cells: Vec<usize> = Vec::new();
        let mut local_cells: FxHashMap<Atom, usize> = FxHashMap::default();

        let n_local = meta.local_decl_order.len();
        let mut env_keys: Vec<Atom> = Vec::with_capacity(n_local);
        let mut env_attrs: Vec<u8> = Vec::with_capacity(n_local);
        let mut env_vals: Vec<Value> = Vec::with_capacity(n_local);
        let mut env_acc: Vec<(Atom, Accessor)> = Vec::new();
        let mut env_bloom: u64 = 0;

        let mut live_keys: Vec<Atom> = Vec::new();
        let mut live_vals: Vec<Value> = Vec::new();
        let mut live_acc: Vec<(Atom, Accessor)> = Vec::new();
        let mut live_bloom: u64 = 0;

        let mut init_acc: Vec<(Atom, Accessor)> = Vec::with_capacity(n_local);
        let mut init_bloom: u64 = 0;

        for &(name, is_const) in &meta.local_decl_order {
            let mode = if is_const {
                BindingMaterializeMode::ConstOnInit
            } else if meta.mut_info.has_direct_eval {
                BindingMaterializeMode::Live
            } else if !meta.exported_local_atoms.contains(&name) {
                BindingMaterializeMode::PrivateOnInit
            } else if !meta.mut_info.mutated_in_deferred.contains(&name) {
                BindingMaterializeMode::ExportedOnEval
            } else {
                BindingMaterializeMode::Live
            };

            let target_env_oid = if mode == BindingMaterializeMode::Live {
                if live_env_oid == INVALID_OBJ {
                    let loid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
                    vm.heap.objects[loid as usize].flags |= FLAG_HAS_OWN_META;
                    vm.module_state.env_roots.push(loid);
                    live_env_oid = loid;
                }
                live_env_oid
            } else {
                if is_const {
                    env_has_const = true;
                }
                env_oid
            };

            let skip_tdz = !meta.mut_info.has_direct_eval
                && mode != BindingMaterializeMode::Live
                && ((mode == BindingMaterializeMode::PrivateOnInit
                    && (meta.hoisted_var_set.contains(&name)
                        || meta.hoisted_fn_set.contains(&name)))
                    || (mode == BindingMaterializeMode::ExportedOnEval
                        && meta.hoisted_fn_set.contains(&name)
                        && !meta.mut_info.mutated_anywhere.contains(&name))
                    || (meta.top_lex_decl_idx.contains_key(&name)
                        && !meta.mut_info.tdz_observable.contains(&name)));

            let cell_idx = vm.module_state.cells.len();
            vm.module_state.cells.push(BindingCell {
                env_oid: target_env_oid,
                local_atom: name,
                is_const,
                mode,
                initialized: false,
                materialized: false,
                ns_targets: Vec::new(),
                imp_targets: Vec::new(),
            });
            if mode == BindingMaterializeMode::ExportedOnEval {
                eval_materialize_cells.push(cell_idx);
            }
            let init_fn = alloc_bound_cell_fn(vm, helpers.init_fn_oid, cell_idx);
            let slot_attr = if mode == BindingMaterializeMode::ConstOnInit {
                // Pre-embed read-only attrs on the batch shape so `native_cell_init` ->
                // `materialize_const_binding` -> `set_prop_attrs` hits 0 shape transitions!
                SHAPE_ATTR_ENUMERABLE
            } else {
                SHAPE_ATTR_DEFAULT
            };
            if skip_tdz {
                env_keys.push(name);
                env_attrs.push(slot_attr);
                env_vals.push(Value::UNDEFINED);
            } else {
                let get_fn = alloc_bound_cell_fn(vm, helpers.get_fn_oid, cell_idx);
                let set_fn = alloc_bound_cell_fn(vm, helpers.set_fn_oid, cell_idx);
                let acc = Accessor {
                    getter: Some(get_fn),
                    setter: Some(set_fn),
                };
                if target_env_oid == env_oid {
                    env_has_tdz_accessor = true;
                    env_keys.push(name);
                    env_attrs.push(slot_attr);
                    env_vals.push(Value::EMPTY);
                    env_acc.push((name, acc));
                    env_bloom |= 1u64 << (name.0 & 63);
                } else {
                    live_keys.push(name);
                    live_vals.push(Value::EMPTY);
                    live_acc.push((name, acc));
                    live_bloom |= 1u64 << (name.0 & 63);
                }
            }
            init_acc.push((
                name,
                Accessor {
                    getter: None,
                    setter: Some(init_fn),
                },
            ));
            init_bloom |= 1u64 << (name.0 & 63);
            local_cells.insert(name, cell_idx);
        }

        if !env_keys.is_empty() {
            let attrs_opt = if env_has_const {
                Some(env_attrs.as_slice())
            } else {
                None
            };
            let env_shape = vm.heap.shapes.create_batch_shape(
                INVALID_OBJ,
                &env_keys,
                attrs_opt,
                env_has_tdz_accessor,
                env_bloom,
            );
            vm.heap
                .init_obj_with_batch_shape(env_oid, env_shape, &env_vals);
            vm.heap.insert_accessors_batch_no_shape(env_oid, &env_acc);
        }
        if env_has_tdz_accessor || env_has_const {
            vm.heap.objects[env_oid as usize].flags |= FLAG_HAS_OWN_META;
        }
        if live_env_oid != INVALID_OBJ && !live_keys.is_empty() {
            let live_shape = vm.heap.shapes.create_batch_shape(
                INVALID_OBJ,
                &live_keys,
                None,
                !live_acc.is_empty(),
                live_bloom,
            );
            vm.heap
                .init_obj_with_batch_shape(live_env_oid, live_shape, &live_vals);
            vm.heap
                .insert_accessors_batch_no_shape(live_env_oid, &live_acc);
        }
        if !init_acc.is_empty() {
            let init_shape = vm
                .heap
                .shapes
                .mark_accessor_shape_with_bloom(null_shape, init_bloom);
            vm.heap.objects[init_oid as usize].shape = init_shape;
            vm.heap
                .insert_accessors_batch_no_shape(init_oid, &init_acc);
            if vm.heap.max_heap_bytes != 0 {
                vm.heap.sync_shape_bytes_cold();
            }
        }

        let mut direct_exports: FxHashMap<Atom, usize> = FxHashMap::default();
        for &(exported, local) in &meta.direct_export_specs {
            if let Some(&cell) = local_cells.get(&local) {
                direct_exports.insert(exported, cell);
            }
        }

        let idx = infos.len();
        info_idx_by_id.insert(entry.id.clone(), idx);
        let init_atoms: Vec<Atom> = init_acc.iter().map(|&(a, _)| a).collect();
        infos.push(ModuleLinkInfo {
            id: entry.id.clone(),
            source_id: entry.source_id,
            ns_oid,
            env_oid,
            live_env_oid,
            env_has_const,
            eval_materialize_cells,
            init_oid,
            init_atoms,
            imp_oid,
            dyn_import_oid: dyn_import_oids[batch_idx],
            deps: entry.deps.clone(),
            direct_exports,
            indirect_exports: meta.indirect_exports.clone(),
            star_as_exports: FxHashMap::default(),
            star_exports: meta.star_exports.clone(),
            imports: meta.imports.clone(),
        });
    }

    // Pass B: Create pre-initialized const BindingCells for `export * as ns from "..."` (and `import * as ns; export { ns }`)
    for (idx, entry) in batch.iter().enumerate() {
        let env_oid = infos[idx].env_oid;
        for (exported, dep_id) in &entry.meta.star_as_raw {
            let dep_ns_oid = lookup_ns_oid(vm, &infos, &info_idx_by_id, dep_id);
            let cell_idx = get_or_create_ns_cell(vm, env_oid, dep_ns_oid);
            infos[idx].star_as_exports.insert(*exported, cell_idx);
        }
    }

    // Pass C: Validate ALL indirect exports and ALL import bindings across the batch!
    for idx in 0..infos.len() {
        // 1. Validate indirect exports (`export { a as b } from "./dep"` and re-exported imports)
        let mod_id = infos[idx].id.clone();
        let indirect_keys: Vec<Atom> = infos[idx].indirect_exports.keys().copied().collect();
        for exp_atom in indirect_keys {
            let mut visited = FxHashSet::default();
            match resolve_export_in_graph(vm, &infos, &info_idx_by_id, &mod_id, exp_atom, &mut visited) {
                ExportResolution::Found(_) => {}
                ExportResolution::NotFound => {
                    let name = vm.interner.resolve(exp_atom).to_owned();
                    return Err(vm.throw_syntax_error(format!(
                        "The requested module does not provide an export named '{name}'"
                    )));
                }
                ExportResolution::Ambiguous => {
                    let name = vm.interner.resolve(exp_atom).to_owned();
                    return Err(vm.throw_syntax_error(format!(
                        "Ambiguous indirect export: '{name}'"
                    )));
                }
            }
        }

        // 2. Validate & wire every import onto `imp_oid` in ONE terminal batch shape!
        let imp_oid = infos[idx].imp_oid;
        let env_oid = infos[idx].env_oid;
        let importer_source_id = infos[idx].source_id;
        let imp_err_val = Value::from_obj_id(helpers.imp_err_fn_oid);
        let num_imports = infos[idx].imports.len();
        let mut imp_keys: Vec<Atom> = Vec::with_capacity(num_imports);
        let mut imp_attrs: Vec<u8> = Vec::with_capacity(num_imports);
        let mut imp_vals: Vec<Value> = Vec::with_capacity(num_imports);
        let mut imp_acc: Vec<(Atom, Accessor)> = Vec::new();
        let mut imp_bloom: u64 = 0;

        for i in 0..num_imports {
            let entry = match &infos[idx].imports[i] {
                RawImportEntry::Default { local, dep_id, span } => {
                    (0u8, *local, dep_id.clone(), atoms::DEFAULT, *span)
                }
                RawImportEntry::Namespace { local, dep_id, span } => {
                    (1u8, *local, dep_id.clone(), atoms::EMPTY, *span)
                }
                RawImportEntry::Named { local, dep_id, imported, span } => {
                    (2u8, *local, dep_id.clone(), *imported, *span)
                }
            };
            let (kind, local, dep_id, imported, imp_span) = entry;
            if kind == 1 {
                // `import * as ns from "./dep"` — namespace object is immutable & already initialized!
                let dep_ns_oid = lookup_ns_oid(vm, &infos, &info_idx_by_id, &dep_id);
                let _ = get_or_create_ns_cell(vm, env_oid, dep_ns_oid);
                imp_keys.push(local);
                imp_attrs.push(SHAPE_ATTR_ENUMERABLE);
                imp_vals.push(Value::from_obj_id(dep_ns_oid));
            } else {
                let mut visited = FxHashSet::default();
                let target_cell = match resolve_export_in_graph(
                    vm,
                    &infos,
                    &info_idx_by_id,
                    &dep_id,
                    imported,
                    &mut visited,
                ) {
                    ExportResolution::Found(c) => c,
                    ExportResolution::NotFound => {
                        let name = vm.interner.resolve(imported).to_owned();
                        let mut avail_atoms = FxHashSet::default();
                        let mut sv = FxHashSet::default();
                        collect_exported_names_in_graph(
                            vm,
                            &infos,
                            &info_idx_by_id,
                            &dep_id,
                            &mut sv,
                            &mut avail_atoms,
                        );
                        let avail_strs: Vec<&str> = avail_atoms
                            .iter()
                            .map(|&a| vm.interner.resolve(a))
                            .collect();
                        let best = find_best_match(&name, avail_strs).map(str::to_owned);
                        let hint = best.as_ref().map(|b| format!("Did you mean '{b}'?"));
                        let span_opt = if importer_source_id.is_valid() && imp_span.is_valid() {
                            Some(SourceSpan::new(importer_source_id, imp_span))
                        } else {
                            None
                        };
                        return Err(vm.alloc_rich_error(
                            "SyntaxError",
                            format!(
                                "The requested module '{dep_id}' does not provide an export named '{name}'"
                            ),
                            Some(codes::E4003_MISSING_EXPORT),
                            hint,
                            best,
                            span_opt,
                        ));
                    }
                    ExportResolution::Ambiguous => {
                        let name = vm.interner.resolve(imported).to_owned();
                        let span_opt = if importer_source_id.is_valid() && imp_span.is_valid() {
                            Some(SourceSpan::new(importer_source_id, imp_span))
                        } else {
                            None
                        };
                        return Err(vm.alloc_rich_error(
                            "SyntaxError",
                            format!(
                                "The requested module '{dep_id}' contains conflicting star exports for name '{name}'"
                            ),
                            Some(codes::E4004_AMBIGUOUS_EXPORT),
                            Some("Re-export the desired binding explicitly to disambiguate.".to_owned()),
                            None,
                            span_opt,
                        ));
                    }
                };
                let (t_mode, t_initialized, t_materialized, t_env_oid, t_local_atom) = {
                    let c = &vm.module_state.cells[target_cell];
                    (c.mode, c.initialized, c.materialized, c.env_oid, c.local_atom)
                };
                if t_initialized && (t_materialized || t_mode == BindingMaterializeMode::ConstOnInit)
                {
                    let val = vm
                        .heap
                        .get_own_prop(t_env_oid, t_local_atom)
                        .unwrap_or(Value::UNDEFINED);
                    imp_keys.push(local);
                    imp_attrs.push(SHAPE_ATTR_ENUMERABLE);
                    imp_vals.push(val);
                } else {
                    if matches!(
                        t_mode,
                        BindingMaterializeMode::ConstOnInit
                            | BindingMaterializeMode::ExportedOnEval
                    ) {
                        vm.module_state.cells[target_cell]
                            .imp_targets
                            .push((imp_oid, local));
                    }
                    let get_fn = alloc_bound_cell_fn(vm, helpers.get_fn_oid, target_cell);
                    imp_keys.push(local);
                    imp_attrs.push(SHAPE_ATTR_ENUMERABLE);
                    imp_vals.push(Value::EMPTY);
                    imp_acc.push((
                        local,
                        Accessor {
                            getter: Some(get_fn),
                            setter: Some(imp_err_val),
                        },
                    ));
                    imp_bloom |= 1u64 << (local.0 & 63);
                }
            }
        }
        if !imp_keys.is_empty() {
            let imp_shape = vm.heap.shapes.create_batch_shape(
                INVALID_OBJ,
                &imp_keys,
                Some(&imp_attrs),
                !imp_acc.is_empty(),
                imp_bloom,
            );
            vm.heap
                .init_obj_with_batch_shape(imp_oid, imp_shape, &imp_vals);
            vm.heap.insert_accessors_batch_no_shape(imp_oid, &imp_acc);
        }
    }

    // Pass D: Populate each module's namespace object (`ns_oid`) in UTF-16 sorted order
    // using ONE terminal batch shape (zero `STORE_PMETA` objects, zero intermediate shapes!)
    let tag_atom = builtins::sym_key_atom(vm, builtins::SYM_TO_STRING_TAG);
    let mod_tag_str = Value::from_str_id(vm.heap.alloc_str("Module"));

    for idx in 0..infos.len() {
        let mod_id = infos[idx].id.clone();
        let ns_oid = infos[idx].ns_oid;
        let mut export_names_set: FxHashSet<Atom> = FxHashSet::default();
        let mut star_visited: FxHashSet<String> = FxHashSet::default();
        collect_exported_names_in_graph(
            vm,
            &infos,
            &info_idx_by_id,
            &mod_id,
            &mut star_visited,
            &mut export_names_set,
        );

        let mut resolved_exports: FxHashMap<Atom, ExportResolution> = FxHashMap::default();
        let mut live_entries: Vec<(Atom, usize)> = Vec::new();
        for name in export_names_set {
            let mut visited = FxHashSet::default();
            let res = resolve_export_in_graph(
                vm,
                &infos,
                &info_idx_by_id,
                &mod_id,
                name,
                &mut visited,
            );
            resolved_exports.insert(name, res);
            if let ExportResolution::Found(cell_idx) = res {
                live_entries.push((name, cell_idx));
            }
        }

        // ECMA-262 §16.2.1.10: sort exported names in ascending UTF-16 code unit order
        live_entries.sort_by(|&(a, _), &(b, _)| {
            kodra_ast::wtf16::cmp_utf16(vm.interner.resolve(a), vm.interner.resolve(b))
        });

        let mut ns_live_bindings: Vec<(Atom, u32, Atom)> = Vec::with_capacity(live_entries.len());
        let mut ns_keys: Vec<Atom> = Vec::with_capacity(live_entries.len() + 1);
        let mut ns_attrs: Vec<u8> = Vec::with_capacity(live_entries.len() + 1);
        let mut ns_vals: Vec<Value> = Vec::with_capacity(live_entries.len() + 1);
        for (export_atom, cell_idx) in live_entries {
            let (cell_env, cell_local) = {
                let cell = &mut vm.module_state.cells[cell_idx];
                cell.ns_targets.push((ns_oid, export_atom));
                (cell.env_oid, cell.local_atom)
            };
            ns_live_bindings.push((export_atom, cell_env, cell_local));
            let cur_val = vm
                .heap
                .get_own_prop(cell_env, cell_local)
                .filter(|&v| v != Value::EMPTY)
                .unwrap_or(Value::UNDEFINED);
            ns_keys.push(export_atom);
            ns_attrs.push(SHAPE_ATTR_WRITABLE | SHAPE_ATTR_ENUMERABLE);
            ns_vals.push(cur_val);
        }

        let extra = vm.heap.objects[ns_oid as usize].extra as usize;
        vm.heap.module_namespaces[extra].live_bindings = ns_live_bindings;

        // `[Symbol.toStringTag] = "Module"` (non-writable, non-enumerable, non-configurable)
        ns_keys.push(tag_atom);
        ns_attrs.push(0u8);
        ns_vals.push(mod_tag_str);
        let ns_shape = vm.heap.shapes.create_batch_shape(
            INVALID_OBJ,
            &ns_keys,
            Some(&ns_attrs),
            false,
            0,
        );
        vm.heap
            .init_obj_with_batch_shape(ns_oid, ns_shape, &ns_vals);
        vm.heap.objects[ns_oid as usize].flags |= FLAG_HAS_OWN_META | FLAG_NON_EXTENSIBLE;

        vm.module_state.records.insert(
            mod_id,
            ModuleRecord {
                state: ModuleEvalState::Linked,
                ns_oid,
                env_oid: infos[idx].env_oid,
                init_oid: infos[idx].init_oid,
                init_atoms: std::mem::take(&mut infos[idx].init_atoms),
                env_has_const: infos[idx].env_has_const,
                eval_materialize_cells: infos[idx].eval_materialize_cells.clone(),
                deps: infos[idx].deps.clone(),
                resolved_exports,
                body_thunk_oid: None,
                error_key: None,
                cycle_root: None,
                eval_waiter_oid: None,
                eval_promise_oid: None,
            },
        );
    }

    Ok(infos)
}

fn get_or_create_ns_cell(vm: &mut Vm, holder_env_oid: u32, dep_ns_oid: u32) -> usize {
    if let Some(&existing) = vm.module_state.ns_cells.get(&dep_ns_oid) {
        return existing;
    }
    let slot_atom = vm.interner.intern(&format!("\x01ns_cell:{dep_ns_oid}"));
    let cell_idx = vm.module_state.cells.len();
    vm.module_state.cells.push(BindingCell {
        env_oid: holder_env_oid,
        local_atom: slot_atom,
        is_const: true,
        mode: BindingMaterializeMode::ConstOnInit,
        initialized: true,
        materialized: true,
        ns_targets: Vec::new(),
        imp_targets: Vec::new(),
    });
    vm.heap
        .set_own_prop(holder_env_oid, slot_atom, Value::from_obj_id(dep_ns_oid));
    vm.module_state.ns_cells.insert(dep_ns_oid, cell_idx);
    cell_idx
}

fn lookup_ns_oid(
    vm: &Vm,
    infos: &[ModuleLinkInfo],
    info_idx_by_id: &FxHashMap<String, usize>,
    mod_id: &str,
) -> u32 {
    if let Some(&idx) = info_idx_by_id.get(mod_id) {
        infos[idx].ns_oid
    } else {
        vm.module_state.records[mod_id].ns_oid
    }
}

fn resolve_export_in_graph(
    vm: &Vm,
    infos: &[ModuleLinkInfo],
    info_idx_by_id: &FxHashMap<String, usize>,
    mod_id: &str,
    export_name: Atom,
    visited: &mut FxHashSet<(String, Atom)>,
) -> ExportResolution {
    if !visited.insert((mod_id.to_owned(), export_name)) {
        return ExportResolution::NotFound;
    }
    if let Some(rec) = vm.module_state.records.get(mod_id) {
        return rec
            .resolved_exports
            .get(&export_name)
            .copied()
            .unwrap_or(ExportResolution::NotFound);
    }
    let Some(&idx) = info_idx_by_id.get(mod_id) else {
        return ExportResolution::NotFound;
    };
    let info = &infos[idx];
    if let Some(&cell) = info.direct_exports.get(&export_name) {
        return ExportResolution::Found(cell);
    }
    if let Some(&cell) = info.star_as_exports.get(&export_name) {
        return ExportResolution::Found(cell);
    }
    if let Some((dep_id, import_name)) = info.indirect_exports.get(&export_name) {
        return resolve_export_in_graph(
            vm,
            infos,
            info_idx_by_id,
            dep_id,
            *import_name,
            visited,
        );
    }
    if export_name == atoms::DEFAULT {
        return ExportResolution::NotFound;
    }
    let mut star_res: Option<usize> = None;
    for dep_id in &info.star_exports {
        match resolve_export_in_graph(vm, infos, info_idx_by_id, dep_id, export_name, visited) {
            ExportResolution::Ambiguous => return ExportResolution::Ambiguous,
            ExportResolution::Found(cell) => match star_res {
                None => star_res = Some(cell),
                Some(prev) if prev != cell => return ExportResolution::Ambiguous,
                Some(_) => {}
            },
            ExportResolution::NotFound => {}
        }
    }
    match star_res {
        Some(cell) => ExportResolution::Found(cell),
        None => ExportResolution::NotFound,
    }
}

fn collect_exported_names_in_graph(
    vm: &Vm,
    infos: &[ModuleLinkInfo],
    info_idx_by_id: &FxHashMap<String, usize>,
    mod_id: &str,
    visited: &mut FxHashSet<String>,
    out: &mut FxHashSet<Atom>,
) {
    if !visited.insert(mod_id.to_owned()) {
        return;
    }
    if let Some(rec) = vm.module_state.records.get(mod_id) {
        for &name in rec.resolved_exports.keys() {
            out.insert(name);
        }
        return;
    }
    let Some(&idx) = info_idx_by_id.get(mod_id) else {
        return;
    };
    let info = &infos[idx];
    for &name in info.direct_exports.keys() {
        out.insert(name);
    }
    for &name in info.star_as_exports.keys() {
        out.insert(name);
    }
    for &name in info.indirect_exports.keys() {
        out.insert(name);
    }
    for dep_id in &info.star_exports {
        let mut sub_names = FxHashSet::default();
        collect_exported_names_in_graph(vm, infos, info_idx_by_id, dep_id, visited, &mut sub_names);
        for name in sub_names {
            if name != atoms::DEFAULT {
                out.insert(name);
            }
        }
    }
}

fn instantiate_module(
    vm: &mut Vm,
    entry: CompiledModuleEntry,
    info: ModuleLinkInfo,
    _helpers: ModuleNativeHelpers,
) -> Result<(), Value> {
    let compiled = entry.compiled;

    // Prevent `vm.run_program` from draining queued user microtasks mid-instantiation!
    let saved_microtasks = std::mem::take(&mut vm.microtasks);
    let factory_res = vm.run_program(compiled);
    let extra_microtasks = std::mem::replace(&mut vm.microtasks, saved_microtasks);
    vm.microtasks.extend(extra_microtasks);
    let factory_val = factory_res.map_err(|e| e.thrown)?;
    let Some(factory_oid) = factory_val.as_obj_id() else {
        return Err(vm.throw_type_error("Internal error: module factory is not a function"));
    };
    if vm.heap.objects[factory_oid as usize].kind == ObjKind::Closure {
        let fc_idx = vm.heap.closures[vm.heap.objects[factory_oid as usize].extra as usize]
            .chunk_idx as usize;
        if let Some(ch) = vm.program.chunks.get_mut(fc_idx) {
            ch.kind = ChunkKind::ModuleFactory;
        }
    }

    let meta_oid = get_or_create_import_meta(vm, &entry.id);
    let dyn_import_oid = info.dyn_import_oid;

    let live_env_val = if info.live_env_oid != INVALID_OBJ {
        Value::from_obj_id(info.live_env_oid)
    } else {
        Value::UNDEFINED
    };

    let root_mark = vm.temp_roots.len();
    vm.temp_roots.push(factory_val);
    let body_thunk_res = vm.call_closure(
        factory_oid,
        Value::UNDEFINED,
        &[
            Value::from_obj_id(info.env_oid),
            live_env_val,
            Value::from_obj_id(info.init_oid),
            Value::from_obj_id(info.imp_oid),
            Value::from_obj_id(meta_oid),
            Value::from_obj_id(dyn_import_oid),
        ],
    );
    vm.temp_roots.truncate(root_mark);
    let body_thunk_val = body_thunk_res?;
    if let Some(thunk_oid) = body_thunk_val.as_obj_id() {
        if vm.heap.objects[thunk_oid as usize].kind == ObjKind::Closure {
            let bc_idx = vm.heap.closures[vm.heap.objects[thunk_oid as usize].extra as usize]
                .chunk_idx as usize;
            if let Some(ch) = vm.program.chunks.get_mut(bc_idx) {
                ch.kind = ChunkKind::ModuleBody;
                ch.clear_type_hints();
            }
        }
        vm.module_state.env_roots.push(thunk_oid);
        if let Some(rec) = vm.module_state.records.get_mut(&entry.id) {
            rec.body_thunk_oid = Some(thunk_oid);
        }
    }
    Ok(())
}

struct TarjanEvalState {
    next_index: u32,
    dfs_index: FxHashMap<String, u32>,
    dfs_ancestor: FxHashMap<String, u32>,
    stack: Vec<String>,
}

fn evaluate_module_entry(vm: &mut Vm, mod_id: &str) -> Result<(), Value> {
    vm.module_graph_dirty = true;
    let mut state = TarjanEvalState {
        next_index: 0,
        dfs_index: FxHashMap::default(),
        dfs_ancestor: FxHashMap::default(),
        stack: Vec::new(),
    };
    let res = inner_evaluate_module(vm, mod_id, &mut state);
    if let Err(err) = res {
        for m in state.stack.drain(..) {
            record_eval_error(vm, &m, err);
        }
        return Err(err);
    }
    Ok(())
}

fn attach_tla_scc_reactions(
    vm: &mut Vm,
    prom_oid: u32,
    root_mod_id: &str,
    scc_mods: Vec<String>,
) {
    let payload_oid = vm.heap.alloc_plain_obj();
    let a_root = vm.interner.intern("\x01tla_root");
    let a_mods = vm.interner.intern("\x01tla_mods");
    let root_val = Value::from_str_id(vm.heap.alloc_str(root_mod_id));
    let mod_vals: Vec<Value> = scc_mods
        .iter()
        .map(|m| Value::from_str_id(vm.heap.alloc_str(m)))
        .collect();
    let mods_arr = vm.heap.alloc_array(mod_vals);
    vm.heap.set_own_prop(payload_oid, a_root, root_val);
    vm.heap
        .set_own_prop(payload_oid, a_mods, Value::from_obj_id(mods_arr));

    let a_ok = vm.interner.intern("\x01tla_ok");
    let a_err = vm.interner.intern("\x01tla_err");
    let ok_nf = vm.heap.alloc_native_fn(a_ok, native_tla_scc_fulfilled);
    let err_nf = vm.heap.alloc_native_fn(a_err, native_tla_scc_rejected);
    let ok_bf = vm.heap.alloc_bound_fn(BoundFnData {
        target: ok_nf,
        bound_this: Value::from_obj_id(payload_oid),
        bound_args: Vec::new(),
    });
    let err_bf = vm.heap.alloc_bound_fn(BoundFnData {
        target: err_nf,
        bound_this: Value::from_obj_id(payload_oid),
        bound_args: Vec::new(),
    });
    let (dummy_oid, dummy_pid) = vm.alloc_pending_promise();
    vm.module_state
        .env_roots
        .extend_from_slice(&[payload_oid, ok_bf, err_bf, dummy_oid]);
    let pid = vm.heap.objects[prom_oid as usize].extra;
    vm.mark_promise_handled_pid(pid);
    let (state, result) = {
        let pd = &vm.heap.promises[pid as usize];
        (pd.state, pd.result)
    };
    match state {
        PromiseState::Pending => {
            vm.heap.promises[pid as usize]
                .reactions
                .push(crate::heap::PromiseReaction {
                    on_fulfilled: Some(Value::from_obj_id(ok_bf)),
                    on_rejected: Some(Value::from_obj_id(err_bf)),
                    target_promise: dummy_pid,
                });
        }
        PromiseState::Fulfilled => {
            vm.microtasks.push_back(Microtask {
                callback: Value::from_obj_id(ok_bf),
                arg: result,
                target_promise: dummy_pid,
            });
        }
        PromiseState::Rejected => {
            vm.microtasks.push_back(Microtask {
                callback: Value::from_obj_id(err_bf),
                arg: result,
                target_promise: dummy_pid,
            });
        }
    }
}

fn native_tla_scc_fulfilled(
    vm: &mut Vm,
    this_val: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let Some(payload_oid) = this_val.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let a_root = vm.interner.intern("\x01tla_root");
    let a_mods = vm.interner.intern("\x01tla_mods");
    let root_id = vm
        .heap
        .get_own_prop(payload_oid, a_root)
        .and_then(|v| v.as_str_id())
        .map(|sid| vm.heap.str_ref(sid).to_owned())
        .unwrap_or_default();
    let mods_arr_oid = vm
        .heap
        .get_own_prop(payload_oid, a_mods)
        .and_then(|v| v.as_obj_id());
    let mut mods: Vec<String> = Vec::new();
    if let Some(aoid) = mods_arr_oid {
        let aid = vm.heap.objects[aoid as usize].extra as usize;
        for &v in &vm.heap.arrays[aid] {
            if let Some(sid) = v.as_str_id() {
                mods.push(vm.heap.str_ref(sid).to_owned());
            }
        }
    }
    let mut to_settle: Vec<(u32, u32)> = Vec::new();
    for m in &mods {
        if let Some(rec) = vm.module_state.records.get_mut(m) {
            if rec.state == ModuleEvalState::Evaluating {
                rec.state = ModuleEvalState::Evaluated;
                rec.cycle_root = Some(root_id.clone());
                if let Some(wait_oid) = rec.eval_waiter_oid.take() {
                    to_settle.push((wait_oid, rec.ns_oid));
                }
            }
        }
    }
    for m in &mods {
        finalize_evaluated_module(vm, m);
    }
    for (wait_oid, ns_oid) in to_settle {
        schedule_eval_waiter_settlement(vm, wait_oid, Ok(Value::from_obj_id(ns_oid)));
    }
    Ok(Value::UNDEFINED)
}

fn native_tla_scc_rejected(
    vm: &mut Vm,
    this_val: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let err = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(payload_oid) = this_val.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let a_root = vm.interner.intern("\x01tla_root");
    let a_mods = vm.interner.intern("\x01tla_mods");
    let root_id = vm
        .heap
        .get_own_prop(payload_oid, a_root)
        .and_then(|v| v.as_str_id())
        .map(|sid| vm.heap.str_ref(sid).to_owned())
        .unwrap_or_default();
    let mods_arr_oid = vm
        .heap
        .get_own_prop(payload_oid, a_mods)
        .and_then(|v| v.as_obj_id());
    let mut mods: Vec<String> = Vec::new();
    if let Some(aoid) = mods_arr_oid {
        let aid = vm.heap.objects[aoid as usize].extra as usize;
        for &v in &vm.heap.arrays[aid] {
            if let Some(sid) = v.as_str_id() {
                mods.push(vm.heap.str_ref(sid).to_owned());
            }
        }
    }
    let mut to_reject: Vec<u32> = Vec::new();
    for m in &mods {
        if let Some(rec) = vm.module_state.records.get_mut(m) {
            rec.cycle_root = Some(root_id.clone());
            if let Some(wait_oid) = rec.eval_waiter_oid.take() {
                to_reject.push(wait_oid);
            }
        }
    }
    record_eval_error(vm, &root_id, err);
    for m in &mods {
        if m != &root_id {
            record_eval_error(vm, m, err);
        }
    }
    for wait_oid in to_reject {
        schedule_eval_waiter_settlement(vm, wait_oid, Err(err));
    }
    Ok(Value::UNDEFINED)
}

fn native_tla_dep_continue(
    vm: &mut Vm,
    this_val: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let Some(payload_oid) = this_val.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let a_mod = vm.interner.intern("\x01tla_mod");
    let a_thunk = vm.interner.intern("\x01tla_thunk");
    let mod_id = vm
        .heap
        .get_own_prop(payload_oid, a_mod)
        .and_then(|v| v.as_str_id())
        .map(|sid| vm.heap.str_ref(sid).to_owned())
        .unwrap_or_default();
    let Some(thunk_oid) = vm
        .heap
        .get_own_prop(payload_oid, a_thunk)
        .and_then(|v| v.as_obj_id())
    else {
        return Ok(Value::UNDEFINED);
    };
    vm.module_state.active_stack.push(mod_id);
    let res = vm.call_closure(thunk_oid, Value::UNDEFINED, &[]);
    vm.module_state.active_stack.pop();
    res
}

fn inner_evaluate_module(
    vm: &mut Vm,
    mod_id: &str,
    tstate: &mut TarjanEvalState,
) -> Result<(), Value> {
    let (state, deps, body_thunk_oid, cycle_root) = {
        let rec = &vm.module_state.records[mod_id];
        (rec.state, rec.deps.clone(), rec.body_thunk_oid, rec.cycle_root.clone())
    };
    if let Some(root_id) = cycle_root {
        if let Some(root_rec) = vm.module_state.records.get(&root_id) {
            if root_rec.state == ModuleEvalState::Errored {
                return Err(get_cached_eval_error(vm, &root_id));
            }
        }
    }
    match state {
        ModuleEvalState::Evaluated => return Ok(()),
        ModuleEvalState::Evaluating => return Ok(()),
        ModuleEvalState::Errored => return Err(get_cached_eval_error(vm, mod_id)),
        ModuleEvalState::Linked => {}
    }

    let idx = tstate.next_index;
    tstate.next_index += 1;
    tstate.dfs_index.insert(mod_id.to_owned(), idx);
    tstate.dfs_ancestor.insert(mod_id.to_owned(), idx);
    tstate.stack.push(mod_id.to_owned());

    vm.module_state
        .records
        .get_mut(mod_id)
        .unwrap()
        .state = ModuleEvalState::Evaluating;

    let mut pending_dep_prom: Option<u32> = None;
    for dep_id in &deps {
        let dep_state = vm.module_state.records[dep_id].state;
        if dep_state == ModuleEvalState::Linked {
            inner_evaluate_module(vm, dep_id, tstate)?;
            if let Some(&dep_anc) = tstate.dfs_ancestor.get(dep_id) {
                let cur_anc = tstate.dfs_ancestor[mod_id];
                if dep_anc < cur_anc {
                    tstate.dfs_ancestor.insert(mod_id.to_owned(), dep_anc);
                }
            }
        } else if dep_state == ModuleEvalState::Evaluating {
            if let Some(&dep_idx) = tstate.dfs_index.get(dep_id) {
                let cur_anc = tstate.dfs_ancestor[mod_id];
                if dep_idx < cur_anc {
                    tstate.dfs_ancestor.insert(mod_id.to_owned(), dep_idx);
                }
            }
        } else if dep_state == ModuleEvalState::Errored {
            let err = get_cached_eval_error(vm, dep_id);
            record_eval_error(vm, mod_id, err);
            return Err(err);
        } else if let Some(root_id) = vm.module_state.records[dep_id].cycle_root.clone() {
            if vm.module_state.records.get(&root_id).is_some_and(|r| r.state == ModuleEvalState::Errored) {
                let err = get_cached_eval_error(vm, &root_id);
                record_eval_error(vm, mod_id, err);
                return Err(err);
            }
        }
        if let Some(dep_ep) = vm.module_state.records[dep_id].eval_promise_oid {
            let pid = vm.heap.objects[dep_ep as usize].extra;
            if vm.heap.promises[pid as usize].state == PromiseState::Pending {
                pending_dep_prom = Some(dep_ep);
            }
        }
    }

    let mut pending_async_prom_oid: Option<u32> = None;

    if let Some(dep_prom_oid) = pending_dep_prom {
        // Chain this module's execution onto the pending async dependency Promise!
        let (out_prom_oid, out_pid) = vm.alloc_pending_promise();
        vm.module_state.env_roots.push(out_prom_oid);
        if let Some(thunk_oid) = body_thunk_oid {
            let payload_oid = vm.heap.alloc_plain_obj();
            let a_mod = vm.interner.intern("\x01tla_mod");
            let a_thunk = vm.interner.intern("\x01tla_thunk");
            let mod_val = Value::from_str_id(vm.heap.alloc_str(mod_id));
            vm.heap.set_own_prop(payload_oid, a_mod, mod_val);
            vm.heap
                .set_own_prop(payload_oid, a_thunk, Value::from_obj_id(thunk_oid));
            let a_cont = vm.interner.intern("\x01tla_cont");
            let cont_nf = vm.heap.alloc_native_fn(a_cont, native_tla_dep_continue);
            let cont_bf = vm.heap.alloc_bound_fn(BoundFnData {
                target: cont_nf,
                bound_this: Value::from_obj_id(payload_oid),
                bound_args: Vec::new(),
            });
            vm.module_state
                .env_roots
                .extend_from_slice(&[payload_oid, cont_bf]);
            let dep_pid = vm.heap.objects[dep_prom_oid as usize].extra;
            vm.heap.promises[dep_pid as usize]
                .reactions
                .push(crate::heap::PromiseReaction {
                    on_fulfilled: Some(Value::from_obj_id(cont_bf)),
                    on_rejected: None,
                    target_promise: out_pid,
                });
        } else {
            let dep_pid = vm.heap.objects[dep_prom_oid as usize].extra;
            vm.heap.promises[dep_pid as usize]
                .reactions
                .push(crate::heap::PromiseReaction {
                    on_fulfilled: None,
                    on_rejected: None,
                    target_promise: out_pid,
                });
        }
        if let Some(rec) = vm.module_state.records.get_mut(mod_id) {
            rec.eval_promise_oid = Some(out_prom_oid);
        }
        pending_async_prom_oid = Some(out_prom_oid);
    } else if let Some(thunk_oid) = body_thunk_oid {
        vm.module_state.active_stack.push(mod_id.to_owned());
        let res = vm.call_closure(thunk_oid, Value::UNDEFINED, &[]);
        vm.module_state.active_stack.pop();
        let sync_err = match res {
            Err(err) => Some(err),
            Ok(ret_val) => {
                if let Some(prom_oid) = ret_val.as_obj_id() {
                    if vm.heap.objects[prom_oid as usize].kind == ObjKind::Promise {
                        let pid = vm.heap.objects[prom_oid as usize].extra;
                        let (p_state, p_res) = {
                            let pd = &vm.heap.promises[pid as usize];
                            (pd.state, pd.result)
                        };
                        match p_state {
                            PromiseState::Fulfilled => None,
                            PromiseState::Rejected => {
                                vm.mark_promise_handled_pid(pid);
                                Some(p_res)
                            }
                            PromiseState::Pending => {
                                vm.module_state.env_roots.push(prom_oid);
                                if let Some(rec) = vm.module_state.records.get_mut(mod_id) {
                                    rec.eval_promise_oid = Some(prom_oid);
                                }
                                pending_async_prom_oid = Some(prom_oid);
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };
        if let Some(err) = sync_err {
            // Propagate cycle_root for every module in this SCC so importing any cycle member rejects!
            let mut to_reject: Vec<u32> = Vec::new();
            while let Some(m) = tstate.stack.pop() {
                if let Some(rec) = vm.module_state.records.get_mut(&m) {
                    rec.cycle_root = Some(mod_id.to_owned());
                    if let Some(wait_oid) = rec.eval_waiter_oid.take() {
                        to_reject.push(wait_oid);
                    }
                }
                if m == mod_id {
                    break;
                }
            }
            record_eval_error(vm, mod_id, err);
            for wait_oid in to_reject {
                schedule_eval_waiter_settlement(vm, wait_oid, Err(err));
            }
            return Err(err);
        }
    }

    if tstate.dfs_ancestor[mod_id] == tstate.dfs_index[mod_id] {
        if let Some(prom_oid) = pending_async_prom_oid {
            let mut scc_mods: Vec<String> = Vec::new();
            while let Some(m) = tstate.stack.pop() {
                if let Some(rec) = vm.module_state.records.get_mut(&m) {
                    rec.cycle_root = Some(mod_id.to_owned());
                }
                let done = m == mod_id;
                scc_mods.push(m);
                if done {
                    break;
                }
            }
            attach_tla_scc_reactions(vm, prom_oid, mod_id, scc_mods);
        } else {
            // Complete SCC rooted at `mod_id` synchronously
            let mut completed_mods: Vec<String> = Vec::new();
            let mut to_settle: Vec<(u32, u32)> = Vec::new();
            while let Some(m) = tstate.stack.pop() {
                if let Some(rec) = vm.module_state.records.get_mut(&m) {
                    rec.state = ModuleEvalState::Evaluated;
                    rec.cycle_root = Some(mod_id.to_owned());
                    if let Some(wait_oid) = rec.eval_waiter_oid.take() {
                        to_settle.push((wait_oid, rec.ns_oid));
                    }
                }
                let done = m == mod_id;
                completed_mods.push(m);
                if done {
                    break;
                }
            }
            for m in &completed_mods {
                finalize_evaluated_module(vm, m);
            }
            for (wait_oid, ns_oid) in to_settle {
                schedule_eval_waiter_settlement(vm, wait_oid, Ok(Value::from_obj_id(ns_oid)));
            }
        }
    }
    Ok(())
}

// ---------- 1-Pass Module AST Mutation & Direct-Eval Scanner ----------

#[derive(Clone)]
struct ModuleMutationInfo {
    has_direct_eval: bool,
    mutated_in_deferred: FxHashSet<Atom>,
    mutated_anywhere: FxHashSet<Atom>,
    tdz_observable: FxHashSet<Atom>,
}

struct MutationScanner<'a> {
    local_env_names: &'a FxHashSet<Atom>,
    top_lex_decl_idx: &'a FxHashMap<Atom, usize>,
    eval_atom: Atom,
    scopes: Vec<FxHashSet<Atom>>,
    in_deferred: bool,
    cur_top_stmt_idx: usize,
    in_hoisted_top_fn: bool,
    has_direct_eval: bool,
    mutated_in_deferred: FxHashSet<Atom>,
    mutated_anywhere: FxHashSet<Atom>,
    tdz_observable: FxHashSet<Atom>,
}

fn scan_module_mutations(
    program: &Program,
    local_env_names: &FxHashSet<Atom>,
    top_lex_decl_idx: &FxHashMap<Atom, usize>,
    eval_atom: Atom,
) -> ModuleMutationInfo {
    let mut scanner = MutationScanner {
        local_env_names,
        top_lex_decl_idx,
        eval_atom,
        scopes: Vec::new(),
        in_deferred: false,
        cur_top_stmt_idx: 0,
        in_hoisted_top_fn: false,
        has_direct_eval: false,
        mutated_in_deferred: FxHashSet::default(),
        mutated_anywhere: FxHashSet::default(),
        tdz_observable: FxHashSet::default(),
    };
    for (stmt_idx, stmt) in program.body.iter().enumerate() {
        scanner.cur_top_stmt_idx = stmt_idx;
        scanner.scan_top_stmt(stmt);
    }
    ModuleMutationInfo {
        has_direct_eval: scanner.has_direct_eval,
        mutated_in_deferred: scanner.mutated_in_deferred,
        mutated_anywhere: scanner.mutated_anywhere,
        tdz_observable: scanner.tdz_observable,
    }
}

impl<'a> MutationScanner<'a> {
    #[inline]
    fn is_shadowed(&self, atom: Atom) -> bool {
        self.scopes.iter().any(|s| s.contains(&atom))
    }

    #[inline]
    fn record_ref(&mut self, atom: Atom) {
        if !self.is_shadowed(atom) {
            if let Some(&decl_idx) = self.top_lex_decl_idx.get(&atom) {
                if self.in_hoisted_top_fn || self.cur_top_stmt_idx <= decl_idx {
                    self.tdz_observable.insert(atom);
                }
            }
        }
    }

    #[inline]
    fn record_write(&mut self, atom: Atom) {
        self.record_ref(atom);
        if !self.is_shadowed(atom) && self.local_env_names.contains(&atom) {
            self.mutated_anywhere.insert(atom);
            if self.in_deferred {
                self.mutated_in_deferred.insert(atom);
            }
        }
    }

    fn scan_top_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Import(_) | StmtKind::ExportNamed(_) | StmtKind::ExportAll(_) => {}
            StmtKind::FnDecl(func) => {
                let prev = self.in_hoisted_top_fn;
                self.in_hoisted_top_fn = true;
                self.scan_function(func);
                self.in_hoisted_top_fn = prev;
            }
            StmtKind::ExportDecl(inner) => self.scan_top_stmt(inner),
            StmtKind::ExportDefault(kind) => match kind {
                ExportDefaultKind::FnDecl(func) => {
                    let prev = self.in_hoisted_top_fn;
                    self.in_hoisted_top_fn = true;
                    self.scan_function(func);
                    self.in_hoisted_top_fn = prev;
                }
                ExportDefaultKind::ClassDecl(cls) => self.scan_class(cls),
                ExportDefaultKind::Expr(expr) => self.scan_expr(expr),
            },
            _ => self.scan_stmt(stmt),
        }
    }

    fn scan_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Empty
            | StmtKind::Break(_)
            | StmtKind::Continue(_)
            | StmtKind::Import(_)
            | StmtKind::ExportNamed(_)
            | StmtKind::ExportAll(_) => {}
            StmtKind::Block(stmts) => {
                let block_lex = collect_block_lex_names(stmts);
                self.scopes.push(block_lex);
                for s in stmts {
                    self.scan_stmt(s);
                }
                self.scopes.pop();
            }
            StmtKind::Expr(e) => self.scan_expr(e),
            StmtKind::VarDecl { decls, .. } => {
                for d in decls {
                    self.scan_binding_pattern(&d.pattern);
                    if let Some(ref init) = d.init {
                        self.scan_expr(init);
                    }
                }
            }
            StmtKind::If { test, consequent, alternate } => {
                self.scan_expr(test);
                self.scan_stmt(consequent);
                if let Some(alt) = alternate {
                    self.scan_stmt(alt);
                }
            }
            StmtKind::While { test, body } => {
                self.scan_expr(test);
                self.scan_stmt(body);
            }
            StmtKind::DoWhile { body, test } => {
                self.scan_stmt(body);
                self.scan_expr(test);
            }
            StmtKind::For { init, test, update, body } => {
                let mut pushed = false;
                if let Some(init) = init {
                    match init {
                        ForInit::VarDecl(kind, decls) => {
                            if *kind != VarKind::Var {
                                let mut sc = FxHashSet::default();
                                for d in decls {
                                    let mut names = Vec::new();
                                    collect_binding_atoms(&d.pattern, &mut names);
                                    sc.extend(names);
                                }
                                self.scopes.push(sc);
                                pushed = true;
                            }
                            for d in decls {
                                self.scan_binding_pattern(&d.pattern);
                                if let Some(ref e) = d.init {
                                    self.scan_expr(e);
                                }
                            }
                        }
                        ForInit::Expr(e) => self.scan_expr(e),
                    }
                }
                if let Some(t) = test {
                    self.scan_expr(t);
                }
                if let Some(u) = update {
                    self.scan_expr(u);
                }
                self.scan_stmt(body);
                if pushed {
                    self.scopes.pop();
                }
            }
            StmtKind::ForIn { lhs, rhs, body } | StmtKind::ForOf { lhs, rhs, body, .. } => {
                let mut pushed = false;
                match lhs {
                    ForLhs::VarDecl(kind, pat) => {
                        if *kind != VarKind::Var {
                            let mut sc = FxHashSet::default();
                            let mut names = Vec::new();
                            collect_binding_atoms(pat, &mut names);
                            sc.extend(names);
                            self.scopes.push(sc);
                            pushed = true;
                        }
                        self.scan_binding_pattern(pat);
                    }
                    ForLhs::Target(e) => self.scan_assign_target(e),
                }
                self.scan_expr(rhs);
                self.scan_stmt(body);
                if pushed {
                    self.scopes.pop();
                }
            }
            StmtKind::Switch { discriminant, cases } => {
                self.scan_expr(discriminant);
                let mut switch_lex = FxHashSet::default();
                for c in cases {
                    switch_lex.extend(collect_block_lex_names(&c.consequent));
                }
                self.scopes.push(switch_lex);
                for c in cases {
                    if let Some(ref t) = c.test {
                        self.scan_expr(t);
                    }
                    for s in &c.consequent {
                        self.scan_stmt(s);
                    }
                }
                self.scopes.pop();
            }
            StmtKind::Return(opt) => {
                if let Some(e) = opt {
                    self.scan_expr(e);
                }
            }
            StmtKind::Throw(e) => self.scan_expr(e),
            StmtKind::Try { block, catch, finally } => {
                let blk_lex = collect_block_lex_names(block);
                self.scopes.push(blk_lex);
                for s in block {
                    self.scan_stmt(s);
                }
                self.scopes.pop();
                if let Some(c) = catch {
                    let mut sc = collect_block_lex_names(&c.body);
                    if let Some(ref p) = c.param {
                        let mut names = Vec::new();
                        collect_binding_atoms(p, &mut names);
                        sc.extend(names);
                    }
                    self.scopes.push(sc);
                    if let Some(ref p) = c.param {
                        self.scan_binding_pattern(p);
                    }
                    for s in &c.body {
                        self.scan_stmt(s);
                    }
                    self.scopes.pop();
                }
                if let Some(f) = finally {
                    let fin_lex = collect_block_lex_names(f);
                    self.scopes.push(fin_lex);
                    for s in f {
                        self.scan_stmt(s);
                    }
                    self.scopes.pop();
                }
            }
            StmtKind::Labeled { body, .. } => self.scan_stmt(body),
            StmtKind::With { obj, body } => {
                self.scan_expr(obj);
                self.scan_stmt(body);
            }
            StmtKind::FnDecl(func) => self.scan_function(func),
            StmtKind::ClassDecl(cls) => self.scan_class(cls),
            StmtKind::ExportDecl(inner) => self.scan_stmt(inner),
            StmtKind::ExportDefault(kind) => match kind {
                ExportDefaultKind::FnDecl(func) => self.scan_function(func),
                ExportDefaultKind::ClassDecl(cls) => self.scan_class(cls),
                ExportDefaultKind::Expr(expr) => self.scan_expr(expr),
            },
        }
    }

    fn scan_function(&mut self, func: &Function) {
        let prev_deferred = self.in_deferred;
        self.in_deferred = true;

        let mut param_scope = FxHashSet::default();
        for p in &func.params {
            let mut names = Vec::new();
            collect_binding_atoms(&p.pattern, &mut names);
            param_scope.extend(names);
        }
        self.scopes.push(param_scope);
        for p in &func.params {
            self.scan_binding_pattern(&p.pattern);
            if let Some(ref def) = p.default {
                self.scan_expr(def);
            }
        }

        let mut body_scope = collect_block_lex_names(&func.body);
        let mut body_vars = Vec::new();
        for s in &func.body {
            collect_module_hoisted_vars_stmt(s, &mut body_vars);
        }
        body_scope.extend(body_vars);
        self.scopes.push(body_scope);
        for s in &func.body {
            self.scan_stmt(s);
        }
        self.scopes.pop();
        self.scopes.pop();

        self.in_deferred = prev_deferred;
    }

    fn scan_class(&mut self, cls: &Class) {
        if let Some(ref sc) = cls.super_class {
            self.scan_expr(sc);
        }
        if let Some(ref ctor) = cls.constructor {
            self.scan_function(ctor);
        }
        for m in &cls.methods {
            self.scan_prop_key(&m.key);
            self.scan_function(&m.func);
        }
        let prev_deferred = self.in_deferred;
        for f in &cls.fields {
            self.scan_prop_key(&f.key);
            if let Some(ref init) = f.init {
                self.in_deferred = true;
                self.scan_expr(init);
                self.in_deferred = prev_deferred;
            }
        }
        for blk in &cls.static_blocks {
            self.in_deferred = true;
            let mut sc = collect_block_lex_names(blk);
            let mut vars = Vec::new();
            for s in blk {
                collect_module_hoisted_vars_stmt(s, &mut vars);
            }
            sc.extend(vars);
            self.scopes.push(sc);
            for s in blk {
                self.scan_stmt(s);
            }
            self.scopes.pop();
            self.in_deferred = prev_deferred;
        }
    }

    fn scan_binding_pattern(&mut self, pat: &BindingPattern) {
        match pat {
            BindingPattern::Ident(_, _) => {}
            BindingPattern::Array { elems, rest, .. } => {
                for opt in elems {
                    if let Some(be) = opt {
                        self.scan_binding_pattern(&be.pattern);
                        if let Some(ref def) = be.default {
                            self.scan_expr(def);
                        }
                    }
                }
                if let Some(r) = rest {
                    self.scan_binding_pattern(r);
                }
            }
            BindingPattern::Object { props, .. } => {
                for p in props {
                    self.scan_prop_key(&p.key);
                    self.scan_binding_pattern(&p.pattern);
                    if let Some(ref def) = p.default {
                        self.scan_expr(def);
                    }
                }
            }
        }
    }

    fn scan_prop_key(&mut self, key: &PropKey) {
        if let PropKey::Computed(e) = key {
            self.scan_expr(e);
        }
    }

    fn scan_assign_target(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(atom) => self.record_write(*atom),
            ExprKind::Paren(inner) => self.scan_assign_target(inner),
            ExprKind::Array(elems) => {
                for el in elems {
                    match el {
                        ArrayElem::Hole => {}
                        ArrayElem::Expr(e) => {
                            if let ExprKind::Assign { op: AssignOp::Assign, lhs, rhs } = &e.kind {
                                self.scan_assign_target(lhs);
                                self.scan_expr(rhs);
                            } else {
                                self.scan_assign_target(e);
                            }
                        }
                        ArrayElem::Spread(e, _) => self.scan_assign_target(e),
                    }
                }
            }
            ExprKind::Object(props) => {
                for p in props {
                    match p {
                        ObjProp::KeyValue { key, value, .. } => {
                            self.scan_prop_key(key);
                            if let ExprKind::Assign { op: AssignOp::Assign, lhs, rhs } = &value.kind
                            {
                                self.scan_assign_target(lhs);
                                self.scan_expr(rhs);
                            } else {
                                self.scan_assign_target(value);
                            }
                        }
                        ObjProp::CoverInit { key, default, .. } => {
                            self.record_write(*key);
                            self.scan_expr(default);
                        }
                        ObjProp::Method { key, func, .. } => {
                            self.scan_prop_key(key);
                            self.scan_function(func);
                        }
                        ObjProp::Spread(e, _) => self.scan_assign_target(e),
                    }
                }
            }
            _ => self.scan_expr(expr),
        }
    }

    fn scan_expr(&mut self, expr: &Expr) {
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
            | ExprKind::ImportMeta => {}
            ExprKind::Ident(atom) => self.record_ref(*atom),
            ExprKind::Paren(inner) => self.scan_expr(inner),
            ExprKind::Array(elems) => {
                for el in elems {
                    match el {
                        ArrayElem::Hole => {}
                        ArrayElem::Expr(e) | ArrayElem::Spread(e, _) => self.scan_expr(e),
                    }
                }
            }
            ExprKind::Object(props) => {
                for p in props {
                    match p {
                        ObjProp::KeyValue { key, value, .. } => {
                            self.scan_prop_key(key);
                            self.scan_expr(value);
                        }
                        ObjProp::CoverInit { key, default, .. } => {
                            self.record_ref(*key);
                            self.scan_expr(default);
                        }
                        ObjProp::Method { key, func, .. } => {
                            self.scan_prop_key(key);
                            self.scan_function(func);
                        }
                        ObjProp::Spread(e, _) => self.scan_expr(e),
                    }
                }
            }
            ExprKind::Template { exprs, .. } => {
                for e in exprs {
                    self.scan_expr(e);
                }
            }
            ExprKind::TemplateObject { .. } => {}
            ExprKind::FnExpr(f) | ExprKind::Arrow(f) => self.scan_function(f),
            ExprKind::ClassExpr(c) => self.scan_class(c),
            ExprKind::Unary { arg, .. } => self.scan_expr(arg),
            ExprKind::Update { arg, .. } => self.scan_assign_target(arg),
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Logical { lhs, rhs, .. } => {
                self.scan_expr(lhs);
                self.scan_expr(rhs);
            }
            ExprKind::Assign { lhs, rhs, .. } => {
                self.scan_assign_target(lhs);
                self.scan_expr(rhs);
            }
            ExprKind::Conditional { test, consequent, alternate } => {
                self.scan_expr(test);
                self.scan_expr(consequent);
                self.scan_expr(alternate);
            }
            ExprKind::Sequence(exprs) => {
                for e in exprs {
                    self.scan_expr(e);
                }
            }
            ExprKind::Member { object, .. } | ExprKind::PrivateMember { object, .. } => {
                self.scan_expr(object);
            }
            ExprKind::PrivateIn { rhs, .. } => self.scan_expr(rhs),
            ExprKind::Index { object, index, .. } => {
                self.scan_expr(object);
                self.scan_expr(index);
            }
            ExprKind::Call { callee, args, .. } => {
                if unwrap_ident(callee) == Some(self.eval_atom) {
                    self.has_direct_eval = true;
                }
                self.scan_expr(callee);
                for a in args {
                    match a {
                        CallArg::Expr(e) | CallArg::Spread(e) => self.scan_expr(e),
                    }
                }
            }
            ExprKind::New { callee, args } => {
                self.scan_expr(callee);
                for a in args {
                    match a {
                        CallArg::Expr(e) | CallArg::Spread(e) => self.scan_expr(e),
                    }
                }
            }
            ExprKind::Await(inner) => self.scan_expr(inner),
            ExprKind::Yield { arg, .. } => {
                if let Some(e) = arg {
                    self.scan_expr(e);
                }
            }
            ExprKind::DynamicImport { specifier, options, .. } => {
                self.scan_expr(specifier);
                if let Some(opts) = options {
                    self.scan_expr(opts);
                }
            }
        }
    }
}

// ---------- AST Lowering for Live Bindings, Hoisting, `import.meta`, and Dynamic `import()` ----------

struct AstLowerer<'a> {
    env_param: Atom,
    live_env_param: Atom,
    init_param: Atom,
    imp_param: Atom,
    meta_param: Atom,
    dyn_import_param: Atom,
    local_env_names: &'a FxHashSet<Atom>,
    live_env_names: &'a FxHashSet<Atom>,
    import_names: &'a FxHashSet<Atom>,
    scopes: Vec<FxHashSet<Atom>>,
    in_function: bool,
}

fn lower_module_program(
    program: Program,
    local_env_names: &FxHashSet<Atom>,
    live_env_names: &FxHashSet<Atom>,
    import_names: &FxHashSet<Atom>,
    interner: &mut Interner,
) -> Program {
    let env_param = interner.intern("\x01mod_env");
    let live_env_param = interner.intern("\x01mod_live");
    let init_param = interner.intern("\x01mod_init");
    let imp_param = interner.intern("\x01mod_imp");
    let meta_param = interner.intern("\x01mod_meta");
    let dyn_import_param = interner.intern("\x01mod_dyn_import");
    let default_slot = interner.intern("\x01default");

    let mut lowerer = AstLowerer {
        env_param,
        live_env_param,
        init_param,
        imp_param,
        meta_param,
        dyn_import_param,
        local_env_names,
        live_env_names,
        import_names,
        scopes: Vec::new(),
        in_function: false,
    };

    let mut factory_stmts: Vec<Stmt> = Vec::new();
    let mut hoisted_fn_inits: Vec<Stmt> = Vec::new();
    let mut body_stmts: Vec<Stmt> = Vec::new();

    // Pre-initialize all module-level hoisted `var`s to `undefined` in the Instantiate phase!
    let mut hoisted_vars: Vec<Atom> = Vec::new();
    for stmt in &program.body {
        collect_module_hoisted_vars_stmt(stmt, &mut hoisted_vars);
    }
    let mut seen_vars: FxHashSet<Atom> = FxHashSet::default();
    for var_atom in hoisted_vars {
        if seen_vars.insert(var_atom) {
            hoisted_fn_inits.push(make_member_assign_stmt(
                init_param,
                var_atom,
                Expr {
                    kind: ExprKind::Ident(atoms::UNDEFINED),
                    span: Span::default(),
                },
                Span::default(),
            ));
        }
    }

    for stmt in program.body {
        let span = stmt.span;
        match stmt.kind {
            StmtKind::Import(_) | StmtKind::ExportNamed(_) | StmtKind::ExportAll(_) => {}
            StmtKind::FnDecl(func) => {
                let name = func.name;
                let rewritten = lowerer.rewrite_function(func);
                factory_stmts.push(Stmt {
                    kind: StmtKind::FnDecl(rewritten),
                    span,
                });
                if let Some(fn_name) = name {
                    hoisted_fn_inits.push(make_member_assign_stmt(
                        init_param,
                        fn_name,
                        Expr {
                            kind: ExprKind::Ident(fn_name),
                            span,
                        },
                        span,
                    ));
                }
            }
            StmtKind::ClassDecl(cls) => {
                let name = cls.name;
                let rewritten = lowerer.rewrite_class(cls);
                if let Some(cls_name) = name {
                    body_stmts.push(make_member_assign_stmt(
                        init_param,
                        cls_name,
                        Expr {
                            kind: ExprKind::ClassExpr(Box::new(rewritten)),
                            span,
                        },
                        span,
                    ));
                } else {
                    body_stmts.push(Stmt {
                        kind: StmtKind::Expr(Expr {
                            kind: ExprKind::ClassExpr(Box::new(rewritten)),
                            span,
                        }),
                        span,
                    });
                }
            }
            StmtKind::VarDecl { kind: kind @ (VarKind::Using | VarKind::AwaitUsing), decls } => {
                let mut bound_names = Vec::new();
                for d in &decls {
                    collect_binding_atoms(&d.pattern, &mut bound_names);
                }
                let decls = decls
                    .into_iter()
                    .map(|d| VarDeclarator {
                        pattern: lowerer.rewrite_binding_pattern(d.pattern),
                        init: d.init.map(|e| lowerer.rewrite_expr(e, false)),
                        span: d.span,
                    })
                    .collect();
                body_stmts.push(Stmt {
                    kind: StmtKind::VarDecl { kind, decls },
                    span,
                });
                for name in bound_names {
                    body_stmts.push(make_member_assign_stmt(
                        init_param,
                        name,
                        Expr {
                            kind: ExprKind::Ident(name),
                            span,
                        },
                        span,
                    ));
                }
            }
            StmtKind::VarDecl { kind, decls } => {
                lowerer.lower_top_var_decl(kind, decls, span, &mut body_stmts);
            }
            StmtKind::ExportDecl(inner) => {
                let inner_span = inner.span;
                match inner.kind {
                    StmtKind::FnDecl(func) => {
                        let name = func.name;
                        let rewritten = lowerer.rewrite_function(func);
                        factory_stmts.push(Stmt {
                            kind: StmtKind::FnDecl(rewritten),
                            span: inner_span,
                        });
                        if let Some(fn_name) = name {
                            hoisted_fn_inits.push(make_member_assign_stmt(
                                init_param,
                                fn_name,
                                Expr {
                                    kind: ExprKind::Ident(fn_name),
                                    span: inner_span,
                                },
                                inner_span,
                            ));
                        }
                    }
                    StmtKind::ClassDecl(cls) => {
                        let name = cls.name;
                        let rewritten = lowerer.rewrite_class(cls);
                        if let Some(cls_name) = name {
                            body_stmts.push(make_member_assign_stmt(
                                init_param,
                                cls_name,
                                Expr {
                                    kind: ExprKind::ClassExpr(Box::new(rewritten)),
                                    span: inner_span,
                                },
                                inner_span,
                            ));
                        }
                    }
                    StmtKind::VarDecl { kind, decls } => {
                        lowerer.lower_top_var_decl(kind, decls, inner_span, &mut body_stmts);
                    }
                    other => {
                        let s = lowerer.rewrite_stmt(Stmt {
                            kind: other,
                            span: inner_span,
                        });
                        body_stmts.push(s);
                    }
                }
            }
            StmtKind::ExportDefault(kind) => match kind {
                ExportDefaultKind::FnDecl(func) => {
                    if let Some(fn_name) = func.name {
                        let rewritten = lowerer.rewrite_function(func);
                        factory_stmts.push(Stmt {
                            kind: StmtKind::FnDecl(rewritten),
                            span,
                        });
                        hoisted_fn_inits.push(make_member_assign_stmt(
                            init_param,
                            fn_name,
                            Expr {
                                kind: ExprKind::Ident(fn_name),
                                span,
                            },
                            span,
                        ));
                    } else {
                        let mut rewritten = lowerer.rewrite_function(func);
                        rewritten.name = Some(atoms::DEFAULT);
                        hoisted_fn_inits.push(make_member_assign_stmt(
                            init_param,
                            default_slot,
                            Expr {
                                kind: ExprKind::FnExpr(Box::new(rewritten)),
                                span,
                            },
                            span,
                        ));
                    }
                }
                ExportDefaultKind::ClassDecl(cls) => {
                    if let Some(cls_name) = cls.name {
                        let rewritten = lowerer.rewrite_class(cls);
                        body_stmts.push(make_member_assign_stmt(
                            init_param,
                            cls_name,
                            Expr {
                                kind: ExprKind::ClassExpr(Box::new(rewritten)),
                                span,
                            },
                            span,
                        ));
                    } else {
                        let mut rewritten = lowerer.rewrite_class(cls);
                        rewritten.name = Some(atoms::DEFAULT);
                        body_stmts.push(make_member_assign_stmt(
                            init_param,
                            default_slot,
                            Expr {
                                kind: ExprKind::ClassExpr(Box::new(rewritten)),
                                span,
                            },
                            span,
                        ));
                    }
                }
                ExportDefaultKind::Expr(expr) => {
                    let mut rewritten = lowerer.rewrite_expr(*expr, false);
                    infer_anon_name(&mut rewritten, atoms::DEFAULT);
                    body_stmts.push(make_member_assign_stmt(
                        init_param,
                        default_slot,
                        rewritten,
                        span,
                    ));
                }
            },
            other => {
                let s = lowerer.rewrite_stmt(Stmt { kind: other, span });
                body_stmts.push(s);
            }
        }
    }

    factory_stmts.extend(hoisted_fn_inits);
    let has_tla = stmts_have_top_level_await(&body_stmts);
    let body_span = match (body_stmts.first(), body_stmts.last()) {
        (Some(f), Some(l)) => f.span.merge(l.span),
        _ => Span::NONE,
    };
    let body_thunk = Expr {
        kind: ExprKind::FnExpr(Box::new(Function {
            name: None,
            params: Vec::new(),
            body: body_stmts,
            is_async: has_tla,
            is_generator: false,
            is_arrow: false,
            is_strict: true,
            span: body_span,
        })),
        span: Span::NONE,
    };
    factory_stmts.push(Stmt {
        kind: StmtKind::Return(Some(body_thunk)),
        span: Span::NONE,
    });

    let make_param = |atom: Atom| Param {
        pattern: BindingPattern::Ident(atom, Span::NONE),
        default: None,
        is_rest: false,
    };

    let factory_fn = Expr {
        kind: ExprKind::FnExpr(Box::new(Function {
            name: None,
            params: vec![
                make_param(env_param),
                make_param(live_env_param),
                make_param(init_param),
                make_param(imp_param),
                make_param(meta_param),
                make_param(dyn_import_param),
            ],
            body: factory_stmts,
            is_async: false,
            is_generator: false,
            is_arrow: false,
            is_strict: true,
            span: Span::NONE,
        })),
        span: Span::NONE,
    };

    Program {
        body: vec![Stmt {
            kind: StmtKind::Expr(factory_fn),
            span: Span::NONE,
        }],
        is_module: false,
        is_strict: true,
    }
}

fn stmts_have_top_level_await(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_has_top_level_await)
}

fn stmt_has_top_level_await(stmt: &Stmt) -> bool {
    match &stmt.kind {
        StmtKind::Expr(e) | StmtKind::Throw(e) => expr_has_top_level_await(e),
        StmtKind::Return(opt) => opt.as_ref().is_some_and(expr_has_top_level_await),
        StmtKind::VarDecl { kind, decls } => {
            *kind == VarKind::AwaitUsing
                || decls.iter().any(|d| {
                    pat_has_top_level_await(&d.pattern)
                        || d.init.as_ref().is_some_and(expr_has_top_level_await)
                })
        }
        StmtKind::Block(ss) => stmts_have_top_level_await(ss),
        StmtKind::If { test, consequent, alternate } => {
            expr_has_top_level_await(test)
                || stmt_has_top_level_await(consequent)
                || alternate.as_deref().is_some_and(stmt_has_top_level_await)
        }
        StmtKind::While { test, body } | StmtKind::DoWhile { body, test } => {
            expr_has_top_level_await(test) || stmt_has_top_level_await(body)
        }
        StmtKind::For { init, test, update, body } => {
            init.as_ref().is_some_and(|i| match i {
                ForInit::VarDecl(kind, decls) => {
                    *kind == VarKind::AwaitUsing
                        || decls.iter().any(|d| {
                            pat_has_top_level_await(&d.pattern)
                                || d.init.as_ref().is_some_and(expr_has_top_level_await)
                        })
                }
                ForInit::Expr(e) => expr_has_top_level_await(e),
            }) || test.as_ref().is_some_and(expr_has_top_level_await)
                || update.as_ref().is_some_and(expr_has_top_level_await)
                || stmt_has_top_level_await(body)
        }
        StmtKind::ForIn { lhs, rhs, body } => {
            for_lhs_has_top_level_await(lhs)
                || expr_has_top_level_await(rhs)
                || stmt_has_top_level_await(body)
        }
        StmtKind::ForOf { lhs, rhs, body, is_await } => {
            *is_await
                || for_lhs_has_top_level_await(lhs)
                || expr_has_top_level_await(rhs)
                || stmt_has_top_level_await(body)
        }
        StmtKind::Switch { discriminant, cases } => {
            expr_has_top_level_await(discriminant)
                || cases.iter().any(|c| {
                    c.test.as_ref().is_some_and(expr_has_top_level_await)
                        || stmts_have_top_level_await(&c.consequent)
                })
        }
        StmtKind::Try { block, catch, finally } => {
            stmts_have_top_level_await(block)
                || catch.as_ref().is_some_and(|h| {
                    h.param.as_ref().is_some_and(pat_has_top_level_await)
                        || stmts_have_top_level_await(&h.body)
                })
                || finally.as_deref().is_some_and(stmts_have_top_level_await)
        }
        StmtKind::Labeled { body, .. } => stmt_has_top_level_await(body),
        StmtKind::With { obj, body } => {
            expr_has_top_level_await(obj) || stmt_has_top_level_await(body)
        }
        StmtKind::ClassDecl(cls) => class_has_top_level_await(cls),
        StmtKind::ExportDefault(ed) => match ed {
            ExportDefaultKind::Expr(e) => expr_has_top_level_await(e),
            ExportDefaultKind::ClassDecl(c) => class_has_top_level_await(c),
            ExportDefaultKind::FnDecl(_) => false,
        },
        StmtKind::ExportDecl(inner) => stmt_has_top_level_await(inner),
        StmtKind::FnDecl(_)
        | StmtKind::Import(_)
        | StmtKind::ExportNamed(_)
        | StmtKind::ExportAll(_)
        | StmtKind::Break(_)
        | StmtKind::Continue(_)
        | StmtKind::Empty => false,
    }
}

fn for_lhs_has_top_level_await(lhs: &ForLhs) -> bool {
    match lhs {
        ForLhs::VarDecl(kind, pattern) => {
            *kind == VarKind::AwaitUsing || pat_has_top_level_await(pattern)
        }
        ForLhs::Target(e) => expr_has_top_level_await(e),
    }
}

fn pat_has_top_level_await(pat: &BindingPattern) -> bool {
    match pat {
        BindingPattern::Ident(_, _) => false,
        BindingPattern::Array { elems, rest, .. } => {
            elems.iter().any(|e| {
                e.as_ref().is_some_and(|be| {
                    pat_has_top_level_await(&be.pattern)
                        || be.default.as_ref().is_some_and(expr_has_top_level_await)
                })
            }) || rest.as_deref().is_some_and(pat_has_top_level_await)
        }
        BindingPattern::Object { props, .. } => props.iter().any(|p| {
            prop_key_has_top_level_await(&p.key)
                || pat_has_top_level_await(&p.pattern)
                || p.default.as_ref().is_some_and(expr_has_top_level_await)
        }),
    }
}

fn prop_key_has_top_level_await(key: &PropKey) -> bool {
    match key {
        PropKey::Computed(e) => expr_has_top_level_await(e),
        _ => false,
    }
}

fn class_has_top_level_await(cls: &Class) -> bool {
    cls.super_class.as_deref().is_some_and(expr_has_top_level_await)
        || cls.methods.iter().any(|m| prop_key_has_top_level_await(&m.key))
        || cls.fields.iter().any(|f| prop_key_has_top_level_await(&f.key))
}

fn call_arg_has_top_level_await(arg: &CallArg) -> bool {
    match arg {
        CallArg::Expr(e) | CallArg::Spread(e) => expr_has_top_level_await(e),
    }
}

fn expr_has_top_level_await(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Await(_) => true,
        ExprKind::FnExpr(_) | ExprKind::Arrow(_) => false,
        ExprKind::ClassExpr(c) => class_has_top_level_await(c),
        ExprKind::Paren(e) | ExprKind::Unary { arg: e, .. } | ExprKind::Update { arg: e, .. } => {
            expr_has_top_level_await(e)
        }
        ExprKind::Yield { arg, .. } => arg.as_deref().is_some_and(expr_has_top_level_await),
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Logical { lhs, rhs, .. }
        | ExprKind::Assign { lhs, rhs, .. } => {
            expr_has_top_level_await(lhs) || expr_has_top_level_await(rhs)
        }
        ExprKind::Conditional { test, consequent, alternate } => {
            expr_has_top_level_await(test)
                || expr_has_top_level_await(consequent)
                || expr_has_top_level_await(alternate)
        }
        ExprKind::Sequence(es) => es.iter().any(expr_has_top_level_await),
        ExprKind::Array(elems) => elems.iter().any(|e| match e {
            ArrayElem::Hole => false,
            ArrayElem::Expr(e) | ArrayElem::Spread(e, _) => expr_has_top_level_await(e),
        }),
        ExprKind::Object(props) => props.iter().any(|p| match p {
            ObjProp::KeyValue { key, value, .. } => {
                prop_key_has_top_level_await(key) || expr_has_top_level_await(value)
            }
            ObjProp::Method { key, .. } => prop_key_has_top_level_await(key),
            ObjProp::Spread(e, _) => expr_has_top_level_await(e),
            ObjProp::CoverInit { default, .. } => expr_has_top_level_await(default),
        }),
        ExprKind::Member { object, .. } | ExprKind::PrivateMember { object, .. } => {
            expr_has_top_level_await(object)
        }
        ExprKind::Index { object, index, .. } => {
            expr_has_top_level_await(object) || expr_has_top_level_await(index)
        }
        ExprKind::PrivateIn { rhs, .. } => expr_has_top_level_await(rhs),
        ExprKind::Call { callee, args, .. } | ExprKind::New { callee, args } => {
            expr_has_top_level_await(callee) || args.iter().any(call_arg_has_top_level_await)
        }
        ExprKind::Template { exprs, .. } => exprs.iter().any(expr_has_top_level_await),
        ExprKind::DynamicImport { specifier, options, .. } => {
            expr_has_top_level_await(specifier)
                || options.as_deref().is_some_and(expr_has_top_level_await)
        }
        ExprKind::TemplateObject { .. }
        | ExprKind::Null
        | ExprKind::Bool(_)
        | ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::BigInt(_)
        | ExprKind::Str(_)
        | ExprKind::RegExp { .. }
        | ExprKind::Ident(_)
        | ExprKind::This
        | ExprKind::Super
        | ExprKind::NewTarget
        | ExprKind::ImportMeta => false,
    }
}

fn make_member_expr(obj_atom: Atom, prop: Atom, span: Span) -> Expr {
    Expr {
        kind: ExprKind::Member {
            object: Box::new(Expr {
                kind: ExprKind::Ident(obj_atom),
                span,
            }),
            prop,
            optional: false,
        },
        span,
    }
}

fn make_member_assign_stmt(obj_atom: Atom, prop: Atom, rhs: Expr, span: Span) -> Stmt {
    Stmt {
        kind: StmtKind::Expr(Expr {
            kind: ExprKind::Assign {
                op: AssignOp::Assign,
                lhs: Box::new(make_member_expr(obj_atom, prop, span)),
                rhs: Box::new(rhs),
            },
            span,
        }),
        span,
    }
}

// Anonymous function/arrow/class name inference for lowered ESM binding assignments is handled
// cleanly in `kodra-bytecode`'s `compile_assign` via `compile_expr_with_name` (`name_override`
// only, avoiding bogus lexical self-bindings & `LoadSuperCtor(flags=2)` on anonymous `FnExpr`s).
fn infer_anon_name(_expr: &mut Expr, _name: Atom) {}

impl<'a> AstLowerer<'a> {
    fn is_shadowed(&self, atom: Atom) -> bool {
        self.scopes.iter().any(|s| s.contains(&atom))
    }

    fn resolve_binding_obj(&self, atom: Atom) -> Option<Atom> {
        if self.is_shadowed(atom) {
            return None;
        }
        if self.live_env_names.contains(&atom) {
            Some(self.live_env_param)
        } else if self.local_env_names.contains(&atom) {
            Some(self.env_param)
        } else if self.import_names.contains(&atom) {
            Some(self.imp_param)
        } else {
            None
        }
    }

    #[inline]
    fn assign_target_obj_for(&self, atom: Atom, use_init: bool) -> Atom {
        if use_init {
            self.init_param
        } else if self.live_env_names.contains(&atom) {
            self.live_env_param
        } else {
            self.env_param
        }
    }

    fn lower_top_var_decl(
        &mut self,
        kind: VarKind,
        decls: Vec<VarDeclarator>,
        span: Span,
        out: &mut Vec<Stmt>,
    ) {
        let use_init = kind != VarKind::Var;
        for d in decls {
            if kind == VarKind::Var && d.init.is_none() {
                // `var x;` without initializer must NOT overwrite an already-assigned `x`!
                continue;
            }
            let mut rhs = match d.init {
                Some(e) => self.rewrite_expr(e, false),
                None => Expr {
                    kind: ExprKind::Ident(atoms::UNDEFINED),
                    span: d.span,
                },
            };
            if let BindingPattern::Ident(name, _) = &d.pattern {
                infer_anon_name(&mut rhs, *name);
            }
            let lhs = self.pattern_to_assign_target(d.pattern, use_init);
            out.push(Stmt {
                kind: StmtKind::Expr(Expr {
                    kind: ExprKind::Assign {
                        op: AssignOp::Assign,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    span: d.span,
                }),
                span,
            });
        }
    }

    fn pattern_to_assign_target(&mut self, pat: BindingPattern, use_init: bool) -> Expr {
        match pat {
            BindingPattern::Ident(name, span) => {
                let target_obj = self.assign_target_obj_for(name, use_init);
                make_member_expr(target_obj, name, span)
            }
            BindingPattern::Array { elems, rest, span } => {
                let mut arr = Vec::with_capacity(elems.len() + usize::from(rest.is_some()));
                for elem in elems {
                    match elem {
                        None => arr.push(ArrayElem::Hole),
                        Some(be) => {
                            let mut target = self.pattern_to_assign_target(be.pattern, use_init);
                            if let Some(def) = be.default {
                                let def_rewritten = self.rewrite_expr(def, false);
                                let sp = target.span.merge(def_rewritten.span);
                                target = Expr {
                                    kind: ExprKind::Assign {
                                        op: AssignOp::Assign,
                                        lhs: Box::new(target),
                                        rhs: Box::new(def_rewritten),
                                    },
                                    span: sp,
                                };
                            }
                            arr.push(ArrayElem::Expr(target));
                        }
                    }
                }
                if let Some(r) = rest {
                    let r_expr = self.pattern_to_assign_target(*r, use_init);
                    arr.push(ArrayElem::Spread(r_expr, false));
                }
                Expr {
                    kind: ExprKind::Array(arr),
                    span,
                }
            }
            BindingPattern::Object { props, rest, span } => {
                let mut out_props = Vec::with_capacity(props.len() + usize::from(rest.is_some()));
                for p in props {
                    let key = self.rewrite_prop_key(p.key);
                    let mut val = self.pattern_to_assign_target(p.pattern, use_init);
                    if let Some(def) = p.default {
                        let def_rewritten = self.rewrite_expr(def, false);
                        let sp = val.span.merge(def_rewritten.span);
                        val = Expr {
                            kind: ExprKind::Assign {
                                op: AssignOp::Assign,
                                lhs: Box::new(val),
                                rhs: Box::new(def_rewritten),
                            },
                            span: sp,
                        };
                    }
                    out_props.push(ObjProp::KeyValue {
                        key,
                        value: val,
                        shorthand: false,
                    });
                }
                if let Some(r_atom) = rest {
                    let target_obj = self.assign_target_obj_for(r_atom, use_init);
                    out_props.push(ObjProp::Spread(
                        make_member_expr(target_obj, r_atom, span),
                        false,
                    ));
                }
                Expr {
                    kind: ExprKind::Object(out_props),
                    span,
                }
            }
        }
    }

    fn rewrite_stmt(&mut self, stmt: Stmt) -> Stmt {
        let span = stmt.span;
        let kind = match stmt.kind {
            StmtKind::Empty
            | StmtKind::Break(_)
            | StmtKind::Continue(_)
            | StmtKind::Import(_)
            | StmtKind::ExportNamed(_)
            | StmtKind::ExportAll(_) => stmt.kind,
            StmtKind::Block(stmts) => {
                let block_lex = collect_block_lex_names(&stmts);
                self.scopes.push(block_lex);
                let out = stmts.into_iter().map(|s| self.rewrite_stmt(s)).collect();
                self.scopes.pop();
                StmtKind::Block(out)
            }
            StmtKind::Expr(e) => StmtKind::Expr(self.rewrite_expr(e, false)),
            StmtKind::VarDecl { kind: VarKind::Var, decls } if !self.in_function => {
                let mut lowered = Vec::new();
                self.lower_top_var_decl(VarKind::Var, decls, span, &mut lowered);
                match lowered.len() {
                    0 => StmtKind::Empty,
                    1 => return lowered.pop().unwrap(),
                    _ => StmtKind::Block(lowered),
                }
            }
            StmtKind::VarDecl { kind, decls } => {
                let decls = decls
                    .into_iter()
                    .map(|d| VarDeclarator {
                        pattern: self.rewrite_binding_pattern(d.pattern),
                        init: d.init.map(|e| self.rewrite_expr(e, false)),
                        span: d.span,
                    })
                    .collect();
                StmtKind::VarDecl { kind, decls }
            }
            StmtKind::If { test, consequent, alternate } => StmtKind::If {
                test: self.rewrite_expr(test, false),
                consequent: Box::new(self.rewrite_stmt(*consequent)),
                alternate: alternate.map(|a| Box::new(self.rewrite_stmt(*a))),
            },
            StmtKind::While { test, body } => StmtKind::While {
                test: self.rewrite_expr(test, false),
                body: Box::new(self.rewrite_stmt(*body)),
            },
            StmtKind::DoWhile { body, test } => StmtKind::DoWhile {
                body: Box::new(self.rewrite_stmt(*body)),
                test: self.rewrite_expr(test, false),
            },
            StmtKind::For { init, test, update, body } => {
                let mut pushed = false;
                let init = match init {
                    Some(ForInit::VarDecl(VarKind::Var, decls)) if !self.in_function => {
                        let mut exprs = Vec::new();
                        for d in decls {
                            if let Some(init_expr) = d.init {
                                let rhs = self.rewrite_expr(init_expr, false);
                                let lhs = self.pattern_to_assign_target(d.pattern, false);
                                exprs.push(Expr {
                                    kind: ExprKind::Assign {
                                        op: AssignOp::Assign,
                                        lhs: Box::new(lhs),
                                        rhs: Box::new(rhs),
                                    },
                                    span: d.span,
                                });
                            }
                        }
                        if exprs.is_empty() {
                            None
                        } else if exprs.len() == 1 {
                            Some(ForInit::Expr(exprs.pop().unwrap()))
                        } else {
                            Some(ForInit::Expr(Expr {
                                kind: ExprKind::Sequence(exprs),
                                span,
                            }))
                        }
                    }
                    Some(ForInit::VarDecl(kind, decls)) => {
                        if kind != VarKind::Var {
                            let mut sc = FxHashSet::default();
                            for d in &decls {
                                let mut names = Vec::new();
                                collect_binding_atoms(&d.pattern, &mut names);
                                sc.extend(names);
                            }
                            self.scopes.push(sc);
                            pushed = true;
                        }
                        let decls = decls
                            .into_iter()
                            .map(|d| VarDeclarator {
                                pattern: self.rewrite_binding_pattern(d.pattern),
                                init: d.init.map(|e| self.rewrite_expr(e, false)),
                                span: d.span,
                            })
                            .collect();
                        Some(ForInit::VarDecl(kind, decls))
                    }
                    Some(ForInit::Expr(e)) => Some(ForInit::Expr(self.rewrite_expr(e, false))),
                    None => None,
                };
                let test = test.map(|e| self.rewrite_expr(e, false));
                let update = update.map(|e| self.rewrite_expr(e, false));
                let body = Box::new(self.rewrite_stmt(*body));
                if pushed {
                    self.scopes.pop();
                }
                StmtKind::For { init, test, update, body }
            }
            StmtKind::ForIn { lhs, rhs, body } => {
                let (lhs, rhs, body) = self.rewrite_for_iter(lhs, rhs, *body);
                StmtKind::ForIn { lhs, rhs, body: Box::new(body) }
            }
            StmtKind::ForOf { lhs, rhs, body, is_await } => {
                let (lhs, rhs, body) = self.rewrite_for_iter(lhs, rhs, *body);
                StmtKind::ForOf {
                    lhs,
                    rhs,
                    body: Box::new(body),
                    is_await,
                }
            }
            StmtKind::Switch { discriminant, cases } => {
                let discriminant = self.rewrite_expr(discriminant, false);
                let mut switch_lex = FxHashSet::default();
                for c in &cases {
                    switch_lex.extend(collect_block_lex_names(&c.consequent));
                }
                self.scopes.push(switch_lex);
                let cases = cases
                    .into_iter()
                    .map(|c| SwitchCase {
                        test: c.test.map(|t| self.rewrite_expr(t, false)),
                        consequent: c
                            .consequent
                            .into_iter()
                            .map(|s| self.rewrite_stmt(s))
                            .collect(),
                    })
                    .collect();
                self.scopes.pop();
                StmtKind::Switch { discriminant, cases }
            }
            StmtKind::Return(opt) => StmtKind::Return(opt.map(|e| self.rewrite_expr(e, false))),
            StmtKind::Throw(e) => StmtKind::Throw(self.rewrite_expr(e, false)),
            StmtKind::Try { block, catch, finally } => {
                let blk_lex = collect_block_lex_names(&block);
                self.scopes.push(blk_lex);
                let block = block.into_iter().map(|s| self.rewrite_stmt(s)).collect();
                self.scopes.pop();

                let catch = catch.map(|c| {
                    let mut sc = collect_block_lex_names(&c.body);
                    if let Some(ref p) = c.param {
                        let mut names = Vec::new();
                        collect_binding_atoms(p, &mut names);
                        sc.extend(names);
                    }
                    self.scopes.push(sc);
                    let param = c.param.map(|p| self.rewrite_binding_pattern(p));
                    let body = c.body.into_iter().map(|s| self.rewrite_stmt(s)).collect();
                    self.scopes.pop();
                    CatchClause { param, body }
                });

                let finally = finally.map(|f| {
                    let fin_lex = collect_block_lex_names(&f);
                    self.scopes.push(fin_lex);
                    let out = f.into_iter().map(|s| self.rewrite_stmt(s)).collect();
                    self.scopes.pop();
                    out
                });

                StmtKind::Try { block, catch, finally }
            }
            StmtKind::Labeled { label, body } => StmtKind::Labeled {
                label,
                body: Box::new(self.rewrite_stmt(*body)),
            },
            StmtKind::With { obj, body } => StmtKind::With {
                obj: self.rewrite_expr(obj, false),
                body: Box::new(self.rewrite_stmt(*body)),
            },
            StmtKind::FnDecl(func) => StmtKind::FnDecl(self.rewrite_function(func)),
            StmtKind::ClassDecl(cls) => StmtKind::ClassDecl(self.rewrite_class(cls)),
            StmtKind::ExportDecl(inner) => StmtKind::ExportDecl(Box::new(self.rewrite_stmt(*inner))),
            StmtKind::ExportDefault(kind) => StmtKind::ExportDefault(kind),
        };
        Stmt { kind, span }
    }

    fn rewrite_for_iter(&mut self, lhs: ForLhs, rhs: Expr, body: Stmt) -> (ForLhs, Expr, Stmt) {
        match lhs {
            ForLhs::VarDecl(VarKind::Var, pat) if !self.in_function => {
                let target = self.pattern_to_assign_target(pat, false);
                let rhs = self.rewrite_expr(rhs, false);
                let body = self.rewrite_stmt(body);
                (ForLhs::Target(target), rhs, body)
            }
            ForLhs::VarDecl(kind, pat) => {
                let pushed = kind != VarKind::Var;
                if pushed {
                    let mut sc = FxHashSet::default();
                    let mut names = Vec::new();
                    collect_binding_atoms(&pat, &mut names);
                    sc.extend(names);
                    self.scopes.push(sc);
                }
                let pat = self.rewrite_binding_pattern(pat);
                let rhs = self.rewrite_expr(rhs, false);
                let body = self.rewrite_stmt(body);
                if pushed {
                    self.scopes.pop();
                }
                (ForLhs::VarDecl(kind, pat), rhs, body)
            }
            ForLhs::Target(e) => {
                let target = self.rewrite_expr(e, true);
                let rhs = self.rewrite_expr(rhs, false);
                let body = self.rewrite_stmt(body);
                (ForLhs::Target(target), rhs, body)
            }
        }
    }

    fn rewrite_function(&mut self, func: Function) -> Function {
        let prev_in_fn = self.in_function;
        self.in_function = true;

        // Parameter scope (visible to parameter defaults, BEFORE body lexical/var bindings)
        let mut param_scope = FxHashSet::default();
        for p in &func.params {
            let mut names = Vec::new();
            collect_binding_atoms(&p.pattern, &mut names);
            param_scope.extend(names);
        }
        self.scopes.push(param_scope);
        let params = func
            .params
            .into_iter()
            .map(|p| Param {
                pattern: self.rewrite_binding_pattern(p.pattern),
                default: p.default.map(|e| self.rewrite_expr(e, false)),
                is_rest: p.is_rest,
            })
            .collect();

        // Body scope (hoisted `var` + top-level `let`/`const`/`class`/`function` inside function body)
        let mut body_scope = collect_block_lex_names(&func.body);
        let mut body_vars = Vec::new();
        for s in &func.body {
            collect_module_hoisted_vars_stmt(s, &mut body_vars);
        }
        body_scope.extend(body_vars);
        self.scopes.push(body_scope);
        let body = func.body.into_iter().map(|s| self.rewrite_stmt(s)).collect();
        self.scopes.pop();
        self.scopes.pop();

        self.in_function = prev_in_fn;
        Function {
            name: func.name,
            params,
            body,
            is_async: func.is_async,
            is_generator: func.is_generator,
            is_arrow: func.is_arrow,
            is_strict: func.is_strict,
            span: func.span,
        }
    }

    fn rewrite_class(&mut self, cls: Class) -> Class {
        let super_class = cls
            .super_class
            .map(|sc| Box::new(self.rewrite_expr(*sc, false)));
        let constructor = cls.constructor.map(|c| self.rewrite_function(c));
        let methods = cls
            .methods
            .into_iter()
            .map(|m| ClassMethod {
                key: self.rewrite_prop_key(m.key),
                func: self.rewrite_function(m.func),
                is_static: m.is_static,
                kind: m.kind,
            })
            .collect();
        let prev_in_fn = self.in_function;
        let fields = cls
            .fields
            .into_iter()
            .map(|f| {
                let key = self.rewrite_prop_key(f.key);
                self.in_function = true;
                let init = f.init.map(|e| self.rewrite_expr(e, false));
                self.in_function = prev_in_fn;
                ClassField {
                    key,
                    init,
                    is_static: f.is_static,
                }
            })
            .collect();
        let static_blocks = cls
            .static_blocks
            .into_iter()
            .map(|blk| {
                self.in_function = true;
                let mut sc = collect_block_lex_names(&blk);
                let mut vars = Vec::new();
                for s in &blk {
                    collect_module_hoisted_vars_stmt(s, &mut vars);
                }
                sc.extend(vars);
                self.scopes.push(sc);
                let out = blk.into_iter().map(|s| self.rewrite_stmt(s)).collect();
                self.scopes.pop();
                self.in_function = prev_in_fn;
                out
            })
            .collect();
        Class {
            name: cls.name,
            super_class,
            constructor,
            methods,
            fields,
            static_blocks,
            elements_order: cls.elements_order,
            span: cls.span,
        }
    }

    fn rewrite_binding_pattern(&mut self, pat: BindingPattern) -> BindingPattern {
        match pat {
            BindingPattern::Ident(a, sp) => BindingPattern::Ident(a, sp),
            BindingPattern::Array { elems, rest, span } => BindingPattern::Array {
                elems: elems
                    .into_iter()
                    .map(|opt| {
                        opt.map(|be| BindingElem {
                            pattern: self.rewrite_binding_pattern(be.pattern),
                            default: be.default.map(|e| self.rewrite_expr(e, false)),
                        })
                    })
                    .collect(),
                rest: rest.map(|r| Box::new(self.rewrite_binding_pattern(*r))),
                span,
            },
            BindingPattern::Object { props, rest, span } => BindingPattern::Object {
                props: props
                    .into_iter()
                    .map(|p| BindingProp {
                        key: self.rewrite_prop_key(p.key),
                        pattern: self.rewrite_binding_pattern(p.pattern),
                        default: p.default.map(|e| self.rewrite_expr(e, false)),
                    })
                    .collect(),
                rest,
                span,
            },
        }
    }

    fn rewrite_prop_key(&mut self, key: PropKey) -> PropKey {
        match key {
            PropKey::Computed(e) => PropKey::Computed(Box::new(self.rewrite_expr(*e, false))),
            other => other,
        }
    }

    fn rewrite_expr(&mut self, expr: Expr, in_assign_target: bool) -> Expr {
        let span = expr.span;
        let kind = match expr.kind {
            ExprKind::Null
            | ExprKind::Bool(_)
            | ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::BigInt(_)
            | ExprKind::Str(_)
            | ExprKind::RegExp { .. }
            | ExprKind::This
            | ExprKind::Super
            | ExprKind::NewTarget => expr.kind,
            ExprKind::ImportMeta => ExprKind::Ident(self.meta_param),
            ExprKind::DynamicImport { specifier, options, phase } => {
                let phase_num = match phase {
                    ImportPhase::Eval => 0,
                    ImportPhase::Source => 1,
                    ImportPhase::Defer => 2,
                };
                let mut args = vec![CallArg::Expr(self.rewrite_expr(*specifier, false))];
                if let Some(opts) = options {
                    args.push(CallArg::Expr(self.rewrite_expr(*opts, false)));
                } else if phase_num != 0 {
                    args.push(CallArg::Expr(Expr {
                        kind: ExprKind::Ident(atoms::UNDEFINED),
                        span,
                    }));
                }
                if phase_num != 0 {
                    args.push(CallArg::Expr(Expr {
                        kind: ExprKind::Int(phase_num),
                        span,
                    }));
                }
                ExprKind::Call {
                    callee: Box::new(Expr {
                        kind: ExprKind::Ident(self.dyn_import_param),
                        span,
                    }),
                    args,
                    optional: false,
                }
            }
            ExprKind::Ident(atom) => {
                if let Some(obj) = self.resolve_binding_obj(atom) {
                    return make_member_expr(obj, atom, span);
                }
                ExprKind::Ident(atom)
            }
            ExprKind::Paren(inner) => {
                ExprKind::Paren(Box::new(self.rewrite_expr(*inner, in_assign_target)))
            }
            ExprKind::Array(elems) => ExprKind::Array(
                elems
                    .into_iter()
                    .map(|el| match el {
                        ArrayElem::Hole => ArrayElem::Hole,
                        ArrayElem::Expr(e) => {
                            if in_assign_target {
                                if let Expr {
                                    kind: ExprKind::Assign { op: AssignOp::Assign, lhs, rhs },
                                    span: esp,
                                } = e
                                {
                                    ArrayElem::Expr(Expr {
                                        kind: ExprKind::Assign {
                                            op: AssignOp::Assign,
                                            lhs: Box::new(self.rewrite_expr(*lhs, true)),
                                            rhs: Box::new(self.rewrite_expr(*rhs, false)),
                                        },
                                        span: esp,
                                    })
                                } else {
                                    ArrayElem::Expr(self.rewrite_expr(e, true))
                                }
                            } else {
                                ArrayElem::Expr(self.rewrite_expr(e, false))
                            }
                        }
                        ArrayElem::Spread(e, hc) => {
                            ArrayElem::Spread(self.rewrite_expr(e, in_assign_target), hc)
                        }
                    })
                    .collect(),
            ),
            ExprKind::Object(props) => ExprKind::Object(
                props
                    .into_iter()
                    .map(|p| match p {
                        ObjProp::KeyValue { key, value, shorthand } => {
                            let key = self.rewrite_prop_key(key);
                            let value = if in_assign_target {
                                if let Expr {
                                    kind: ExprKind::Assign { op: AssignOp::Assign, lhs, rhs },
                                    span: esp,
                                } = value
                                {
                                    Expr {
                                        kind: ExprKind::Assign {
                                            op: AssignOp::Assign,
                                            lhs: Box::new(self.rewrite_expr(*lhs, true)),
                                            rhs: Box::new(self.rewrite_expr(*rhs, false)),
                                        },
                                        span: esp,
                                    }
                                } else {
                                    self.rewrite_expr(value, true)
                                }
                            } else {
                                self.rewrite_expr(value, false)
                            };
                            let still_shorthand = shorthand && matches!(value.kind, ExprKind::Ident(_));
                            ObjProp::KeyValue {
                                key,
                                value,
                                shorthand: still_shorthand,
                            }
                        }
                        ObjProp::CoverInit { key, default, span: csp } => {
                            let def_rewritten = self.rewrite_expr(default, false);
                            if in_assign_target {
                                if let Some(obj) = self.resolve_binding_obj(key) {
                                    ObjProp::KeyValue {
                                        key: PropKey::Ident(key),
                                        value: Expr {
                                            kind: ExprKind::Assign {
                                                op: AssignOp::Assign,
                                                lhs: Box::new(make_member_expr(obj, key, csp)),
                                                rhs: Box::new(def_rewritten),
                                            },
                                            span: csp,
                                        },
                                        shorthand: false,
                                    }
                                } else {
                                    ObjProp::CoverInit {
                                        key,
                                        default: def_rewritten,
                                        span: csp,
                                    }
                                }
                            } else {
                                ObjProp::CoverInit {
                                    key,
                                    default: def_rewritten,
                                    span: csp,
                                }
                            }
                        }
                        ObjProp::Method { key, func, kind } => ObjProp::Method {
                            key: self.rewrite_prop_key(key),
                            func: self.rewrite_function(func),
                            kind,
                        },
                        ObjProp::Spread(e, hc) => {
                            ObjProp::Spread(self.rewrite_expr(e, in_assign_target), hc)
                        }
                    })
                    .collect(),
            ),
            ExprKind::Template { quasis, exprs } => ExprKind::Template {
                quasis,
                exprs: exprs
                    .into_iter()
                    .map(|e| self.rewrite_expr(e, false))
                    .collect(),
            },
            ExprKind::TemplateObject { cooked, raw } => ExprKind::TemplateObject { cooked, raw },
            ExprKind::FnExpr(f) => ExprKind::FnExpr(Box::new(self.rewrite_function(*f))),
            ExprKind::Arrow(f) => ExprKind::Arrow(Box::new(self.rewrite_function(*f))),
            ExprKind::ClassExpr(c) => ExprKind::ClassExpr(Box::new(self.rewrite_class(*c))),
            ExprKind::Unary { op, arg } => ExprKind::Unary {
                op,
                arg: Box::new(self.rewrite_expr(*arg, false)),
            },
            ExprKind::Update { op, prefix, arg } => ExprKind::Update {
                op,
                prefix,
                arg: Box::new(self.rewrite_expr(*arg, false)),
            },
            ExprKind::Binary { op, lhs, rhs } => ExprKind::Binary {
                op,
                lhs: Box::new(self.rewrite_expr(*lhs, false)),
                rhs: Box::new(self.rewrite_expr(*rhs, false)),
            },
            ExprKind::Logical { op, lhs, rhs } => ExprKind::Logical {
                op,
                lhs: Box::new(self.rewrite_expr(*lhs, false)),
                rhs: Box::new(self.rewrite_expr(*rhs, false)),
            },
            ExprKind::Assign { op, lhs, rhs } => {
                let inferred_atom = if op == AssignOp::Assign {
                    if let ExprKind::Ident(a) = lhs.kind {
                        Some(a)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let lhs = self.rewrite_expr(*lhs, op == AssignOp::Assign);
                let mut rhs = self.rewrite_expr(*rhs, false);
                if let Some(a) = inferred_atom {
                    infer_anon_name(&mut rhs, a);
                }
                ExprKind::Assign {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                }
            }
            ExprKind::Conditional { test, consequent, alternate } => ExprKind::Conditional {
                test: Box::new(self.rewrite_expr(*test, false)),
                consequent: Box::new(self.rewrite_expr(*consequent, false)),
                alternate: Box::new(self.rewrite_expr(*alternate, false)),
            },
            ExprKind::Sequence(exprs) => ExprKind::Sequence(
                exprs
                    .into_iter()
                    .map(|e| self.rewrite_expr(e, false))
                    .collect(),
            ),
            ExprKind::Member { object, prop, optional } => ExprKind::Member {
                object: Box::new(self.rewrite_expr(*object, false)),
                prop,
                optional,
            },
            ExprKind::PrivateMember { object, prop, optional } => ExprKind::PrivateMember {
                object: Box::new(self.rewrite_expr(*object, false)),
                prop,
                optional,
            },
            ExprKind::PrivateIn { prop, rhs } => ExprKind::PrivateIn {
                prop,
                rhs: Box::new(self.rewrite_expr(*rhs, false)),
            },
            ExprKind::Index { object, index, optional } => ExprKind::Index {
                object: Box::new(self.rewrite_expr(*object, false)),
                index: Box::new(self.rewrite_expr(*index, false)),
                optional,
            },
            ExprKind::Call { callee, args, optional } => {
                // Direct call to a module-level or imported identifier MUST pass `this = undefined`,
                // never `__mod_env` or `__mod_imp`! Wrap rewritten Member callee as `(0, obj.prop)(...)`.
                let was_bare_ident = unwrap_ident(&callee).is_some();
                let mut callee = self.rewrite_expr(*callee, false);
                if was_bare_ident && matches!(callee.kind, ExprKind::Member { .. }) {
                    let csp = callee.span;
                    callee = Expr {
                        kind: ExprKind::Sequence(vec![
                            Expr { kind: ExprKind::Int(0), span: csp },
                            callee,
                        ]),
                        span: csp,
                    };
                }
                let args = args
                    .into_iter()
                    .map(|a| match a {
                        CallArg::Expr(e) => CallArg::Expr(self.rewrite_expr(e, false)),
                        CallArg::Spread(e) => CallArg::Spread(self.rewrite_expr(e, false)),
                    })
                    .collect();
                ExprKind::Call {
                    callee: Box::new(callee),
                    args,
                    optional,
                }
            }
            ExprKind::New { callee, args } => ExprKind::New {
                callee: Box::new(self.rewrite_expr(*callee, false)),
                args: args
                    .into_iter()
                    .map(|a| match a {
                        CallArg::Expr(e) => CallArg::Expr(self.rewrite_expr(e, false)),
                        CallArg::Spread(e) => CallArg::Spread(self.rewrite_expr(e, false)),
                    })
                    .collect(),
            },
            ExprKind::Await(inner) => ExprKind::Await(Box::new(self.rewrite_expr(*inner, false))),
            ExprKind::Yield { arg, delegate } => ExprKind::Yield {
                arg: arg.map(|e| Box::new(self.rewrite_expr(*e, false))),
                delegate,
            },
        };
        Expr { kind, span }
    }
}

fn unwrap_ident(expr: &Expr) -> Option<Atom> {
    let mut cur = expr;
    while let ExprKind::Paren(inner) = &cur.kind {
        cur = inner;
    }
    if let ExprKind::Ident(a) = cur.kind {
        Some(a)
    } else {
        None
    }
}

fn collect_binding_atoms(pat: &BindingPattern, out: &mut Vec<Atom>) {
    match pat {
        BindingPattern::Ident(a, _) => out.push(*a),
        BindingPattern::Array { elems, rest, .. } => {
            for e in elems.iter().flatten() {
                collect_binding_atoms(&e.pattern, out);
            }
            if let Some(r) = rest {
                collect_binding_atoms(r, out);
            }
        }
        BindingPattern::Object { props, rest, .. } => {
            for p in props {
                collect_binding_atoms(&p.pattern, out);
            }
            if let Some(r) = rest {
                out.push(*r);
            }
        }
    }
}

fn collect_block_lex_names(stmts: &[Stmt]) -> FxHashSet<Atom> {
    let mut out = FxHashSet::default();
    for s in stmts {
        match &s.kind {
            StmtKind::VarDecl {
                kind: VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing,
                decls,
            } => {
                for d in decls {
                    let mut names = Vec::new();
                    collect_binding_atoms(&d.pattern, &mut names);
                    out.extend(names);
                }
            }
            StmtKind::FnDecl(f) => {
                if let Some(n) = f.name {
                    out.insert(n);
                }
            }
            StmtKind::ClassDecl(c) => {
                if let Some(n) = c.name {
                    out.insert(n);
                }
            }
            _ => {}
        }
    }
    out
}

fn collect_module_hoisted_vars_stmt(stmt: &Stmt, out: &mut Vec<Atom>) {
    match &stmt.kind {
        StmtKind::VarDecl { kind: VarKind::Var, decls } => {
            for d in decls {
                collect_binding_atoms(&d.pattern, out);
            }
        }
        StmtKind::ExportDecl(inner) => collect_module_hoisted_vars_stmt(inner, out),
        StmtKind::Block(ss) => {
            for s in ss {
                collect_module_hoisted_vars_stmt(s, out);
            }
        }
        StmtKind::If { consequent, alternate, .. } => {
            collect_module_hoisted_vars_stmt(consequent, out);
            if let Some(alt) = alternate {
                collect_module_hoisted_vars_stmt(alt, out);
            }
        }
        StmtKind::While { body, .. }
        | StmtKind::DoWhile { body, .. }
        | StmtKind::With { body, .. }
        | StmtKind::Labeled { body, .. } => {
            collect_module_hoisted_vars_stmt(body, out);
        }
        StmtKind::For { init, body, .. } => {
            if let Some(ForInit::VarDecl(VarKind::Var, decls)) = init {
                for d in decls {
                    collect_binding_atoms(&d.pattern, out);
                }
            }
            collect_module_hoisted_vars_stmt(body, out);
        }
        StmtKind::ForIn { lhs, body, .. } | StmtKind::ForOf { lhs, body, .. } => {
            if let ForLhs::VarDecl(VarKind::Var, pat) = lhs {
                collect_binding_atoms(pat, out);
            }
            collect_module_hoisted_vars_stmt(body, out);
        }
        StmtKind::Switch { cases, .. } => {
            for c in cases {
                for s in &c.consequent {
                    collect_module_hoisted_vars_stmt(s, out);
                }
            }
        }
        StmtKind::Try { block, catch, finally } => {
            for s in block {
                collect_module_hoisted_vars_stmt(s, out);
            }
            if let Some(c) = catch {
                for s in &c.body {
                    collect_module_hoisted_vars_stmt(s, out);
                }
            }
            if let Some(f) = finally {
                for s in f {
                    collect_module_hoisted_vars_stmt(s, out);
                }
            }
        }
        _ => {}
    }
}

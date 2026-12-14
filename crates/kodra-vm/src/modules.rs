//! ES Modules (`import`, `export`, live bindings, circular graphs, `import.meta`, dynamic `import()`).

use crate::value::Value;
use crate::vm::{RuntimeError, Vm};
use kodra_ast::Atom;
use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};

/// Pluggable host module resolver & source loader (filesystem for CLI/Test262, in-memory for Convex W1).
pub trait ModuleLoader {
    fn resolve(&self, specifier: &str, referrer: Option<&str>) -> Result<String, String>;
    fn load(&self, resolved_id: &str) -> Result<String, String>;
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
        let canonical = candidate.canonicalize().unwrap_or(candidate);
        Ok(canonical.to_string_lossy().into_owned())
    }

    fn load(&self, resolved_id: &str) -> Result<String, String> {
        std::fs::read_to_string(resolved_id).map_err(|e| format!("Cannot load module '{resolved_id}': {e}"))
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
    fn resolve(&self, specifier: &str, _referrer: Option<&str>) -> Result<String, String> {
        if self.modules.contains_key(specifier) {
            return Ok(specifier.to_owned());
        }
        let stripped = specifier.strip_prefix("./").unwrap_or(specifier);
        if self.modules.contains_key(stripped) {
            return Ok(stripped.to_owned());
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
    /// Extra GC-rooted module environment objects.
    pub env_roots: Vec<u32>,
}

impl ModuleState {
    pub fn gc_root_objects(&self) -> impl Iterator<Item = u32> + '_ {
        self.cache
            .values()
            .copied()
            .chain(self.meta_cache.values().copied())
            .chain(self.env_roots.iter().copied())
    }
}

pub(crate) fn dynamic_import(vm: &mut Vm, _specifier: Value) -> Result<Value, Value> {
    let err = vm.throw_type_error("Dynamic import() not yet implemented");
    Ok(crate::builtins::make_rejected_promise(vm, err))
}

pub(crate) fn load_import_meta(vm: &mut Vm) -> Value {
    let obj = vm.heap.alloc_obj(vm.heap.plain_root_shape, crate::heap::ObjKind::Plain, crate::heap::NO_EXTRA);
    Value::from_obj_id(obj)
}

pub(crate) fn module_ns_get(vm: &mut Vm, ns_oid: u32, atom: Atom) -> Result<Value, Value> {
    let extra = vm.heap.objects[ns_oid as usize].extra as usize;
    let ns = &vm.heap.module_namespaces[extra];
    for &(export_name, env_oid, local_atom) in &ns.live_bindings {
        if export_name == atom {
            return Ok(vm
                .heap
                .get_own_prop(env_oid, local_atom)
                .unwrap_or(Value::UNDEFINED));
        }
    }
    Ok(vm.heap.get_own_prop(ns_oid, atom).unwrap_or(Value::UNDEFINED))
}

pub fn eval_module(_vm: &mut Vm, _specifier: &str) -> Result<Value, RuntimeError> {
    Err(RuntimeError {
        message: "ES module execution pending".to_owned(),
        thrown: Value::UNDEFINED,
    })
}

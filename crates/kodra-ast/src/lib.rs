pub mod wtf16;

use rustc_hash::FxHashMap;
use std::fmt;
use std::sync::Arc;

/// Source byte span `[start, end)`.
///
/// `Span::NONE` (`u32::MAX..u32::MAX`) explicitly represents an unknown/synthetic span,
/// distinct from byte offset `0..0` at the start of a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub const EMPTY: Self = Self { start: 0, end: 0 };
    pub const NONE: Self = Self {
        start: u32::MAX,
        end: u32::MAX,
    };

    #[inline]
    pub const fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }

    #[inline]
    pub const fn point(offset: u32) -> Self {
        Self {
            start: offset,
            end: offset,
        }
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        self.start == u32::MAX && self.end == u32::MAX
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        !self.is_none()
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.is_none() || self.start >= self.end
    }

    #[inline]
    pub const fn len(self) -> u32 {
        if self.is_none() || self.end <= self.start {
            0
        } else {
            self.end - self.start
        }
    }

    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        if self.is_none() {
            return other;
        }
        if other.is_none() {
            return self;
        }
        Self {
            start: if self.start < other.start { self.start } else { other.start },
            end: if self.end > other.end { self.end } else { other.end },
        }
    }
}

/// Stable identifier of a registered source file in a `SourceTable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SourceId(pub u32);

impl SourceId {
    pub const NONE: Self = Self(u32::MAX);

    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != u32::MAX
    }
}

impl Default for SourceId {
    #[inline]
    fn default() -> Self {
        Self::NONE
    }
}

/// Interned identifier / property-key ID (`u32` equality = 1 cycle).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Atom(pub u32);

impl fmt::Debug for Atom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Atom({})", self.0)
    }
}

macro_rules! define_well_known_atoms {
    ($( $const_name:ident => $str_lit:literal ),* $(,)?) => {
        #[repr(u32)]
        #[allow(non_camel_case_types)]
        enum WellKnownIdx {
            $( $const_name, )*
        }

        pub mod atoms {
            use super::{Atom, WellKnownIdx};
            $( pub const $const_name: Atom = Atom(WellKnownIdx::$const_name as u32); )*
        }

        pub const WELL_KNOWN_ATOM_STRS: &[&str] = &[ $( $str_lit ),* ];
    };
}

define_well_known_atoms! {
    EMPTY => "",
    LENGTH => "length",
    PROTOTYPE => "prototype",
    CONSTRUCTOR => "constructor",
    TO_STRING => "toString",
    VALUE_OF => "valueOf",
    NAME => "name",
    MESSAGE => "message",
    STACK => "stack",
    PROTO => "__proto__",
    CALL => "call",
    APPLY => "apply",
    BIND => "bind",
    NEXT => "next",
    DONE => "done",
    VALUE => "value",
    THEN => "then",
    CATCH => "catch",
    FINALLY => "finally",
    ARGUMENTS => "arguments",
    DEFAULT => "default",
    UNDEFINED => "undefined",
    NAN => "NaN",
    INFINITY => "Infinity",
    GLOBAL_THIS => "globalThis",
    CONSOLE => "console",
    LOG => "log",
    WARN => "warn",
    ERROR_FN => "error",
    MATH => "Math",
    OBJECT => "Object",
    ARRAY => "Array",
    STRING => "String",
    NUMBER => "Number",
    BOOLEAN => "Boolean",
    JSON => "JSON",
    MAP => "Map",
    SET => "Set",
    DATE => "Date",
    REGEXP => "RegExp",
    ERROR => "Error",
    TYPE_ERROR => "TypeError",
    RANGE_ERROR => "RangeError",
    REFERENCE_ERROR => "ReferenceError",
    SYNTAX_ERROR => "SyntaxError",
    PROMISE => "Promise",
    SYMBOL => "Symbol",
    FUNCTION => "Function",
    REFLECT => "Reflect",
    PARSE_INT => "parseInt",
    PARSE_FLOAT => "parseFloat",
    IS_NAN => "isNaN",
    IS_FINITE => "isFinite",
    PUSH => "push",
    POP => "pop",
    SHIFT => "shift",
    UNSHIFT => "unshift",
    MAP_FN => "map",
    FILTER => "filter",
    REDUCE => "reduce",
    FOR_EACH => "forEach",
    SLICE => "slice",
    SPLICE => "splice",
    JOIN => "join",
    SPLIT => "split",
    REPEAT => "repeat",
    PAD_START => "padStart",
    PAD_END => "padEnd",
    INDEX_OF => "indexOf",
    LAST_INDEX_OF => "lastIndexOf",
    INCLUDES => "includes",
    TRIM => "trim",
    TRIM_START => "trimStart",
    TRIM_END => "trimEnd",
    TO_LOWER_CASE => "toLowerCase",
    TO_UPPER_CASE => "toUpperCase",
    STARTS_WITH => "startsWith",
    ENDS_WITH => "endsWith",
    REPLACE => "replace",
    REPLACE_ALL => "replaceAll",
    CHAR_AT => "charAt",
    CHAR_CODE_AT => "charCodeAt",
    SUBSTRING => "substring",
    KEYS => "keys",
    VALUES => "values",
    ENTRIES => "entries",
    ASSIGN => "assign",
    CREATE => "create",
    DEFINE_PROPERTY => "defineProperty",
    FREEZE => "freeze",
    HAS_OWN => "hasOwn",
    HAS_OWN_PROPERTY => "hasOwnProperty",
    FROM => "from",
    FROM_ENTRIES => "fromEntries",
    IS_ARRAY => "isArray",
    SORT => "sort",
    FIND => "find",
    FIND_INDEX => "findIndex",
    SOME => "some",
    EVERY => "every",
    FLAT => "flat",
    FLAT_MAP => "flatMap",
    CONCAT => "concat",
    REVERSE => "reverse",
    FILL => "fill",
    AT => "at",
    HAS => "has",
    GET => "get",
    SET_FN => "set",
    DELETE => "delete",
    CLEAR => "clear",
    SIZE => "size",
    ADD => "add",
    PARSE => "parse",
    STRINGIFY => "stringify",
    NOW => "now",
    GET_TIME => "getTime",
    TO_ISO_STRING => "toISOString",
    FLOOR => "floor",
    CEIL => "ceil",
    ROUND => "round",
    ABS => "abs",
    MIN => "min",
    MAX => "max",
    SQRT => "sqrt",
    POW => "pow",
    RANDOM => "random",
    MATH_LOG => "log2",
    LOG10 => "log10",
    TRUNC => "trunc",
    SIGN => "sign",
    IMUL => "imul",
    CLZ32 => "clz32",
    SIN => "sin",
    COS => "cos",
    PI => "PI",
    E => "E",
    TO_FIXED => "toFixed",
    IS_INTEGER => "isInteger",
    IS_SAFE_INTEGER => "isSafeInteger",
    MAX_SAFE_INTEGER => "MAX_SAFE_INTEGER",
    MIN_SAFE_INTEGER => "MIN_SAFE_INTEGER",
    EPSILON => "EPSILON",
    RESOLVE => "resolve",
    REJECT => "reject",
    ALL => "all",
    RACE => "race",
    ALL_SETTLED => "allSettled",
    TEST => "test",
    EXEC => "exec",
    MATCH => "match",
    SEARCH => "search",
    SOURCE => "source",
    FLAGS => "flags",
    LAST_INDEX => "lastIndex",
    FROM_CHAR_CODE => "fromCharCode",
    TO_JSON => "toJSON",
    GET_PROTOTYPE_OF => "getPrototypeOf",
    SET_PROTOTYPE_OF => "setPrototypeOf",
    IS => "is",
    PERFORMANCE => "performance",
    MOD_GET => "\x01mod_get",
    MOD_SET => "\x01mod_set",
    MOD_INIT_FN => "\x01mod_init_fn",
    MOD_IMP_ERR => "\x01mod_imp_err",
    MOD_DYN_IMPORT => "\x01mod_dyn_import",
    MOD_DYN_JOB => "\x01mod_dyn_job",
    MOD_WAIT_OK => "\x01mod_wait_ok",
    MOD_WAIT_ERR => "\x01mod_wait_err",
    URL => "url",
}

/// Immutable frozen snapshot of an `Interner` prefix shared zero-copy via `Arc`
/// across all VMs derived from the same `BaseRuntimeImage` or `CompiledModuleCache`.
#[derive(Debug)]
pub struct FrozenInterner {
    map: FxHashMap<Arc<str>, Atom>,
    strings: Box<[Arc<str>]>,
}

impl FrozenInterner {
    #[inline]
    pub fn len(&self) -> usize {
        self.strings.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }

    #[inline]
    pub fn strings_slice(&self) -> &[Arc<str>] {
        &self.strings
    }
}

/// Fast string interner mapping strings <-> `Atom(u32)`.
///
/// Supports an immutable `Arc<FrozenInterner>` prefix (`0..shared_len`) shared zero-copy across
/// pooled VMs so each VM pays **0 bytes** for base-image and cached-module atoms and only allocates
/// private `map`/`strings` entries if it interns fresh atoms beyond the shared prefix.
#[derive(Debug, Clone)]
pub struct Interner {
    shared: Option<Arc<FrozenInterner>>,
    shared_len: usize,
    map: FxHashMap<Arc<str>, Atom>,
    strings: Vec<Arc<str>>,
    approx_bytes: usize,
}

impl Default for Interner {
    fn default() -> Self {
        Self::new()
    }
}

impl Interner {
    pub fn new() -> Self {
        let cap = WELL_KNOWN_ATOM_STRS.len().next_power_of_two() * 2;
        let mut interner = Self {
            shared: None,
            shared_len: 0,
            map: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
            strings: Vec::with_capacity(cap),
            approx_bytes: 0,
        };
        for &s in WELL_KNOWN_ATOM_STRS {
            interner.intern(s);
        }
        interner
    }

    /// Construct a fresh `Interner` backed zero-copy by `frozen` (`0` private bytes).
    #[inline]
    pub fn from_frozen(frozen: Arc<FrozenInterner>) -> Self {
        let shared_len = frozen.strings.len();
        Self {
            shared: Some(frozen),
            shared_len,
            map: FxHashMap::default(),
            strings: Vec::new(),
            approx_bytes: 0,
        }
    }

    /// Freeze all current atoms (`0..self.len()`) into a shareable `Arc<FrozenInterner>`.
    pub fn freeze(&self) -> Arc<FrozenInterner> {
        if self.strings.is_empty() {
            if let Some(sh) = &self.shared {
                if sh.strings.len() == self.shared_len {
                    return Arc::clone(sh);
                }
            }
        }
        let total = self.len();
        let mut strings = Vec::with_capacity(total);
        let mut map = FxHashMap::with_capacity_and_hasher(total, Default::default());
        if let Some(sh) = &self.shared {
            for (i, s) in sh.strings[..self.shared_len].iter().enumerate() {
                strings.push(Arc::clone(s));
                map.insert(Arc::clone(s), Atom(i as u32));
            }
        }
        for (off, s) in self.strings.iter().enumerate() {
            let id = (self.shared_len + off) as u32;
            strings.push(Arc::clone(s));
            map.insert(Arc::clone(s), Atom(id));
        }
        Arc::new(FrozenInterner {
            map,
            strings: strings.into_boxed_slice(),
        })
    }

    #[inline]
    pub fn intern(&mut self, s: &str) -> Atom {
        if let Some(atom) = self.lookup(s) {
            return atom;
        }
        let id = (self.shared_len + self.strings.len()) as u32;
        let shared: Arc<str> = Arc::from(s);
        let atom = Atom(id);
        self.strings.push(Arc::clone(&shared));
        self.map.insert(shared, atom);
        // Single Arc<str> payload (~16B header + len) + Vec slot (16B) + map bucket (~32B).
        self.approx_bytes = self.approx_bytes.saturating_add(64usize.saturating_add(s.len()));
        atom
    }

    #[inline]
    pub fn lookup(&self, s: &str) -> Option<Atom> {
        if let Some(sh) = &self.shared {
            if let Some(&atom) = sh.map.get(s) {
                if (atom.0 as usize) < self.shared_len {
                    return Some(atom);
                }
            }
        }
        if self.map.is_empty() {
            return None;
        }
        self.map.get(s).copied()
    }

    #[inline]
    pub fn resolve(&self, atom: Atom) -> &str {
        let idx = atom.0 as usize;
        if idx < self.shared_len {
            // SAFETY: `shared_len > 0` guarantees `shared.is_some()` and `idx < shared.strings.len()`.
            unsafe { self.shared.as_ref().unwrap_unchecked().strings.get_unchecked(idx) }
        } else {
            &self.strings[idx - self.shared_len]
        }
    }

    #[inline]
    pub fn resolve_arc(&self, atom: Atom) -> &Arc<str> {
        let idx = atom.0 as usize;
        if idx < self.shared_len {
            unsafe { self.shared.as_ref().unwrap_unchecked().strings.get_unchecked(idx) }
        } else {
            &self.strings[idx - self.shared_len]
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.shared_len + self.strings.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Approximate PRIVATE heap bytes retained by this interner (excluding shared `Arc<FrozenInterner>`).
    #[inline]
    pub fn approx_bytes(&self) -> usize {
        self.approx_bytes
    }

    /// Attach a canonical frozen snapshot (`0..req_len`) originating from the same `base_len`
    /// base image in O(1) with **0 private heap allocations** whenever `self` has not diverged.
    ///
    /// Returns `true` iff every `Atom(0..req_len)` now resolves identically to `frozen[..req_len]`.
    /// Returns `false` (leaving `self` untouched) if `self` diverged from `frozen`.
    pub fn attach_frozen_after(
        &mut self,
        base_len: usize,
        frozen: &Arc<FrozenInterner>,
        req_len: usize,
    ) -> bool {
        let canonical = &frozen.strings;
        if self.len() < base_len || req_len < base_len || req_len > canonical.len() {
            return false;
        }
        // O(1) fast path: already backed by the exact same `Arc<FrozenInterner>` with no private atoms!
        if self.strings.is_empty()
            && self.shared.as_ref().is_some_and(|sh| Arc::ptr_eq(sh, frozen))
        {
            if self.shared_len < req_len {
                self.shared_len = req_len;
            }
            return true;
        }
        if base_len > 0 {
            let last = base_len - 1;
            let cur_last = self.resolve_arc(Atom(last as u32));
            if !Arc::ptr_eq(cur_last, &canonical[last]) && **cur_last != *canonical[last] {
                return false;
            }
        }
        let my_len = self.len();
        let common = my_len.min(req_len);
        for i in base_len..common {
            let cur = self.resolve_arc(Atom(i as u32));
            if !Arc::ptr_eq(cur, &canonical[i]) && **cur != *canonical[i] {
                return false;
            }
        }
        if my_len > req_len {
            return true;
        }
        // `self[0..my_len]` matches `frozen[0..my_len]` and `my_len <= req_len`:
        // replace `self` with the frozen prefix (`0..req_len`) zero-copy!
        self.shared = Some(Arc::clone(frozen));
        self.shared_len = req_len;
        self.strings.clear();
        self.strings.shrink_to_fit();
        self.map.clear();
        self.map.shrink_to_fit();
        self.approx_bytes = 0;
        true
    }

    /// Incrementally append atoms `self.len()..req_len` from a mutable canonical `Interner`
    /// (used during cold batch compilation before freezing the bundle's `FrozenInterner` once).
    pub fn sync_from_interner_after(
        &mut self,
        base_len: usize,
        canonical: &Interner,
        req_len: usize,
    ) -> bool {
        if self.len() < base_len || req_len < base_len || req_len > canonical.len() {
            return false;
        }
        if base_len > 0 {
            let last = base_len - 1;
            let cur_last = self.resolve_arc(Atom(last as u32));
            let can_last = canonical.resolve_arc(Atom(last as u32));
            if !Arc::ptr_eq(cur_last, can_last) && **cur_last != **can_last {
                return false;
            }
        }
        let my_len = self.len();
        let common = my_len.min(req_len);
        for i in base_len..common {
            let cur = self.resolve_arc(Atom(i as u32));
            let can = canonical.resolve_arc(Atom(i as u32));
            if !Arc::ptr_eq(cur, can) && **cur != **can {
                return false;
            }
        }
        if my_len >= req_len {
            return true;
        }
        let delta = req_len - my_len;
        self.strings.reserve(delta);
        self.map.reserve(delta);
        for i in my_len..req_len {
            let s = Arc::clone(canonical.resolve_arc(Atom(i as u32)));
            let atom = Atom(i as u32);
            self.approx_bytes = self.approx_bytes.saturating_add(48);
            self.strings.push(Arc::clone(&s));
            self.map.insert(s, atom);
        }
        true
    }
}

#[derive(Debug, Clone)]
pub struct Program {
    pub body: Vec<Stmt>,
    pub is_module: bool,
    pub is_strict: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarKind {
    Var,
    Let,
    Const,
    Using,
    AwaitUsing,
}

#[derive(Debug, Clone)]
pub struct VarDeclarator {
    pub pattern: BindingPattern,
    pub init: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum BindingPattern {
    Ident(Atom, Span),
    Array {
        elems: Vec<Option<BindingElem>>,
        rest: Option<Box<BindingPattern>>,
        span: Span,
    },
    Object {
        props: Vec<BindingProp>,
        rest: Option<Atom>,
        span: Span,
    },
}

#[derive(Debug, Clone)]
pub struct BindingElem {
    pub pattern: BindingPattern,
    pub default: Option<Expr>,
}

#[derive(Debug, Clone)]
pub struct BindingProp {
    pub key: PropKey,
    pub pattern: BindingPattern,
    pub default: Option<Expr>,
}

#[derive(Debug, Clone)]
pub enum PropKey {
    Ident(Atom),
    Private(Atom),
    Str(Box<str>),
    Int(i32),
    Float(f64),
    Computed(Box<Expr>),
}

#[derive(Debug, Clone)]
pub struct Param {
    pub pattern: BindingPattern,
    pub default: Option<Expr>,
    pub is_rest: bool,
}

#[derive(Debug, Clone)]
pub struct Function {
    pub name: Option<Atom>,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
    pub is_async: bool,
    pub is_generator: bool,
    pub is_arrow: bool,
    pub is_strict: bool,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassElemRef {
    Method(usize),
    Field(usize),
    StaticBlock(usize),
}

#[derive(Debug, Clone)]
pub struct Class {
    pub name: Option<Atom>,
    pub super_class: Option<Box<Expr>>,
    pub constructor: Option<Function>,
    pub methods: Vec<ClassMethod>,
    pub fields: Vec<ClassField>,
    pub static_blocks: Vec<Vec<Stmt>>,
    pub elements_order: Vec<ClassElemRef>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ClassMethod {
    pub key: PropKey,
    pub func: Function,
    pub is_static: bool,
    pub kind: MethodKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MethodKind {
    Method,
    Getter,
    Setter,
}

#[derive(Debug, Clone)]
pub struct ClassField {
    pub key: PropKey,
    pub init: Option<Expr>,
    pub is_static: bool,
}

#[derive(Debug, Clone)]
pub enum ForInit {
    VarDecl(VarKind, Vec<VarDeclarator>),
    Expr(Expr),
}

#[derive(Debug, Clone)]
pub enum ForLhs {
    VarDecl(VarKind, BindingPattern),
    Target(Expr),
}

#[derive(Debug, Clone)]
pub struct SwitchCase {
    pub test: Option<Expr>,
    pub consequent: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub struct CatchClause {
    pub param: Option<BindingPattern>,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub struct ImportAttribute {
    pub key: Box<str>,
    pub value: Box<str>,
}

#[derive(Debug, Clone)]
pub enum ImportSpecifier {
    /// `import def from "./a.js"`
    Default { local: Atom, span: Span },
    /// `import * as ns from "./a.js"`
    Namespace { local: Atom, span: Span },
    /// `import { imported as local } from "./a.js"` (or `import { "str" as local } from "./a.js"`)
    Named { imported: Atom, local: Atom, span: Span },
}

#[derive(Debug, Clone)]
pub struct ImportDecl {
    pub specifiers: Vec<ImportSpecifier>,
    pub source: Box<str>,
    pub attributes: Vec<ImportAttribute>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ExportSpecifier {
    pub local: Atom,
    pub exported: Atom,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum ExportDefaultKind {
    FnDecl(Function),
    ClassDecl(Class),
    Expr(Box<Expr>),
}

#[derive(Debug, Clone)]
pub struct ExportNamedDecl {
    pub specifiers: Vec<ExportSpecifier>,
    pub source: Option<Box<str>>,
    pub attributes: Vec<ImportAttribute>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ExportAllDecl {
    pub exported: Option<Atom>,
    pub source: Box<str>,
    pub attributes: Vec<ImportAttribute>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum StmtKind {
    Empty,
    Block(Vec<Stmt>),
    Expr(Expr),
    VarDecl {
        kind: VarKind,
        decls: Vec<VarDeclarator>,
    },
    If {
        test: Expr,
        consequent: Box<Stmt>,
        alternate: Option<Box<Stmt>>,
    },
    While {
        test: Expr,
        body: Box<Stmt>,
    },
    DoWhile {
        body: Box<Stmt>,
        test: Expr,
    },
    For {
        init: Option<ForInit>,
        test: Option<Expr>,
        update: Option<Expr>,
        body: Box<Stmt>,
    },
    ForIn {
        lhs: ForLhs,
        rhs: Expr,
        body: Box<Stmt>,
    },
    ForOf {
        lhs: ForLhs,
        rhs: Expr,
        body: Box<Stmt>,
        is_await: bool,
    },
    Switch {
        discriminant: Expr,
        cases: Vec<SwitchCase>,
    },
    Return(Option<Expr>),
    Break(Option<Atom>),
    Continue(Option<Atom>),
    Throw(Expr),
    Try {
        block: Vec<Stmt>,
        catch: Option<CatchClause>,
        finally: Option<Vec<Stmt>>,
    },
    Labeled {
        label: Atom,
        body: Box<Stmt>,
    },
    With {
        obj: Expr,
        body: Box<Stmt>,
    },
    FnDecl(Function),
    ClassDecl(Class),
    ExportDefault(ExportDefaultKind),
    ExportDecl(Box<Stmt>),
    ExportNamed(ExportNamedDecl),
    ExportAll(ExportAllDecl),
    Import(ImportDecl),
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Plus,
    Not,
    BitNot,
    Typeof,
    Void,
    Delete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateOp {
    Inc,
    Dec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Ushr,
    Eq,
    Neq,
    StrictEq,
    StrictNeq,
    Lt,
    Lte,
    Gt,
    Gte,
    In,
    Instanceof,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalOp {
    And,
    Or,
    Nullish,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    ModAssign,
    PowAssign,
    BitAndAssign,
    BitOrAssign,
    BitXorAssign,
    ShlAssign,
    ShrAssign,
    UshrAssign,
    AndAssign,
    OrAssign,
    NullishAssign,
}

#[derive(Debug, Clone)]
pub enum ArrayElem {
    Hole,
    Expr(Expr),
    Spread(Expr, bool),
}

#[derive(Debug, Clone)]
pub enum ObjProp {
    KeyValue { key: PropKey, value: Expr, shorthand: bool },
    CoverInit { key: Atom, default: Expr, span: Span },
    Method { key: PropKey, func: Function, kind: MethodKind },
    Spread(Expr, bool),
}

#[derive(Debug, Clone)]
pub enum CallArg {
    Expr(Expr),
    Spread(Expr),
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Null,
    Bool(bool),
    Int(i32),
    Float(f64),
    BigInt(Box<str>),
    Str(Box<str>),
    RegExp {
        pattern: Box<str>,
        flags: Box<str>,
    },
    Ident(Atom),
    This,
    Super,
    NewTarget,
    Paren(Box<Expr>),
    Array(Vec<ArrayElem>),
    Object(Vec<ObjProp>),
    Template {
        quasis: Vec<Box<str>>,
        exprs: Vec<Expr>,
    },
    TemplateObject {
        cooked: Vec<Option<Box<str>>>,
        raw: Vec<Box<str>>,
    },
    FnExpr(Box<Function>),
    Arrow(Box<Function>),
    ClassExpr(Box<Class>),
    Unary {
        op: UnaryOp,
        arg: Box<Expr>,
    },
    Update {
        op: UpdateOp,
        prefix: bool,
        arg: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Logical {
        op: LogicalOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Assign {
        op: AssignOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Conditional {
        test: Box<Expr>,
        consequent: Box<Expr>,
        alternate: Box<Expr>,
    },
    Sequence(Vec<Expr>),
    Member {
        object: Box<Expr>,
        prop: Atom,
        optional: bool,
    },
    PrivateMember {
        object: Box<Expr>,
        prop: Atom,
        optional: bool,
    },
    PrivateIn {
        prop: Atom,
        rhs: Box<Expr>,
    },
    Index {
        object: Box<Expr>,
        index: Box<Expr>,
        optional: bool,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<CallArg>,
        optional: bool,
    },
    New {
        callee: Box<Expr>,
        args: Vec<CallArg>,
    },
    Await(Box<Expr>),
    Yield {
        arg: Option<Box<Expr>>,
        delegate: bool,
    },
    DynamicImport {
        specifier: Box<Expr>,
        options: Option<Box<Expr>>,
        phase: ImportPhase,
    },
    ImportMeta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportPhase {
    Eval,
    Source,
    Defer,
}

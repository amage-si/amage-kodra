use kodra_ast::{Atom, SourceId, Span};
use std::ops::Deref;
use std::sync::Arc;

/// Fixed-width 8-byte register bytecode instruction.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Instr {
    pub op: Op,
    pub flags: u8,
    pub dst: u16,
    pub a: u16,
    pub b: u16,
}

const _: () = assert!(std::mem::size_of::<Instr>() == 8);

impl Instr {
    #[inline]
    pub const fn new(op: Op, dst: u16, a: u16, b: u16) -> Self {
        Self { op, flags: 0, dst, a, b }
    }

    #[inline]
    pub const fn with_flags(op: Op, flags: u8, dst: u16, a: u16, b: u16) -> Self {
        Self { op, flags, dst, a, b }
    }

    #[inline]
    pub const fn imm_u32(op: Op, dst: u16, imm: u32) -> Self {
        Self {
            op,
            flags: 0,
            dst,
            a: (imm & 0xFFFF) as u16,
            b: (imm >> 16) as u16,
        }
    }

    #[inline]
    pub const fn imm_i32(op: Op, dst: u16, imm: i32) -> Self {
        Self::imm_u32(op, dst, imm as u32)
    }

    #[inline]
    pub const fn get_u32(self) -> u32 {
        (self.a as u32) | ((self.b as u32) << 16)
    }

    #[inline]
    pub const fn get_i32(self) -> i32 {
        self.get_u32() as i32
    }

    #[inline]
    pub fn set_u32(&mut self, imm: u32) {
        self.a = (imm & 0xFFFF) as u16;
        self.b = (imm >> 16) as u16;
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    // Loads & Moves
    Move = 0,
    LoadUndefined,
    LoadNull,
    LoadBool,      // flags: 0 = false, 1 = true
    LoadInt,       // dst, imm_i32
    LoadConst,     // dst, imm_u32 (index in chunk.consts)
    LoadThis,      // dst
    LoadArguments, // dst (array-like `arguments` object for current non-arrow call)
    LoadSuperCtor, // dst (resolves current class constructor's superclass)
    LoadSuperProto,// dst (resolves proto(home_proto) for super.method())

    // Globals & Upvalues
    GetGlobal,     // dst, imm_u32 (atom)
    SetGlobal,     // dst = value reg, imm_u32 (atom)
    DefineGlobal,  // dst = value reg, imm_u32 (atom)
    TypeofGlobal,  // dst, imm_u32 (atom)
    GetUpvalue,    // dst, a = upvalue idx
    SetUpvalue,    // dst = upvalue idx, a = value reg
    CloseUpvalues, // a = from_reg

    // Arithmetic & Bitwise
    Add,           // dst = a + b
    Sub,           // dst = a - b
    Mul,           // dst = a * b
    Div,           // dst = a / b
    Mod,           // dst = a % b
    Pow,           // dst = a ** b
    AddIntImm,     // dst = a + (b as i16)
    Inc,           // dst = dst + 1
    Dec,           // dst = dst - 1
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Ushr,
    Neg,           // dst = -a
    ToNumber,      // dst = +a
    Not,           // dst = !a
    BitNot,        // dst = ~a
    Typeof,        // dst = typeof a

    // Comparisons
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

    // Control Flow
    Jump,              // imm_u32 = target pc
    JumpIfFalse,       // dst = cond reg, imm_u32 = target pc
    JumpIfTrue,        // dst = cond reg, imm_u32 = target pc
    JumpIfNullish,     // dst = val reg, imm_u32 = target pc
    JumpIfNotNullish,  // dst = val reg, imm_u32 = target pc

    // Fused Compare-and-Jump (hot loops: 1 instruction instead of 2)
    LtJumpFalse,       // dst = lhs, a = rhs, b = target pc (u16)
    LteJumpFalse,      // dst = lhs, a = rhs, b = target pc (u16)
    GtJumpFalse,       // dst = lhs, a = rhs, b = target pc (u16)
    GteJumpFalse,      // dst = lhs, a = rhs, b = target pc (u16)
    StrictEqJumpFalse, // dst = lhs, a = rhs, b = target pc (u16)
    StrictNeqJumpFalse,// dst = lhs, a = rhs, b = target pc (u16)

    // Objects, Arrays & Inline Caches
    NewObject,          // dst
    NewObjectLiteral,   // dst, a = site_idx (literal shape cache), b = base reg of props, flags = count
    NewArray,           // dst, a = base reg, b = len
    ArrayPush,          // dst = arr, a = val
    ArraySpread,        // dst = arr, a = iterable
    ObjectSpread,       // dst = obj, a = src
    GetProp,            // dst, a = obj, b = ic_idx
    SetProp,            // dst = obj, a = val, b = ic_idx
    DefineProp,         // dst = obj, a = val, b = ic_idx
    DeleteProp,         // dst = result, a = obj, b = ic_idx
    GetElem,            // dst, a = obj, b = key
    SetElem,            // dst = obj, a = key, b = val
    DeleteElem,         // dst = result, a = obj, b = key
    GetLength,          // dst, a = obj

    // Calls, Closures & Classes
    CreateClosure,      // dst, imm_u32 = func_idx
    Call,               // dst, a = callee, b = arg_base, flags = argc (this = undefined)
    CallThis,           // dst, a = callee, b = this_reg (args at b+1..b+1+flags), flags = argc
    CallSpread,         // dst, a = callee, b = args_arr (this in dst before call if flags=1 else undefined)
    Construct,          // dst, a = callee, b = arg_base, flags = argc
    ConstructSpread,    // dst, a = callee, b = args_arr
    Return,             // a = val reg
    ReturnUndefined,

    // Exceptions
    PushHandler,        // dst = err_reg, a = catch_pc (0xFFFF = none), b = finally_pc (0xFFFF = none)
    PopHandler,
    Throw,              // a = err_reg
    EndFinally,

    // Iteration & Strings
    ForInKeys,             // dst = keys array, a = obj
    IterInit,              // dst = iter obj, a = iterable (flags: 0=sync, 1=async)
    IterNext,              // dst = value, a = iter obj, b = done_reg (flags: 0=sync, 1=async)
    IterClose,             // a = iter obj, b = done_reg (flags: bit 0=abrupt, bit 1=async)
    RequireObjectCoercible,// a = val reg (throws TypeError if null or undefined)
    ConcatStr,             // dst, a = base reg, b = count

    // Async / Generators / Classes
    Await,              // dst, a = promise/val
    WrapPromise,        // dst, a = val
    Yield,              // dst = resume_val_reg, a = yielded_val_reg (flags: 0=yield, 1=initial generator start)
    YieldStar,          // dst = completion_val_reg, a = iterable_reg
    CreateClass,        // dst, a = ctor closure, b = super_cls (0xFFFF if none)
    DefineMethod,       // dst = target (proto or class), a = fn, b = ic_idx (flags: bits 0..1 = 0:method/1:get/2:set, bit 2 = non-enumerable)
    DefineComputedProp, // dst = obj, a = key, b = val (flags: 0=data prop; else bits 0..1=kind, bit 2=non-enum, bit 3=method)

    // ES Modules
    DynamicImport,      // dst = Promise, a = specifier_reg
    LoadImportMeta,     // dst = import.meta object
}

/// Constant pool entry inside a compiled `Chunk`.
#[derive(Debug, Clone)]
pub enum Constant {
    Float(f64),
    BigInt(Box<str>),
    Str(Box<str>),
    RegExp(Box<str>, Box<str>),
    Func(u32),
}

pub const PIC_MAX: usize = 4;

/// Single polymorphic inline cache entry (own slot, shape transition, or prototype lookup).
#[derive(Debug, Clone, Copy)]
pub struct PicEntry {
    pub shape_id: u32,
    pub target_shape_id: u32,
    pub proto_obj: u32,
    pub slot: u16,
    /// `1` = own property, `2` = transition, `3` = prototype property
    pub kind: u8,
    pub _pad: u8,
}

impl PicEntry {
    pub const EMPTY: Self = Self {
        shape_id: u32::MAX,
        target_shape_id: u32::MAX,
        proto_obj: u32::MAX,
        slot: 0,
        kind: 0,
        _pad: 0,
    };
}

/// Inline cache descriptor for a `GetProp` / `SetProp` / `DefineProp` site.
///
/// States:
/// - `0`: uninitialized
/// - `1`: monomorphic own property (`shape_id`, `slot`)
/// - `2`: monomorphic shape transition (`shape_id -> target_shape_id`, `slot`), valid only while
///   `transition_epoch` is current
/// - `3`: monomorphic prototype property (`shape_id`, `proto_obj`, `slot`)
/// - `4`: polymorphic 2..=4 entries (`entries[0..pic_len]`)
/// - `255`: megamorphic (> 4 shapes)
#[derive(Debug, Clone, Copy)]
pub struct PropIc {
    pub atom: Atom,
    pub shape_id: u32,
    pub target_shape_id: u32,
    pub slot: u16,
    pub state: u8,
    pub pic_len: u8,
    pub proto_obj: u32,
    /// `Vm::proto_epoch` under which every transition in this cache was recorded (`0` = none).
    /// A prototype that gains a setter or a read-only property makes the plain store wrong.
    pub transition_epoch: u32,
    pub entries: [PicEntry; PIC_MAX],
}

impl PropIc {
    #[inline]
    pub const fn new(atom: Atom) -> Self {
        Self {
            atom,
            shape_id: u32::MAX,
            target_shape_id: u32::MAX,
            slot: 0,
            state: 0,
            pic_len: 0,
            proto_obj: u32::MAX,
            transition_epoch: 0,
            entries: [PicEntry::EMPTY; PIC_MAX],
        }
    }
}

/// Site cache for object literals `{ k0: v0, k1: v1, ... }` with static keys.
/// Static keys live in immutable `ChunkCode::obj_site_keys`; this per-VM cell is only 4 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectLiteralSite {
    /// Cached final `ShapeId` once built on first execution (`u32::MAX` = uninitialized).
    pub cached_shape_id: u32,
}

impl ObjectLiteralSite {
    pub const EMPTY: Self = Self {
        cached_shape_id: u32::MAX,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpvalueDesc {
    pub is_local: bool,
    pub index: u16,
}

/// Semantic kind of a compiled chunk (used to filter internal module wrappers from user stacks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChunkKind {
    #[default]
    Script,
    Function,
    ModuleBody,
    ModuleFactory,
    InternalHelper,
}

/// Compact run-length-encoded `pc -> Span` entry (stored out-of-line so `Instr` stays 8 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcSpanEntry {
    pub pc: u32,
    pub span: Span,
}

/// Single polymorphic call-site target entry recorded by Tier-1 / interpreter for Tier-2 inlining.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallIcEntry {
    /// Target JS `chunk_idx` (`u32::MAX` = empty / non-JS target).
    pub callee_chunk: u32,
    /// Observed receiver `ShapeId` for `Op::CallThis` (`u32::MAX` = any / plain `Op::Call`).
    pub recv_shape: u32,
    /// Number of observed dispatches matching `(callee_chunk, recv_shape)`.
    pub hits: u32,
}

impl CallIcEntry {
    pub const EMPTY: Self = Self {
        callee_chunk: u32::MAX,
        recv_shape: u32::MAX,
        hits: 0,
    };
}

/// Polymorphic 4-way call-target feedback for one `Call` / `CallThis` / `Construct` PC.
///
/// States:
/// - `0`: uninitialized
/// - `1`: monomorphic (`entries[0]`)
/// - `2..=4`: polymorphic (`entries[0..len]`)
/// - `255`: megamorphic (> 4 distinct targets)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallSiteFeedback {
    pub pc: u32,
    pub total_hits: u32,
    pub state: u8,
    pub len: u8,
    pub _pad: u16,
    pub entries: [CallIcEntry; PIC_MAX],
}

impl CallSiteFeedback {
    #[inline]
    pub const fn new(pc: u32) -> Self {
        Self {
            pc,
            total_hits: 0,
            state: 0,
            len: 0,
            _pad: 0,
            entries: [CallIcEntry::EMPTY; PIC_MAX],
        }
    }

    #[inline]
    pub fn record(&mut self, callee_chunk: u32, recv_shape: u32) {
        self.total_hits = self.total_hits.saturating_add(1);
        if self.state == 255 {
            return;
        }
        let n = self.len as usize;
        for e in &mut self.entries[..n] {
            if e.callee_chunk == callee_chunk && e.recv_shape == recv_shape {
                e.hits = e.hits.saturating_add(1);
                return;
            }
        }
        if n < PIC_MAX {
            self.entries[n] = CallIcEntry {
                callee_chunk,
                recv_shape,
                hits: 1,
            };
            self.len = (n + 1) as u8;
            self.state = self.len;
        } else {
            self.state = 255;
        }
    }
}

/// Lightweight TypeScript type hint extracted by `kodra-ts` (used for guarded AOT/JIT specialization).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TsTypeHint {
    #[default]
    Unknown,
    Number,
    Int32,
    String,
    Boolean,
    Null,
    Undefined,
    Array,
    Object,
}

/// Extracted TypeScript field hint for `interface` / `type` / `class` layouts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TsFieldHint {
    pub name: Atom,
    pub ty: TsTypeHint,
}

/// Optional per-chunk TypeScript type hints (allocated only when `.ts` annotations are present).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChunkTypeHints {
    pub param_types: Vec<TsTypeHint>,
    pub return_type: TsTypeHint,
    pub this_fields: Vec<TsFieldHint>,
}

/// Program-level TypeScript type hints keyed by executable byte offset (`Span::start`).
/// Passed from `kodra-cli` / embedders to `kodra-bytecode` / `kodra-vm` so `Chunk::type_hints`
/// is populated with O(log N) lookup and zero dependency from `kodra-vm` on `kodra-ts`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProgramTypeHints {
    /// Sorted by `exec_offset`: `(exec_offset, alt_offsets, hints)`.
    pub functions: Vec<(u32, ChunkTypeHints)>,
}

impl ProgramTypeHints {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty()
    }

    /// Find type hints matching a function's `Span::start` (exact or within tolerance for
    /// `export`/`async` prefixes, using sorted binary search).
    #[inline]
    pub fn find_at_offset(&self, exec_offset: u32) -> Option<&ChunkTypeHints> {
        if self.functions.is_empty() {
            return None;
        }
        if let Ok(idx) = self.functions.binary_search_by_key(&exec_offset, |&(o, _)| o) {
            return Some(&self.functions[idx].1);
        }
        None
    }
}

/// Sparse compile-time metadata for `obj.prop(...)` call sites (zero runtime cost on happy path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallSiteInfo {
    pub call_pc: u32,
    pub prop: Atom,
    pub prop_span: Span,
}

/// Zero-overhead unwind metadata for a `for..of` / `for await..of` loop body.
/// Stored inner-to-outer so exception / `generator.return()` unwinding closes
/// every exited active iterator in exact ECMA-262 order without per-loop handlers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IterCloseRegion {
    pub start_pc: u32,
    pub end_pc: u32,
    pub iter_reg: u16,
    pub done_reg: u16,
    pub is_async: bool,
}

/// Out-of-line 32-bit `Op::PushHandler` targets used only when `catch_pc` or `finally_pc`
/// exceeds 16-bit bytecode offsets (`>= 0xFFFF`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideHandler {
    pub catch_pc: u32,
    pub finally_pc: u32,
}

/// Immutable compiled bytecode & static metadata shared across VMs via `Arc<ChunkCode>`.
///
/// Every slice is stored as exact-capacity `Box<[T]>` (zero `Vec` capacity slack), and
/// `Op::CreateClosure` payloads stay chunk-local (resolved via `Chunk::chunk_base`), so
/// `ChunkCode` never needs mutation after compilation.
#[derive(Debug, Clone)]
pub struct ChunkCode {
    pub name: Option<Atom>,
    pub param_count: u16,
    pub fn_length: u16,
    pub max_regs: u16,
    pub is_async: bool,
    pub is_generator: bool,
    pub is_arrow: bool,
    pub is_method: bool,
    pub is_strict: bool,
    pub is_class_ctor: bool,
    pub is_derived_ctor: bool,
    pub default_skip_jit: bool,
    pub has_rest_param: bool,
    pub uses_arguments: bool,
    /// `true` iff `code` contains an adjacent `Op::Mul; Op::Mod` pair eligible for fusion check.
    pub has_mul_mod: bool,
    pub default_kind: ChunkKind,
    pub span: Span,
    pub code: Box<[Instr]>,
    pub consts: Box<[Constant]>,
    /// Static property-site atoms (`4 B/site`), decoupled from mutable per-VM `PropIc` (`92 B/site`).
    pub prop_ic_atoms: Box<[Atom]>,
    /// Static object-literal key lists, decoupled from mutable per-VM `ObjectLiteralSite` (`4 B/site`).
    pub obj_site_keys: Box<[Box<[Atom]>]>,
    pub upvalues: Box<[UpvalueDesc]>,
    /// Compact RLE bytecode PC -> source `Span` table (sorted ascending by `pc`).
    pub spans: Box<[PcSpanEntry]>,
    /// Deduplicated local variable & parameter names (used for cold `ReferenceError` suggestions).
    pub local_names: Box<[Atom]>,
    /// Sparse `obj.prop(...)` call-site metadata (sorted ascending by `call_pc`).
    pub call_sites: Box<[CallSiteInfo]>,
    /// Zero-overhead unwind regions for `for..of` / `for await..of` (inner-to-outer).
    pub iter_close_regions: Box<[IterCloseRegion]>,
    /// Out-of-line 32-bit handler targets for `Op::PushHandler` with `flags == 1`.
    pub wide_handlers: Box<[WideHandler]>,
    /// Tagged template callsite `(cooked, raw)` string lists (`None` cooked = invalid escape -> `undefined`).
    pub template_sites: Box<[(Box<[Option<Box<str>>]>, Box<[Box<str>]>)]>,
    /// Optional TypeScript type hints preserved by `kodra-ts` for guarded Tier-2 specialization.
    pub type_hints: Option<Box<ChunkTypeHints>>,
}

impl ChunkCode {
    /// Decode `(catch_pc, finally_pc)` for an `Op::PushHandler` instruction (16-bit inline or 32-bit wide).
    #[inline]
    pub fn handler_targets(&self, ins: Instr) -> (Option<u32>, Option<u32>) {
        if ins.flags == 0 {
            let c = if ins.a != 0xFFFF { Some(ins.a as u32) } else { None };
            let f = if ins.b != 0xFFFF { Some(ins.b as u32) } else { None };
            (c, f)
        } else {
            let wh = self.wide_handlers[ins.a as usize];
            let c = if wh.catch_pc != u32::MAX { Some(wh.catch_pc) } else { None };
            let f = if wh.finally_pc != u32::MAX { Some(wh.finally_pc) } else { None };
            (c, f)
        }
    }

    /// Look up the source `Span` for bytecode instruction index `pc` (O(log N), cold path only).
    #[inline]
    pub fn span_at_pc(&self, pc: usize) -> Span {
        if self.spans.is_empty() {
            return self.span;
        }
        let pc_u32 = pc as u32;
        let idx = self.spans.partition_point(|e| e.pc <= pc_u32);
        if idx > 0 {
            self.spans[idx - 1].span
        } else {
            self.span
        }
    }

    /// Look up compile-time property metadata for an `Op::CallThis` / `Op::CallSpread` site.
    #[inline]
    pub fn call_site_at_pc(&self, pc: usize) -> Option<&CallSiteInfo> {
        let pc_u32 = pc as u32;
        self.call_sites
            .binary_search_by_key(&pc_u32, |c| c.call_pc)
            .ok()
            .map(|idx| &self.call_sites[idx])
    }

    #[inline]
    pub fn span_table_bytes(&self) -> usize {
        self.spans.len() * std::mem::size_of::<PcSpanEntry>()
            + self.call_sites.len() * std::mem::size_of::<CallSiteInfo>()
    }
}

/// Mutable builder used during compilation (and unit tests) to produce an immutable `Arc<ChunkCode>`.
#[derive(Debug, Clone)]
pub struct ChunkBuilder {
    pub name: Option<Atom>,
    pub param_count: u16,
    pub fn_length: u16,
    pub max_regs: u16,
    pub is_async: bool,
    pub is_generator: bool,
    pub is_arrow: bool,
    pub is_method: bool,
    pub is_strict: bool,
    pub is_class_ctor: bool,
    pub is_derived_ctor: bool,
    pub skip_jit: bool,
    pub has_rest_param: bool,
    pub uses_arguments: bool,
    pub kind: ChunkKind,
    pub source_id: SourceId,
    pub span: Span,
    pub code: Vec<Instr>,
    pub consts: Vec<Constant>,
    pub prop_ic_atoms: Vec<Atom>,
    pub obj_site_keys: Vec<Box<[Atom]>>,
    pub upvalues: Vec<UpvalueDesc>,
    pub spans: Vec<PcSpanEntry>,
    pub local_names: Vec<Atom>,
    pub call_sites: Vec<CallSiteInfo>,
    pub iter_close_regions: Vec<IterCloseRegion>,
    pub wide_handlers: Vec<WideHandler>,
    pub template_sites: Vec<(Box<[Option<Box<str>>]>, Box<[Box<str>]>)>,
    pub type_hints: Option<Box<ChunkTypeHints>>,
}

impl ChunkBuilder {
    pub fn new(name: Option<Atom>) -> Self {
        Self {
            name,
            param_count: 0,
            fn_length: 0,
            max_regs: 0,
            is_async: false,
            is_generator: false,
            is_arrow: false,
            is_method: false,
            is_strict: false,
            is_class_ctor: false,
            is_derived_ctor: false,
            skip_jit: false,
            has_rest_param: false,
            uses_arguments: false,
            kind: ChunkKind::Function,
            source_id: SourceId::NONE,
            span: Span::NONE,
            code: Vec::new(),
            consts: Vec::new(),
            prop_ic_atoms: Vec::new(),
            obj_site_keys: Vec::new(),
            upvalues: Vec::new(),
            spans: Vec::new(),
            local_names: Vec::new(),
            call_sites: Vec::new(),
            iter_close_regions: Vec::new(),
            wide_handlers: Vec::new(),
            template_sites: Vec::new(),
            type_hints: None,
        }
    }

    /// Freeze this builder into a compact `Chunk` backed by exact-capacity `Arc<ChunkCode>`
    /// with lazily unallocated per-VM `prop_ics` and `obj_sites` (0 bytes while cold).
    pub fn finish(self) -> Chunk {
        let kind = self.kind;
        let skip_jit = self.skip_jit;
        let source_id = self.source_id;
        let has_mul_mod = self.code.len() >= 2
            && self.code.windows(2).any(|w| {
                w[0].op == Op::Mul
                    && w[1].op == Op::Mod
                    && w[1].a == w[0].dst
                    && w[1].b != w[0].dst
            });
        let shared = Arc::new(ChunkCode {
            name: self.name,
            param_count: self.param_count,
            fn_length: self.fn_length,
            max_regs: self.max_regs,
            is_async: self.is_async,
            is_generator: self.is_generator,
            is_arrow: self.is_arrow,
            is_method: self.is_method,
            is_strict: self.is_strict,
            is_class_ctor: self.is_class_ctor,
            is_derived_ctor: self.is_derived_ctor,
            default_skip_jit: skip_jit,
            has_rest_param: self.has_rest_param,
            uses_arguments: self.uses_arguments,
            has_mul_mod,
            default_kind: kind,
            span: self.span,
            code: self.code.into_boxed_slice(),
            consts: self.consts.into_boxed_slice(),
            prop_ic_atoms: self.prop_ic_atoms.into_boxed_slice(),
            obj_site_keys: self.obj_site_keys.into_boxed_slice(),
            upvalues: self.upvalues.into_boxed_slice(),
            spans: self.spans.into_boxed_slice(),
            local_names: self.local_names.into_boxed_slice(),
            call_sites: self.call_sites.into_boxed_slice(),
            iter_close_regions: self.iter_close_regions.into_boxed_slice(),
            wide_handlers: self.wide_handlers.into_boxed_slice(),
            template_sites: self.template_sites.into_boxed_slice(),
            type_hints: self.type_hints,
        });
        Chunk {
            shared,
            prop_ics: Box::new([]),
            obj_sites: Box::new([]),
            chunk_base: 0,
            hot_count: 0,
            source_id,
            kind,
            skip_jit,
        }
    }
}

/// Per-VM runtime wrapper around an immutable `Arc<ChunkCode>`.
///
/// Cold chunks (~85–90% of functions in large 100+ module apps) pay **0 bytes** for
/// `prop_ics` and `obj_sites` until their first execution (`ensure_ics()`).
#[derive(Debug, Clone)]
pub struct Chunk {
    pub shared: Arc<ChunkCode>,
    /// Lazily materialized per-VM inline caches (`len() == 0` when cold, `== shared.prop_ic_atoms.len()` when warm).
    pub prop_ics: Box<[PropIc]>,
    /// Lazily materialized per-VM object-literal shape caches (`len() == 0` when cold, `== shared.obj_site_keys.len()` when warm).
    pub obj_sites: Box<[ObjectLiteralSite]>,
    /// Base offset added to raw `Op::CreateClosure` indices in `shared.code` so `ChunkCode` stays immutable.
    pub chunk_base: u32,
    /// Hotness counter (incremented on calls & loop backedges to trigger JIT tier-up).
    pub hot_count: u32,
    pub source_id: SourceId,
    pub kind: ChunkKind,
    pub skip_jit: bool,
}

const _: () = assert!(std::mem::size_of::<Chunk>() <= 64);

impl Deref for Chunk {
    type Target = ChunkCode;
    #[inline(always)]
    fn deref(&self) -> &ChunkCode {
        &self.shared
    }
}

impl Chunk {
    pub fn new(name: Option<Atom>) -> Self {
        ChunkBuilder::new(name).finish()
    }

    /// Instantiate a cold per-VM `Chunk` sharing `shared` (`1` refcount bump, `0` heap allocs).
    #[inline]
    pub fn from_shared(shared: Arc<ChunkCode>, source_id: SourceId) -> Self {
        let kind = shared.default_kind;
        let skip_jit = shared.default_skip_jit;
        Self {
            shared,
            prop_ics: Box::new([]),
            obj_sites: Box::new([]),
            chunk_base: 0,
            hot_count: 0,
            source_id,
            kind,
            skip_jit,
        }
    }

    /// Materialize per-VM `prop_ics` and `obj_sites` on first entry so interpreter and JIT
    /// raw pointers stay valid for the entire frame lifetime with zero per-op null checks.
    #[inline(always)]
    pub fn ensure_ics(&mut self) {
        if self.prop_ics.is_empty() && !self.shared.prop_ic_atoms.is_empty() {
            self.materialize_prop_ics_cold();
        }
        if self.obj_sites.is_empty() && !self.shared.obj_site_keys.is_empty() {
            self.materialize_obj_sites_cold();
        }
    }

    #[cold]
    #[inline(never)]
    fn materialize_prop_ics_cold(&mut self) {
        self.prop_ics = self
            .shared
            .prop_ic_atoms
            .iter()
            .map(|&atom| PropIc::new(atom))
            .collect::<Vec<_>>()
            .into_boxed_slice();
    }

    #[cold]
    #[inline(never)]
    fn materialize_obj_sites_cold(&mut self) {
        self.obj_sites = vec![ObjectLiteralSite::EMPTY; self.shared.obj_site_keys.len()]
            .into_boxed_slice();
    }

    /// Resolve a raw chunk-local `Op::CreateClosure` operand to its global VM chunk index.
    #[inline(always)]
    pub fn resolve_closure_chunk(&self, raw_idx: u32) -> u32 {
        raw_idx.wrapping_add(self.chunk_base)
    }

    /// Static number of property inline-cache sites in this chunk (safe even when cold).
    #[inline(always)]
    pub fn prop_ic_count(&self) -> usize {
        self.shared.prop_ic_atoms.len()
    }

    /// Static property `Atom` at `idx` (prefers materialized `prop_ics[idx].atom` so embedder
    /// rewrites such as Convex return-converter overrides are always observed).
    #[inline(always)]
    pub fn prop_ic_atom(&self, idx: usize) -> Atom {
        if let Some(ic) = self.prop_ics.get(idx) {
            ic.atom
        } else {
            self.shared.prop_ic_atoms[idx]
        }
    }

    #[inline(always)]
    pub fn prop_ic_atom_opt(&self, idx: usize) -> Option<Atom> {
        self.prop_ics
            .get(idx)
            .map(|ic| ic.atom)
            .or_else(|| self.shared.prop_ic_atoms.get(idx).copied())
    }

    /// Override the property `Atom` at IC site `idx` for this VM only (without mutating `Arc<ChunkCode>`).
    /// Used by embedders (e.g. Convex return-converter redirection) while keeping `ChunkCode` shared.
    #[inline]
    pub fn set_prop_ic_atom(&mut self, idx: usize, atom: Atom) {
        self.ensure_ics();
        if let Some(ic) = self.prop_ics.get_mut(idx) {
            *ic = PropIc::new(atom);
        }
    }

    /// Return materialized `PropIc` if warm, or an empty cold `PropIc::new(atom)` without allocating.
    #[inline(always)]
    pub fn prop_ic_or_empty(&self, idx: usize) -> PropIc {
        if let Some(ic) = self.prop_ics.get(idx) {
            *ic
        } else {
            PropIc::new(self.shared.prop_ic_atoms[idx])
        }
    }

    #[inline(always)]
    pub fn prop_ic_or_empty_opt(&self, idx: usize) -> Option<PropIc> {
        self.prop_ics
            .get(idx)
            .copied()
            .or_else(|| self.shared.prop_ic_atoms.get(idx).copied().map(PropIc::new))
    }

    /// Static number of object-literal sites in this chunk (safe even when cold).
    #[inline(always)]
    pub fn obj_site_count(&self) -> usize {
        self.shared.obj_site_keys.len()
    }

    #[inline(always)]
    pub fn obj_site_keys(&self, idx: usize) -> &[Atom] {
        &self.shared.obj_site_keys[idx]
    }

    #[inline(always)]
    pub fn obj_site_keys_opt(&self, idx: usize) -> Option<&[Atom]> {
        self.shared.obj_site_keys.get(idx).map(|k| &**k)
    }

    #[inline(always)]
    pub fn obj_site_cached_shape(&self, idx: usize) -> u32 {
        self.obj_sites.get(idx).map_or(u32::MAX, |s| s.cached_shape_id)
    }

    #[inline]
    pub fn set_obj_site_cached_shape(&mut self, idx: usize, shape_id: u32) {
        if self.obj_sites.is_empty() && !self.shared.obj_site_keys.is_empty() {
            self.materialize_obj_sites_cold();
        }
        if let Some(site) = self.obj_sites.get_mut(idx) {
            site.cached_shape_id = shape_id;
        }
    }

    /// Clear `type_hints` on this chunk (copy-on-write only when actually set).
    pub fn clear_type_hints(&mut self) {
        if self.shared.type_hints.is_some() {
            Arc::make_mut(&mut self.shared).type_hints = None;
        }
    }

    /// Approximate per-VM private heap bytes held by this chunk (excluding shared `Arc<ChunkCode>`).
    #[inline]
    pub fn approx_private_bytes(&self) -> usize {
        self.prop_ics.len() * std::mem::size_of::<PropIc>()
            + self.obj_sites.len() * std::mem::size_of::<ObjectLiteralSite>()
    }
}

/// Complete compiled program (chunk 0 is top-level script; 1..N are nested functions).
#[derive(Debug, Clone)]
pub struct CompiledProgram {
    pub chunks: Vec<Chunk>,
}

impl CompiledProgram {
    pub fn set_source_id(&mut self, source_id: SourceId) {
        for ch in &mut self.chunks {
            ch.source_id = source_id;
        }
    }

    /// Instantiate a cold copy of this program sharing every `Arc<ChunkCode>` (`0` bytecode copies).
    pub fn clone_shared(&self, source_id: SourceId) -> Self {
        Self {
            chunks: self
                .chunks
                .iter()
                .map(|ch| {
                    let mut c = Chunk::from_shared(Arc::clone(&ch.shared), source_id);
                    c.kind = ch.kind;
                    c.skip_jit = ch.skip_jit;
                    c
                })
                .collect(),
        }
    }

    /// Instantiate a cold copy preserving each chunk's `source_id`, `chunk_base`, `kind`, and
    /// `skip_jit`, while sharing `Arc<ChunkCode>` with zero per-VM `prop_ics`/`obj_sites` allocation.
    pub fn clone_shared_preserving_meta(&self) -> Self {
        Self {
            chunks: self
                .chunks
                .iter()
                .map(|ch| {
                    let mut c = Chunk::from_shared(Arc::clone(&ch.shared), ch.source_id);
                    c.chunk_base = ch.chunk_base;
                    c.kind = ch.kind;
                    c.skip_jit = ch.skip_jit;
                    c
                })
                .collect(),
        }
    }
}

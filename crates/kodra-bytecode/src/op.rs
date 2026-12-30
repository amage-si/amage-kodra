use kodra_ast::{Atom, SourceId, Span};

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
#[derive(Debug, Clone)]
pub struct ObjectLiteralSite {
    pub keys: Vec<Atom>,
    /// Cached final `ShapeId` once built on first execution (`u32::MAX` = uninitialized).
    pub cached_shape_id: u32,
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

/// A compiled function or top-level script chunk.
#[derive(Debug, Clone)]
pub struct Chunk {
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
    pub prop_ics: Vec<PropIc>,
    pub obj_sites: Vec<ObjectLiteralSite>,
    pub upvalues: Vec<UpvalueDesc>,
    /// Compact RLE bytecode PC -> source `Span` table (sorted ascending by `pc`).
    pub spans: Vec<PcSpanEntry>,
    /// Deduplicated local variable & parameter names (used for cold `ReferenceError` suggestions).
    pub local_names: Vec<Atom>,
    /// Sparse `obj.prop(...)` call-site metadata (sorted ascending by `call_pc`).
    pub call_sites: Vec<CallSiteInfo>,
    /// Zero-overhead unwind regions for `for..of` / `for await..of` (inner-to-outer).
    pub iter_close_regions: Vec<IterCloseRegion>,
    /// Out-of-line 32-bit handler targets for `Op::PushHandler` with `flags == 1`.
    pub wide_handlers: Vec<WideHandler>,
    /// Tagged template callsite `(cooked, raw)` string lists (`None` cooked = invalid escape -> `undefined`).
    pub template_sites: Vec<(Box<[Option<Box<str>>]>, Box<[Box<str>]>)>,
    /// Hotness counter (incremented on calls & loop backedges to trigger JIT tier-up).
    pub hot_count: u32,
    /// Optional TypeScript type hints preserved by `kodra-ts` for guarded Tier-2 specialization.
    pub type_hints: Option<Box<ChunkTypeHints>>,
}

impl Chunk {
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
            prop_ics: Vec::new(),
            obj_sites: Vec::new(),
            upvalues: Vec::new(),
            spans: Vec::new(),
            local_names: Vec::new(),
            call_sites: Vec::new(),
            iter_close_regions: Vec::new(),
            wide_handlers: Vec::new(),
            template_sites: Vec::new(),
            hot_count: 0,
            type_hints: None,
        }
    }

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
}

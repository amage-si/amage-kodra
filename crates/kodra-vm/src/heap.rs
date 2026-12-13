use crate::shape::{ShapeId, ShapeTable, INVALID_OBJ};
use crate::value::Value;
use kodra_ast::Atom;
use rustc_hash::FxHashMap;

pub const INLINE_SLOTS: usize = 6;
pub const NO_EXTRA: u32 = u32::MAX;
pub const NO_OVERFLOW: u32 = u32::MAX;
/// `JsObject.flags` bit 0: object is used as a prototype (mutations bump `Vm::proto_epoch`).
pub const FLAG_IS_PROTO: u8 = 1 << 0;
/// `JsObject.flags` bit 1: mark bit used by the arena mark-sweep GC.
pub const FLAG_GC_MARK: u8 = 1 << 1;
/// `JsObject.flags` bit 2: slot is currently on the GC free list.
pub const FLAG_GC_FREE: u8 = 1 << 2;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjKind {
    Plain = 0,
    Array = 1,
    Closure = 2,
    NativeFn = 3,
    BoundFn = 4,
    Map = 5,
    Set = 6,
    Date = 7,
    RegExp = 8,
    Error = 9,
    Promise = 10,
    Iterator = 11,
}

/// Cache-line-aligned (64-byte) JS Object.
///
/// Layout (guaranteed by `#[repr(C)]` for direct Cranelift JIT inline loads):
/// - offset  0: `shape: u32`
/// - offset  4: `kind: ObjKind (u8)`, `flags: u8`, `slot_len: u16`
/// - offset  8: `extra: u32` (handle into side table for Array/Closure/Map/etc.)
/// - offset 12: `overflow: u32` (`u32::MAX` when <= 6 properties)
/// - offset 16: `inline_slots: [Value; 6]` (48 bytes)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JsObject {
    pub shape: ShapeId,
    pub kind: ObjKind,
    pub flags: u8,
    pub slot_len: u16,
    pub extra: u32,
    pub overflow: u32,
    pub inline_slots: [Value; INLINE_SLOTS],
}

const _: () = assert!(std::mem::size_of::<JsObject>() == 64);

impl JsObject {
    #[inline]
    pub const fn new(shape: ShapeId, kind: ObjKind, extra: u32) -> Self {
        Self {
            shape,
            kind,
            flags: 0,
            slot_len: 0,
            extra,
            overflow: NO_OVERFLOW,
            inline_slots: [Value::UNDEFINED; INLINE_SLOTS],
        }
    }
}

#[derive(Debug, Clone)]
pub struct ClosureData {
    pub chunk_idx: u32,
    pub upvalues: Vec<u32>,
    /// Home prototype (for class methods `super.m()`) or superclass ctor (for `super(...)`).
    pub home_proto: u32,
}

#[derive(Debug, Clone, Copy)]
pub enum UpvalueState {
    /// Open: points directly to `vm.regs[stack_idx]`.
    Open(usize),
    /// Closed: owns the captured value after the defining frame returns.
    Closed(Value),
}

pub type NativeFnPtr = fn(&mut crate::vm::Vm, Value, &[Value]) -> Result<Value, Value>;

#[derive(Clone, Copy)]
pub struct NativeFnData {
    pub name: Atom,
    pub func: NativeFnPtr,
}

#[derive(Debug, Clone)]
pub struct BoundFnData {
    pub target: u32,
    pub bound_this: Value,
    pub bound_args: Vec<Value>,
}

/// Insertion-ordered JS `Map` backing store (using NaN-boxed `Value` key bits with `SameValueZero`).
#[derive(Debug, Clone, Default)]
pub struct MapData {
    pub entries: Vec<(Value, Value)>,
    pub index: FxHashMap<u64, usize>,
    pub live_count: usize,
}

#[derive(Debug, Clone, Default)]
pub struct SetData {
    pub items: Vec<Value>,
    pub index: FxHashMap<u64, usize>,
    pub live_count: usize,
}

#[derive(Debug, Clone)]
pub struct RegExpData {
    pub pattern: Box<str>,
    pub flags: Box<str>,
    pub last_index: usize,
}

#[derive(Debug, Clone)]
pub struct ErrorData {
    pub name: Box<str>,
    pub message: Box<str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromiseState {
    Pending,
    Fulfilled,
    Rejected,
}

#[derive(Debug, Clone)]
pub struct PromiseReaction {
    pub on_fulfilled: Option<Value>,
    pub on_rejected: Option<Value>,
    pub target_promise: u32,
}

#[derive(Debug, Clone)]
pub struct PromiseData {
    pub state: PromiseState,
    pub result: Value,
    pub reactions: Vec<PromiseReaction>,
}

#[derive(Debug, Clone)]
pub enum IterKind {
    Array(u32),
    String(u32),
    Map(u32),
    Set(u32),
    Empty,
}

#[derive(Debug, Clone)]
pub struct IterData {
    pub kind: IterKind,
    pub index: usize,
}

#[derive(Debug, Clone)]
pub struct Accessor {
    pub getter: Option<Value>,
    pub setter: Option<Value>,
}

/// `#[repr(C)]` flat array data header for zero-overhead JIT `GetElem` / `SetElem` fast paths.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArrayHeader {
    pub ptr: *mut Value,
    pub len: usize,
}

const _: () = assert!(std::mem::size_of::<ArrayHeader>() == 16);

/// Data-oriented contiguous arena heap.
///
/// Zero `Rc`, zero `RefCell`, zero per-object `malloc` for objects <= 6 properties.
pub struct Heap {
    pub objects: Vec<JsObject>,
    pub overflow_slots: Vec<Vec<Value>>,
    pub overflow_headers: Vec<ArrayHeader>,
    pub strings: Vec<Box<str>>,
    pub str_intern: FxHashMap<Box<str>, u32>,
    pub arrays: Vec<Vec<Value>>,
    pub array_headers: Vec<ArrayHeader>,
    pub closures: Vec<ClosureData>,
    pub upvalues: Vec<UpvalueState>,
    pub native_fns: Vec<NativeFnData>,
    pub bound_fns: Vec<BoundFnData>,
    pub maps: Vec<MapData>,
    pub sets: Vec<SetData>,
    pub dates: Vec<f64>,
    pub regexps: Vec<RegExpData>,
    pub errors: Vec<ErrorData>,
    pub promises: Vec<PromiseData>,
    pub iters: Vec<IterData>,
    pub symbols: Vec<Option<Box<str>>>,
    pub accessors: FxHashMap<(u32, Atom), Accessor>,
    pub shapes: ShapeTable,

    // Built-in prototype object IDs (initialized on VM startup)
    pub object_proto: u32,
    pub array_proto: u32,
    pub function_proto: u32,
    pub string_proto: u32,
    pub number_proto: u32,
    pub map_proto: u32,
    pub set_proto: u32,
    pub date_proto: u32,
    pub regexp_proto: u32,
    pub error_proto: u32,
    pub promise_proto: u32,

    // Cached root shapes for zero-lookup allocation in hot paths
    pub plain_root_shape: ShapeId,
    pub array_root_shape: ShapeId,
    pub fn_root_shape: ShapeId,
    pub map_root_shape: ShapeId,
    pub set_root_shape: ShapeId,
    pub date_root_shape: ShapeId,
    pub regexp_root_shape: ShapeId,
    pub error_root_shape: ShapeId,
    pub promise_root_shape: ShapeId,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

impl Heap {
    pub fn new() -> Self {
        let mut heap = Self {
            objects: Vec::with_capacity(4096),
            overflow_slots: Vec::with_capacity(256),
            overflow_headers: Vec::with_capacity(256),
            strings: Vec::with_capacity(2048),
            str_intern: FxHashMap::with_capacity_and_hasher(2048, Default::default()),
            arrays: Vec::with_capacity(1024),
            array_headers: Vec::with_capacity(1024),
            closures: Vec::with_capacity(256),
            upvalues: Vec::with_capacity(256),
            native_fns: Vec::with_capacity(256),
            bound_fns: Vec::with_capacity(32),
            maps: Vec::with_capacity(64),
            sets: Vec::with_capacity(64),
            dates: Vec::with_capacity(64),
            regexps: Vec::with_capacity(64),
            errors: Vec::with_capacity(32),
            promises: Vec::with_capacity(64),
            iters: Vec::with_capacity(64),
            symbols: Vec::with_capacity(32),
            accessors: FxHashMap::default(),
            shapes: ShapeTable::new(),
            object_proto: INVALID_OBJ,
            array_proto: INVALID_OBJ,
            function_proto: INVALID_OBJ,
            string_proto: INVALID_OBJ,
            number_proto: INVALID_OBJ,
            map_proto: INVALID_OBJ,
            set_proto: INVALID_OBJ,
            date_proto: INVALID_OBJ,
            regexp_proto: INVALID_OBJ,
            error_proto: INVALID_OBJ,
            promise_proto: INVALID_OBJ,
            plain_root_shape: 0,
            array_root_shape: 0,
            fn_root_shape: 0,
            map_root_shape: 0,
            set_root_shape: 0,
            date_root_shape: 0,
            regexp_root_shape: 0,
            error_root_shape: 0,
            promise_root_shape: 0,
        };
        // String 0 is always empty string ""
        heap.alloc_str("");
        heap
    }

    #[inline]
    pub fn alloc_str(&mut self, s: &str) -> u32 {
        if s.len() <= 32 {
            if let Some(&id) = self.str_intern.get(s) {
                return id;
            }
            let id = self.strings.len() as u32;
            let boxed: Box<str> = s.into();
            self.strings.push(boxed.clone());
            self.str_intern.insert(boxed, id);
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.into());
        id
    }

    #[inline]
    pub fn alloc_string(&mut self, s: String) -> u32 {
        if s.len() <= 32 {
            if let Some(&id) = self.str_intern.get(s.as_str()) {
                return id;
            }
            let id = self.strings.len() as u32;
            let boxed: Box<str> = s.into_boxed_str();
            self.strings.push(boxed.clone());
            self.str_intern.insert(boxed, id);
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.into_boxed_str());
        id
    }

    #[inline]
    pub fn str_ref(&self, id: u32) -> &str {
        &self.strings[id as usize]
    }

    #[inline]
    pub fn alloc_obj(&mut self, shape: ShapeId, kind: ObjKind, extra: u32) -> u32 {
        let id = self.objects.len() as u32;
        self.objects.push(JsObject::new(shape, kind, extra));
        id
    }

    #[inline]
    pub fn alloc_plain_obj(&mut self) -> u32 {
        self.alloc_obj(self.plain_root_shape, ObjKind::Plain, NO_EXTRA)
    }

    /// Allocate a plain object directly in a cached final `ShapeId` with its initial slot values!
    #[inline]
    pub fn alloc_literal_obj(&mut self, shape: ShapeId, vals: &[Value]) -> u32 {
        let id = self.objects.len() as u32;
        let mut obj = JsObject::new(shape, ObjKind::Plain, NO_EXTRA);
        obj.slot_len = vals.len() as u16;
        let inline_n = vals.len().min(INLINE_SLOTS);
        obj.inline_slots[..inline_n].copy_from_slice(&vals[..inline_n]);
        if vals.len() > INLINE_SLOTS {
            let mut ov = vals[INLINE_SLOTS..].to_vec();
            let hdr = ArrayHeader { ptr: ov.as_mut_ptr(), len: ov.len() };
            let ov_id = self.overflow_slots.len() as u32;
            self.overflow_slots.push(ov);
            self.overflow_headers.push(hdr);
            obj.overflow = ov_id;
        }
        self.objects.push(obj);
        id
    }

    #[inline]
    pub fn sync_overflow_header(&mut self, ov_id: usize) {
        let ov = &mut self.overflow_slots[ov_id];
        self.overflow_headers[ov_id] = ArrayHeader {
            ptr: ov.as_mut_ptr(),
            len: ov.len(),
        };
    }

    #[inline]
    pub fn mark_as_proto(&mut self, obj_id: u32) {
        if obj_id != INVALID_OBJ && (obj_id as usize) < self.objects.len() {
            self.objects[obj_id as usize].flags |= FLAG_IS_PROTO;
        }
    }

    #[inline]
    pub fn is_proto(&self, obj_id: u32) -> bool {
        (obj_id as usize) < self.objects.len()
            && (self.objects[obj_id as usize].flags & FLAG_IS_PROTO) != 0
    }

    #[inline]
    pub fn alloc_array(&mut self, mut elems: Vec<Value>) -> u32 {
        let arr_id = self.arrays.len() as u32;
        let hdr = ArrayHeader {
            ptr: elems.as_mut_ptr(),
            len: elems.len(),
        };
        self.arrays.push(elems);
        self.array_headers.push(hdr);
        self.alloc_obj(self.array_root_shape, ObjKind::Array, arr_id)
    }

    #[inline]
    pub fn sync_array_header(&mut self, arr_id: usize) {
        let arr = &mut self.arrays[arr_id];
        self.array_headers[arr_id] = ArrayHeader {
            ptr: arr.as_mut_ptr(),
            len: arr.len(),
        };
    }

    pub fn sync_all_array_headers(&mut self) {
        for (i, arr) in self.arrays.iter_mut().enumerate() {
            self.array_headers[i] = ArrayHeader {
                ptr: arr.as_mut_ptr(),
                len: arr.len(),
            };
        }
    }

    #[inline]
    pub fn alloc_closure(&mut self, chunk_idx: u32, upvalues: Vec<u32>) -> u32 {
        let cid = self.closures.len() as u32;
        self.closures.push(ClosureData {
            chunk_idx,
            upvalues,
            home_proto: INVALID_OBJ,
        });
        self.alloc_obj(self.fn_root_shape, ObjKind::Closure, cid)
    }

    #[inline]
    pub fn alloc_native_fn(&mut self, name: Atom, func: NativeFnPtr) -> u32 {
        let nid = self.native_fns.len() as u32;
        self.native_fns.push(NativeFnData { name, func });
        self.alloc_obj(self.fn_root_shape, ObjKind::NativeFn, nid)
    }

    #[inline]
    pub fn alloc_error(&mut self, name: &str, message: String) -> u32 {
        let eid = self.errors.len() as u32;
        self.errors.push(ErrorData {
            name: name.into(),
            message: message.into_boxed_str(),
        });
        let obj = self.alloc_obj(self.error_root_shape, ObjKind::Error, eid);
        let name_val = Value::from_str_id(self.alloc_str(name));
        let msg_val = Value::from_str_id(self.alloc_str(&self.errors[eid as usize].message.clone()));
        self.set_own_prop(obj, kodra_ast::atoms::NAME, name_val);
        self.set_own_prop(obj, kodra_ast::atoms::MESSAGE, msg_val);
        obj
    }

    #[inline]
    pub fn get_slot(&self, obj_id: u32, slot: u16) -> Value {
        let obj = &self.objects[obj_id as usize];
        let idx = slot as usize;
        if idx < INLINE_SLOTS {
            obj.inline_slots[idx]
        } else {
            self.overflow_slots[obj.overflow as usize][idx - INLINE_SLOTS]
        }
    }

    #[inline]
    pub fn set_slot(&mut self, obj_id: u32, slot: u16, val: Value) {
        let idx = slot as usize;
        if idx < INLINE_SLOTS {
            let obj = &mut self.objects[obj_id as usize];
            obj.inline_slots[idx] = val;
            if slot + 1 > obj.slot_len {
                obj.slot_len = slot + 1;
            }
        } else {
            let ov_idx = idx - INLINE_SLOTS;
            let mut ov_id = self.objects[obj_id as usize].overflow;
            if ov_id == NO_OVERFLOW {
                let mut v = Vec::with_capacity(8);
                let hdr = ArrayHeader { ptr: v.as_mut_ptr(), len: 0 };
                ov_id = self.overflow_slots.len() as u32;
                self.overflow_slots.push(v);
                self.overflow_headers.push(hdr);
                self.objects[obj_id as usize].overflow = ov_id;
            }
            let ov = &mut self.overflow_slots[ov_id as usize];
            if ov_idx >= ov.len() {
                ov.resize(ov_idx + 1, Value::UNDEFINED);
                self.overflow_headers[ov_id as usize] = ArrayHeader {
                    ptr: ov.as_mut_ptr(),
                    len: ov.len(),
                };
            }
            ov[ov_idx] = val;
            if slot + 1 > self.objects[obj_id as usize].slot_len {
                self.objects[obj_id as usize].slot_len = slot + 1;
            }
        }
    }

    #[inline]
    pub fn get_own_prop(&self, obj_id: u32, key: Atom) -> Option<Value> {
        let shape = self.objects[obj_id as usize].shape;
        let slot = self.shapes.get(shape).lookup(key)?;
        Some(self.get_slot(obj_id, slot))
    }

    /// Set own property, transitioning shape if new, returning `(old_shape, new_shape, slot)`.
    #[inline]
    pub fn set_own_prop(&mut self, obj_id: u32, key: Atom, val: Value) -> (ShapeId, ShapeId, u16) {
        let old_shape = self.objects[obj_id as usize].shape;
        if let Some(slot) = self.shapes.get(old_shape).lookup(key) {
            self.set_slot(obj_id, slot, val);
            return (old_shape, old_shape, slot);
        }
        let (new_shape, slot) = self.shapes.transition_add(old_shape, key);
        self.objects[obj_id as usize].shape = new_shape;
        self.set_slot(obj_id, slot, val);
        (old_shape, new_shape, slot)
    }

    pub fn delete_own_prop(&mut self, obj_id: u32, key: Atom) -> bool {
        let old_shape = self.objects[obj_id as usize].shape;
        let (new_shape, removed) = self.shapes.without_key(old_shape, key);
        let Some(rem_slot) = removed else {
            return true;
        };
        let old_len = self.objects[obj_id as usize].slot_len as usize;
        let mut vals = Vec::with_capacity(old_len.saturating_sub(1));
        for s in 0..old_len {
            if s != rem_slot as usize {
                vals.push(self.get_slot(obj_id, s as u16));
            }
        }
        self.objects[obj_id as usize].shape = new_shape;
        self.objects[obj_id as usize].slot_len = vals.len() as u16;
        let inline_n = vals.len().min(INLINE_SLOTS);
        self.objects[obj_id as usize].inline_slots[..inline_n].copy_from_slice(&vals[..inline_n]);
        if vals.len() > INLINE_SLOTS {
            let ov_id = self.objects[obj_id as usize].overflow;
            if ov_id != NO_OVERFLOW {
                self.overflow_slots[ov_id as usize] = vals[INLINE_SLOTS..].to_vec();
                self.sync_overflow_header(ov_id as usize);
            } else {
                let mut v = vals[INLINE_SLOTS..].to_vec();
                let hdr = ArrayHeader { ptr: v.as_mut_ptr(), len: v.len() };
                let id = self.overflow_slots.len() as u32;
                self.overflow_slots.push(v);
                self.overflow_headers.push(hdr);
                self.objects[obj_id as usize].overflow = id;
            }
        }
        true
    }

    /// Lookup property walking the prototype chain. Returns `(value, owner_obj_id, slot_if_found)`.
    #[inline]
    pub fn get_prop_chain(&self, obj_id: u32, key: Atom) -> Option<(Value, u32, u16)> {
        let mut cur = obj_id;
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            let shape_id = self.objects[cur as usize].shape;
            let shape = self.shapes.get(shape_id);
            if let Some(slot) = shape.lookup(key) {
                return Some((self.get_slot(cur, slot), cur, slot));
            }
            cur = shape.proto;
            depth += 1;
        }
        None
    }

    #[inline]
    pub fn set_proto(&mut self, obj_id: u32, new_proto: u32) {
        self.mark_as_proto(new_proto);
        let old_shape = self.objects[obj_id as usize].shape;
        let new_shape = self.shapes.with_proto(old_shape, new_proto);
        self.objects[obj_id as usize].shape = new_shape;
    }

    #[inline]
    pub fn get_proto(&self, obj_id: u32) -> u32 {
        let shape = self.objects[obj_id as usize].shape;
        self.shapes.get(shape).proto
    }
}

/// Canonical key for Map/Set (`SameValueZero`: `-0` == `+0`, `NaN` == `NaN`, string equality by content).
#[inline]
pub fn map_key_hash(heap: &Heap, v: Value) -> u64 {
    if v.is_int() {
        let i = v.as_int_unchecked();
        return if i == 0 { 0u64 } else { Value::from_int(i).bits() };
    }
    if let Some(f) = v.as_f64() {
        if f == 0.0 {
            return 0u64;
        }
        if f.is_nan() {
            return Value::NAN.bits();
        }
        let i = f as i32;
        if (i as f64) == f {
            return Value::from_int(i).bits();
        }
        return f.to_bits();
    }
    if let Some(sid) = v.as_str_id() {
        // Hash string contents directly so non-interned strings (>32 bytes) match!
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        0x517cc1b727220a95u64.hash(&mut h);
        heap.str_ref(sid).hash(&mut h);
        return h.finish() | 1;
    }
    v.bits()
}

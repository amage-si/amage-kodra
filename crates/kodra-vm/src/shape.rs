use kodra_ast::Atom;
use rustc_hash::FxHashMap;
use std::fmt;
use std::sync::atomic::{AtomicPtr, AtomicU8, Ordering};

const _: () = assert!(std::mem::size_of::<Atom>() == 4);

pub type ShapeId = u32;
pub const INVALID_OBJ: u32 = u32::MAX;

/// 3-bit ECMA-262 data property attribute flags stored compactly per slot on `Shape`.
pub const SHAPE_ATTR_WRITABLE: u8 = 1 << 0;
pub const SHAPE_ATTR_ENUMERABLE: u8 = 1 << 1;
pub const SHAPE_ATTR_CONFIGURABLE: u8 = 1 << 2;
pub const SHAPE_ATTR_DEFAULT: u8 =
    SHAPE_ATTR_WRITABLE | SHAPE_ATTR_ENUMERABLE | SHAPE_ATTR_CONFIGURABLE;

const SHAPE_ATTR_FLAG_NON_DEFAULT: u8 = 1 << 0;
const SHAPE_ATTR_FLAG_NON_ENUM: u8 = 1 << 1;
const SHAPE_ATTR_FLAG_NON_WRITABLE: u8 = 1 << 2;
const SHAPE_ATTR_FLAG_NON_CONFIGURABLE: u8 = 1 << 3;

#[inline]
fn compute_attr_flags(attrs: &[u8]) -> u8 {
    let mut flags = 0u8;
    for &a in attrs {
        let masked = a & SHAPE_ATTR_DEFAULT;
        if masked != SHAPE_ATTR_DEFAULT {
            flags |= SHAPE_ATTR_FLAG_NON_DEFAULT;
            if (masked & SHAPE_ATTR_ENUMERABLE) == 0 {
                flags |= SHAPE_ATTR_FLAG_NON_ENUM;
            }
            if (masked & SHAPE_ATTR_WRITABLE) == 0 {
                flags |= SHAPE_ATTR_FLAG_NON_WRITABLE;
            }
            if (masked & SHAPE_ATTR_CONFIGURABLE) == 0 {
                flags |= SHAPE_ATTR_FLAG_NON_CONFIGURABLE;
            }
        }
    }
    flags
}

/// Shapes with `<= SMALL_SHAPE_THRESHOLD` properties fit in a single 64-byte cache line
/// (`16 × 4B = 64B`), scan in ~2–4 cycles via auto-vectorized `u32` compares, and never
/// allocate a `prop_index` hash map.
const SMALL_SHAPE_THRESHOLD: usize = 16;

/// For large shapes (`> 16` properties), materialize `prop_index` lazily only after this many
/// `lookup()` calls on that shape. Intermediate shapes created linearly while building built-in
/// prototypes or large array-like plain objects are looked up a few times and incur ZERO `FxHashMap` allocations!
const LAZY_INDEX_MIN_LOOKUPS: u8 = 2;

#[derive(Debug, Clone, Default)]
struct ShapeRare {
    proto_transitions: Option<FxHashMap<u32, ShapeId>>,
    prop_attrs: Option<Vec<u8>>,
    /// 64-bit bloom filter of own accessor `Atom`s present on objects carrying this shape
    /// (`0` when `!has_own_accessor`, `u64::MAX` when marked via legacy atom-less `mark_accessor_shape`).
    own_accessor_bloom: u64,
}

/// Hidden class (V8 `Map` / SpiderMonkey `Shape`) describing object layout and prototype.
///
/// Objects created with the same property insertion order share a single `ShapeId`.
/// Inline caches compare `obj.shape == ic.shape_id` in 1 instruction and index `inline_slots[slot]`.
/// Cold spill maps (`proto_transitions`, `prop_attrs`) are bundled into a single 8B `Option<Box<ShapeRare>>`
/// so `Shape` stays **96 bytes** even with full 3-bit per-property data attributes!
pub struct Shape {
    pub proto: u32,
    fast_len: u8,
    lookup_hits: AtomicU8,
    /// `true` iff any object with this shape may carry an own accessor in `Heap::accessors`.
    /// Propagated through `transition_add`, `with_proto`, and `without_key` so `GetProp` ICs
    /// can safely bypass `FLAG_HAS_OWN_META` (non-enumerable/non-writable data properties)
    /// while remaining 100% sound on own getters/setters.
    pub has_own_accessor: bool,
    /// Summary bitmask of non-default 3-bit property attributes across `prop_order`:
    /// `0` means every property has default `{ writable: true, enumerable: true, configurable: true }`
    /// and `rare.prop_attrs` is `None` (ZERO overhead on normal objects!).
    attr_flags: u8,
    pub prop_order: Vec<Atom>,
    fast_transitions: [(Atom, ShapeId); 4],
    /// L2-TDM: Cache-friendly single-allocation flat open-addressing property lookup table
    /// (`[header: (cap_mask | (count << 32)), entry_i: (atom.0 | ((slot + 1) << 32))]`).
    /// Built lazily after `LAZY_INDEX_MIN_LOOKUPS` lookups on shapes with `> SMALL_SHAPE_THRESHOLD` keys.
    prop_index: AtomicPtr<u64>,
    transitions: Option<Box<FxHashMap<Atom, ShapeId>>>,
    /// Rare side-data (`proto_transitions` & per-slot 3-bit `prop_attrs`), allocated ONLY when used.
    rare: Option<Box<ShapeRare>>,
}

const _: () = assert!(std::mem::size_of::<Shape>() <= 96);

impl Drop for Shape {
    #[inline]
    fn drop(&mut self) {
        let ptr = *self.prop_index.get_mut();
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated via `Layout::array::<u64>(1 + cap)` in `build_prop_index`,
            // with `cap_mask = cap - 1` stored in low 32 bits of header word `*ptr`.
            unsafe {
                let cap = ((*ptr as u32) as usize) + 1;
                let layout = std::alloc::Layout::array::<u64>(1 + cap).unwrap_unchecked();
                std::alloc::dealloc(ptr as *mut u8, layout);
            }
        }
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shape")
            .field("proto", &self.proto)
            .field("prop_order", &self.prop_order)
            .field("fast_len", &self.fast_len)
            .field("has_own_accessor", &self.has_own_accessor)
            .field("attr_flags", &self.attr_flags)
            .field("has_prop_index", &self.has_prop_index())
            .finish()
    }
}

impl Clone for Shape {
    fn clone(&self) -> Self {
        Self {
            proto: self.proto,
            fast_len: self.fast_len,
            lookup_hits: AtomicU8::new(0),
            has_own_accessor: self.has_own_accessor,
            attr_flags: self.attr_flags,
            prop_order: self.prop_order.clone(),
            fast_transitions: self.fast_transitions,
            prop_index: AtomicPtr::new(std::ptr::null_mut()),
            transitions: self.transitions.clone(),
            rare: self.rare.clone(),
        }
    }
}

impl Shape {
    #[inline]
    fn new(proto: u32) -> Self {
        Self {
            proto,
            fast_len: 0,
            lookup_hits: AtomicU8::new(0),
            has_own_accessor: false,
            attr_flags: 0,
            prop_order: Vec::new(),
            fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
            prop_index: AtomicPtr::new(std::ptr::null_mut()),
            transitions: None,
            rare: None,
        }
    }

    #[inline(always)]
    fn prop_attrs_slice(&self) -> Option<&[u8]> {
        self.rare.as_deref().and_then(|r| r.prop_attrs.as_deref())
    }

    #[inline(always)]
    fn rare_with_attrs_and_bloom(
        attrs: Option<Vec<u8>>,
        own_accessor_bloom: u64,
    ) -> Option<Box<ShapeRare>> {
        if attrs.is_none() && own_accessor_bloom == 0 {
            return None;
        }
        Some(Box::new(ShapeRare {
            proto_transitions: None,
            prop_attrs: attrs,
            own_accessor_bloom,
        }))
    }

    /// 64-bit bloom filter of own accessor `Atom`s on this shape (`0` when `!has_own_accessor`,
    /// `u64::MAX` when marked without specific atoms).
    #[inline(always)]
    pub fn own_accessor_bloom(&self) -> u64 {
        if !self.has_own_accessor {
            return 0;
        }
        self.rare
            .as_deref()
            .map_or(u64::MAX, |r| r.own_accessor_bloom)
    }

    /// Fast 1-cycle negative filter for own accessors on this shape: returns `false` iff objects
    /// with this shape DEFINITELY do not carry an own accessor for `atom`.
    #[inline(always)]
    pub fn may_have_own_accessor(&self, atom: Atom) -> bool {
        if !self.has_own_accessor {
            return false;
        }
        let bloom = self
            .rare
            .as_deref()
            .map_or(u64::MAX, |r| r.own_accessor_bloom);
        (bloom & (1u64 << (atom.0 & 63))) != 0
    }

    /// Returns `true` iff at least one property in this shape has non-default `{w, e, c}` attributes.
    #[inline(always)]
    pub fn has_non_default_attrs(&self) -> bool {
        self.attr_flags != 0
    }

    /// Returns `true` iff at least one property in this shape has `enumerable: false`.
    #[inline(always)]
    pub fn has_non_enumerable(&self) -> bool {
        (self.attr_flags & SHAPE_ATTR_FLAG_NON_ENUM) != 0
    }

    /// Returns `true` iff at least one property in this shape has `writable: false`.
    #[inline(always)]
    pub fn has_non_writable(&self) -> bool {
        (self.attr_flags & SHAPE_ATTR_FLAG_NON_WRITABLE) != 0
    }

    /// Returns `true` iff at least one property in this shape has `configurable: false`.
    #[inline(always)]
    pub fn has_non_configurable(&self) -> bool {
        (self.attr_flags & SHAPE_ATTR_FLAG_NON_CONFIGURABLE) != 0
    }

    /// 3-bit data property attributes for `slot` (`SHAPE_ATTR_DEFAULT` when default).
    #[inline(always)]
    pub fn slot_attrs(&self, slot: u16) -> u8 {
        if self.attr_flags == 0 {
            return SHAPE_ATTR_DEFAULT;
        }
        match self.prop_attrs_slice() {
            None => SHAPE_ATTR_DEFAULT,
            Some(v) => v.get(slot as usize).copied().unwrap_or(SHAPE_ATTR_DEFAULT),
        }
    }

    /// Returns `true` iff property at `slot` is enumerable (1-cycle when `attr_flags == 0`).
    #[inline(always)]
    pub fn is_enumerable(&self, slot: u16) -> bool {
        !self.has_non_enumerable() || (self.slot_attrs(slot) & SHAPE_ATTR_ENUMERABLE) != 0
    }

    /// Returns `true` iff property at `slot` is writable (1-cycle when `attr_flags == 0`).
    #[inline(always)]
    pub fn is_writable(&self, slot: u16) -> bool {
        !self.has_non_writable() || (self.slot_attrs(slot) & SHAPE_ATTR_WRITABLE) != 0
    }

    /// Returns `true` iff property at `slot` is configurable (1-cycle when `attr_flags == 0`).
    #[inline(always)]
    pub fn is_configurable(&self, slot: u16) -> bool {
        !self.has_non_configurable() || (self.slot_attrs(slot) & SHAPE_ATTR_CONFIGURABLE) != 0
    }

    #[inline(always)]
    fn record_transition(&mut self, key: Atom, next: ShapeId) {
        let len = self.fast_len as usize;
        if len < 4 {
            self.fast_transitions[len] = (key, next);
            self.fast_len = (len + 1) as u8;
        } else {
            self.transitions
                .get_or_insert_with(|| Box::new(FxHashMap::default()))
                .insert(key, next);
        }
    }

    #[inline(always)]
    pub fn has_prop_index(&self) -> bool {
        !self.prop_index.load(Ordering::Acquire).is_null()
    }

    #[inline(always)]
    pub fn prop_index_len(&self) -> Option<usize> {
        let ptr = self.prop_index.load(Ordering::Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: header word holds `(cap_mask | (count << 32))`.
            Some(unsafe { (*ptr >> 32) as usize })
        }
    }

    #[inline(always)]
    fn hash_atom(raw: u32) -> usize {
        let mut h = raw.wrapping_mul(0x9E37_79B1);
        h ^= h >> 16;
        h as usize
    }

    #[inline(always)]
    unsafe fn probe_flat_table(ptr: *const u64, key: Atom) -> Option<u16> {
        let hdr = unsafe { *ptr };
        let mask = (hdr as u32) as usize;
        let table = unsafe { ptr.add(1) };
        let raw = key.0;
        let mut idx = Self::hash_atom(raw) & mask;
        loop {
            let entry = unsafe { *table.add(idx) };
            if entry == 0 {
                return None;
            }
            if (entry as u32) == raw {
                return Some(((entry >> 32) - 1) as u16);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    #[inline(never)]
    fn build_prop_index(&self) -> *const u64 {
        let existing = self.prop_index.load(Ordering::Acquire);
        if !existing.is_null() {
            return existing;
        }
        let len = self.prop_order.len();
        let cap = len.saturating_mul(2).next_power_of_two().max(64);
        let mask = cap - 1;
        let layout = std::alloc::Layout::array::<u64>(1 + cap).expect("prop_index layout overflow");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut u64 };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        unsafe {
            *ptr = (mask as u64) | ((len as u64) << 32);
            let table = ptr.add(1);
            for (i, &k) in self.prop_order.iter().enumerate() {
                let raw = k.0;
                let mut idx = Self::hash_atom(raw) & mask;
                while *table.add(idx) != 0 {
                    idx = (idx + 1) & mask;
                }
                *table.add(idx) = (raw as u64) | (((i as u64) + 1) << 32);
            }
        }
        match self.prop_index.compare_exchange(
            std::ptr::null_mut(),
            ptr,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => ptr as *const u64,
            Err(winner) => {
                unsafe {
                    std::alloc::dealloc(ptr as *mut u8, layout);
                }
                winner as *const u64
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn lookup_linear_sse2(&self, slice: &[Atom], raw: u32) -> Option<u16> {
        use std::arch::x86_64::{
            _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_movemask_ps, _mm_set1_epi32,
            __m128i,
        };
        let n = slice.len();
        let ptr = slice.as_ptr() as *const u32;
        let needle = unsafe { _mm_set1_epi32(raw as i32) };
        let mut i = 0usize;
        while i + 4 <= n {
            let chunk = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
            let cmp = unsafe { _mm_cmpeq_epi32(chunk, needle) };
            let mask = unsafe { _mm_movemask_ps(_mm_castsi128_ps(cmp)) };
            if mask != 0 {
                return Some((i + (mask.trailing_zeros() as usize)) as u16);
            }
            i += 4;
        }
        while i < n {
            if unsafe { *ptr.add(i) } == raw {
                return Some(i as u16);
            }
            i += 1;
        }
        None
    }

    #[inline(always)]
    fn lookup_linear(&self, key: Atom) -> Option<u16> {
        let slice = self.prop_order.as_slice();
        let raw = key.0;
        let n = slice.len();
        #[cfg(target_arch = "x86_64")]
        if n >= 5 && n <= SMALL_SHAPE_THRESHOLD {
            // SAFETY: `Atom` is `#[repr(transparent)]` around `u32`, and SSE2 is baseline on x86_64.
            return unsafe { self.lookup_linear_sse2(slice, raw) };
        }
        for (i, &k) in slice.iter().enumerate() {
            if k.0 == raw {
                return Some(i as u16);
            }
        }
        None
    }

    #[inline(never)]
    fn lookup_large(&self, key: Atom) -> Option<u16> {
        let ptr = self.prop_index.load(Ordering::Acquire);
        if !ptr.is_null() {
            return unsafe { Self::probe_flat_table(ptr, key) };
        }
        let hits = self.lookup_hits.load(Ordering::Relaxed);
        if hits < LAZY_INDEX_MIN_LOOKUPS {
            self.lookup_hits.store(hits + 1, Ordering::Relaxed);
            return self.lookup_linear(key);
        }
        let table = self.build_prop_index();
        unsafe { Self::probe_flat_table(table, key) }
    }

    #[inline(always)]
    pub fn lookup(&self, key: Atom) -> Option<u16> {
        if self.prop_order.len() <= SMALL_SHAPE_THRESHOLD {
            self.lookup_linear(key)
        } else {
            self.lookup_large(key)
        }
    }

    /// Lookup without bumping `lookup_hits` or materializing a throwaway `prop_index` table
    /// (used inside `ShapeTable::transition_add` when leaving a transient intermediate shape).
    #[inline(always)]
    fn lookup_no_alloc(&self, key: Atom) -> Option<u16> {
        let ptr = self.prop_index.load(Ordering::Acquire);
        if !ptr.is_null() {
            return unsafe { Self::probe_flat_table(ptr, key) };
        }
        self.lookup_linear(key)
    }

    #[inline]
    pub fn prop_count(&self) -> usize {
        self.prop_order.len()
    }
}

#[derive(Debug, Clone)]
pub struct ShapeTable {
    pub shapes: Vec<Shape>,
    root_by_proto: FxHashMap<u32, ShapeId>,
    accessor_variants: FxHashMap<ShapeId, ShapeId>,
    accessor_bloom_variants: FxHashMap<(ShapeId, u64), ShapeId>,
    clean_variants: FxHashMap<ShapeId, ShapeId>,
    attr_add_transitions: FxHashMap<(ShapeId, Atom, u8), ShapeId>,
    attr_mod_transitions: FxHashMap<(ShapeId, u16, u8), ShapeId>,
    /// First object id that does not belong to the active `RequestCheckpoint` (`u32::MAX` = none).
    local_proto_wm: u32,
    /// `true` once a shape hanging off a request-local prototype (`proto >= local_proto_wm`) was
    /// requested. Shapes outlive the request while that prototype's object id is recycled, so
    /// every `proto_epoch`-guarded cache has to be invalidated when the request is rolled back.
    local_proto_linked: bool,
}

impl Default for ShapeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeTable {
    pub fn new() -> Self {
        let mut table = Self {
            // Startup registers ~1,155 built-in prototype shapes; 1,280 avoids 4 Vec reallocs on cold start.
            shapes: Vec::with_capacity(1280),
            root_by_proto: FxHashMap::with_capacity_and_hasher(64, Default::default()),
            accessor_variants: FxHashMap::default(),
            accessor_bloom_variants: FxHashMap::default(),
            clean_variants: FxHashMap::default(),
            attr_add_transitions: FxHashMap::default(),
            attr_mod_transitions: FxHashMap::default(),
            local_proto_wm: u32::MAX,
            local_proto_linked: false,
        };
        // Shape 0: empty object with null prototype (patched/replaced once Object.prototype exists)
        table.root_for_proto(INVALID_OBJ);
        table
    }

    #[inline]
    pub fn get(&self, id: ShapeId) -> &Shape {
        &self.shapes[id as usize]
    }

    /// Iterate over all unique prototype object IDs referenced by any `Shape` in this table.
    /// Every shape inherits its `proto` from a `root_for_proto(proto)` entry (~35 protos vs 1,200+ shapes).
    #[inline]
    pub fn root_protos(&self) -> impl Iterator<Item = u32> + '_ {
        self.root_by_proto.keys().copied()
    }

    /// Start tracking prototypes allocated from object id `wm` onwards as request-local.
    pub(crate) fn set_local_proto_watermark(&mut self, wm: u32) {
        self.local_proto_wm = wm;
        self.local_proto_linked = false;
    }

    /// `true` iff any shape was linked to a request-local prototype since the watermark was set.
    #[inline]
    pub(crate) fn local_proto_linked(&self) -> bool {
        self.local_proto_linked
    }

    /// Every way of obtaining a shape for a *new* `(proto, layout)` pair goes through
    /// `root_for_proto` or `with_proto`, so noting the link in both is exhaustive.
    #[inline(always)]
    fn note_proto_link(&mut self, proto: u32) {
        if proto >= self.local_proto_wm && proto != INVALID_OBJ {
            self.local_proto_linked = true;
        }
    }

    #[inline]
    pub fn root_for_proto(&mut self, proto: u32) -> ShapeId {
        self.note_proto_link(proto);
        if let Some(&id) = self.root_by_proto.get(&proto) {
            return id;
        }
        let id = self.shapes.len() as ShapeId;
        self.shapes.push(Shape::new(proto));
        self.root_by_proto.insert(proto, id);
        id
    }

    /// Transition from `from` by adding property `key`, returning `(new_shape, slot_index)`.
    #[inline]
    pub fn transition_add(&mut self, from: ShapeId, key: Atom) -> (ShapeId, u16) {
        let parent = &self.shapes[from as usize];
        // Fast path 1: 4-entry inline polymorphic transition array (zero hashing, zero FxHashMap alloc!)
        let fast_len = parent.fast_len as usize;
        for i in 0..fast_len {
            let (fk, fnext) = parent.fast_transitions[i];
            if fk == key {
                return (fnext, parent.prop_order.len() as u16);
            }
        }
        // Fast path 2: property already exists in `from` (do not build a throwaway HashMap on transient parent!)
        if let Some(slot) = parent.lookup_no_alloc(key) {
            return (from, slot);
        }
        // Fast path 3: cached outgoing transition in spill map (only allocated if > 4 children)
        if fast_len == 4 {
            if let Some(ref map) = parent.transitions {
                if let Some(&next) = map.get(&key) {
                    return (next, parent.prop_order.len() as u16);
                }
            }
        }
        // Cold path: create a new child Shape (ZERO eager `prop_index` alloc/clone!)
        let parent_len = parent.prop_order.len();
        let new_len = parent_len + 1;
        let slot = parent_len as u16;
        let mut prop_order = Vec::with_capacity(new_len);
        prop_order.extend_from_slice(&parent.prop_order);
        prop_order.push(key);
        let proto = parent.proto;
        let has_own_accessor = parent.has_own_accessor;
        let own_acc_bloom = parent.own_accessor_bloom();
        let attr_flags = parent.attr_flags;
        let prop_attrs = parent.prop_attrs_slice().map(|pa| {
            let mut v = Vec::with_capacity(new_len);
            v.extend_from_slice(pa);
            v.push(SHAPE_ATTR_DEFAULT);
            v
        });
        let next_id = self.shapes.len() as ShapeId;
        self.shapes.push(Shape {
            proto,
            fast_len: 0,
            lookup_hits: AtomicU8::new(0),
            has_own_accessor,
            attr_flags,
            prop_order,
            fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
            prop_index: AtomicPtr::new(std::ptr::null_mut()),
            transitions: None,
            rare: Shape::rare_with_attrs_and_bloom(prop_attrs, own_acc_bloom),
        });
        self.shapes[from as usize].record_transition(key, next_id);
        (next_id, slot)
    }

    /// Transition from `from` by adding property `key` with explicit 3-bit data attributes `attrs`.
    /// When `attrs == SHAPE_ATTR_DEFAULT`, delegates directly to `transition_add` with zero overhead.
    #[inline]
    pub fn transition_add_with_attrs(
        &mut self,
        from: ShapeId,
        key: Atom,
        attrs: u8,
    ) -> (ShapeId, u16) {
        let attrs = attrs & SHAPE_ATTR_DEFAULT;
        if attrs == SHAPE_ATTR_DEFAULT {
            return self.transition_add(from, key);
        }
        if let Some(&cached) = self.attr_add_transitions.get(&(from, key, attrs)) {
            let slot = self.shapes[from as usize].prop_order.len() as u16;
            return (cached, slot);
        }
        if let Some(existing_slot) = self.shapes[from as usize].lookup_no_alloc(key) {
            let next = self.transition_set_attr(from, existing_slot, attrs);
            return (next, existing_slot);
        }
        let parent = &self.shapes[from as usize];
        let parent_len = parent.prop_order.len();
        let new_len = parent_len + 1;
        let slot = parent_len as u16;
        let mut prop_order = Vec::with_capacity(new_len);
        prop_order.extend_from_slice(&parent.prop_order);
        prop_order.push(key);
        let mut pa = Vec::with_capacity(new_len);
        match parent.prop_attrs_slice() {
            Some(existing) => pa.extend_from_slice(existing),
            None => pa.resize(parent_len, SHAPE_ATTR_DEFAULT),
        }
        pa.push(attrs);
        let attr_flags = compute_attr_flags(&pa);
        let proto = parent.proto;
        let has_own_accessor = parent.has_own_accessor;
        let own_acc_bloom = parent.own_accessor_bloom();
        let next_id = self.shapes.len() as ShapeId;
        self.shapes.push(Shape {
            proto,
            fast_len: 0,
            lookup_hits: AtomicU8::new(0),
            has_own_accessor,
            attr_flags,
            prop_order,
            fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
            prop_index: AtomicPtr::new(std::ptr::null_mut()),
            transitions: None,
            rare: Shape::rare_with_attrs_and_bloom(Some(pa), own_acc_bloom),
        });
        self.attr_add_transitions.insert((from, key, attrs), next_id);
        (next_id, slot)
    }

    /// Transition an existing slot `slot` of shape `from` to new 3-bit data attributes `attrs`.
    /// Never mutates shapes in-place so existing ICs observe the new `ShapeId` cleanly.
    #[inline]
    pub fn transition_set_attr(&mut self, from: ShapeId, slot: u16, attrs: u8) -> ShapeId {
        let attrs = attrs & SHAPE_ATTR_DEFAULT;
        if self.shapes[from as usize].slot_attrs(slot) == attrs {
            return from;
        }
        if let Some(&cached) = self.attr_mod_transitions.get(&(from, slot, attrs)) {
            return cached;
        }
        let parent = &self.shapes[from as usize];
        let len = parent.prop_order.len();
        debug_assert!((slot as usize) < len);
        let mut pa = match parent.prop_attrs_slice() {
            Some(existing) => existing.to_vec(),
            None => vec![SHAPE_ATTR_DEFAULT; len],
        };
        if pa.len() < len {
            pa.resize(len, SHAPE_ATTR_DEFAULT);
        }
        pa[slot as usize] = attrs;
        let attr_flags = compute_attr_flags(&pa);
        let proto = parent.proto;
        let has_own_accessor = parent.has_own_accessor;
        let own_acc_bloom = parent.own_accessor_bloom();
        let next_id = if attr_flags == 0 {
            let keys = parent.prop_order.clone();
            let base = self.shape_for_keys(proto, &keys);
            if has_own_accessor {
                self.mark_accessor_shape_with_bloom(base, own_acc_bloom)
            } else {
                base
            }
        } else {
            let prop_order = parent.prop_order.clone();
            let id = self.shapes.len() as ShapeId;
            self.shapes.push(Shape {
                proto,
                fast_len: 0,
                lookup_hits: AtomicU8::new(0),
                has_own_accessor,
                attr_flags,
                prop_order,
                fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
                prop_index: AtomicPtr::new(std::ptr::null_mut()),
                transitions: None,
                rare: Shape::rare_with_attrs_and_bloom(Some(pa), own_acc_bloom),
            });
            id
        };
        self.attr_mod_transitions.insert((from, slot, attrs), next_id);
        next_id
    }

    /// Build or fetch the final shape for a static object literal `{ k0, k1, ... }`.
    pub fn shape_for_keys(&mut self, base_proto: u32, keys: &[Atom]) -> ShapeId {
        let mut shape = self.root_for_proto(base_proto);
        for &k in keys {
            let (next, _) = self.transition_add(shape, k);
            shape = next;
        }
        shape
    }

    /// Build or fetch the canonical shape for `(keys, attrs)` with per-slot 3-bit data attributes.
    pub fn shape_for_keys_with_attrs(
        &mut self,
        base_proto: u32,
        keys: &[Atom],
        attrs: &[u8],
    ) -> ShapeId {
        debug_assert_eq!(keys.len(), attrs.len());
        let mut shape = self.root_for_proto(base_proto);
        for (&k, &a) in keys.iter().zip(attrs.iter()) {
            let (next, _) = self.transition_add_with_attrs(shape, k, a);
            shape = next;
        }
        shape
    }

    /// Transition to an identical layout with `has_own_accessor = true` and conservative
    /// `own_accessor_bloom = u64::MAX` (for callers without a specific `Atom`).
    /// Never mutates clean shapes in place so existing `GetProp` ICs on `from` automatically miss!
    pub fn mark_accessor_shape(&mut self, from: ShapeId) -> ShapeId {
        if self.shapes[from as usize].has_own_accessor
            && self.shapes[from as usize].own_accessor_bloom() == u64::MAX
        {
            return from;
        }
        if let Some(&cached) = self.accessor_variants.get(&from) {
            return cached;
        }
        let acc_id = self.mark_accessor_shape_with_bloom(from, u64::MAX);
        self.accessor_variants.insert(from, acc_id);
        acc_id
    }

    /// Transition `from` by adding own accessor `atom` into `ShapeRare::own_accessor_bloom`
    /// without mutating shared shapes in place.
    #[inline]
    pub fn transition_add_own_accessor(&mut self, from: ShapeId, atom: Atom) -> ShapeId {
        let bit = 1u64 << (atom.0 & 63);
        let cur_bloom = self.shapes[from as usize].own_accessor_bloom();
        let new_bloom = cur_bloom | bit;
        if self.shapes[from as usize].has_own_accessor && cur_bloom == new_bloom {
            return from;
        }
        self.mark_accessor_shape_with_bloom(from, new_bloom)
    }

    /// Transition `from` to an identical layout with `has_own_accessor = true` and exact
    /// `own_accessor_bloom = bloom` (OR-ed with any existing bloom on `from`).
    pub fn mark_accessor_shape_with_bloom(&mut self, from: ShapeId, bloom: u64) -> ShapeId {
        let cur_sh = &self.shapes[from as usize];
        let cur_bloom = cur_sh.own_accessor_bloom();
        let combined = cur_bloom | bloom;
        if cur_sh.has_own_accessor && cur_bloom == combined {
            return from;
        }
        let clean_base = if cur_sh.has_own_accessor {
            self.clean_variants.get(&from).copied().unwrap_or(from)
        } else {
            from
        };
        if let Some(&cached) = self.accessor_bloom_variants.get(&(clean_base, combined)) {
            return cached;
        }
        let proto = self.shapes[from as usize].proto;
        let prop_order = self.shapes[from as usize].prop_order.clone();
        let attr_flags = self.shapes[from as usize].attr_flags;
        let prop_attrs = self.shapes[from as usize]
            .prop_attrs_slice()
            .map(|s| s.to_vec());
        let acc_id = self.shapes.len() as ShapeId;
        self.shapes.push(Shape {
            proto,
            fast_len: 0,
            lookup_hits: AtomicU8::new(0),
            has_own_accessor: true,
            attr_flags,
            prop_order,
            fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
            prop_index: AtomicPtr::new(std::ptr::null_mut()),
            transitions: None,
            rare: Shape::rare_with_attrs_and_bloom(prop_attrs, combined),
        });
        self.accessor_bloom_variants
            .insert((clean_base, combined), acc_id);
        if !self.shapes[clean_base as usize].has_own_accessor {
            self.clean_variants.insert(acc_id, clean_base);
        }
        acc_id
    }

    /// Transition an accessor shape back to its clean (`has_own_accessor = false`) equivalent
    /// once all own accessors have been removed or overwritten with data properties (e.g. Zod lazy getters).
    pub fn clear_accessor_shape(&mut self, from: ShapeId) -> ShapeId {
        if !self.shapes[from as usize].has_own_accessor {
            return from;
        }
        if let Some(&cached) = self.clean_variants.get(&from) {
            return cached;
        }
        let proto = self.shapes[from as usize].proto;
        let clean = if self.shapes[from as usize].prop_order.is_empty() {
            self.root_for_proto(proto)
        } else if let Some(pa) = self.shapes[from as usize]
            .prop_attrs_slice()
            .map(|s| s.to_vec())
        {
            let keys = self.shapes[from as usize].prop_order.clone();
            self.shape_for_keys_with_attrs(proto, &keys, &pa)
        } else {
            let keys = self.shapes[from as usize].prop_order.clone();
            self.shape_for_keys(proto, &keys)
        };
        self.clean_variants.insert(from, clean);
        self.accessor_variants.entry(clean).or_insert(from);
        clean
    }

    /// Transition to an identical layout with a different prototype.
    pub fn with_proto(&mut self, from: ShapeId, new_proto: u32) -> ShapeId {
        if self.shapes[from as usize].proto == new_proto {
            return from;
        }
        self.note_proto_link(new_proto);
        if let Some(ref rare) = self.shapes[from as usize].rare {
            if let Some(ref map) = rare.proto_transitions {
                if let Some(&cached) = map.get(&new_proto) {
                    return cached;
                }
            }
        }
        let had_acc = self.shapes[from as usize].has_own_accessor;
        let own_acc_bloom = self.shapes[from as usize].own_accessor_bloom();
        let base_next = if self.shapes[from as usize].prop_order.is_empty() {
            self.root_for_proto(new_proto)
        } else if let Some(pa) = self.shapes[from as usize]
            .prop_attrs_slice()
            .map(|s| s.to_vec())
        {
            let keys = self.shapes[from as usize].prop_order.clone();
            self.shape_for_keys_with_attrs(new_proto, &keys, &pa)
        } else {
            let keys = self.shapes[from as usize].prop_order.clone();
            self.shape_for_keys(new_proto, &keys)
        };
        let next = if had_acc {
            self.mark_accessor_shape_with_bloom(base_next, own_acc_bloom)
        } else {
            base_next
        };
        self.shapes[from as usize]
            .rare
            .get_or_insert_with(|| Box::new(ShapeRare::default()))
            .proto_transitions
            .get_or_insert_with(FxHashMap::default)
            .insert(new_proto, next);
        next
    }

    /// Create a fresh shape with `key` deleted (maintaining slot alignment via tombstone-free rebuild).
    pub fn without_key(&mut self, from: ShapeId, key: Atom) -> (ShapeId, Option<u16>) {
        let Some(removed_slot) = self.shapes[from as usize].lookup(key) else {
            return (from, None);
        };
        let proto = self.shapes[from as usize].proto;
        let had_acc = self.shapes[from as usize].has_own_accessor;
        let own_acc_bloom = self.shapes[from as usize].own_accessor_bloom();
        let rem_idx = removed_slot as usize;
        let base_next = if let Some(pa) = self.shapes[from as usize]
            .prop_attrs_slice()
            .map(|s| s.to_vec())
        {
            let mut rem_keys = Vec::with_capacity(self.shapes[from as usize].prop_order.len() - 1);
            let mut rem_attrs = Vec::with_capacity(rem_keys.capacity());
            for (i, &k) in self.shapes[from as usize].prop_order.iter().enumerate() {
                if i != rem_idx {
                    rem_keys.push(k);
                    rem_attrs.push(pa.get(i).copied().unwrap_or(SHAPE_ATTR_DEFAULT));
                }
            }
            if compute_attr_flags(&rem_attrs) == 0 {
                self.shape_for_keys(proto, &rem_keys)
            } else {
                self.shape_for_keys_with_attrs(proto, &rem_keys, &rem_attrs)
            }
        } else {
            let remaining: Vec<Atom> = self.shapes[from as usize]
                .prop_order
                .iter()
                .copied()
                .filter(|&k| k != key)
                .collect();
            self.shape_for_keys(proto, &remaining)
        };
        let next = if had_acc {
            self.mark_accessor_shape_with_bloom(base_next, own_acc_bloom)
        } else {
            base_next
        };
        (next, Some(removed_slot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_and_large_shape_lookup_transitions_and_delete() {
        assert!(std::mem::size_of::<Shape>() <= 96);
        let mut table = ShapeTable::new();
        let root = table.root_for_proto(42);
        let mut s = root;
        // Grow from 0 -> 24 properties (crossing SMALL_SHAPE_THRESHOLD = 16)
        for i in 0..24u32 {
            let (next, slot) = table.transition_add(s, Atom(100 + i));
            assert_eq!(slot, i as u16);
            s = next;
            let sh = table.get(s);
            assert_eq!(sh.prop_count(), (i + 1) as usize);
            if sh.prop_count() <= SMALL_SHAPE_THRESHOLD {
                assert!(!sh.has_prop_index());
            } else {
                // Lazy index is not eagerly built during `transition_add`!
                assert!(!sh.has_prop_index());
            }
            for j in 0..=i {
                assert_eq!(sh.lookup(Atom(100 + j)), Some(j as u16));
            }
            if sh.prop_count() > SMALL_SHAPE_THRESHOLD {
                // After > LAZY_INDEX_MIN_LOOKUPS lookups, lazy `prop_index` is materialized
                assert_eq!(sh.prop_index_len(), Some(sh.prop_count()));
            }
            assert_eq!(sh.lookup(Atom(999)), None);
        }

        // Adding existing property returns same shape and existing slot
        let (same, slot) = table.transition_add(s, Atom(103));
        assert_eq!(same, s);
        assert_eq!(slot, 3);

        // Repeat same transition path from root hits fast_transition MRU cache
        let s2 = table.shape_for_keys(42, &(0..24u32).map(|i| Atom(100 + i)).collect::<Vec<_>>());
        assert_eq!(s2, s);

        // Polymorphic branch from root preserves both transitions
        let (alt, alt_slot) = table.transition_add(root, Atom(500));
        assert_eq!(alt_slot, 0);
        assert_ne!(alt, table.transition_add(root, Atom(100)).0);
        assert_eq!(table.transition_add(root, Atom(500)), (alt, 0));

        // Delete from large shape (> 16) and from small shape (<= 16)
        let (s_del_large, rem) = table.without_key(s, Atom(105));
        assert_eq!(rem, Some(5));
        assert_eq!(table.get(s_del_large).prop_count(), 23);
        assert_eq!(table.get(s_del_large).lookup(Atom(105)), None);
        assert_eq!(table.get(s_del_large).lookup(Atom(106)), Some(5));

        let small = table.shape_for_keys(42, &[Atom(1), Atom(2), Atom(3)]);
        let (small_del, rem2) = table.without_key(small, Atom(2));
        assert_eq!(rem2, Some(1));
        assert_eq!(table.get(small_del).lookup(Atom(1)), Some(0));
        assert_eq!(table.get(small_del).lookup(Atom(2)), None);
        assert_eq!(table.get(small_del).lookup(Atom(3)), Some(1));

        // with_proto preserves key layout
        let re_proto = table.with_proto(small, 99);
        assert_eq!(table.get(re_proto).proto, 99);
        assert_eq!(table.get(re_proto).prop_order, vec![Atom(1), Atom(2), Atom(3)]);

        // Polymorphic fan-out > 4 children from the same root shape (inline 4 + map spill)
        let mut children = Vec::new();
        for k in 0..8u32 {
            let (cid, cslot) = table.transition_add(root, Atom(700 + k));
            assert_eq!(cslot, 0);
            children.push(cid);
        }
        for (k, &cid) in children.iter().enumerate() {
            assert_eq!(table.transition_add(root, Atom(700 + k as u32)), (cid, 0));
        }
    }
}

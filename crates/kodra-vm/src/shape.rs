use kodra_ast::Atom;
use rustc_hash::FxHashMap;
use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

pub type ShapeId = u32;
pub const INVALID_OBJ: u32 = u32::MAX;

/// Shapes with `<= SMALL_SHAPE_THRESHOLD` properties fit in a single 64-byte cache line
/// (`16 × 4B = 64B`), scan in ~2–4 cycles via auto-vectorized `u32` compares, and never
/// allocate a `prop_index` hash map.
const SMALL_SHAPE_THRESHOLD: usize = 16;

/// For large shapes (`> 16` properties), materialize `prop_index` lazily only after this many
/// `lookup()` calls on that shape. Intermediate shapes created linearly while building built-in
/// prototypes or large array-like plain objects are looked up a few times and incur ZERO `FxHashMap` allocations!
const LAZY_INDEX_MIN_LOOKUPS: u8 = 4;

/// Hidden class (V8 `Map` / SpiderMonkey `Shape`) describing object layout and prototype.
///
/// Objects created with the same property insertion order share a single `ShapeId`.
/// Inline caches compare `obj.shape == ic.shape_id` in 1 instruction and index `inline_slots[slot]`.
/// Cold spill maps are boxed/lazy so `Shape` shrinks from 160B -> 96B (better L1/L2 density and
/// keeps `ShapeTable::new()` under glibc's 128 KB `mmap` threshold on cold startup!).
pub struct Shape {
    pub proto: u32,
    fast_len: u8,
    lookup_hits: AtomicU8,
    /// `true` iff any object with this shape may carry an own accessor in `Heap::accessors`.
    /// Propagated through `transition_add`, `with_proto`, and `without_key` so `GetProp` ICs
    /// can safely bypass `FLAG_HAS_OWN_META` (non-enumerable/non-writable data properties)
    /// while remaining 100% sound on own getters/setters.
    pub has_own_accessor: bool,
    pub prop_order: Vec<Atom>,
    fast_transitions: [(Atom, ShapeId); 4],
    prop_index: OnceLock<Box<FxHashMap<Atom, u16>>>,
    transitions: Option<Box<FxHashMap<Atom, ShapeId>>>,
    proto_transitions: Option<Box<FxHashMap<u32, ShapeId>>>,
}

const _: () = assert!(std::mem::size_of::<Shape>() <= 96);

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shape")
            .field("proto", &self.proto)
            .field("prop_order", &self.prop_order)
            .field("fast_len", &self.fast_len)
            .field("has_own_accessor", &self.has_own_accessor)
            .field("has_prop_index", &self.prop_index.get().is_some())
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
            prop_order: self.prop_order.clone(),
            fast_transitions: self.fast_transitions,
            prop_index: OnceLock::new(),
            transitions: self.transitions.clone(),
            proto_transitions: self.proto_transitions.clone(),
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
            prop_order: Vec::new(),
            fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
            prop_index: OnceLock::new(),
            transitions: None,
            proto_transitions: None,
        }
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
    fn lookup_linear(&self, key: Atom) -> Option<u16> {
        let raw = key.0;
        for (i, &k) in self.prop_order.iter().enumerate() {
            if k.0 == raw {
                return Some(i as u16);
            }
        }
        None
    }

    #[inline(never)]
    fn lookup_large(&self, key: Atom) -> Option<u16> {
        if let Some(map) = self.prop_index.get() {
            return map.get(&key).copied();
        }
        let hits = self.lookup_hits.load(Ordering::Relaxed);
        if hits < LAZY_INDEX_MIN_LOOKUPS {
            self.lookup_hits.store(hits + 1, Ordering::Relaxed);
            return self.lookup_linear(key);
        }
        let map = self.prop_index.get_or_init(|| {
            let mut m =
                FxHashMap::with_capacity_and_hasher(self.prop_order.len(), Default::default());
            for (i, &k) in self.prop_order.iter().enumerate() {
                m.insert(k, i as u16);
            }
            Box::new(m)
        });
        map.get(&key).copied()
    }

    #[inline(always)]
    pub fn lookup(&self, key: Atom) -> Option<u16> {
        if self.prop_order.len() <= SMALL_SHAPE_THRESHOLD {
            self.lookup_linear(key)
        } else {
            self.lookup_large(key)
        }
    }

    /// Lookup without bumping `lookup_hits` or materializing a throwaway `prop_index` `FxHashMap`
    /// (used inside `ShapeTable::transition_add` when leaving a transient intermediate shape).
    #[inline(always)]
    fn lookup_no_alloc(&self, key: Atom) -> Option<u16> {
        if let Some(map) = self.prop_index.get() {
            return map.get(&key).copied();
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
    clean_variants: FxHashMap<ShapeId, ShapeId>,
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
            clean_variants: FxHashMap::default(),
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

    #[inline]
    pub fn root_for_proto(&mut self, proto: u32) -> ShapeId {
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
        let next_id = self.shapes.len() as ShapeId;
        self.shapes.push(Shape {
            proto,
            fast_len: 0,
            lookup_hits: AtomicU8::new(0),
            has_own_accessor,
            prop_order,
            fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
            prop_index: OnceLock::new(),
            transitions: None,
            proto_transitions: None,
        });
        self.shapes[from as usize].record_transition(key, next_id);
        (next_id, slot)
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

    /// Transition to an identical layout with `has_own_accessor = true`.
    /// Never mutates clean shapes in place so existing `GetProp` ICs on `from` automatically miss!
    pub fn mark_accessor_shape(&mut self, from: ShapeId) -> ShapeId {
        if self.shapes[from as usize].has_own_accessor {
            return from;
        }
        if let Some(&cached) = self.accessor_variants.get(&from) {
            return cached;
        }
        let proto = self.shapes[from as usize].proto;
        let prop_order = self.shapes[from as usize].prop_order.clone();
        let acc_id = self.shapes.len() as ShapeId;
        self.shapes.push(Shape {
            proto,
            fast_len: 0,
            lookup_hits: AtomicU8::new(0),
            has_own_accessor: true,
            prop_order,
            fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
            prop_index: OnceLock::new(),
            transitions: None,
            proto_transitions: None,
        });
        self.accessor_variants.insert(from, acc_id);
        self.clean_variants.insert(acc_id, from);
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
        if let Some(ref map) = self.shapes[from as usize].proto_transitions {
            if let Some(&cached) = map.get(&new_proto) {
                return cached;
            }
        }
        let had_acc = self.shapes[from as usize].has_own_accessor;
        let base_next = if self.shapes[from as usize].prop_order.is_empty() {
            self.root_for_proto(new_proto)
        } else {
            let keys = self.shapes[from as usize].prop_order.clone();
            self.shape_for_keys(new_proto, &keys)
        };
        let next = if had_acc {
            self.mark_accessor_shape(base_next)
        } else {
            base_next
        };
        self.shapes[from as usize]
            .proto_transitions
            .get_or_insert_with(|| Box::new(FxHashMap::default()))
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
        let remaining: Vec<Atom> = self.shapes[from as usize]
            .prop_order
            .iter()
            .copied()
            .filter(|&k| k != key)
            .collect();
        let base_next = self.shape_for_keys(proto, &remaining);
        let next = if had_acc {
            self.mark_accessor_shape(base_next)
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
                assert!(sh.prop_index.get().is_none());
            } else {
                // Lazy index is not eagerly built during `transition_add`!
                assert!(sh.prop_index.get().is_none());
            }
            for j in 0..=i {
                assert_eq!(sh.lookup(Atom(100 + j)), Some(j as u16));
            }
            if sh.prop_count() > SMALL_SHAPE_THRESHOLD {
                // After > LAZY_INDEX_MIN_LOOKUPS lookups, lazy `prop_index` is materialized
                assert_eq!(sh.prop_index.get().map(|m| m.len()), Some(sh.prop_count()));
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

use kodra_ast::Atom;
use rustc_hash::FxHashMap;

pub type ShapeId = u32;
pub const INVALID_OBJ: u32 = u32::MAX;

/// Shapes with `<= SMALL_SHAPE_THRESHOLD` properties use linear scan over `prop_order`
/// (`u32` compares inside a single cache line) and skip allocating/cloning `prop_index`.
const SMALL_SHAPE_THRESHOLD: usize = 8;

/// Hidden class (V8 `Map` / SpiderMonkey `Shape`) describing object layout and prototype.
///
/// Objects created with the same property insertion order share a single `ShapeId`.
/// Inline caches compare `obj.shape == ic.shape_id` in 1 instruction and index `inline_slots[slot]`.
#[derive(Debug, Clone)]
pub struct Shape {
    pub proto: u32,
    pub prop_order: Vec<Atom>,
    pub prop_index: FxHashMap<Atom, u16>,
    pub transitions: FxHashMap<Atom, ShapeId>,
    pub proto_transitions: FxHashMap<u32, ShapeId>,
    fast_transitions: [(Atom, ShapeId); 4],
    fast_len: u8,
}

impl Shape {
    fn new(proto: u32) -> Self {
        Self {
            proto,
            prop_order: Vec::new(),
            prop_index: FxHashMap::default(),
            transitions: FxHashMap::default(),
            proto_transitions: FxHashMap::default(),
            fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
            fast_len: 0,
        }
    }

    #[inline(always)]
    fn record_transition(&mut self, key: Atom, next: ShapeId) {
        let len = self.fast_len as usize;
        if len < 4 {
            self.fast_transitions[len] = (key, next);
            self.fast_len = (len + 1) as u8;
        } else {
            self.transitions.insert(key, next);
        }
    }

    #[inline(always)]
    pub fn lookup(&self, key: Atom) -> Option<u16> {
        if self.prop_order.len() <= SMALL_SHAPE_THRESHOLD {
            for (i, &k) in self.prop_order.iter().enumerate() {
                if k == key {
                    return Some(i as u16);
                }
            }
            None
        } else {
            self.prop_index.get(&key).copied()
        }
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
        };
        // Shape 0: empty object with null prototype (patched/replaced once Object.prototype exists)
        table.root_for_proto(INVALID_OBJ);
        table
    }

    #[inline]
    pub fn get(&self, id: ShapeId) -> &Shape {
        &self.shapes[id as usize]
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
        // Fast path 2: property already exists in `from`
        if let Some(slot) = parent.lookup(key) {
            return (from, slot);
        }
        // Fast path 3: cached outgoing transition in spill map (only allocated if > 4 children)
        if fast_len == 4 && !parent.transitions.is_empty() {
            if let Some(&next) = parent.transitions.get(&key) {
                return (next, parent.prop_order.len() as u16);
            }
        }
        // Cold path: create a new child Shape
        let parent_len = parent.prop_order.len();
        let new_len = parent_len + 1;
        let slot = parent_len as u16;
        let mut prop_order = Vec::with_capacity(new_len);
        prop_order.extend_from_slice(&parent.prop_order);
        prop_order.push(key);
        let prop_index = if new_len <= SMALL_SHAPE_THRESHOLD {
            FxHashMap::default()
        } else if new_len == SMALL_SHAPE_THRESHOLD + 1 {
            let mut map = FxHashMap::with_capacity_and_hasher(new_len, Default::default());
            for (i, &k) in prop_order.iter().enumerate() {
                map.insert(k, i as u16);
            }
            map
        } else {
            let mut map = parent.prop_index.clone();
            map.insert(key, slot);
            map
        };
        let proto = parent.proto;
        let next_id = self.shapes.len() as ShapeId;
        self.shapes.push(Shape {
            proto,
            prop_order,
            prop_index,
            transitions: FxHashMap::default(),
            proto_transitions: FxHashMap::default(),
            fast_transitions: [(Atom(u32::MAX), u32::MAX); 4],
            fast_len: 0,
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

    /// Transition to an identical layout with a different prototype.
    pub fn with_proto(&mut self, from: ShapeId, new_proto: u32) -> ShapeId {
        if self.shapes[from as usize].proto == new_proto {
            return from;
        }
        if let Some(&cached) = self.shapes[from as usize].proto_transitions.get(&new_proto) {
            return cached;
        }
        let keys = self.shapes[from as usize].prop_order.clone();
        let next = self.shape_for_keys(new_proto, &keys);
        self.shapes[from as usize].proto_transitions.insert(new_proto, next);
        next
    }

    /// Create a fresh shape with `key` deleted (maintaining slot alignment via tombstone-free rebuild).
    pub fn without_key(&mut self, from: ShapeId, key: Atom) -> (ShapeId, Option<u16>) {
        let Some(removed_slot) = self.shapes[from as usize].lookup(key) else {
            return (from, None);
        };
        let proto = self.shapes[from as usize].proto;
        let remaining: Vec<Atom> = self.shapes[from as usize]
            .prop_order
            .iter()
            .copied()
            .filter(|&k| k != key)
            .collect();
        let next = self.shape_for_keys(proto, &remaining);
        (next, Some(removed_slot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_and_large_shape_lookup_transitions_and_delete() {
        let mut table = ShapeTable::new();
        let root = table.root_for_proto(42);
        let mut s = root;
        // Grow from 0 -> 12 properties (crossing SMALL_SHAPE_THRESHOLD = 8)
        for i in 0..12u32 {
            let (next, slot) = table.transition_add(s, Atom(100 + i));
            assert_eq!(slot, i as u16);
            s = next;
            let sh = table.get(s);
            assert_eq!(sh.prop_count(), (i + 1) as usize);
            if sh.prop_count() <= SMALL_SHAPE_THRESHOLD {
                assert!(sh.prop_index.is_empty());
            } else {
                assert_eq!(sh.prop_index.len(), sh.prop_count());
            }
            for j in 0..=i {
                assert_eq!(sh.lookup(Atom(100 + j)), Some(j as u16));
            }
            assert_eq!(sh.lookup(Atom(999)), None);
        }

        // Adding existing property returns same shape and existing slot
        let (same, slot) = table.transition_add(s, Atom(103));
        assert_eq!(same, s);
        assert_eq!(slot, 3);

        // Repeat same transition path from root hits fast_transition MRU cache
        let s2 = table.shape_for_keys(42, &(0..12u32).map(|i| Atom(100 + i)).collect::<Vec<_>>());
        assert_eq!(s2, s);

        // Polymorphic branch from root preserves both transitions
        let (alt, alt_slot) = table.transition_add(root, Atom(500));
        assert_eq!(alt_slot, 0);
        assert_ne!(alt, table.transition_add(root, Atom(100)).0);
        assert_eq!(table.transition_add(root, Atom(500)), (alt, 0));

        // Delete from large shape (> 8) and from small shape (<= 8)
        let (s_del_large, rem) = table.without_key(s, Atom(105));
        assert_eq!(rem, Some(5));
        assert_eq!(table.get(s_del_large).prop_count(), 11);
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

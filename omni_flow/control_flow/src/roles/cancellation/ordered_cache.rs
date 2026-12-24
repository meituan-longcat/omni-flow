//! OrderedDict operations for bounded role caches without shifting history.
//!
//! Order is represented by links between stable keys. Removing one key touches
//! at most its two neighbours; eviction and a cache hit never walk the cache.
use ahash::AHashMap;
use std::hash::Hash;

struct Entry<K, V> {
    value: V,
    previous: Option<K>,
    next: Option<K>,
}

pub(super) struct OrderedCache<K, V> {
    entries: AHashMap<K, Entry<K, V>>,
    first: Option<K>,
    last: Option<K>,
}

impl<K: Eq + Hash + Clone, V> OrderedCache<K, V> {
    pub(super) fn new() -> Self {
        Self {
            entries: AHashMap::new(),
            first: None,
            last: None,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|entry| &entry.value)
    }
    /// Promote an existing key to MRU without removing/re-allocating when it
    /// is already the most recently used entry.
    pub(super) fn touch(&mut self, key: &K) -> Option<&V> {
        if !self.entries.contains_key(key) {
            return None;
        }
        if self.last.as_ref() != Some(key) {
            let entry = self.entries.get_mut(key).unwrap();
            let previous = entry.previous.take();
            let next = entry.next.take();
            if let Some(prev) = &previous {
                self.entries.get_mut(prev).unwrap().next = next.clone();
            } else {
                self.first = next.clone();
            }
            if let Some(nxt) = &next {
                self.entries.get_mut(nxt).unwrap().previous = previous;
            }
            let old_last = self.last.replace(key.clone());
            if let Some(last) = &old_last {
                self.entries.get_mut(last).unwrap().next = Some(key.clone());
            } else {
                self.first = Some(key.clone());
            }
            let entry = self.entries.get_mut(key).unwrap();
            entry.previous = old_last;
            entry.next = None;
        }
        self.entries.get(key).map(|entry| &entry.value)
    }

    pub(super) fn first(&self) -> Option<(&K, &V)> {
        let key = self.first.as_ref()?;
        Some((key, &self.entries.get(key)?.value))
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &K> {
        let mut current = self.first.as_ref();
        std::iter::from_fn(move || {
            let key = current?;
            current = self.entries.get(key)?.next.as_ref();
            Some(key)
        })
    }

    pub(super) fn remove(&mut self, key: &K) -> Option<V> {
        let entry = self.entries.remove(key)?;
        if let Some(previous) = &entry.previous {
            self.entries.get_mut(previous).unwrap().next = entry.next.clone();
        } else {
            self.first = entry.next.clone();
        }
        if let Some(next) = &entry.next {
            self.entries.get_mut(next).unwrap().previous = entry.previous;
        } else {
            self.last = entry.previous;
        }
        Some(entry.value)
    }

    /// Insert or replace at the MRU end, preserving the caller's timestamp.
    pub(super) fn insert(&mut self, key: K, value: V) -> Option<V> {
        let replaced = self.remove(&key);
        if let Some(last) = &self.last {
            self.entries.get_mut(last).unwrap().next = Some(key.clone());
        } else {
            self.first = Some(key.clone());
        }
        self.entries.insert(
            key.clone(),
            Entry {
                value,
                previous: self.last.take(),
                next: None,
            },
        );
        self.last = Some(key);
        replaced
    }

    pub(super) fn pop_first(&mut self) -> Option<(K, V)> {
        let key = self.first.clone()?;
        self.remove(&key).map(|value| (key, value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn remove_replace_and_front_eviction_match_ordered_dict() {
        let mut cache = OrderedCache::new();
        for key in 0..6 {
            assert_eq!(cache.insert(key, key * 10), None);
        }
        assert_eq!(
            cache.keys().copied().collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5]
        );
        assert_eq!(cache.remove(&2), Some(20));
        assert_eq!(cache.insert(0, 77), Some(0));
        assert_eq!(cache.remove(&5), Some(50));
        assert_eq!(cache.keys().copied().collect::<Vec<_>>(), [1, 3, 4, 0]);
        assert_eq!(cache.first(), Some((&1, &10)));
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.pop_first(), Some((1, 10)));
        assert_eq!(cache.pop_first(), Some((3, 30)));
        assert_eq!(cache.pop_first(), Some((4, 40)));
        assert_eq!(cache.pop_first(), Some((0, 77)));
        assert_eq!(cache.pop_first(), None);
        assert_eq!(cache.first(), None);
        assert_eq!(cache.len(), 0);
        cache.insert(9, 90);
        assert_eq!(cache.pop_first(), Some((9, 90)));
    }

    struct Key {
        id: usize,
        clones: Arc<AtomicUsize>,
    }
    impl Clone for Key {
        fn clone(&self) -> Self {
            self.clones.fetch_add(1, Ordering::Relaxed);
            Self {
                id: self.id,
                clones: self.clones.clone(),
            }
        }
    }
    impl PartialEq for Key {
        fn eq(&self, other: &Self) -> bool {
            self.id == other.id
        }
    }
    impl Eq for Key {}
    impl Hash for Key {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            self.id.hash(state);
        }
    }

    #[test]
    fn eviction_and_key_relink_touch_a_fixed_number_of_keys_after_history_grows() {
        // Count key-link rewrites in this representation, independently of
        // wall time. Unrelated retained keys are never copied or visited.
        for capacity in [8, 4096] {
            let clones = Arc::new(AtomicUsize::new(0));
            let key = |id| Key {
                id,
                clones: clones.clone(),
            };
            let mut cache = OrderedCache::new();
            for index in 0..capacity {
                cache.insert(key(index), index);
            }
            clones.store(0, Ordering::Relaxed);
            assert_eq!(cache.remove(&key(capacity / 2)), Some(capacity / 2));
            cache.insert(key(capacity / 2), 99);
            assert_eq!(
                cache.pop_first().map(|(key, value)| (key.id, value)),
                Some((0, 0))
            );
            assert!(clones.load(Ordering::Relaxed) <= 8);
            assert_eq!(cache.len(), capacity - 1);
        }
    }
}

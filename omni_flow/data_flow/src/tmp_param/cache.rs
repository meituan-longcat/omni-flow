//! A ref-only LRU, not another allocator. Callers hold owner locks before this
//! cache lock, never the reverse. Removed entries must be dropped outside it.
use super::{BufferLease,buffer::ResourceIdentity};
use crate::{memory::StorageMedium, types::{DataFlowError, Result}};
use serde_json::Value;
use std::{cmp::Reverse, collections::{BTreeMap, HashMap, HashSet}, sync::Arc};

pub(super) struct Cached { pub lease: Arc<BufferLease>, pub aux: Option<Value> }
struct TierEntry { pool: Option<String>, tier: u8, value: Cached, stamp: u64 }
#[derive(Default)]
pub(super) struct Cache {
    entries: HashMap<String, Vec<TierEntry>>,
    order: BTreeMap<u64, (String, Option<String>)>,
    clock: u64,
    count: usize,
}
fn identity(lease: &Arc<BufferLease>) -> usize { Arc::as_ptr(lease) as usize }
fn pool_key(lease: &BufferLease) -> Option<String> {
    lease.tensor().ok().map(|t| t.allocation().location.pool.clone())
}
fn storage_tier(lease: &BufferLease) -> u8 {
    match lease.tensor() {
        Ok(tensor) => match tensor.allocation().location.storage {
            StorageMedium::Device { .. } => 0,
            StorageMedium::Host { .. } => 1,
            StorageMedium::File { .. } => 2,
        },
        Err(_) => 1,
    }
}
fn compatible_for_tiering(existing: &BufferLease, incoming: &BufferLease) -> bool {
    match (existing.tensor(), incoming.tensor()) {
        (Ok(a), Ok(b)) => a.spec() == b.spec(),
        _ => false,
    }
}
impl Cache {
    fn select_index(list: &[TierEntry], preferred_pools: &[String]) -> Option<usize> {
        if list.is_empty() { return None; }
        for wanted in preferred_pools {
            if let Some(pos) = list.iter().position(|e| e.pool.as_deref() == Some(wanted.as_str())) {
                return Some(pos);
            }
        }
        list.iter()
            .enumerate()
            .min_by_key(|(_, e)| (e.tier, Reverse(e.stamp)))
            .map(|(idx, _)| idx)
    }
    fn remove_entry(&mut self, key: &str, pool: &Option<String>) -> Option<Cached> {
        let list = self.entries.get_mut(key)?;
        let pos = list.iter().position(|e| &e.pool == pool)?;
        let entry = list.remove(pos);
        self.order.remove(&entry.stamp);
        self.count -= 1;
        if list.is_empty() {
            self.entries.remove(key);
        }
        Some(entry.value)
    }
    fn remove_all_for_key(&mut self, key: &str) -> Vec<Cached> {
        let Some(list) = self.entries.remove(key) else { return Vec::new(); };
        let mut retired = Vec::with_capacity(list.len());
        for entry in list {
            self.order.remove(&entry.stamp);
            self.count -= 1;
            retired.push(entry.value);
        }
        retired
    }
    pub fn reclaim_location(&mut self,location:&crate::memory::Location,count:usize)->Vec<Cached> {
        let idle=self.idle_resources();let mut allocations=HashSet::new();let mut targets=Vec::new();
        for (key, pool) in self.order.values() {
            let Some(entry)=self.entries.get(key).and_then(|list|list.iter().find(|e|&e.pool==pool)) else {continue;};
            if !idle.contains_key(&entry.value.lease.resource_identity()) {continue;}
            let Ok(tensor)=entry.value.lease.tensor() else {continue;};
            let allocation=tensor.allocation();if &allocation.location!=location {continue;}
            let identity=(allocation.slot,allocation.generation);
            if allocations.len()>=count && !allocations.contains(&identity) {continue;}
            allocations.insert(identity);targets.push((key.clone(), pool.clone()));
        }
        targets.into_iter().filter_map(|(key, pool)| self.remove_entry(&key, &pool)).collect()
    }
    pub fn len(&self) -> usize { self.count }
    pub fn hit_count(&self, keys: &[&str]) -> usize { keys.iter().filter(|key|self.entries.contains_key(**key)).count() }
    pub fn peek_preferred(&self, key: &str, preferred_pools: &[String]) -> Option<&Arc<BufferLease>> {
        let list = self.entries.get(key)?;
        let idx = Self::select_index(list, preferred_pools)?;
        Some(&list[idx].value.lease)
    }
    pub fn has_pool(&self, key: &str, pool: &str) -> bool {
        self.entries
            .get(key)
            .is_some_and(|list| list.iter().any(|e| e.pool.as_deref() == Some(pool)))
    }
    pub fn peek_pool_cached(&self, key: &str, pool: &str) -> Option<Cached> {
        let entry = self
            .entries
            .get(key)?
            .iter()
            .find(|e| e.pool.as_deref() == Some(pool))?;
        Some(Cached { lease: entry.value.lease.clone(), aux: entry.value.aux.clone() })
    }
    /// Inspect each physical resource once. Counts are temporary cache-key
    /// indexes; no second persistent reference ledger is maintained.
    fn idle_resources(&self)->HashMap<ResourceIdentity,(usize,usize)> {
        let mut groups:HashMap<ResourceIdentity,HashMap<usize,(&Arc<BufferLease>,usize)>>=HashMap::new();
        for list in self.entries.values() {
            for entry in list {
                let lease=&entry.value.lease;
                let wrapper=groups.entry(lease.resource_identity()).or_default().entry(identity(lease)).or_insert((lease,0));wrapper.1+=1;
            }
        }
        groups.into_iter().filter_map(|(resource,wrappers)| {
            if !wrappers.values().all(|(lease,count)|Arc::strong_count(lease)==*count) {return None;}
            if !BufferLease::cache_only(wrappers.values().map(|(lease,_)|*lease).collect()) {return None;}
            Some((resource,(wrappers.values().map(|(_,count)|count).sum(),wrappers.values().next().unwrap().0.charged_bytes())))
        }).collect()
    }
    fn check_ticks(&self, count: usize) -> Result<()> {
        self.clock.checked_add(count as u64).ok_or_else(|| DataFlowError::Exhausted("temporary cache clock".into())).map(|_| ())
    }
    fn touch_entry(&mut self, key: &str, idx: usize) {
        let list = self.entries.get_mut(key).unwrap();
        let entry = &mut list[idx];
        self.order.remove(&entry.stamp);
        self.clock += 1;
        entry.stamp = self.clock;
        self.order.insert(self.clock, (key.to_owned(), entry.pool.clone()));
    }
    /// Complete metadata preflight before replacing keys or evicting entries.
    pub fn publish(&mut self, values: Vec<(String,Cached)>, limit: usize) -> Result<Vec<Cached>> {
        self.check_ticks(values.len())?;
        let mut protected_pairs: HashSet<(&str, Option<String>)> = HashSet::with_capacity(values.len());
        let mut projected = self.count as isize;
        for (key, value) in &values {
            let incoming_pool = pool_key(&value.lease);
            protected_pairs.insert((key.as_str(), incoming_pool.clone()));
            if let Some(list) = self.entries.get(key) {
                let compatible = list.first().is_some_and(|e| compatible_for_tiering(&e.value.lease, &value.lease));
                if !compatible {
                    for existing in list {
                        protected_pairs.insert((key.as_str(), existing.pool.clone()));
                    }
                    projected += 1 - (list.len() as isize);
                } else if !list.iter().any(|e| e.pool == incoming_pool) {
                    projected += 1;
                }
            } else {
                projected += 1;
            }
        }
        let need = (projected.max(0) as usize).saturating_sub(limit);
        let idle = self.idle_resources();
        let victims: Vec<(String, Option<String>)> = self
            .order
            .values()
            .filter(|(key, pool)| {
                !protected_pairs.contains(&(key.as_str(), pool.clone()))
                    && self
                        .entries
                        .get(key)
                        .and_then(|list| list.iter().find(|e| &e.pool == pool))
                        .is_some_and(|e| idle.contains_key(&e.value.lease.resource_identity()))
            })
            .take(need)
            .cloned()
            .collect();
        if victims.len() < need { return Err(DataFlowError::Exhausted("temporary cache entry budget; entries in use".into())); }
        let mut retired: Vec<Cached> = victims
            .into_iter()
            .filter_map(|(key, pool)| self.remove_entry(&key, &pool))
            .collect();
        for (key, value) in values {
            let incoming_pool = pool_key(&value.lease);
            let incoming_tier = storage_tier(&value.lease);
            if let Some(list) = self.entries.get(&key) {
                let compatible = list.first().is_some_and(|e| compatible_for_tiering(&e.value.lease, &value.lease));
                if !compatible {
                    retired.extend(self.remove_all_for_key(&key));
                } else if list.iter().any(|e| e.pool == incoming_pool) {
                    if let Some(old) = self.remove_entry(&key, &incoming_pool) {
                        retired.push(old);
                    }
                }
            }
            self.clock += 1;
            let stamp = self.clock;
            self.order.insert(stamp, (key.clone(), incoming_pool.clone()));
            self.entries.entry(key).or_default().push(TierEntry {
                pool: incoming_pool,
                tier: incoming_tier,
                value,
                stamp,
            });
            self.count += 1;
        }
        Ok(retired)
    }
    /// Best-effort insertion of an asynchronously demoted cold replica.
    /// Never overwrites an existing entry on the same pool or conflicts with a
    /// newer incompatible spec, and silently skips if cache capacity cannot
    /// free an idle slot.
    pub fn publish_demoted(&mut self, key: String, value: Cached, limit: usize) -> std::result::Result<Vec<Cached>, Cached> {
        if limit == 0 || self.check_ticks(1).is_err() { return Err(value); }
        let incoming_pool = pool_key(&value.lease);
        let incoming_tier = storage_tier(&value.lease);
        if let Some(list) = self.entries.get(&key) {
            if list.iter().any(|e| e.pool == incoming_pool) { return Err(value); }
            if !list.first().is_some_and(|e| compatible_for_tiering(&e.value.lease, &value.lease)) {
                return Err(value);
            }
        }
        let mut retired = Vec::new();
        if self.count >= limit {
            let idle = self.idle_resources();
            let Some(victim) = self
                .order
                .values()
                .find(|(k, p)| {
                    k != &key
                        && self
                            .entries
                            .get(k)
                            .and_then(|list| list.iter().find(|e| &e.pool == p))
                            .is_some_and(|e| {
                                e.tier >= incoming_tier
                                    && idle.contains_key(&e.value.lease.resource_identity())
                            })
                })
                .cloned() else {
                    return Err(value);
                };
            if let Some(old) = self.remove_entry(&victim.0, &victim.1) {
                retired.push(old);
            }
        }
        self.clock += 1;
        let stamp = self.clock;
        self.order.insert(stamp, (key.clone(), incoming_pool.clone()));
        self.entries.entry(key).or_default().push(TierEntry {
            pool: incoming_pool,
            tier: incoming_tier,
            value,
            stamp,
        });
        self.count += 1;
        Ok(retired)
    }
    pub fn borrow_preferred(&mut self, items: &[(&str, &[String])]) -> Result<Vec<Option<Cached>>> {
        self.check_ticks(items.len())?;
        Ok(items.iter().map(|(key, preferred)| {
            let idx = self.entries.get(*key).and_then(|list| Self::select_index(list, preferred))?;
            self.touch_entry(key, idx);
            let value = &self.entries[*key][idx].value;
            Some(Cached { lease: value.lease.clone(), aux: value.aux.clone() })
        }).collect())
    }
    /// Select before removing: detached refs also keep allocations alive until
    /// the caller leaves the lock. Weak-reader upgrades are safe because final
    /// allocation admission still checks the actual charged bytes atomically.
    pub fn reclaim_bytes(&mut self, needed: usize) -> Vec<Cached> {
        let idle=self.idle_resources();
        let mut freed = 0usize; let mut selected = HashMap::<ResourceIdentity,usize>::new(); let mut targets = Vec::new();
        for (key, pool) in self.order.values() {
            if freed >= needed { break; }
            let Some(entry) = self.entries.get(key).and_then(|list| list.iter().find(|e| &e.pool == pool)) else {continue;};
            let id=entry.value.lease.resource_identity();
            let Some(&(aliases,bytes))=idle.get(&id) else {continue;};
            let count=selected.entry(id).or_default();*count+=1;
            if *count==aliases {freed+=bytes;}
            targets.push((key.clone(), pool.clone()));
        }
        targets.into_iter().filter_map(|(key, pool)| self.remove_entry(&key, &pool)).collect()
    }
    pub fn evict(&mut self, keys: &[String]) -> (Vec<bool>,Vec<Cached>) {
        let idle=self.idle_resources();
        let mut removable = Vec::with_capacity(keys.len());
        let mut retired = Vec::new();
        for key in keys {
            let pools: Vec<Option<String>> = self
                .entries
                .get(key)
                .map(|list| {
                    list.iter()
                        .filter(|e| idle.contains_key(&e.value.lease.resource_identity()))
                        .map(|e| e.pool.clone())
                        .collect()
                })
                .unwrap_or_default();
            removable.push(!pools.is_empty());
            for pool in pools {
                if let Some(old) = self.remove_entry(key, &pool) {
                    retired.push(old);
                }
            }
        }
        (removable,retired)
    }
    pub fn clear_idle(&mut self) -> Vec<Cached> {
        let idle=self.idle_resources();
        let targets: Vec<(String, Option<String>)> = self
            .order
            .values()
            .filter(|(key, pool)| {
                self.entries
                    .get(key)
                    .and_then(|list| list.iter().find(|e| &e.pool == pool))
                    .is_some_and(|e| idle.contains_key(&e.value.lease.resource_identity()))
            })
            .cloned()
            .collect();
        targets.into_iter().filter_map(|(key, pool)| self.remove_entry(&key, &pool)).collect()
    }
}

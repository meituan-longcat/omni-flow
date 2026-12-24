//! A ref-only LRU, not another allocator. Callers hold owner locks before this
//! cache lock, never the reverse. Removed entries must be dropped outside it.
use super::{BufferLease,buffer::ResourceIdentity};
use crate::types::{DataFlowError, Result};
use serde_json::Value;
use std::{collections::{BTreeMap, HashMap, HashSet}, sync::Arc};

pub(super) struct Cached { pub lease: Arc<BufferLease>, pub aux: Option<Value> }
struct Entry { value: Cached, stamp: u64 }
#[derive(Default)]
pub(super) struct Cache {
    entries: HashMap<String, Entry>, order: BTreeMap<u64, String>, clock: u64,
}
fn identity(lease: &Arc<BufferLease>) -> usize { Arc::as_ptr(lease) as usize }
impl Cache {
    pub fn reclaim_location(&mut self,location:&crate::memory::Location,count:usize)->Vec<Cached> {
        let idle=self.idle_resources();let mut allocations=HashSet::new();let mut keys=Vec::new();
        for key in self.order.values() {
            let entry=&self.entries[key];if !idle.contains_key(&entry.value.lease.resource_identity()) {continue;}
            let Ok(tensor)=entry.value.lease.tensor() else {continue;};
            let allocation=tensor.allocation();if &allocation.location!=location {continue;}
            let identity=(allocation.slot,allocation.generation);
            if allocations.len()>=count && !allocations.contains(&identity) {continue;}
            allocations.insert(identity);keys.push(key.clone());
        }
        keys.iter().map(|key|self.remove(key)).collect()
    }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn hit_count(&self, keys: &[&str]) -> usize { keys.iter().filter(|key|self.entries.contains_key(**key)).count() }
    pub fn peek(&self, key: &str) -> Option<&Arc<BufferLease>> {
        self.entries.get(key).map(|entry| &entry.value.lease)
    }
    /// Inspect each physical resource once. Counts are temporary cache-key
    /// indexes; no second persistent reference ledger is maintained.
    fn idle_resources(&self)->HashMap<ResourceIdentity,(usize,usize)> {
        let mut groups:HashMap<ResourceIdentity,HashMap<usize,(&Arc<BufferLease>,usize)>>=HashMap::new();
        for entry in self.entries.values() {
            let lease=&entry.value.lease;
            let wrapper=groups.entry(lease.resource_identity()).or_default().entry(identity(lease)).or_insert((lease,0));wrapper.1+=1;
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
    fn touch(&mut self, key: &str) {
        let entry = self.entries.get_mut(key).unwrap(); self.order.remove(&entry.stamp);
        self.clock += 1; entry.stamp = self.clock; self.order.insert(self.clock,key.into());
    }
    fn remove(&mut self, key: &str) -> Cached {
        let entry = self.entries.remove(key).unwrap(); self.order.remove(&entry.stamp);
        entry.value
    }
    /// Complete metadata preflight before replacing keys or evicting entries.
    pub fn publish(&mut self, values: Vec<(String,Cached)>, limit: usize) -> Result<Vec<Cached>> {
        self.check_ticks(values.len())?;
        let replaced: HashSet<_> = values.iter().map(|(key,_)|key.as_str()).collect();
        let added = values.iter().filter(|(key,_)| !self.entries.contains_key(key)).count();
        let need = (self.entries.len()+added).saturating_sub(limit);
        let idle=self.idle_resources();
        let victims: Vec<_> = self.order.values().filter(|key| !replaced.contains(key.as_str()) && idle.contains_key(&self.entries[*key].value.lease.resource_identity()))
            .take(need).cloned().collect();
        if victims.len() < need { return Err(DataFlowError::Exhausted("temporary cache entry budget; entries in use".into())); }
        let mut retired: Vec<_> = victims.iter().map(|key|self.remove(key)).collect();
        for (key,value) in values {
            if self.entries.contains_key(&key) { retired.push(self.remove(&key)); }
            self.clock += 1; self.order.insert(self.clock,key.clone());
            self.entries.insert(key,Entry {value,stamp:self.clock});
        }
        Ok(retired)
    }
    pub fn borrow(&mut self, keys: &[&str]) -> Result<Vec<Option<Cached>>> {
        self.check_ticks(keys.len())?;
        Ok(keys.iter().map(|key| {
            if !self.entries.contains_key(*key) { return None; }
            self.touch(key);
            let value = &self.entries[*key].value;
            Some(Cached {lease:value.lease.clone(),aux:value.aux.clone()})
        }).collect())
    }
    /// Select before removing: detached refs also keep allocations alive until
    /// the caller leaves the lock. Weak-reader upgrades are safe because final
    /// allocation admission still checks the actual charged bytes atomically.
    pub fn reclaim_bytes(&mut self, needed: usize) -> Vec<Cached> {
        let idle=self.idle_resources();
        let mut freed = 0usize; let mut selected = HashMap::<ResourceIdentity,usize>::new(); let mut keys = Vec::new();
        for key in self.order.values() {
            if freed >= needed { break; }
            let entry = &self.entries[key];let id=entry.value.lease.resource_identity();
            let Some(&(aliases,bytes))=idle.get(&id) else {continue;};
            let count=selected.entry(id).or_default();*count+=1;
            if *count==aliases {freed+=bytes;}
            keys.push(key.clone());
        }
        keys.iter().map(|key|self.remove(key)).collect()
    }
    pub fn evict(&mut self, keys: &[String]) -> (Vec<bool>,Vec<Cached>) {
        let idle=self.idle_resources();
        let removable: Vec<_> = keys.iter().map(|key|self.entries.get(key).is_some_and(|e|idle.contains_key(&e.value.lease.resource_identity()))).collect();
        let retired = keys.iter().zip(&removable).filter_map(|(key,yes)| yes.then(||self.remove(key))).collect();
        (removable,retired)
    }
    pub fn clear_idle(&mut self) -> Vec<Cached> {
        let idle=self.idle_resources();
        let keys: Vec<_> = self.order.values().filter(|key|idle.contains_key(&self.entries[*key].value.lease.resource_identity())).cloned().collect();
        keys.iter().map(|key|self.remove(key)).collect()
    }
}

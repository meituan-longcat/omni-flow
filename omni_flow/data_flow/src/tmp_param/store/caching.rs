//! CPU-ready cache facade; owner locks precede the cache lock. No cache-held
//! path acquires an owner lock or allocates/copies tensor bytes.
use super::*;
use crate::tmp_param::cache::Cached;
impl TmpParams {
    pub(super) fn reclaim_for(&self, bytes: usize) {
        let needed = self.used_bytes().saturating_add(bytes).saturating_sub(self.limits.capacity_bytes);
        if needed == 0 { return; }
        let retired = self.cache.lock().reclaim_bytes(needed);
        drop(retired); // no owner/cache lock held while returning capacity
    }
    /// Explicit second phase: only already-published immutable outputs enter
    /// the cache. Replacing a key never overwrites or invalidates old readers.
    pub fn publish_cache_batch(&self, owner: OwnerId, items: Vec<CachePublication>) -> Result<usize> {
        if self.limits.max_cache_entries == 0 { return Err(DataFlowError::Invalid("temporary cache disabled".into())); }
        self.selection(&items.iter().map(|i|i.key.clone()).collect::<Vec<_>>())?;
        for item in &items {
            if item.name.is_empty() || item.name.len()>512
                || item.aux.as_ref().map(serde_json::to_vec).transpose()?.is_some_and(|v|v.len()>self.limits.max_output_bytes.min(65536)) {
                return Err(DataFlowError::Invalid("temporary cache name or aux bounds".into()));
            }
        }
        let scope = self.lookup(owner)?;
        let (count,retired,demote_candidates) = {
            let owner = scope.lock(); Self::active(&owner)?;
            let mut values = Vec::with_capacity(items.len());
            let mut demote_candidates = Vec::new();
            for item in items {
                let output = owner.outputs.get(&item.name).ok_or_else(||DataFlowError::NotFound("temporary cache source".into()))?;
                output.check()?;
                // Original Tmp semantics: empty outputs remain named refs but
                // do not publish cache entries or replace existing keys.
                if !output.lease.is_empty() {
                    if let Ok(tensor) = output.lease.tensor() {
                        demote_candidates.push((item.key.clone(), tensor.allocation().location.pool.clone()));
                    }
                    values.push((item.key,Cached {lease:output.lease.for_cache(),aux:item.aux}));
                }
            }
            Self::active(&owner)?;
            let count = values.len(); let retired = self.cache.lock().publish(values,self.limits.max_cache_entries)?;
            (count,retired,demote_candidates)
        };
        drop(retired);
        if !demote_candidates.is_empty() {
            if let Some(notifier) = self.demotion_notifier.lock().clone() {
                notifier(demote_candidates);
            }
        }
        Ok(count)
    }
    /// Query-only misses allocate nothing and create no output name. Hits
    /// borrow refs without removing the entry; every hit includes its aux.
    pub fn query_cache_batch(&self, id: OwnerId, items: Vec<CacheQuery>) -> Result<Vec<CacheHit>> {
        self.query_cache_inner(id,None,items)
    }
    pub fn query_request_cache_batch(&self, request: &Arc<RequestScope>, items: Vec<CacheQuery>) -> Result<Vec<CacheHit>> {
        self.query_cache_inner(request.owner(),Some(request),items)
    }
    fn query_cache_inner(&self, id: OwnerId, request: Option<&Arc<RequestScope>>, items: Vec<CacheQuery>) -> Result<Vec<CacheHit>> {
        let names: Vec<_> = items.iter().map(|i|i.name.clone()).collect(); self.selection(&names)?;
        if items.iter().any(|i|i.key.is_empty() || i.key.len()>512) {
            return Err(DataFlowError::Invalid("temporary cache key".into()));
        }
        let scope = self.lookup(id)?; let mut owner = scope.lock(); Self::active(&owner)?;
        Self::check_request(request)?;
        if names.iter().any(|name|owner.outputs.contains_key(name)) {
            return Err(DataFlowError::Busy("temporary output already published".into()));
        }
        let mut cache = self.cache.lock();
        // Peek hit count before recency/ref mutation. Misses do not consume
        // output capacity, even when this owner's name table is already full.
        let keys: Vec<_> = items.iter().map(|i|i.key.as_str()).collect();
        let hits = cache.hit_count(&keys);
        if owner.outputs.len()+hits>self.limits.max_outputs_per_owner {
            return Err(self.output_limit_error(&owner,hits));
        }
        Self::active(&owner)?;
        Self::check_generations(&owner,hits)?;
        let query_refs: Vec<(&str, &[String])> = items
            .iter()
            .map(|i| (i.key.as_str(), i.preferred_pools.as_slice()))
            .collect();
        let borrowed = cache.borrow_preferred(&query_refs)?.into_iter().map(|value|value.map(|mut value| {value.lease=value.lease.for_request(request)?;Ok(value)}).transpose()).collect::<Result<Vec<_>>>()?;
        let mut result = Vec::with_capacity(items.len());
        for (item,value) in items.into_iter().zip(borrowed) {
            let (hit,bytes,aux,binding,pool) = if let Some(value) = value {
                let bytes = value.lease.len();
                let pool = value.lease.tensor().ok().map(|tensor| tensor.allocation().location.pool.clone());
                let binding = Self::install(&mut owner,id,item.name.clone(),value.lease,request.cloned());
                (true,Some(bytes),value.aux,Some(binding),pool)
            } else { (false,None,None,None,None) };
            result.push(CacheHit {name:item.name,hit,bytes,aux,binding,pool});
        }
        Ok(result)
    }
    pub fn evict_cache_batch(&self, keys: &[String]) -> Result<Vec<bool>> {
        self.selection(keys)?;
        let (removed,retired) = self.cache.lock().evict(keys); drop(retired); Ok(removed)
    }
    pub fn clear_cache(&self) -> usize {
        let retired = self.cache.lock().clear_idle(); let count = retired.len(); drop(retired); count
    }
    pub fn cached_entries(&self) -> usize { self.cache.lock().len() }
}

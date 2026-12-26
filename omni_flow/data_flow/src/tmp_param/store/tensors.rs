//! Typed installations reuse the existing named outputs and reference cache.
//! Replay records contain results only; RequestScope remains lifecycle authority.
use super::*;
use crate::tmp_param::{NamedTensor,TensorLease,TensorSpec};
pub(super) struct Replay {digest:[u8;32],bindings:Vec<TmpBinding>}
pub(super) fn scoped(request:u64,name:&str)->Result<String> {
    if name.is_empty() || name.len()>480 || name.contains('\0') {
        return Err(DataFlowError::Invalid("request tensor name".into()));
    }
    Ok(format!("\0{request}:{name}"))
}
impl TmpParams {
    /// The original scheduler first validates real completion and records its
    /// retired operation fence. Removing receipts cannot authorize resubmission.
    pub(crate) fn retire_tensor_receipts(&self,owner:OwnerId,request:u64,operations:&[u64])->Result<()> {
        let scope=self.lookup(owner)?;let mut state=scope.lock();
        for operation in operations {state.tensor_operations.remove(&(request,*operation));}
        Ok(())
    }
    pub(crate) fn charge_tensor_leases(&self,tensors:&[Arc<TensorLease>])->Result<()> {
        self.reclaim_for(tensors.iter().map(|t|t.reserved_bytes()).sum());
        drop(BufferLease::from_tensors(tensors.to_vec(),&self.used,self.limits.capacity_bytes)?);Ok(())
    }
    pub(crate) fn tensor_batch_budget(&self,arena:&crate::tmp_param::TensorArena,specs:&[TensorSpec])->Result<usize> {
        if specs.is_empty() || specs.len()>256 || specs.len()>self.limits.max_outputs_per_owner {
            return Err(DataFlowError::Invalid("temporary tensor batch count".into()));
        }
        for spec in specs {spec.validate(arena.capacity_bytes()?)?;if spec.byte_len()?>self.limits.max_output_bytes {return Err(DataFlowError::Exhausted("temporary tensor size".into()));}}
        let bytes=arena.batch_bytes(specs)?;
        if bytes>self.limits.capacity_bytes {return Err(DataFlowError::Exhausted("temporary tensor batch capacity".into()));}Ok(bytes)
    }
    /// Cold-path snapshot of existing named references, never a second ledger.
    /// Allocation identities let admission deduplicate aliases and exclude
    /// bytes held by requests that can still progress and release them.
    pub(crate) fn request_tensor_allocations(&self,requests:&[Arc<RequestScope>],location:&crate::memory::Location)->Result<Vec<crate::memory::Allocation>> {
        let mut allocations=Vec::new();
        for request in requests {
            let owner=self.lookup(request.owner())?;let owner=owner.lock();
            for output in owner.outputs.values().filter(|output|output.request.as_ref().is_some_and(|scope|Arc::ptr_eq(scope,request))) {
                if let Ok(tensor)=output.lease.tensor() {if &tensor.allocation().location==location {allocations.push(tensor.allocation().clone());}}
            }
        }
        Ok(allocations)
    }
    pub fn prepare_tensor_batch(&self,request:&Arc<RequestScope>,arena:&crate::tmp_param::TensorArena,specs:&[TensorSpec])->Result<crate::tmp_param::TensorWriteBatch> {
        request.check()?;let bytes=self.tensor_batch_budget(arena,specs)?;self.reclaim_for(bytes);
        let slots=bytes.div_ceil(arena.slot_bytes().max(1)).max(1);
        loop {match arena.prepare_native_batch(specs) {
            Err(error@DataFlowError::Capacity(_))=> {let retired=self.cache.lock().reclaim_location(arena.location(),slots);if retired.is_empty() {return Err(error);}drop(retired);request.check()?;},
            Ok(batch)=> {self.charge_tensor_leases(batch.leases())?;return Ok(batch);},
            Err(error)=>return Err(error),
        }
        }
    }
    pub async fn write_tensor_batch(&self,request:&Arc<RequestScope>,arena:&crate::tmp_param::TensorArena,specs:&[TensorSpec],input:&[Vec<u8>])->Result<Vec<Arc<TensorLease>>> {
        request.check()?;let bytes=self.tensor_batch_budget(arena,specs)?;
        if specs.len()!=input.len() || specs.iter().zip(input).any(|(s,b)|s.byte_len().ok()!=Some(b.len()) || s.is_contiguous().ok()!=Some(true)) {
            return Err(DataFlowError::Invalid("temporary tensor input layout or size".into()));
        }
        self.reclaim_for(bytes);
        let slots=bytes.div_ceil(arena.slot_bytes().max(1)).max(1);
        loop {match arena.write_batch(specs,input).await {
            Err(error@DataFlowError::Capacity(_))=> {let retired=self.cache.lock().reclaim_location(arena.location(),slots);if retired.is_empty() {return Err(error);}drop(retired);request.check()?;},
            result=>{let result=result?;self.charge_tensor_leases(&result)?;request.check()?;return Ok(result);},
        }
        }
    }
    /// Zero-copy fan-out/handoff including different requests of the same owner.
    /// Every destination is preflighted before any binding changes.
    pub fn transfer_tensors(&self,source:&Arc<RequestScope>,operation:u64,
        targets:&[(Arc<RequestScope>,Vec<(String,String)>)],moving:bool)->Result<Vec<TmpBinding>> {
        source.check()?;
        if operation==0 || targets.is_empty() || targets.len()>256 || (moving && targets.len()!=1)
            || targets.iter().map(|(_,n)|n.len()).sum::<usize>()>4096 {
            return Err(DataFlowError::Invalid("tensor fan-out operation".into()));
        }
        let descriptor=targets.iter().map(|(r,n)|(r.owner(),r.request(),n)).collect::<Vec<_>>();
        let digest=crate::util::hash_json(&("share",moving,descriptor))?;
        let mut ids=HashSet::from([source.owner()]);
        for (request,names) in targets {request.check()?;self.selection(&names.iter().map(|(_,n)|n.clone()).collect::<Vec<_>>())?;ids.insert(request.owner());}
        let mut scopes=ids.into_iter().map(|id|Ok((id,self.lookup(id)?))).collect::<Result<Vec<_>>>()?;
        scopes.sort_unstable_by_key(|(id,_)|id.id);
        let index=|id:OwnerId|scopes.iter().position(|(i,_)|*i==id).unwrap();
        let src=index(source.owner());
        let mut owners=scopes.iter().map(|(_,s)|s.lock()).collect::<Vec<_>>();
        for owner in &owners {Self::active(owner)?;}
        source.check()?;
        if let Some(replay)=owners[src].tensor_operations.get(&(source.request(),operation)) {
            if replay.digest!=digest {return Err(DataFlowError::Invalid("tensor operation payload changed".into()));}
            for binding in &replay.bindings {
                let output=owners[index(binding.owner)].outputs.get(&binding.name).filter(|o|o.generation==binding.generation)
                    .ok_or_else(||DataFlowError::Stale("handoff result released".into()))?;
                output.check()?;
            }
            return Ok(replay.bindings.clone());
        }
        if owners[src].tensor_operations.keys().filter(|(r,_)|*r==source.request()).count()>=256 {
            return Err(DataFlowError::Exhausted("temporary operation limit".into()));
        }
        let mut prepared=Vec::new();let mut destinations=HashSet::new();let mut counts=HashMap::<usize,usize>::new();
        for (request,names) in targets {
            let dst=index(request.owner());request.check()?;
            for (from,to) in names {
                let from=scoped(source.request(),from)?;let to=scoped(request.request(),to)?;
                if !destinations.insert((dst,to.clone())) || owners[dst].outputs.contains_key(&to) {
                    return Err(DataFlowError::Busy("tensor destination exists or duplicate".into()));
                }
                let output=owners[src].outputs.get(&from).ok_or_else(||DataFlowError::NotFound("tensor share source".into()))?;
                output.check()?;output.lease.tensor()?;
                *counts.entry(dst).or_default()+=1;
                prepared.push((dst,request.clone(),from,to,output.lease.for_request(Some(request))?));
            }
        }
        for (&dst,&count) in &counts {
            if owners[dst].outputs.len()+count>self.limits.max_outputs_per_owner {return Err(self.output_limit_error(&owners[dst],count));}
            Self::check_generations(&owners[dst],count)?;
        }
        let mut bindings=Vec::new();let mut removed=HashSet::new();
        for (dst,request,from,to,lease) in prepared {
            bindings.push(Self::install(&mut owners[dst],request.owner(),to,lease,Some(request)));
            if moving {removed.insert(from);}
        }
        for name in removed {owners[src].outputs.remove(&name);}
        owners[src].tensor_operations.insert((source.request(),operation),Replay {digest,bindings:bindings.clone()});
        Ok(bindings)
    }
    /// Install only physically completed immutable tensors. Names are local to
    /// this request; no byte copy or IO occurs while holding an owner lock.
    pub fn publish_tensors(&self,request:&Arc<RequestScope>,operation:u64,outputs:Vec<NamedTensor>)->Result<Vec<TmpLease>> {
        request.check()?;
        if operation==0 || outputs.is_empty() || outputs.len()>self.limits.max_outputs_per_owner {
            return Err(DataFlowError::Invalid("tensor operation/batch".into()));
        }
        let names=outputs.iter().map(|o|scoped(request.request(),&o.name)).collect::<Result<Vec<_>>>()?;
        self.selection(&names)?;
        if outputs.iter().any(|o|o.tensor.spec().byte_len().is_ok_and(|n|n>self.limits.max_output_bytes)) {
            return Err(DataFlowError::Exhausted("temporary tensor size".into()));
        }
        let descriptor=outputs.iter().map(|o|(&o.name,o.tensor.spec(),o.tensor.allocation())).collect::<Vec<_>>();
        let digest=crate::util::hash_json(&descriptor)?;
        let scope=self.lookup(request.owner())?;
        let mut owner=scope.lock();Self::active(&owner)?;request.check()?;
        if let Some(replay)=owner.tensor_operations.get(&(request.request(),operation)) {
            if replay.digest!=digest {return Err(DataFlowError::Invalid("tensor operation payload changed".into()));}
            return replay.bindings.iter().map(|b| {
                let output=owner.outputs.get(&b.name).filter(|o|o.generation==b.generation)
                    .ok_or_else(||DataFlowError::Stale("replayed tensor binding was released".into()))?;
                output.check()?;Ok(TmpLease {binding:b.clone(),lease:output.lease.clone()})
            }).collect();
        }
        if owner.tensor_operations.keys().filter(|(r,_)|*r==request.request()).count()>=256 {
            return Err(DataFlowError::Exhausted("temporary operation limit".into()));
        }
        self.admit_names(&owner,&names)?;
        // Allocation already completed outside this facade. Accounting and
        // binding commit are atomic; no cache eviction or physical IO here.
        let leases=BufferLease::from_tensors(outputs.into_iter().map(|o|o.tensor).collect(),&self.used,self.limits.capacity_bytes)?
            .iter().map(|lease|lease.for_request(Some(request))).collect::<Result<Vec<_>>>()?;
        request.check()?;
        let result=names.into_iter().zip(leases).map(|(name,lease)| {
            let binding=Self::install(&mut owner,request.owner(),name,lease.clone(),Some(request.clone()));
            TmpLease {binding,lease}
        }).collect::<Vec<_>>();
        owner.tensor_operations.insert((request.request(),operation),Replay {digest,bindings:result.iter().map(|l|l.binding.clone()).collect()});
        Ok(result)
    }
    pub fn acquire_tensor(&self,request:&Arc<RequestScope>,name:&str)->Result<TmpLease> {
        request.check()?;
        let lease=self.acquire(request.owner(),&scoped(request.request(),name)?)?;
        lease.tensor()?;Ok(lease)
    }
    pub fn publish_tensor_cache(&self,request:&Arc<RequestScope>,items:Vec<CachePublication>)->Result<usize> {
        request.check()?;
        let items=items.into_iter().map(|mut i| {i.name=scoped(request.request(),&i.name)?;Ok(i)}).collect::<Result<Vec<_>>>()?;
        self.publish_cache_batch(request.owner(),items)
    }
    pub fn cache_has_pool(&self, key: &str, pool: &str) -> bool {
        self.cache.lock().has_pool(key, pool)
    }
    pub fn borrow_cached_tensor_for_demotion(&self, key: &str, pool: &str) -> Option<(Arc<TensorLease>, Option<serde_json::Value>)> {
        let cached = self.cache.lock().peek_pool_cached(key, pool)?;
        let tensor = cached.lease.tensor().ok()?.clone();
        Some((tensor, cached.aux))
    }
    pub fn reclaim_location_idle(&self, location: &crate::memory::Location, slots: usize) -> usize {
        let retired = self.cache.lock().reclaim_location(location, slots);
        let count = retired.len();
        drop(retired);
        count
    }
    /// Best-effort installation of a background-demoted tensor replica into a
    /// colder storage tier without interfering with foreground owners.
    pub fn publish_demoted_tensor_cache(&self, key: String, tensor: Arc<TensorLease>, aux: Option<serde_json::Value>) -> bool {
        if self.limits.max_cache_entries == 0 || tensor.spec().byte_len().is_ok_and(|n| n == 0) {
            return false;
        }
        let bytes = tensor.reserved_bytes();
        // Background demotion must never evict warmer tiers via global byte
        // reclamation; only reclaim idle entries from its own target location.
        let overflow = self
            .used_bytes()
            .saturating_add(bytes)
            .saturating_sub(self.limits.capacity_bytes);
        if overflow > 0 {
            let slot_bytes = (bytes / tensor.allocation().reserved_slots().max(1)).max(1);
            let slots = overflow.div_ceil(slot_bytes).max(1);
            let _ = self.reclaim_location_idle(&tensor.allocation().location, slots);
        }
        let Ok(mut leases) = BufferLease::from_tensors(vec![tensor], &self.used, self.limits.capacity_bytes) else {
            return false;
        };
        let lease = leases.pop().unwrap().for_cache();
        let outcome = self
            .cache
            .lock()
            .publish_demoted(key, crate::tmp_param::cache::Cached { lease, aux }, self.limits.max_cache_entries);
        match outcome {
            Ok(old) => { drop(old); true }
            Err(rejected) => { drop(rejected); false }
        }
    }
    /// Query-only: misses allocate no slot and install no binding. Expected
    /// typed layout is checked before installing any hit from this batch.
    pub fn query_tensor_cache(&self,request:&Arc<RequestScope>,items:Vec<(CacheQuery,TensorSpec)>)->Result<Vec<CacheHit>> {
        self.query_tensor_cache_inner(request,items.into_iter().map(|(q,s)|(q,Some(s))).collect())
    }
    pub fn query_tensor_cache_any(&self,request:&Arc<RequestScope>,items:Vec<CacheQuery>)->Result<Vec<CacheHit>> {
        self.query_tensor_cache_inner(request,items.into_iter().map(|q|(q,None)).collect())
    }
    fn query_tensor_cache_inner(&self,request:&Arc<RequestScope>,items:Vec<(CacheQuery,Option<TensorSpec>)>)->Result<Vec<CacheHit>> {
        request.check()?;
        let names=items.iter().map(|(i,_)|scoped(request.request(),&i.name)).collect::<Result<Vec<_>>>()?;
        self.selection(&names)?;
        if items.iter().any(|(i,_)|i.key.is_empty() || i.key.len()>512) {return Err(DataFlowError::Invalid("tensor cache key".into()));}
        let scope=self.lookup(request.owner())?;let mut owner=scope.lock();Self::active(&owner)?;
        let mut cache=self.cache.lock();
        if names.iter().any(|n|owner.outputs.contains_key(n)) {return Err(DataFlowError::Busy("tensor name exists".into()));}
        let mut hits=0usize;
        for (item,expected) in &items {
            if let Some(lease)=cache.peek_preferred(&item.key, &item.preferred_pools) {
                let actual=lease.tensor()?.spec();
                if expected.as_ref().is_some_and(|expected|actual!=expected) {
                    return Err(DataFlowError::Stale("cached tensor dtype/shape/strides mismatch".into()));
                }
                hits+=1;
            }
        }
        if owner.outputs.len()+hits>self.limits.max_outputs_per_owner {return Err(self.output_limit_error(&owner,hits));}
        Self::check_generations(&owner,hits)?;request.check()?;
        let query_refs: Vec<(&str, &[String])> = items
            .iter()
            .map(|(i, _)| (i.key.as_str(), i.preferred_pools.as_slice()))
            .collect();
        let borrowed=cache.borrow_preferred(&query_refs)?.into_iter().map(|value|value.map(|mut value| {value.lease=value.lease.for_request(Some(request))?;Ok(value)}).transpose()).collect::<Result<Vec<_>>>()?;
        Ok(items.into_iter().zip(names).zip(borrowed).map(|(((item,_),name),value)| {
            let (hit,bytes,aux,binding,pool)=if let Some(value)=value {
                let bytes=value.lease.len();
                let pool=value.lease.tensor().ok().map(|tensor|tensor.allocation().location.pool.clone());
                let binding=Self::install(&mut owner,request.owner(),name,value.lease,Some(request.clone()));
                (true,Some(bytes),value.aux,Some(binding),pool)
            } else {(false,None,None,None,None)};
            CacheHit {name:item.name,hit,bytes,aux,binding,pool}
        }).collect())
    }
    /// Copy-output is one physical transport batch; the result can be installed
    /// using publish_tensors after the returned real fence.
    pub async fn copy_tensors(&self,request:&Arc<RequestScope>,names:&[String],target:&crate::tmp_param::TensorArena)->Result<Vec<Arc<TensorLease>>> {
        let sources=names.iter().map(|n|self.acquire_tensor(request,n).and_then(|l|Ok(l.tensor()?.clone()))).collect::<Result<Vec<_>>>()?;
        self.copy_tensor_leases(request,&sources,target).await
    }
    pub(crate) async fn copy_tensor_leases(&self,request:&Arc<RequestScope>,sources:&[Arc<TensorLease>],target:&crate::tmp_param::TensorArena)->Result<Vec<Arc<TensorLease>>> {
        request.check()?;self.tensor_batch_budget(target,&sources.iter().map(|s|s.spec().clone()).collect::<Vec<_>>())?;
        let bytes=target.copy_reservation_bytes(sources)?;
        if bytes>self.limits.capacity_bytes {return Err(DataFlowError::Exhausted("temporary physical copy budget".into()));}
        self.reclaim_for(bytes);
        let slots=bytes.div_ceil(target.slot_bytes().max(1)).max(1);
        loop {match target.copy_batch_checked(sources,||request.check()).await {
            Err(error@DataFlowError::Capacity(_))=> {let retired=self.cache.lock().reclaim_location(target.location(),slots);if retired.is_empty() {return Err(error);}drop(retired);request.check()?;},
            result=> {let result=result?;request.check()?;return Ok(result)},
        }}
    }
}

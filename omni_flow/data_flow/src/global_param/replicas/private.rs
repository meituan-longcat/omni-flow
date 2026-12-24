//! Unpublished request write space, using the same physical pool as replicas.
//! No content ID, Redis publication, allocator or independent request lifecycle.
use super::*;
use crate::lifecycle::RequestScope;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use crate::global_param::allocation_group::AllocationGroup;


pub(crate) struct PrivateCharge {
    used: Arc<AtomicUsize>, quarantined: Arc<AtomicUsize>, pub count: usize,
    quarantine_counted: AtomicBool,
}
impl PrivateCharge {
    pub(crate) fn new(used:Arc<AtomicUsize>,quarantined:Arc<AtomicUsize>,count:usize)->Self {
        Self {used,quarantined,count,quarantine_counted:AtomicBool::new(false)}
    }
    // Accounting on the original reservation, not permission to free it.
    // Native unknown completion can retain this owner indefinitely, so its
    // quarantine must be visible before the final destructor runs.
    fn mark_quarantined(&self) {
        if !self.quarantine_counted.swap(true,Ordering::AcqRel) {
            self.quarantined.fetch_add(self.count,Ordering::AcqRel);
        }
    }
}
impl Drop for PrivateCharge {
    fn drop(&mut self) {
        if *self.quarantine_counted.get_mut() {self.quarantined.fetch_sub(self.count,Ordering::AcqRel);}
        self.used.fetch_sub(self.count,Ordering::AcqRel);
    }
}

pub(super) struct Owned {
    transport: Arc<dyn Transport>, allocations: Vec<Allocation>, sources: Vec<Arc<ReplicaLease>>,
    charge: PrivateCharge,
    persistent:Option<crate::memory::PersistentWorkspaceCharge>,
}
impl Owned {
    pub(super) fn try_free(&self)->Result<()> {
        if self.allocations.is_empty() {return Ok(());}
        self.transport.free_group(&self.allocations)
    }
    pub(super) fn allocation_count(&self) -> usize {
        self.allocations.len()
    }
}
/// Native in-process reservation, not a wire descriptor or publication proof.
/// Keep this handle alive through every actual producer/consumer access. Scratch
/// bytes are uninitialized; only COW targets contain confirmed copied data.
pub(crate) struct PrivateBatch {
    scope: Arc<RequestScope>, owned: Option<Owned>, safe_to_free: bool,
    authority: Arc<()>,
    borrowed_transport: Option<Arc<dyn Transport>>,
    releases:Arc<release::DeferredReleases>,
    // Composite reservations borrow existing batches; their descriptor array
    // is a projection, never a second allocation/free authority.
    parents:Vec<Arc<PrivateBatch>>,
    projection:Vec<Allocation>,
}
impl PrivateBatch {
    pub(crate) fn borrowed_external(
        scope: Arc<RequestScope>,
        store: &ReplicaStore,
        allocations: Vec<Allocation>,
    ) -> Self {
        Self {
            scope,
            owned: None,
            safe_to_free: true,
            authority: store.authority.clone(),
            borrowed_transport: Some(store.transport.clone()),
            releases: store.deferred_releases.clone(),
            parents: Vec::new(),
            projection: allocations,
        }
    }
    pub(crate) fn mark_quarantined(&self) {
        if let Some(owned)=&self.owned {owned.charge.mark_quarantined();}
        for parent in &self.parents {parent.mark_quarantined();}
    }
    pub(crate) fn check_selection(&self,indices:&[usize])->Result<()> {
        self.check_publishable()?;
        let allocations=self.allocations()?;
        if indices.iter().any(|i|*i>=allocations.len()) {return Err(DataFlowError::Invalid("reservation selection index".into()));}
        self.check_unadopted(0,indices)
    }
    pub(crate) fn check_publishable(&self)->Result<()> {
        if self.owned.as_ref().is_some_and(|owned|owned.persistent.is_some()) {
            return Err(DataFlowError::Invalid("persistent workspace cannot become published pages or request continuation".into()));
        }
        if self.borrowed_transport.is_some() {
            return Err(DataFlowError::Invalid("borrowed peer session slots cannot become published pages".into()));
        }
        Ok(())
    }
    pub(crate) fn join(scope:Arc<RequestScope>,parts:Vec<(Arc<Self>,Vec<usize>)>)->Result<Self> {
        let first=parts.first().ok_or_else(||DataFlowError::Invalid("empty reservation join".into()))?.0.clone();
        let mut allocations=Vec::new();let mut seen=std::collections::HashSet::new();
        let mut parents=Vec::new();let mut owners=std::collections::HashSet::new();
        for (batch,indices) in parts {
            if !Arc::ptr_eq(&scope,&batch.scope) || !Arc::ptr_eq(&first.authority,&batch.authority) {
                return Err(DataFlowError::Invalid("reservation join authority".into()));
            }
            batch.check_selection(&indices)?;
            for index in indices {
                let row=&batch.descriptors()[index];
                if !seen.insert(row.slot_key()?) {return Err(DataFlowError::Invalid("overlapping reservation join".into()));}
                allocations.push(row.clone());
            }
            // Keep original physical owners alive, without a recursive view
            // chain, index mapping, fabricated Owned object, or quota charge.
            let leaves=if batch.parents.is_empty() {std::slice::from_ref(&batch)}else{&batch.parents};
            for parent in leaves {
                if owners.insert(Arc::as_ptr(parent)) {parents.push(parent.clone());}
            }
        }
        Ok(Self {scope,owned:None,safe_to_free:true,authority:first.authority.clone(),
            borrowed_transport:None,releases:first.releases.clone(),parents,projection:allocations})
    }
    pub(crate) fn owns_range(&self,range:std::ops::Range<usize>)->bool {
        self.descriptors().get(range).is_some_and(|rows|rows.iter().any(Allocation::writable))
    }
    pub(crate) fn uses_store(&self,store:&ReplicaStore)->bool {Arc::ptr_eq(&self.authority,&store.authority)}
    fn check_unadopted(&self,start:usize,indices:&[usize])->Result<()> {
        let rows=self.descriptors();
        for index in indices {
            let allocation=start.checked_add(*index).and_then(|index|rows.get(index))
                .ok_or_else(||DataFlowError::Invalid("reservation selection index".into()))?;
            if !allocation.writable() {
                return Err(DataFlowError::Stale("allocation was handed to immutable storage or retired".into()));
            }
        }
        Ok(())
    }
    fn transport(&self)->&Arc<dyn Transport> {
        match (&self.owned, &self.borrowed_transport) {
            (Some(owned), _) => &owned.transport,
            (None, Some(transport)) => transport,
            (None, None) => self.parents[0].transport(),
        }
    }
    pub(crate) fn prepare_device_write(&self, range: std::ops::Range<usize>, indices: &[usize]) -> Result<crate::memory::DeviceWrite> {
        let allocations=self.allocations()?.get(range.clone()).ok_or_else(||DataFlowError::Invalid("private producer range".into()))?;
        if indices.is_empty() || indices.len() > 256 || indices.iter().any(|i| *i >= allocations.len()) {
            return Err(DataFlowError::Invalid("private producer selection".into()));
        }
        self.check_unadopted(range.start,indices)?;
        // CUDA event creation is outside the private-state mutex. The physical
        // write pins exclude adoption's retained producer pins. Recheck closes
        // the race where adoption completed after the first check but before
        // these pins were acquired; no pointers have been exposed yet.
        let native=self.transport().prepare_device_write(
            &indices.iter().map(|i| allocations[*i].clone()).collect::<Vec<_>>())?;
        self.check_unadopted(range.start,indices)?;
        Ok(native)
    }
    pub(crate) fn adopt(&self,indices:&[usize]) {
        let allocations=self.descriptors();
        crate::core::memory::SlotContent::handoff_batch(indices.iter().map(|index|allocations[*index].content()));
    }
    pub(crate) fn prepare_host_write(&self, range:std::ops::Range<usize>, indices:&[usize])->Result<crate::memory::HostWrite> {
        let allocations=self.allocations()?.get(range.clone()).ok_or_else(||DataFlowError::Invalid("private producer range".into()))?;
        if indices.is_empty() || indices.len()>256 || indices.iter().any(|i|*i>=allocations.len()) {
            return Err(DataFlowError::Invalid("private producer selection".into()));
        }
        self.check_unadopted(range.start,indices)?;
        let native=self.transport().prepare_host_write(
            &indices.iter().map(|i|allocations[*i].clone()).collect::<Vec<_>>())?;
        self.check_unadopted(range.start,indices)?;
        Ok(native)
    }
    pub(crate) fn retain_request_range(&self,range:std::ops::Range<usize>,indices:&[usize])->Result<crate::memory::AllocationRetention> {
        let allocations=self.allocations()?.get(range.clone()).ok_or_else(||DataFlowError::Invalid("request retention range".into()))?;
        if indices.is_empty() || indices.len()>65536 || indices.iter().any(|i|*i>=allocations.len()) {
            return Err(DataFlowError::Invalid("request retention selection".into()));
        }
        self.check_unadopted(range.start,indices)?;
        let retained=self.transport().retain_allocations(allocations,indices)?;
        self.check_unadopted(range.start,indices)?;
        Ok(retained)
    }
    pub(crate) fn prepare_request_device_fence(&self,location:&Location)->Result<crate::memory::DeviceWrite> {
        self.scope.check()?;
        self.transport().prepare_device_fence(location)
    }
    /// Trusted native integrations only. These descriptors are not Ready pages
    /// and cannot authorize an external DMA or bypass the future producer fence.
    pub fn allocations(&self) -> Result<&[Allocation]> {
        self.scope.check()?;
        Ok(self.descriptors())
    }
    /// Immutable metadata of this retained batch, also usable while draining.
    /// This does not grant access: the caller must hold its original IO guard
    /// and check scope before arming any new transfer.
    pub(crate) fn descriptors(&self)->&[Allocation] {self.owned.as_ref().map_or(&self.projection,|owned|&owned.allocations)}
}
impl Drop for PrivateBatch {
    fn drop(&mut self) {
        let Some(mut owned) = self.owned.take() else { return; };
        owned.allocations.retain(Allocation::writable);
        // free_group validates every remaining physical owner atomically, including
        // partial adoption selections. It runs without facade,
        // scheduler or page locks and only after synchronous COW has stopped.
        if self.safe_to_free {
            match owned.try_free() {
                Ok(())=>return,
                Err(DataFlowError::Busy(_))=>{
                    owned.charge.mark_quarantined();
                    self.releases.retain_busy(release::DeferredOwner::Private(owned));return;
                },
                Err(_)=>(),
            }
        }
        owned.charge.mark_quarantined();
        // Unknown completion / failed free is not permission to reuse slots.
        // Retain backing, source readers AND quota, like the common IoGuard.
        self.releases.retain_unknown(release::DeferredOwner::Private(owned));
    }
}

impl ReplicaStore {
    pub(crate) async fn prepare_private_group(&self, scope: Arc<RequestScope>, group: &AllocationGroup,
        charge: PrivateCharge, shared_sources:HashMap<(PageIdentity,ReplicaKey),Arc<ReplicaLease>>) -> Result<PrivateBatch> {
        self.prepare_private_group_inner(scope,group,charge,shared_sources,false).await
    }
    /// Only after validating the complete logical plan: subtraction can leave
    /// empty component deltas, which are not standalone public allocations.
    pub(crate) async fn prepare_private_delta(&self,scope:Arc<RequestScope>,group:&AllocationGroup,
        charge:PrivateCharge,shared_sources:HashMap<(PageIdentity,ReplicaKey),Arc<ReplicaLease>>)->Result<PrivateBatch> {
        self.prepare_private_group_inner(scope,group,charge,shared_sources,true).await
    }
    async fn prepare_private_group_inner(&self, scope:Arc<RequestScope>,group:&AllocationGroup,
        charge:PrivateCharge,mut shared_sources:HashMap<(PageIdentity,ReplicaKey),Arc<ReplicaLease>>,delta:bool)->Result<PrivateBatch> {
        scope.check()?;
        let count=if delta {group.branches.iter().map(|b|b.plan.cow_sources.len()+b.plan.scratch_pages).sum()} else {group.counts()?.0};
        let mut copy_sources = Vec::new();
        let mut requests = Vec::new();
        let mut offset = 0;
        for branch in &group.branches {
            let plan = &branch.plan;
            let can_takeover_in_place = group.branches.len() == 1
                && !group.aligned
                && !group.persistent_workspace
                && plan.cow_sources.len() == 1
                && plan.scratch_pages == 0
                && plan.cow_sources[0].1 == plan.target
                && !shared_sources.contains_key(&plan.cow_sources[0]);
            if can_takeover_in_place {
                let (page, key) = &plan.cow_sources[0];
                scope.check()?;
                if let Some(reopened) = self.try_takeover_local_exclusive(page, key, 1)? {
                    if reopened.bytes == plan.page_bytes {
                        let batch = PrivateBatch {
                            scope,
                            safe_to_free: true,
                            authority: self.authority.clone(),
                            borrowed_transport: None,
                            releases: self.deferred_releases.clone(),
                            parents: vec![],
                            projection: vec![],
                            owned: Some(Owned {
                                transport: self.transport.clone(),
                                allocations: vec![reopened],
                                sources: vec![],
                                charge,
                                persistent: None,
                            }),
                        };
                        batch.scope.check()?;
                        return Ok(batch);
                    }
                    let _ = self.transport.free_group(&[reopened]);
                }
            }
            for (index,(page,key)) in plan.cow_sources.iter().enumerate() {
                scope.check()?;
                let source = match shared_sources.entry((page.clone(),key.clone())) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => e.insert(Arc::new(self.acquire(page,key)?)),
                };
                if source.allocation().bytes != plan.page_bytes {
                    return Err(DataFlowError::Invalid("COW source page size".into()));
                }
                let copy_bytes = plan.cow_bytes_for(index)?;
                copy_sources.push((source.clone(),offset+index,copy_bytes));
            }
            let count = if delta {plan.cow_sources.len()+plan.scratch_pages}else{plan.count()?};
            if count > 0 {
                requests.push((plan.target.location.clone(),plan.page_bytes,count));
            }
            offset += count;
        }
        // Only COW sources need to survive unknown DMA; unrelated prefixes do not.
        let sources = copy_sources.iter().map(|(s,_,_)|s.clone()).collect();
        drop(shared_sources);
        scope.check()?;
        // All-or-none real reservation: COW and scratch never hold a partial
        // allocation while waiting for the remainder of this batch.
        let grouped = requests.len() > 1 || group.aligned;
        let (allocations,cardinality_ok) = if requests.is_empty() {(Vec::new(),true)} else if grouped {
            let allocated=if group.aligned {self.transport.allocate_aligned_group(&requests)?} else {self.transport.allocate_group(&requests)?};
            let valid=allocated.len()==requests.len() && allocated.iter().zip(&requests)
                .all(|(items,(_,_,count))|items.len()==*count);
            (allocated.into_iter().flatten().collect(),valid)
        } else {
            let (location,bytes,count) = &requests[0];
            (self.transport.allocate_replicas(location,*bytes,*count)?,true)
        };
        let mut batch = PrivateBatch { scope, safe_to_free: true, authority:self.authority.clone(),borrowed_transport:None,releases:self.deferred_releases.clone(),parents:vec![],projection:vec![],
            owned: Some(Owned {transport: self.transport.clone(), allocations, sources, charge,persistent:None}) };
        if !cardinality_ok || batch.owned.as_ref().unwrap().allocations.len() != count {
            // A trusted allocator broke its cardinality contract. We cannot
            // infer whether its returned list accounts for every reservation.
            batch.safe_to_free = false;
            return Err(DataFlowError::Quarantined("private allocator cardinality".into()));
        }
        if group.persistent_workspace {
            let events=self.capacity_events().ok_or_else(||DataFlowError::Invalid("workspace requires registered pool capacity".into()))?;
            batch.owned.as_mut().unwrap().persistent=Some(events.charge_persistent(&requests)?);
        }
        batch.scope.check()?;
        let owned = batch.owned.as_ref().unwrap();
        let has_bounded = copy_sources.iter().any(|(s, _, bytes)| *bytes < s.allocation().bytes);
        let bounded_copies: Vec<_> = copy_sources.iter()
            .map(|(s, index, bytes)| (s.allocation().clone(), owned.allocations[*index].clone(), *bytes)).collect();
        drop(copy_sources);
        for wave in bounded_copies.chunks(512) {
            batch.scope.check()?;
            batch.safe_to_free = false; // unwinding is not a completion fence
            let completion = if has_bounded {
                self.transport.clone().copy_replicas_bounded_async(wave.to_vec()).await
            } else {
                let pairs = wave.iter().map(|(s, t, _)| (s.clone(), t.clone())).collect();
                self.transport.clone().copy_replicas_async(pairs).await
            };
            match completion {
                Completion::Complete => batch.safe_to_free = true,
                Completion::Unavailable(ticket) => { batch.safe_to_free = true; return Err(DataFlowError::DeviceCapacity(ticket)); }
                Completion::FailedSafe(error) => {
                    batch.safe_to_free = true;
                    return Err(DataFlowError::Transfer(error));
                }
                Completion::Unknown(error) => return Err(DataFlowError::Quarantined(error)),
            }
        }
        // Confirmed COW no longer needs the immutable source; no source metadata
        // is withdrawn and no target has ever entered the public page catalog.
        batch.owned.as_mut().unwrap().sources.clear();
        batch.scope.check()?;
        Ok(batch)
    }
}

#[cfg(test)]
mod deferred_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;
    fn fixture(count:usize)->(Arc<LocalTransport>,ReplicaStore,Location,Vec<Allocation>,Arc<AtomicUsize>,Arc<AtomicUsize>) {
        let transport=Arc::new(LocalTransport::default());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"deferred".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(location.clone(),count,8).unwrap();
        let store=ReplicaStore::new(transport.clone());
        let allocations=transport.allocate_replicas(&location,8,count).unwrap();
        (transport,store,location,allocations,Arc::new(AtomicUsize::new(count)),Arc::new(AtomicUsize::new(0)))
    }
    fn batch(store:&ReplicaStore,transport:Arc<LocalTransport>,allocation:Allocation,used:Arc<AtomicUsize>,quarantined:Arc<AtomicUsize>)->PrivateBatch {
        PrivateBatch {scope:Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id:1},1,Arc::new(std::sync::atomic::AtomicBool::new(false)))),
            owned:Some(Owned {transport,allocations:vec![allocation],sources:vec![],charge:PrivateCharge::new(used,quarantined,1),persistent:None}),
            safe_to_free:true,authority:store.authority.clone(),borrowed_transport:None,releases:store.deferred_releases.clone(),parents:vec![],projection:vec![]}
    }
    #[test]
    fn composed_views_share_original_handoff_state_and_free_only_unpublished_slots() {omni_native_runtime::task::block_on(async {
        let (transport,store,location,allocations,used,quarantined)=fixture(2);
        let mut original=batch(&store,transport.clone(),allocations[0].clone(),used.clone(),quarantined.clone());
        original.owned.as_mut().unwrap().allocations=allocations.clone();
        original.owned.as_mut().unwrap().charge.count=2;
        let original=Arc::new(original);let scope=original.scope.clone();
        let first=Arc::new(PrivateBatch::join(scope.clone(),vec![(original.clone(),vec![1,0])]).unwrap());
        let sibling=PrivateBatch::join(scope.clone(),vec![(original.clone(),vec![0])]).unwrap();
        let nested=PrivateBatch::join(scope,vec![(first.clone(),vec![1])]).unwrap();
        assert!(first.owned.is_none() && sibling.owned.is_none() && nested.owned.is_none());
        assert!(nested.parents.iter().all(|parent|Arc::ptr_eq(parent,&original)));
        assert!(matches!(original.prepare_device_write(0..3,&[0]),Err(DataFlowError::Invalid(_))));
        nested.adopt(&[0]);
        assert!(transport.prepare_host_write(&allocations[..1]).is_err(),"physical writer cannot bypass the original slot handoff");
        for (view,index) in [(&*original,0),(&*first,1),(&sibling,0),(&nested,0)] {
            assert!(matches!(view.check_selection(&[index]),Err(DataFlowError::Stale(_))));
            assert!(matches!(view.prepare_host_write(0..view.descriptors().len(),&[index]),Err(DataFlowError::Stale(_))));
        }
        assert!(first.check_selection(&[0]).is_ok());
        assert!(original.owns_range(1..2));
        drop(nested);drop(sibling);drop(first);
        assert_eq!(used.load(Ordering::Acquire),2,"views never release allocation quota");
        drop(original);
        assert_eq!(transport.pool_usage(&location).unwrap().available,1,"published slot remains with its canonical owner");
        assert_eq!(used.load(Ordering::Acquire),0);assert_eq!(quarantined.load(Ordering::Acquire),0);
        transport.free_group(&[allocations[0].clone()]).unwrap();
        assert_eq!(transport.pool_usage(&location).unwrap().available,2);
    })}
    #[test]
    fn completed_private_busy_retains_original_quota_until_physical_pin_drops() {omni_native_runtime::task::block_on(async {
        let (transport,store,location,allocations,used,quarantined)=fixture(1);
        let retained=transport.retain_allocations(&allocations,&[0]).unwrap();
        drop(batch(&store,transport.clone(),allocations[0].clone(),used.clone(),quarantined.clone()));
        assert_eq!(used.load(Ordering::Acquire),1);assert_eq!(quarantined.load(Ordering::Acquire),1);
        assert_eq!(store.reap_publications().await.unwrap(),0);
        assert!(matches!(store.drain_publications().await,Err(DataFlowError::Busy(_))));
        assert_eq!(transport.pool_usage(&location).unwrap().available,0);
        drop(retained);
        assert_eq!(store.reap_publications().await.unwrap(),1);
        assert_eq!(used.load(Ordering::Acquire),0);assert_eq!(quarantined.load(Ordering::Acquire),0);
        assert_eq!(store.drain_publications().await.unwrap(),0);
        let next=transport.allocate_replicas(&location,8,1).unwrap();
        assert!(next[0].generation>allocations[0].generation);transport.free_replicas(&next).unwrap();
    })}
    #[test]
    fn retained_quarantine_counts_original_owner_once_through_deferred_release() {omni_native_runtime::task::block_on(async {
        let (transport,store,location,allocations,used,quarantined)=fixture(1);
        let original=Arc::new(batch(&store,transport.clone(),allocations[0].clone(),used.clone(),quarantined.clone()));
        let view=PrivateBatch::join(original.scope.clone(),vec![(original.clone(),vec![0])]).unwrap();
        original.mark_quarantined();view.mark_quarantined();view.mark_quarantined();
        assert_eq!(used.load(Ordering::Acquire),1);
        assert_eq!(quarantined.load(Ordering::Acquire),1);
        let pin=transport.retain_allocations(&allocations,&[0]).unwrap();
        drop(original);drop(view);
        assert_eq!(quarantined.load(Ordering::Acquire),1);
        assert_eq!(store.reap_publications().await.unwrap(),0);
        assert_eq!(transport.pool_usage(&location).unwrap().available,0);
        drop(pin);
        assert_eq!(store.drain_publications().await.unwrap(),1);
        assert_eq!(used.load(Ordering::Acquire),0);
        assert_eq!(quarantined.load(Ordering::Acquire),0);
        assert_eq!(transport.pool_usage(&location).unwrap().available,1);
    })}
    #[test]
    fn partially_adopted_private_batch_frees_remaining_pools_atomically() {omni_native_runtime::task::block_on(async {
        let (transport,store,location,allocations,used,quarantined)=fixture(2);
        let other=Location {pool:"other".into(),..location.clone()};
        transport.register_location(other.clone(),1,8).unwrap();
        let remaining=transport.allocate_replica(&other,8).unwrap();
        used.store(3,Ordering::Release);
        let mut private=batch(&store,transport.clone(),allocations[0].clone(),used.clone(),quarantined.clone());
        let owned=private.owned.as_mut().unwrap();
        owned.allocations=vec![allocations[0].clone(),allocations[1].clone(),remaining.clone()];
        owned.charge.count=3;
        // This slot has transferred to a canonical owner. Private cleanup must
        // neither free it nor require it to release the remaining real owners.
        private.descriptors()[0].handoff();
        let pin=transport.retain_allocations(&[remaining.clone()],&[0]).unwrap();
        drop(private);
        assert_eq!(transport.pool_usage(&location).unwrap().available,0,"Busy cannot partially free another pool");
        assert_eq!(transport.pool_usage(&other).unwrap().available,0);
        assert_eq!(used.load(Ordering::Acquire),3);
        drop(pin);
        assert_eq!(store.drain_publications().await.unwrap(),1);
        assert_eq!(transport.pool_usage(&location).unwrap().available,1);
        assert_eq!(transport.pool_usage(&other).unwrap().available,1);
        assert_eq!(used.load(Ordering::Acquire),0);
        assert_eq!(quarantined.load(Ordering::Acquire),0);
        transport.free_group(&[allocations[0].clone()]).unwrap();
    })}
    #[test]
    fn unknown_private_io_never_retries_physical_free() {omni_native_runtime::task::block_on(async {
        let (transport,store,location,allocations,used,quarantined)=fixture(1);
        let mut private=batch(&store,transport.clone(),allocations[0].clone(),used.clone(),quarantined.clone());
        private.safe_to_free=false;
        drop(private);
        assert_eq!(store.reap_publications().await.unwrap(),0);
        assert!(matches!(store.drain_publications().await,Err(DataFlowError::Quarantined(_))));
        assert_eq!(transport.pool_usage(&location).unwrap().available,0);
        assert_eq!(used.load(Ordering::Acquire),1);
        assert_eq!(quarantined.load(Ordering::Acquire),1);
    })}
    #[test]
    fn cancelling_reaper_between_groups_keeps_remaining_original_owner() {omni_native_runtime::task::block_on(async {
        use std::future::Future;
        let (transport,store,location,allocations,used,quarantined)=fixture(2);
        let retained=transport.retain_allocations(&allocations,&[0,1]).unwrap();
        for allocation in allocations {drop(batch(&store,transport.clone(),allocation,used.clone(),quarantined.clone()));}
        drop(retained);
        let mut reaper=Box::pin(store.deferred_releases.reap(4));
        assert!(reaper.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
        drop(reaper);assert_eq!(used.load(Ordering::Acquire),1);
        assert_eq!(store.drain_publications().await.unwrap(),1);
        assert_eq!(used.load(Ordering::Acquire),0);assert_eq!(quarantined.load(Ordering::Acquire),0);
        assert_eq!(transport.pool_usage(&location).unwrap().available,2);
    })}
}

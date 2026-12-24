//! One local lease and budget guard per session replica. Operation views
//! share page handles; unchanged indexes never update per-page counters.
use super::*;
pub(super) struct SessionPages {
    session:SessionToken,business_session:Option<Arc<String>>,store:Arc<ReplicaStore>,pub(super) capacity:Arc<capacity::SessionCapacity>,
    pages:Mutex<HashMap<Arc<ReplicaAddress>,std::sync::Weak<HeldPage>,ahash::RandomState>>,
}
impl SessionPages {
    pub(super) fn business_session(&self)->Option<&Arc<String>> {self.business_session.as_ref()}
    pub(super) fn require_local_publication(&self)->Result<()> {
        if self.business_session.is_some() {return Err(DataFlowError::Invalid("named session requires manifest publication".into()));}
        Ok(())
    }
    pub(super) fn new(session:SessionToken,business_session:Option<String>,store:Arc<ReplicaStore>,capacity:Arc<capacity::SessionCapacity>)->Self {
        Self {session,business_session:business_session.map(Arc::new),store,capacity,pages:Mutex::new(HashMap::with_hasher(ahash::RandomState::default()))}
    }
    /// Preserve the caller's order without constructing and re-querying a
    /// temporary result map for replicas already owned by this session.
    /// Cold replicas and aliases use the same canonical index and ledger.
    pub(super) fn acquire_ordered<'a>(self:&Arc<Self>,references:impl IntoIterator<Item=&'a PageRef>,held:&crate::global_param::replicas::ReplicaSources,bytes:usize)->Result<(Vec<Arc<HeldPage>>,capacity::Charge)> {
        self.acquire_ordered_impl(references,held,None,bytes)
    }
    fn acquire_ordered_impl<'a>(self:&Arc<Self>,references:impl IntoIterator<Item=&'a PageRef>,held:&crate::global_param::replicas::ReplicaSources,
        selected:Option<&crate::global_param::replicas::SelectedReplicaSources>,bytes:usize)->Result<(Vec<Arc<HeldPage>>,capacity::Charge)> {
        let references=references.into_iter();
        let hint=references.size_hint().0;
        self.acquire_ordered_with_hint(references,hint,held,selected,bytes)
    }
    pub(super) fn acquire_ordered_selected_with_hint<'a>(self:&Arc<Self>,references:impl IntoIterator<Item=&'a PageRef>,hint:usize,
        sources:&crate::global_param::replicas::SelectedReplicaSources,bytes:usize)->Result<(Vec<Arc<HeldPage>>,capacity::Charge)> {
        self.acquire_ordered_with_hint(references,hint,&HashMap::new(),Some(sources),bytes)
    }
    fn acquire_ordered_with_hint<'a>(self:&Arc<Self>,references:impl IntoIterator<Item=&'a PageRef>,hint:usize,held:&crate::global_param::replicas::ReplicaSources,
        selected:Option<&crate::global_param::replicas::SelectedReplicaSources>,bytes:usize)->Result<(Vec<Arc<HeldPage>>,capacity::Charge)> {
        // Strong holders must outlive the index guard on every error path:
        // dropping HeldPage reacquires the canonical reverse-index lock.
        let mut ordered=Vec::with_capacity(hint);let mut created=Vec::with_capacity(hint);
        let mut index=self.pages.lock();
        let index_empty = index.is_empty();
        let mut missing_pos:HashMap<Arc<ReplicaAddress>,usize,ahash::RandomState>=HashMap::with_capacity_and_hasher(hint,ahash::RandomState::default());
        let mut missing_addrs=Vec::with_capacity(hint);
        let mut missing_leases=Vec::with_capacity(if selected.is_some() {hint} else {0});
        let mut pending=Vec::with_capacity(hint);
        let mut cached_ns: Option<(&PageIdentity, &ReplicaKey, Option<&std::collections::HashMap<u64, crate::global_param::replicas::SelectedReplicaSource, ahash::RandomState>>)> = None;
        for reference in references {
            let source=match selected {
                Some(sources)=>{
                    let same_ns = cached_ns.is_some_and(|(p, k, _)| {
                        p.component == reference.page.component
                            && p.parameter == reference.page.parameter
                            && p.revision == reference.page.revision
                            && p.schema == reference.page.schema
                            && *k == reference.replica
                    });
                    let bucket = if same_ns {
                        cached_ns.unwrap().2
                    } else {
                        let b = sources.bucket(&reference.page, &reference.replica);
                        cached_ns = Some((&reference.page, &reference.replica, b));
                        b
                    };
                    match bucket.and_then(|map| map.get(&reference.page.page_id)) {
                        Some(entry)=>{
                            self.store.check_lease_authority(entry.lease())?;
                            Some((entry.address(), entry.lease()))
                        }
                        None=>None,
                    }
                }
                None=>None,
            };
            let (address, lease)=match source {
                Some((address, lease))=>(address.clone(), Some(lease.clone())),
                None=>(Arc::new(self.store.resolve_replica(&reference.page,&reference.replica)?), None),
            };
            let page=if index_empty {None} else {index.get(address.as_ref()).and_then(std::sync::Weak::upgrade)};
            if page.is_none() {
                let slot=match missing_pos.get(&address) {
                    Some(&pos)=>pos,
                    None=>{
                        let pos=missing_addrs.len();
                        missing_pos.insert(address.clone(),pos);
                        missing_addrs.push(address);
                        if selected.is_some() {missing_leases.push(lease);}
                        pos
                    }
                };
                pending.push((ordered.len(),slot));
            }
            ordered.push(page);
        }
        let projection=self.acquire_missing_impl(&mut index,missing_addrs,held,selected,missing_leases,bytes,&mut created)?;
        for (position,slot) in pending {
            ordered[position]=Some(created[slot].clone());
        }
        drop(index);
        Ok((ordered.into_iter().map(|page|page.expect("every requested replica acquired")).collect(),projection))
    }
    #[cfg(test)]
    fn acquire_missing(self:&Arc<Self>,index:&mut HashMap<Arc<ReplicaAddress>,std::sync::Weak<HeldPage>,ahash::RandomState>,
        missing:HashSet<Arc<ReplicaAddress>,ahash::RandomState>,held:&crate::global_param::replicas::ReplicaSources,bytes:usize,
        ready:&mut Vec<Arc<HeldPage>>)->Result<capacity::Charge> {
        self.acquire_missing_impl(index,missing.into_iter().collect(),held,None,Vec::new(),bytes,ready)
    }
    fn acquire_missing_impl(self:&Arc<Self>,index:&mut HashMap<Arc<ReplicaAddress>,std::sync::Weak<HeldPage>,ahash::RandomState>,
        missing:Vec<Arc<ReplicaAddress>>,held:&crate::global_param::replicas::ReplicaSources,
        selected:Option<&crate::global_param::replicas::SelectedReplicaSources>,
        selected_leases:Vec<Option<Arc<crate::global_param::replicas::ReplicaLease>>>,
        bytes:usize,
        ready:&mut Vec<Arc<HeldPage>>)->Result<capacity::Charge> {
        let (charges,projection)=self.capacity.retain_each(self.session,missing,bytes)?;
        index.reserve(charges.len());
        let now=std::time::Instant::now();
        let now_ns=crate::global_param::replicas::ReplicaLease::demand_now_ns(now);
        let mut selected_iter=selected_leases.into_iter();
        for (address,charge) in charges {
            let identity=address.identity();let replica=address.replica();
            let source=match selected {
                Some(sources)=>match selected_iter.next().flatten() {
                    Some(lease)=>Some(lease),
                    None=>sources.get(&self.store,identity,replica)?.map(|(_,lease)|lease.clone()),
                },
                None=>held.get(address.as_ref()).cloned(),
            };
            if source.as_ref().is_some_and(|lease|!address.accepts(lease)) {return Err(DataFlowError::Stale("session source differs from canonical page".into()));}
            let lease=match (self.business_session.as_ref(),source) {
                (Some(session),Some(source)) if selected.is_some()=>self.store.acquire_session_with_selected_source_at(identity,replica,session,source,now)?,
                (Some(session),source)=>self.store.acquire_session_with_source(identity,replica,session,source)?,
                (None,Some(source)) if selected.is_some()=>self.store.reuse_selected_source_at(identity,replica,source,now_ns)?,
                (None,Some(lease))=>{lease.record_demand()?;lease},
                (None,None)=>Arc::new(self.store.acquire_resolved(&address)?),
            };
            if !address.accepts(&lease) {return Err(DataFlowError::Stale("session source differs from canonical page".into()));}
            let page=Arc::new(HeldPage {address:address.clone(),lease,descriptor:std::sync::OnceLock::new(),owner:Arc::downgrade(self),_retained:charge});
            index.insert(address,Arc::downgrade(&page));ready.push(page);
        }
        Ok(projection)
    }
    pub(super) fn batch_drop_held(&self,mut dying:Vec<HeldPage>) {
        if dying.is_empty() {return;}
        let mut total_pages=0usize;
        {
            let mut pages=self.pages.lock();
            for page in &mut dying {
                let identity=page.address.as_ref();
                if pages.get(identity).is_some_and(|weak|weak.strong_count()==0) {
                    pages.remove(identity);
                }
                page.owner=std::sync::Weak::new();
                total_pages+=page._retained.disarm_retained(self.session);
            }
        }
        drop(dying);
        self.capacity.release_retained_batch(self.session,total_pages);
    }
}
impl Drop for HeldPage {
    fn drop(&mut self) {
        if let Some(owner)=self.owner.upgrade() {
            let mut pages=owner.pages.lock();let identity=self.address.as_ref();
            if pages.get(identity).is_some_and(|p|p.as_ptr()==self as *const Self) {pages.remove(identity);}
        }
    }
}

impl HeldPage {
    pub(crate) fn page(&self)->&PageIdentity {self.address.identity()}
    pub(crate) fn replica(&self)->&ReplicaKey {self.address.replica()}
    pub(crate) fn slot(&self)->u32 {self.lease.allocation().slot}
    pub(crate) fn generation(&self)->u64 {self.lease.allocation().generation}
    /// Canonical descriptor of this exact held immutable replica/allocation.
    /// No lookup or readiness authority: the original lease still owns bytes,
    /// and every publication still passes normal scope, staging and CAS checks.
    pub(crate) fn publication_descriptor(&self)->Result<Arc<crate::global_param::metadata::redis::JointDescriptor>> {
        self.publication_descriptor_using(||crate::global_param::metadata::redis::PublishedReplica::from_allocation(self.replica(),self.lease.allocation()))
    }
    pub(crate) fn publication_descriptor_with(&self,encoding:&mut crate::global_param::metadata::redis::PublicationDescriptors)
        ->Result<Arc<crate::global_param::metadata::redis::JointDescriptor>> {
        self.publication_descriptor_using(||encoding.describe(self.replica(),self.lease.allocation()))
    }
    fn publication_descriptor_using(&self,build:impl FnOnce()->Result<crate::global_param::metadata::redis::PublishedReplica>)
        ->Result<Arc<crate::global_param::metadata::redis::JointDescriptor>> {
        if let Some(descriptor)=self.descriptor.get() {return Ok(descriptor.clone());}
        let descriptor=Arc::new(crate::global_param::metadata::redis::JointDescriptor {
            page:self.page().clone(),
            row:build()?,
        });
        // Concurrent callers may derive the same value. Only the winner is
        // retained; all callers return the canonical owner, never a new pin.
        let _=self.descriptor.set(descriptor);
        Ok(self.descriptor.get().expect("descriptor installed").clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn last_holder_drop_racing_admission_keeps_charge_until_release_and_wakes_retry() {
        use std::time::{Duration,Instant};
        omni_native_runtime::task::block_on(async {
            use crate::global_param::local_transport::LocalTransport;
            use crate::memory::{Location,StorageMedium,CapacityEvents};
            let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:"cpu".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            let id=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"c".into(),page_id:7};
            let transport=Arc::new(LocalTransport::default());
            transport.register_location(key.location.clone(),1,8).unwrap();
            let store=Arc::new(ReplicaStore::new(transport));
            drop(store.initialize(&id,&key,&[7;8]).await.unwrap());
            let events=Arc::new(CapacityEvents::default());
            let capacity=capacity::SessionCapacity::new(SessionLimits {max_sessions:1,max_streams:1,
                max_pages_per_session:1,max_retained_pages:1,max_publication_pages:1,max_retained_bytes:128},Some(events.clone()));
            let pages=Arc::new(SessionPages::new(SessionToken {epoch:1,instance:1,id:1},None,store.clone(),capacity.clone()));
            let reference=PageRef {page:id,replica:key};
            let (held,projection)=pages.acquire_ordered([&reference],&HashMap::new(),0).unwrap();
            let address=held[0].address.clone();
            let mut created=Vec::new();
            let mut index=pages.pages.lock();
            let dropping=std::thread::spawn(move||drop(held));
            let deadline=Instant::now()+Duration::from_secs(2);
            while index[&address].strong_count()!=0 {
                assert!(Instant::now()<deadline,"last holder did not start dropping");
                std::thread::yield_now();
            }
            // The last holder is blocked on the original index lock. Its
            // physical lease and count are still owned; no replacement may
            // overcommit a full budget or manufacture a capacity notification.
            let ticket=capacity.ticket();let observed=events.observe();
            assert!(matches!(pages.acquire_missing(&mut index,[address].into_iter().collect(),
                &HashMap::new(),0,&mut created),Err(DataFlowError::Capacity(_))));
            assert!(created.is_empty());assert!(ticket.unchanged());
            assert_eq!(capacity.retained_pages(),1);
            assert!(store.evict(&reference.page,&reference.replica).await.is_err());
            drop(index);dropping.join().unwrap();
            assert!(!ticket.unchanged());events.wait(observed,None);
            assert_eq!(capacity.retained_pages(),0);
            let (retry,bytes)=pages.acquire_ordered([&reference],&HashMap::new(),0).unwrap();
            assert_eq!(retry[0].lease.read().unwrap(),vec![7;8]);
            assert_eq!(capacity.retained_pages(),1);
            drop(retry);drop(bytes);drop(projection);
            assert_eq!(capacity.retained_pages(),0);assert_eq!(capacity.retained_sessions(),0);
        });
    }
    #[test]
    fn session_stream_and_source_index_share_one_page_owner_and_capacity_charge() {
        omni_native_runtime::task::block_on(async {
            use crate::global_param::local_transport::LocalTransport;
            use crate::memory::{Location,StorageMedium};
            let key=ReplicaKey {layout:"full".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:"cpu".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            let id=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"c".into(),page_id:7};
            let transport=Arc::new(LocalTransport::default());
            transport.register_location(key.location.clone(),2,8).unwrap();
            let store=Arc::new(ReplicaStore::new(transport));
            drop(store.initialize(&id,&key,&[7;8]).await.unwrap());
            let capacity=capacity::SessionCapacity::new(SessionLimits {max_sessions:1,max_streams:2,
                max_pages_per_session:2,max_retained_pages:4,max_publication_pages:4,max_retained_bytes:128},None);
            let pages=Arc::new(SessionPages::new(SessionToken {epoch:1,instance:1,id:1},None,store,capacity.clone()));
            let reference=PageRef {page:id,replica:key};
            // A canonical key cannot authenticate an unrelated physical lease.
            let foreign_transport=Arc::new(LocalTransport::default());
            foreign_transport.register_location(reference.replica.location.clone(),2,8).unwrap();
            let foreign=ReplicaStore::new(foreign_transport);
            let foreign_lease=Arc::new(foreign.initialize(&reference.page,&reference.replica,&[9;8]).await.unwrap());
            let address=pages.store.resolve_replica(&reference.page,&reference.replica).unwrap();
            let invalid=HashMap::from([(address,foreign_lease)]);
            assert!(matches!(pages.acquire_ordered([&reference],&invalid,0),Err(DataFlowError::Stale(_))));
            assert!(pages.pages.lock().is_empty());
            assert_eq!(capacity.retained_pages(),0);
            let (held,projection)=pages.acquire_ordered([&reference,&reference],&HashMap::new(),0).unwrap();
            assert!(Arc::ptr_eq(&held[0],&held[1]));
            assert_eq!(capacity.retained_pages(),1);
            let identity=held[0].address.clone();
            assert!(Arc::ptr_eq(pages.pages.lock().keys().next().unwrap(),&identity));
            let streams=HashMap::from([("a".into(),Arc::new(held))]);
            let inventory=replica_inventory(&streams);
            assert!(Arc::ptr_eq(inventory.entries.keys().next().unwrap(),&identity));
            assert_eq!(inventory.len(),1);
            let original=Arc::downgrade(&streams["a"][0]);
            assert!(Arc::ptr_eq(&streams["a"][0],inventory.entries.values().next().unwrap()));
            let ticket=capacity.ticket();
            drop(streams);
            assert!(original.upgrade().is_some());
            assert_eq!(capacity.retained_pages(),1,"source view cannot retain data outside the original page charge");
            assert!(ticket.unchanged());
            assert_eq!(inventory.get(identity.as_ref()).unwrap().read().unwrap(),vec![7;8]);
            let (again,empty)=pages.acquire_ordered([&reference],&HashMap::new(),0).unwrap();
            assert!(Arc::ptr_eq(&again[0],&original.upgrade().unwrap()));
            assert_eq!(capacity.retained_pages(),1,"source-only holder remains canonical on reacquisition");
            drop(inventory);assert!(ticket.unchanged());
            assert!(pages.store.evict(&reference.page,&reference.replica).await.is_err());
            drop(again);drop(empty);
            assert!(original.upgrade().is_none(),"no index/page ownership cycle");
            assert!(pages.pages.lock().is_empty());assert_eq!(capacity.retained_pages(),0);
            assert!(!ticket.unchanged());drop(projection);
            pages.store.evict(&reference.page,&reference.replica).await.unwrap();
        })
    }
}

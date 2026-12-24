//! Residency wave: independent admission -> coalesced copy -> independent
//! publication transactions. Sharing a pool/domain never merges request authority.
use super::*;
use std::collections::HashSet;

// At most 256 distinct physical pins (source + target) per copy wave.
pub(crate) use crate::global_param::limits::DEFAULT_PAGE_WAVE as MAX_COPY_PAGES;
struct PendingCopy {
    handle: PageHandle,
    target: ReplicaKey,
    source: Arc<Allocation>,
    allocation: Option<Arc<Allocation>>,
    resolved: bool,
    publication_started:bool}
impl PendingCopy {
    fn remove(&mut self) {
        let mut page = self.handle.lock();
        ReplicaStore::release_source(&mut page, &self.target);
        page.replicas.remove(&self.target);
        self.resolved = true;
    }
    fn quarantine(&mut self) {
        let mut page=self.handle.lock();let entry=page.replicas.get_mut(&self.target).unwrap();
        if self.publication_started {
            entry.fail_completed_publication(adoption::PublicationOwner::failed(vec![
                (self.handle.identity.clone(),self.target.clone(),self.allocation.as_deref().unwrap().clone())]));
        } else {entry.set_phase(ReplicaPhase::Quarantined);}
        self.resolved = true;
    }
}
impl Drop for PendingCopy {
    fn drop(&mut self) {
        // A panic cannot undo outstanding IO or an ambiguous publication.
        if !self.resolved { self.quarantine(); }
    }
}
type CopyItem = (PageIdentity, ReplicaKey, ReplicaKey);
impl ReplicaStore {
    pub async fn copy_batch(&self, copies: &[CopyItem]) -> Result<Vec<Result<ReplicaLease>>> {
        self.copy_batch_with_gate(copies, |indices| vec![true; indices.len()]).await
    }

    /// Gate runs once after physical completion, before metadata submission.
    /// It must linearize request cancellation against commit admission. Once
    /// admitted, late cancellation cannot revoke an ambiguous/confirmed commit.
    pub(crate) async fn copy_batch_with_gate(&self, copies: &[CopyItem], gate: impl FnOnce(&[usize]) -> Vec<bool>)
        -> Result<Vec<Result<ReplicaLease>>> {
        if copies.is_empty() || copies.len() > MAX_COPY_PAGES {
            return Err(DataFlowError::Invalid("copy wave must have 1..128 pages".into()));
        }
        let mut seen = HashSet::new();
        for (identity, source, target) in copies {
            identity.validate()?; source.validate()?; target.validate()?;
            if source.layout != target.layout || !seen.insert(identity.clone()) {
                return Err(DataFlowError::Invalid("copy wave needs distinct pages and exact layouts".into()));
            }
        }
        let mut wake=CanonicalWake {pages:Vec::new(),events:self.capacity_events()};
        let mut pending = Vec::with_capacity(copies.len());
        let mut results: Vec<Option<Result<ReplicaLease>>> = (0..copies.len()).map(|_| None).collect();
        for (index, (identity, source, target)) in copies.iter().enumerate() {
            let prepared = (|| -> Result<Option<PendingCopy>> {
                let handle = self.page(identity, false)?;
                let mut page = handle.lock();
                if page.replicas.contains_key(target) {
                    results[index] = Some(self.lease(&handle, &mut page, target));
                    return Ok(None);
                }
                let entry = page.replicas.get_mut(source).ok_or_else(|| DataFlowError::NotFound("source replica".into()))?;
                if entry.phase() != ReplicaPhase::Ready || entry.publication_owner.is_some() { return Err(DataFlowError::Busy("source is not public ready".into())); }
                entry.references().acquire()?;
                let allocation = entry.allocation.clone().unwrap();
                let source_references = entry.references().clone();
                let membership=self.index_replica(target,&handle);
                // Never acquire sibling page locks while holding `page`'s mutex;
                // commit updates `metadata_published = did_publish` after publication.
                page.replicas.insert(membership.key.clone(), Entry {_scan_membership:membership,publication_owner:None,touched:std::time::Instant::now(),allocation: None, column_view:None, pending_failed:false,
                    metadata_published: false, sessions:None,source: Some(source_references) });
                drop(page);wake.pages.push(handle.clone());
                Ok(Some(PendingCopy { handle, target: target.clone(),
                    source: allocation, allocation: None, resolved: false,publication_started:false }))
            })();
            match prepared {
                Ok(item) => pending.push(item),
                Err(error) => { results[index] = Some(Err(error)); pending.push(None); }
            }
        }
        let mut groups: HashMap<(Location, usize), Vec<usize>> = HashMap::new();
        for (i, item) in pending.iter().enumerate() {
            if let Some(item) = item { groups.entry((item.target.location.clone(), item.source.bytes)).or_default().push(i); }
        }
        for ((location, bytes), indices) in groups {
            let allocations = self.transport.allocate_requests(&location, bytes, &vec![1; indices.len()]);
            let outcomes = match allocations {
                Ok(outcomes) if outcomes.len() == indices.len() => outcomes,
                Err(error) => {
                    for i in indices {
                        pending[i].as_mut().unwrap().remove(); pending[i] = None;
                        results[i] = Some(Err(if matches!(error, DataFlowError::Capacity(_)) {
                            DataFlowError::Capacity(error.to_string())
                        } else { DataFlowError::Transfer(format!("reservation preflight: {error}")) }));
                    }
                    continue;
                }
                Ok(outcomes) => {
                    self.retain_malformed_allocations(outcomes.into_iter().filter_map(Result::ok).flatten().collect());
                    for i in indices {
                        // Unknown allocator contract violation is never treated as a
                        // safe partial reservation. Explicit pool errors precede IO.
                        pending[i].as_mut().unwrap().quarantine();
                        results[i] = Some(Err(DataFlowError::Quarantined("invalid allocator cardinality".into())));
                        pending[i] = None;
                    }
                    continue;
                }
            };
            for (i, allocation) in indices.into_iter().zip(outcomes) {
                let item = pending[i].as_mut().unwrap();
                match allocation {
                    Ok(mut allocations) if allocations.len() == 1 => {
                        let allocation = Arc::new(allocations.remove(0));
                        let mut page = item.handle.lock();
                        let entry = page.replicas.get_mut(&item.target).unwrap();
                        entry.allocation = Some(allocation.clone()); entry.set_phase(ReplicaPhase::Writing);
                        item.allocation = Some(allocation);
                    }
                    Ok(allocations) => {
                        self.retain_malformed_allocations(allocations);
                        item.quarantine(); pending[i] = None;
                        results[i] = Some(Err(DataFlowError::Quarantined("invalid request allocation cardinality".into())));
                    }
                    Err(error) => { item.remove(); pending[i] = None; results[i] = Some(Err(error)); }
                }
            }
        }
        let indices: Vec<_> = (0..pending.len()).filter(|i| pending[*i].is_some()).collect();
        if !indices.is_empty() {
            let physical: Vec<_> = indices.iter().map(|i| {
                let item = pending[*i].as_ref().unwrap(); (item.source.as_ref().clone(), item.allocation.as_deref().unwrap().clone())
            }).collect();
            let mut guards = self.begin_local_copy_guards(physical.iter().map(|(s, _)| (&s.location, s.bytes)));
            let copy_outcome = self.transport.clone().copy_replicas_async(physical).await;
            if matches!(copy_outcome, Completion::Complete) {
                for g in &mut guards { g.mark_completed(); }
            }
            drop(guards);
            match copy_outcome {
                Completion::Unavailable(ticket) => {
                    self.cleanup_batch(&mut pending, &mut results, &indices, Some("device execution capacity"));
                    for i in indices {
                        if matches!(results[i], Some(Err(DataFlowError::Transfer(_)))) {
                            results[i] = Some(Err(DataFlowError::DeviceCapacity(ticket.clone())));
                        }
                    }
                }
                Completion::Unknown(reason) => {
                    for i in indices {
                        pending[i].as_mut().unwrap().quarantine(); pending[i] = None;
                        results[i] = Some(Err(DataFlowError::Quarantined(reason.clone())));
                    }
                }
                Completion::FailedSafe(reason) => self.cleanup_batch(&mut pending, &mut results, &indices, Some(&reason)),
                Completion::Complete => ()}
        }
        // Include cache hits in the same request-cancellation decision. They
        // need no new publication, but a cancelled caller must not gain a lease.
        let candidates: Vec<_> = (0..copies.len()).filter(|i|
            pending[*i].is_some() || matches!(results[*i], Some(Ok(_)))).collect();
        if !candidates.is_empty() {
            let allowed = gate(&candidates);
            let malformed = allowed.len() != candidates.len();
            let cancelled: Vec<_> = candidates.iter().enumerate().filter_map(|(position, i)|
                (malformed || !allowed[position]).then_some(*i)).collect();
            let physical_cancelled: Vec<_> = cancelled.iter().copied().filter(|i| pending[*i].is_some()).collect();
            self.cleanup_batch(&mut pending, &mut results, &physical_cancelled,
                malformed.then_some("invalid commit gate cardinality"));
            for i in cancelled {
                if matches!(results[i], Some(Ok(_))) {
                    results[i] = Some(Err(if malformed { DataFlowError::Invalid("invalid commit gate cardinality".into()) }
                        else { DataFlowError::Cancelled }));
                }
            }
        }
        for result in &mut results {
            if let Some(Ok(lease))=result {
                if let Err(error)=lease.validate_read() {*result=Some(Err(error));}
            }
        }
        // IO has physically completed. Recheck the exact source incarnation
        // after commit admission; invalid contents cannot create a new replica.
        let invalid:Vec<_>=pending.iter().enumerate().filter_map(|(index,item)| {
            let item=item.as_ref()?;let page=item.handle.lock();
            let source=page.replicas[&item.target].source.as_ref()?;
            (!page.replicas.get(&copies[index].1).is_some_and(|entry|entry.owns(source)
                && entry.phase()==ReplicaPhase::Ready)).then_some(index)
        }).collect();
        self.cleanup_batch(&mut pending,&mut results,&invalid,Some("copy source was invalidated"));
        let indices: Vec<_> = (0..pending.len()).filter(|i| pending[*i].is_some()).collect();
        if !indices.is_empty() {
            let mut publish_positions: Vec<usize> = Vec::with_capacity(indices.len());
            let mut requests: Vec<crate::global_param::metadata::Publication> = Vec::with_capacity(indices.len());
            let mut batch_pages_by_target: HashMap<ReplicaKey, std::collections::HashSet<u64>, ahash::RandomState> =
                HashMap::with_hasher(ahash::RandomState::new());
            for &i in &indices {
                let item = pending[i].as_ref().unwrap();
                batch_pages_by_target
                    .entry(item.target.clone())
                    .or_default()
                    .insert(item.handle.identity.page_id);
            }
            let macro_enabled = self.macro_page_policy().enabled();
            let mut candidates: Vec<(usize, usize, Option<(LogicalPageKey, Location, usize)>)> =
                Vec::with_capacity(indices.len());
            let mut aligned_group_cache: HashMap<Location, Option<(Location, usize)>, ahash::RandomState> =
                HashMap::with_hasher(ahash::RandomState::new());
            let mut aligned_group_counts: HashMap<(LogicalPageKey, Location), (usize, std::collections::HashSet<Location, ahash::RandomState>), ahash::RandomState> =
                HashMap::with_hasher(ahash::RandomState::new());
            for (pos, &i) in indices.iter().enumerate() {
                let item = pending[i].as_ref().unwrap();
                let batch_set = batch_pages_by_target.get(&item.target);
                if self.should_publish_fine_replica_to_metadata_for_target(
                    &item.handle.identity,
                    &item.target,
                    batch_set,
                ) {
                    let aligned_tag = if macro_enabled
                        && self.effective_macro_pages_for(&item.handle.identity) > 1
                        && self.has_complete_local_stripes_for(&item.target)
                    {
                        let info = aligned_group_cache
                            .entry(item.target.location.clone())
                            .or_insert_with(|| {
                                let members = self
                                    .transport
                                    .aligned_group_locations(&item.target.location)
                                    .unwrap_or_default();
                                if members.len() > 1 {
                                    members.iter().min().cloned().map(|anchor| (anchor, members.len()))
                                } else {
                                    None
                                }
                            })
                            .clone();
                        if let Some((anchor, expected_len)) = info {
                            let key = (item.handle.identity.logical_key(), anchor.clone());
                            aligned_group_counts
                                .entry(key.clone())
                                .or_insert_with(|| (expected_len, std::collections::HashSet::with_hasher(ahash::RandomState::new())))
                                .1
                                .insert(item.target.location.clone());
                            Some((key.0, anchor, expected_len))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    candidates.push((pos, i, aligned_tag));
                }
            }
            for (pos, i, aligned_tag) in candidates {
                if let Some((logical_key, anchor, expected_len)) = aligned_tag {
                    let seen_len = aligned_group_counts
                        .get(&(logical_key, anchor))
                        .map_or(0, |(_, locs)| locs.len());
                    if seen_len != expected_len {
                        continue;
                    }
                }
                let item = pending[i].as_ref().unwrap();
                publish_positions.push(pos);
                requests.push(crate::global_param::metadata::Publication {
                    pages: vec![(item.handle.identity.clone(), item.target.clone(), item.allocation.as_deref().unwrap().clone())]});
                pending[i].as_mut().unwrap().publication_started = true;
            }
            let mut outcomes: Vec<Result<()>> = (0..indices.len()).map(|_| Ok(())).collect();
            if !requests.is_empty() {
                let pub_res = match &self.metadata {
                    Some(metadata) => metadata.publish_requests(&requests).await,
                    None => Ok((0..requests.len()).map(|_| Ok(())).collect::<Vec<_>>()),
                };
                match pub_res {
                    Ok(pub_outcomes) if pub_outcomes.len() == publish_positions.len() => {
                        for (pos, outcome) in publish_positions.into_iter().zip(pub_outcomes) {
                            outcomes[pos] = outcome;
                        }
                    }
                    other => {
                        let reason = other.err().map_or_else(|| "invalid publication cardinality".into(), |error| error.to_string());
                        for pos in publish_positions {
                            outcomes[pos] = Err(DataFlowError::Metadata(reason.clone()));
                        }
                    }
                }
            };
            for (i, publication) in indices.into_iter().zip(outcomes) {
                let mut item = pending[i].take().unwrap();
                if let Err(error) = publication {
                    if is_definite_pre_execution_oom(&error) {
                        let freed = item.allocation.as_deref().map_or(Ok(()), |allocation| self.transport.free_group(std::slice::from_ref(allocation)));
                        if freed.is_ok() {
                            item.remove();
                            results[i] = Some(Err(DataFlowError::Exhausted(format!("metadata storage full: {error}"))));
                        } else {
                            item.quarantine();
                            results[i] = Some(Err(DataFlowError::Quarantined(format!("publication oom cleanup failed: {error}"))));
                        }
                    } else {
                        item.quarantine();
                        results[i] = Some(Err(DataFlowError::Quarantined(format!("publication unconfirmed: {error}"))));
                    }
                } else {
                    let did_publish = item.publication_started;
                    let mut page = item.handle.lock();
                    Self::release_source(&mut page, &item.target);
                    let entry = page.replicas.get_mut(&item.target).unwrap();
                    entry.metadata_published = did_publish;
                    entry.mark_ready();
                    results[i] = Some(self.lease(&item.handle, &mut page, &item.target));
                    item.resolved = true;
                    drop(page);
                }
            }
            let installed: Vec<(PageIdentity, ReplicaKey)> = copies
                .iter()
                .enumerate()
                .filter_map(|(idx, copy_spec)| {
                    results[idx]
                        .as_ref()
                        .is_some_and(Result::is_ok)
                        .then(|| (copy_spec.0.clone(), copy_spec.2.clone()))
                })
                .collect();
            self.mark_pages_resident_in_topology(&installed);
            if self.macro_page_policy().enabled() {
                self.try_mirror_mount_and_publish_for_pages(&installed).await;
            }
        }
        Ok(results.into_iter().map(|result| result.expect("every wave item has an outcome")).collect())
    }

    fn retain_malformed_allocations(&self,allocations:Vec<Allocation>) {
        // Invalid cardinality cannot prove the allocator's full physical
        // reservation. Keep even an empty result's original owner as unknown.
        self.deferred_releases.retain_unknown(release::DeferredOwner::Staging {
            transport:self.transport.clone(),allocations});
    }

    fn cleanup_batch(&self, pending: &mut [Option<PendingCopy>], results: &mut [Option<Result<ReplicaLease>>],
        indices: &[usize], failure: Option<&str>) {
        if indices.is_empty() {return;}
        // This selection shares a confirmed IO fence (safe failure, cancelled
        // commit, or source invalidation after completion). Unknown IO never
        // reaches here. Validate every remaining physical owner in one free.
        let allocations: Vec<_> = indices.iter().map(|i| pending[*i].as_ref().unwrap().allocation.as_deref().unwrap().clone()).collect();
        let freed = self.transport.free_group(&allocations);
        let deferred=matches!(&freed,Err(DataFlowError::Busy(_))).then(||adoption::PublicationOwner::unpublished(
            indices.iter().map(|i|{let item=pending[*i].as_ref().unwrap();(item.handle.identity.clone(),item.target.clone(),item.allocation.as_deref().unwrap().clone())}).collect()));
        for &i in indices {
            let mut item = pending[i].take().unwrap();
            results[i] = Some(Err(match &freed {
                Ok(()) => { item.remove(); failure.map_or(DataFlowError::Cancelled, |reason| DataFlowError::Transfer(reason.into())) }
                Err(error) => {
                    if let Some(owner)=&deferred {
                        item.handle.lock().replicas.get_mut(&item.target).unwrap().fail_completed_publication(owner.clone());item.resolved=true;
                    } else {item.quarantine();}
                    DataFlowError::Quarantined(format!("batch cleanup failed: {error}"))
                }
            }));
        }
    }
}

#[cfg(test)]
mod cleanup_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;
    struct Backend {local:LocalTransport,malformed:usize,unknown:bool,frees:Mutex<Vec<usize>>}
    impl Transport for Backend {
        fn allocate_replica(&self,l:&Location,n:usize)->Result<Allocation> {self.local.allocate_replica(l,n)}
        fn write_replica(&self,a:&Allocation,b:&[u8])->Completion {self.local.write_replica(a,b)}
        fn allocate_requests(&self,l:&Location,n:usize,counts:&[usize])->Result<Vec<Result<Vec<Allocation>>>> {
            let mut counts=counts.to_vec();
            match self.malformed {
                1=>{counts.pop();},
                2=>counts.push(1),
                3=>counts.fill(2),
                _=>()}
            if self.malformed==4 {return Ok(counts.iter().map(|_|Ok(vec![])).collect());}
            self.local.allocate_requests(l,n,&counts)
        }
        fn copy_replicas_async(self:Arc<Self>,_:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
            Box::pin(async move {if self.unknown {Completion::Unknown("unfenced IO".into())}
                else {Completion::FailedSafe("completed failure".into())}})
        }
        fn free_group(&self,a:&[Allocation])->Result<()> {
            self.frees.lock().push(a.len());self.local.free_group(a)
        }
    }
    async fn fixture(malformed:usize,unknown:bool)->(Arc<Backend>,ReplicaStore,Vec<CopyItem>) {
        let backend=Arc::new(Backend {local:LocalTransport::default(),malformed,unknown,frees:Mutex::default()});
        let store=ReplicaStore::new(backend.clone());
        let key=|pool:&str|ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),
            storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}}};
        for pool in ["source","first","second"] {backend.local.register_location(key(pool).location,8,8).unwrap();}
        let mut copies=Vec::new();
        for page_id in 0..2 {
            let page=PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id};
            drop(store.initialize(&page,&key("source"),&[1;8]).await.unwrap());
            copies.push((page,key("source"),key(if malformed>0 || page_id==0 {"first"}else{"second"})));
        }
        (backend,store,copies)
    }
    #[test]
    fn fenced_copy_failure_releases_distinct_pools_in_one_atomic_call() {omni_native_runtime::task::block_on(async {
        let (backend,store,copies)=fixture(0,false).await;
        let outcomes=store.copy_batch(&copies).await.unwrap();
        assert!(outcomes.iter().all(|result|matches!(result,Err(DataFlowError::Transfer(_)))));
        assert_eq!(*backend.frees.lock(),vec![2]);
        for (page,source,target) in copies {
            assert_eq!(backend.local.pool_usage(&target.location).unwrap().available,8);
            assert!(store.acquire(&page,&source).is_ok());assert!(store.acquire(&page,&target).is_err());
        }
    })}
    #[test]
    fn unknown_copy_never_enters_fenced_cleanup() {omni_native_runtime::task::block_on(async {
        let (backend,store,copies)=fixture(0,true).await;
        assert!(store.copy_batch(&copies).await.unwrap().iter().all(|result|matches!(result,Err(DataFlowError::Quarantined(_)))));
        assert!(backend.frees.lock().is_empty());
        for (_,_,target) in copies {assert_eq!(backend.local.pool_usage(&target.location).unwrap().available,7);}
        assert!(matches!(store.drain_publications().await,Err(DataFlowError::Quarantined(_))));
    })}
    #[test]
    fn malformed_copy_allocations_retain_descriptors_and_original_owner() {omni_native_runtime::task::block_on(async {
        for malformed in 1..=4 {
            let (backend,store,copies)=fixture(malformed,false).await;
            let owners=Arc::strong_count(&backend);
            assert!(store.copy_batch(&copies).await.unwrap().iter().all(|result|matches!(result,Err(DataFlowError::Quarantined(_)))));
            assert!(Arc::strong_count(&backend)>owners,"original malformed reservation owner must survive");
            let available=backend.local.pool_usage(&copies[0].2.location).unwrap().available;
            assert_eq!(store.reap_publications().await.unwrap(),0);
            assert!(matches!(store.drain_publications().await,Err(DataFlowError::Quarantined(_))));
            assert!(backend.frees.lock().is_empty());
            assert_eq!(backend.local.pool_usage(&copies[0].2.location).unwrap().available,available);
        }
    })}
}

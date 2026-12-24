//! One canonical retirement transaction for explicit eviction and pressure
//! reclaim, independent of the physical allocator's independent/aligned owner.
use super::*;

type RetirementRow=(PageIdentity,Arc<ReplicaKey>,Arc<Allocation>,PageHandle);

// Owns only the original canonical Removing transition, never a second slot
// ledger. Before native IO starts, dropping this value rolls back that claim.
pub(super) struct RetirementClaim {data:Option<RetirementData>,submitted:bool}
struct RetirementData {
    rows:Vec<RetirementRow>,
    published_rows:Vec<(PageIdentity,Arc<ReplicaKey>,Arc<Allocation>)>,
    pins:Vec<Arc<ReplicaLease>>,
    wake:CanonicalWake,
    metadata:Option<Arc<dyn ReplicaMetadata>>,
    transport:Arc<dyn Transport>,
    prefix_topology:Arc<crate::global_param::replicas::prefix_topology::PrefixTopology>,
    eviction_anchors:Vec<(crate::global_param::replicas::prefix_topology::PrefixNamespace,Location,Vec<u64>)>,
    started:std::time::Instant,
    validate_ms:f64}
impl RetirementClaim {
    pub(super) async fn retire(self)->Result<()> {
        // Failed submission drops an unstarted claim and restores Ready.
        // Successful submission owns it independently of this observer.
        // Withdrawal also performs local metadata validation, physical free and
        // canonical settlement. Drive that CPU work on the shared continuation
        // workers; its actual asynchronous IO keeps the existing IO adapters.
        self.submit()?.await
            .ok_or_else(||DataFlowError::Quarantined("retirement completion lost".into()))?
    }
    pub(super) fn submit(self)->Result<omni_native_runtime::promise::Promise<Result<()>>> {
        omni_native_runtime::task::submit_owned(self.finish(std::time::Instant::now()))
            .map_err(|error|DataFlowError::Transfer(error.into()))
    }
    async fn finish(mut self,submitted:std::time::Instant)->Result<()> {
        self.submitted=true;
        match omni_native_runtime::task::catch_unwind(ReplicaStore::retire_owned(self.data.as_ref().unwrap(),submitted)).await {
            Ok(result)=>{self.data.take();result},
            Err(_)=>Err(DataFlowError::Quarantined("replica retirement unwound".into()))}
    }
}

#[cfg(test)]
#[path="retirement_readiness_tests.rs"]
mod readiness_tests;
impl Drop for RetirementClaim {
    fn drop(&mut self) {
        let Some(data)=&self.data else {return;};
        settle_rows(&data.rows,&data.wake.pages,Some(if self.submitted {ReplicaPhase::Quarantined}else{ReplicaPhase::Ready}),None);
    }
}

// All rows were claimed under this same stable page order. Keep rollback,
// failed withdrawal and physical completion atomic across that canonical set.
// A delayed completion can only affect its original Removing incarnation.
fn settle_rows(rows:&[RetirementRow],pages:&[PageHandle],phase:Option<ReplicaPhase>,defer_until:Option<std::time::Instant>) {
    let mut pending_removals: ahash::AHashMap<usize, (PhysicalSlotIndex, Vec<PendingSlotIndexRemove>)> =
        ahash::AHashMap::new();
    let mut deferred_entries = Vec::new();
    let mut guards=pages.iter().map(|handle|handle.lock()).collect::<Vec<_>>();
    for (group,page) in rows.chunk_by(|left,right|Arc::ptr_eq(&left.3,&right.3)).zip(&mut guards) {
        for (_,key,allocation,_) in group {
            let original=page.replicas.get(key.as_ref()).is_some_and(|entry|
                entry.phase()==ReplicaPhase::Removing && entry.allocation.as_deref()==Some(allocation.as_ref()));
            if !original {continue;}
            if let Some(phase)=phase {
                let entry=page.replicas.get_mut(key.as_ref()).unwrap();entry.set_phase(phase);
                // Metadata refusal must yield the scan to later candidates.
                // Bump both `touched` and `frequency` so a Redis-leased page
                // does not remain the minimum `(frequency_tier, touched)` key
                // in `idle_pages_missing` and stall tier retirement.
                if let Some(touched)=defer_until {
                    entry.touched=touched;
                    entry._scan_membership.frequency.access(&entry._scan_membership.changes);
                }
            }
            else if let Some(removed) = page.replicas.remove(key.as_ref()) {
                if let Some((inventory, item)) = removed._scan_membership.prepare_batched_remove() {
                    let inv_ptr = Arc::as_ptr(&inventory) as usize;
                    pending_removals
                        .entry(inv_ptr)
                        .or_insert_with(|| (inventory, Vec::new()))
                        .1
                        .push(item);
                }
                deferred_entries.push(removed);
            }
        }
    }
    release_pages(guards);
    if !pending_removals.is_empty() {
        let mut remove_changes = reclaim::ChangeBatch::default();
        for (_, (inventory, items)) in pending_removals {
            let mut inv_guard = inventory.lock();
            for item in items {
                inv_guard.remove_batched(item, &mut remove_changes);
            }
        }
        drop(remove_changes);
    }
    drop(deferred_entries);
}

impl ReplicaStore {
    pub(super) async fn retire_replica_checked(&self,identity:&PageIdentity,key:&ReplicaKey,backups:Option<&reclaim::ReclaimBackups>)->Result<()> {
        self.offload_to_external_kv_best_effort(identity, key);
        let started=std::time::Instant::now();
        let records=if let Some(backups)=backups {
            backups.rows().map(|((id,key),allocation)|(id.clone(),key.clone(),allocation.clone())).collect()
        } else {self.slot_records(identity,key)?};
        let rows=records.into_iter().map(|(id,key,allocation)| {
            let handle=self.page(&id,false)?;
            Ok((id,Arc::new(key),Arc::new(allocation),handle))
        }).collect::<Result<Vec<_>>>()?;
        if rows.is_empty() || rows.len()>crate::global_param::replicas::MAX_EVICTION_ROWS {
            return Err(DataFlowError::Invalid("replica retirement bounds".into()));
        }
        let backed = backups.is_some_and(reclaim::ReclaimBackups::has_verified_backups);
        self.claim_retirement_rows(rows,backups.map_or_else(Vec::new,|backups|backups.retained_leases()),backed,started)?.retire().await
    }
    #[cfg(test)]
    pub(super) async fn retire_slots_checked(&self,identities:&[PageIdentity],key:&ReplicaKey,members:&[Location],backups:Option<&reclaim::ReclaimBackups>)->Result<()> {
        self.claim_retirement_slots(identities,key,members,backups)?.retire().await
    }
    pub(super) fn claim_retirement_slots_from_candidates(
        &self,
        candidates: &[reclaim::ReclaimCandidate],
        key: &ReplicaKey,
        members: &[Location],
    ) -> Result<RetirementClaim> {
        let started = std::time::Instant::now();
        if candidates.is_empty()
            || members.is_empty()
            || candidates.len().checked_mul(members.len()).is_none_or(|n| n > crate::global_param::replicas::MAX_EVICTION_ROWS)
        {
            return Err(DataFlowError::Invalid("aligned eviction batch bounds".into()));
        }
        let first = &candidates[0].identity;
        if candidates.iter().any(|candidate| {
            candidate.identity.parameter != first.parameter
                || candidate.identity.revision != first.revision
                || candidate.identity.schema != first.schema
        }) {
            return Err(DataFlowError::Invalid("aligned eviction batch spans resources".into()));
        }
        let mut slots: HashMap<u64, u32, ahash::RandomState> =
            HashMap::with_capacity_and_hasher(candidates.len(), Default::default());
        let mut rows = Vec::with_capacity(candidates.len() * members.len());
        let member_set: std::collections::HashSet<&Location, ahash::RandomState> =
            members.iter().collect();
        for candidate in candidates {
            self.offload_to_external_kv_best_effort(&candidate.identity, key);
            let slot = candidate
                .allocations
                .iter()
                .find(|(id, rk, _, _)| id == &candidate.identity && rk.as_ref() == key)
                .map(|(_, _, a, _)| a.slot)
                .ok_or_else(|| DataFlowError::NotFound("aligned batch source".into()))?;
            if slots.insert(candidate.identity.page_id, slot).is_some() {
                return Err(DataFlowError::Invalid("duplicate aligned eviction page".into()));
            }
            rows.extend(candidate.allocations.iter().cloned());
        }
        let mut coverage: std::collections::HashSet<(u64, &Location), ahash::RandomState> =
            std::collections::HashSet::with_capacity_and_hasher(rows.len(), Default::default());
        if rows.len() != candidates.len() * members.len()
            || rows.iter().any(|(id, k, a, _)| {
                id.parameter != first.parameter
                    || id.revision != first.revision
                    || id.schema != first.schema
                    || slots.get(&id.page_id) != Some(&a.slot)
                    || !member_set.contains(&k.location)
                    || !coverage.insert((id.page_id, &k.location))
            })
        {
            return Err(DataFlowError::Busy("slot batch has incomplete or changed members".into()));
        }
        self.claim_retirement_rows(rows, Vec::new(), false, started)
    }

    pub(super) fn claim_retirement_slots(&self,identities:&[PageIdentity],key:&ReplicaKey,members:&[Location],backups:Option<&reclaim::ReclaimBackups>)->Result<RetirementClaim> {
        let started=std::time::Instant::now();
        if identities.is_empty() || members.is_empty() || identities.len().checked_mul(members.len()).is_none_or(|n|n>crate::global_param::replicas::MAX_EVICTION_ROWS) {
            return Err(DataFlowError::Invalid("aligned eviction batch bounds".into()));
        }
        let first=&identities[0];
        if identities.iter().any(|id|id.parameter!=first.parameter || id.revision!=first.revision || id.schema!=first.schema) {
            return Err(DataFlowError::Invalid("aligned eviction batch spans resources".into()));
        }
        let mut slots: HashMap<u64, u32, ahash::RandomState> = HashMap::with_capacity_and_hasher(identities.len(), Default::default());
        for identity in identities {
            self.offload_to_external_kv_best_effort(identity, key);
            // A selected candidate already carries its exact anchor capability.
            // Coverage uses that same selection; the canonical claim rechecks every
            // live allocation under all canonical page locks before mutation.
            let slot=if let Some(backups)=backups {
                backups.allocation(identity,key).map(|a|a.slot)
            } else {
                self.page(identity,false)?.lock().replicas.get(key).and_then(|e|e.allocation.as_ref()).map(|a|a.slot)
            }.ok_or_else(||DataFlowError::NotFound("aligned batch source".into()))?;
            if slots.insert(identity.page_id,slot).is_some() {
                return Err(DataFlowError::Invalid("duplicate aligned eviction page".into()));
            }
        }
        let mut rows=Vec::with_capacity(identities.len()*members.len());
        if let Some(backups)=backups {
            // The selected slot already carries exact physical capabilities.
            // Re-read canonical entries below, never rediscover its components.
            for ((id,replica),(allocation,cached_handle)) in backups.rows_with_handles() {
                let handle = match cached_handle {
                    Some(handle) => handle.clone(),
                    None => self.page(id, false)?};
                rows.push((id.clone(),Arc::new(replica.clone()),Arc::new(allocation.clone()),handle));
            }
        } else {
            for identity in identities {
                for (id,replica,allocation) in self.slot_records(identity,key)? {
                    let handle=self.page(&id,false)?;
                    rows.push((id,Arc::new(replica),Arc::new(allocation),handle));
                }
            }
        }
        let mut coverage: std::collections::HashSet<(u64, &Location), ahash::RandomState> = std::collections::HashSet::with_capacity_and_hasher(rows.len(), Default::default());
        let member_set: std::collections::HashSet<&Location, ahash::RandomState> = members.iter().collect();
        if rows.len()!=identities.len()*members.len() || rows.iter().any(|(id,k,a,_)|
            id.parameter!=first.parameter || id.revision!=first.revision || id.schema!=first.schema
            || slots.get(&id.page_id)!=Some(&a.slot) || !member_set.contains(&k.location)
            || !coverage.insert((id.page_id,&k.location))) {
            return Err(DataFlowError::Busy("slot batch has incomplete or changed members".into()));
        }
        let backed = backups.is_some_and(reclaim::ReclaimBackups::has_verified_backups);
        self.claim_retirement_rows(rows,backups.map_or_else(Vec::new,|backups|backups.retained_leases()),backed,started)
    }

    // All complete-slot callers use the same synchronous canonical claim.
    // No IO starts and no mutex survives this function.
    // Session-protected pages may retire an upper-tier replica ONLY when
    // `backed_verified == true` (meaning complete local cold backup leases are
    // pinned in `pins`), so the last local copy is never deleted.
    fn claim_retirement_rows(&self,mut rows:Vec<RetirementRow>,pins:Vec<Arc<ReplicaLease>>,backed_verified:bool,started:std::time::Instant)->Result<RetirementClaim> {
        let validation=std::time::Instant::now();
        rows.sort_unstable_by_key(|(_,_,_,handle)|Arc::as_ptr(handle) as usize);
        let groups=||rows.chunk_by(|left,right|Arc::ptr_eq(&left.3,&right.3));
        let wake=CanonicalWake {pages:groups().map(|group|group[0].3.clone()).collect(),events:self.capacity_events()};
        let metadata=self.metadata.clone();let transport=self.transport.clone();
        let mut anchor_map: HashMap<(&str, &str, &str, Location), (crate::global_param::replicas::prefix_topology::PrefixNamespace, Vec<u64>), ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        let mut loc_anchors: HashMap<&Location, Location, ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::default());
        let mut single_anchor_fast: Option<(&str, &str, &str, Location, crate::global_param::replicas::prefix_topology::PrefixNamespace, Vec<u64>)> = None;
        for (id, replica, _, _) in &rows {
            let anchor = if let Some(existing) = loc_anchors.get(&replica.location) {
                existing
            } else {
                let resolved = self.anchor_location_for(&replica.location);
                loc_anchors.entry(&replica.location).or_insert(resolved)
            };
            if let Some((p, r, s, ref fast_anchor, _, ref mut ids)) = single_anchor_fast {
                if p == id.parameter.as_ref()
                    && r == id.revision.as_ref()
                    && s == id.schema.as_ref()
                    && fast_anchor == anchor
                {
                    ids.push(id.page_id);
                    continue;
                }
            } else if anchor_map.is_empty() {
                let ns = crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                    id.parameter.clone(),
                    id.revision.clone(),
                    id.schema.clone(),
                );
                let mut ids = Vec::with_capacity(rows.len());
                ids.push(id.page_id);
                single_anchor_fast = Some((id.parameter.as_ref(), id.revision.as_ref(), id.schema.as_ref(), anchor.clone(), ns, ids));
                continue;
            }
            if let Some((p, r, s, fast_anchor, fast_ns, fast_ids)) = single_anchor_fast.take() {
                anchor_map.insert((p, r, s, fast_anchor), (fast_ns, fast_ids));
            }
            anchor_map
                .entry((id.parameter.as_ref(), id.revision.as_ref(), id.schema.as_ref(), anchor.clone()))
                .or_insert_with(|| {
                    (
                        crate::global_param::replicas::prefix_topology::PrefixNamespace::new(
                            id.parameter.clone(),
                            id.revision.clone(),
                            id.schema.clone(),
                        ),
                        Vec::new(),
                    )
                })
                .1
                .push(id.page_id);
        }
        let eviction_anchors = if let Some((_, _, _, anchor, ns, mut ids)) = single_anchor_fast {
            ids.sort_unstable();
            ids.dedup();
            vec![(ns, anchor, ids)]
        } else {
            anchor_map
                .into_iter()
                .map(|((_, _, _, anchor), (ns, mut ids))| {
                    ids.sort_unstable();
                    ids.dedup();
                    (ns, anchor, ids)
                })
                .collect()
        };
        let mut published_rows=Vec::with_capacity(rows.len());
        {
            let mut guards=wake.pages.iter().map(|handle|handle.lock()).collect::<Vec<_>>();
            for (group,page) in groups().zip(&guards) {
                for (id,replica,allocation,_) in group {
                    let entry=page.replicas.get(replica.as_ref()).ok_or_else(||DataFlowError::Busy("retirement component changed".into()))?;
                    if (!backed_verified && page.protection_count()!=0) || entry.phase()!=ReplicaPhase::Ready || entry.readers()!=0 || entry.publication_owner.is_some() || entry.allocation.as_deref()!=Some(allocation.as_ref()) {
                        return Err(DataFlowError::Busy("retirement component remains leased or pending".into()));
                    }
                    if entry.metadata_published {
                        published_rows.push((id.clone(),replica.clone(),allocation.clone()));
                    }
                }
            }
            for (group,page) in groups().zip(&mut guards) {
                for (_,replica,_,_) in group {page.replicas.get_mut(replica.as_ref()).unwrap().set_phase(ReplicaPhase::Removing);}
            }
            release_pages(guards);
        }
        Ok(RetirementClaim {data:Some(RetirementData {rows,published_rows,pins,wake,metadata,transport,
            prefix_topology:self.prefix_topology.clone(),eviction_anchors,started,
            validate_ms:validation.elapsed().as_secs_f64()*1000.0}),submitted:false})
    }

    async fn retire_owned(data:&RetirementData,submitted:std::time::Instant)->Result<()> {
        let RetirementData {rows,published_rows,pins,wake,metadata,transport,prefix_topology,eviction_anchors,started,validate_ms}=data;
        // The original claim owns rollback/quarantine through this entire
        // future, including native task cancellation and callback unwinding.
        // Its field order releases backup pins before waking capacity waiters.
        let _wake=wake;let _pins=pins;
        let validate_ms=*validate_ms;
        let queue_ms=submitted.elapsed().as_secs_f64()*1000.0;
        let scan_ms=started.elapsed().as_secs_f64()*1000.0-validate_ms;
        if !published_rows.is_empty() {
            if let Some(metadata)=&metadata {
                // Transaction width selects the metadata API, never physical owner
                // kind. Both paths authorize the same canonical retirement below.
                let withdrawal=if let [(id,key,allocation)]=published_rows.as_slice() {
                    metadata.withdraw(id,key.as_ref(),allocation.as_ref()).await
                } else {metadata.withdraw_shared_batch(published_rows).await};
                if let Err(error)=withdrawal {
                    settle_rows(&rows,&_wake.pages,Some(ReplicaPhase::Ready),Some(std::time::Instant::now()));
                    return Err(error);
                }
            }
        }
        let metadata_ms=started.elapsed().as_secs_f64()*1000.0-scan_ms-validate_ms;
        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let free_started=trace.then(std::time::Instant::now);
        let allocations=rows.iter().map(|(_,_,allocation,_)|allocation.as_ref().clone()).collect::<Vec<_>>();
        let result=transport.free_group(&allocations);
        let physical_free_ms=free_started.map_or(0.0,|s|s.elapsed().as_secs_f64()*1000.0);
        let recovery_meta=if published_rows.is_empty() {None} else {metadata.as_ref()};
        let (result,failure_phase)=if matches!(&result,Err(DataFlowError::Busy(_))) && recovery_meta.is_some() {
            let owned_published: Vec<(PageIdentity, ReplicaKey, Allocation)> = published_rows
                .iter()
                .map(|(id, key, alloc)| (id.clone(), key.as_ref().clone(), alloc.as_ref().clone()))
                .collect();
            Self::recover_busy_eviction(recovery_meta, result, &owned_published).await
        } else {
            Self::recover_busy_eviction(None, result, &[]).await
        };
        let recovery_ms=free_started.map_or(0.0,|s|s.elapsed().as_secs_f64()*1000.0)-physical_free_ms;
        settle_rows(&rows,&_wake.pages,if result.is_ok() {None} else {Some(failure_phase)},None);
        if result.is_ok() {
            for (ns, anchor, ids) in eviction_anchors {
                prefix_topology.mark_evicted_batch(ns, ids, anchor);
            }
        }
        if trace {
            let canonical_remove_ms=free_started.unwrap().elapsed().as_secs_f64()*1000.0-physical_free_ms-recovery_ms;
            let pages=rows.iter().map(|(id,_,_,_)|id.page_id).collect::<std::collections::HashSet<_>>().len();
            eprintln!("[ttft.v2.watermark.evict_batch] pages={} components={} scan_ms={scan_ms:.3} queue_within_scan_ms={queue_ms:.3} validate_ms={validate_ms:.3} metadata_ms={metadata_ms:.3} physical_free_within_free_ms={physical_free_ms:.3} recovery_within_free_ms={recovery_ms:.3} canonical_remove_within_free_ms={canonical_remove_ms:.3} free_ms={:.3}",
                pages,rows.len()/pages,started.elapsed().as_secs_f64()*1000.0-scan_ms-validate_ms-metadata_ms);
        }
        result
    }
    /// Busy from atomic physical free guarantees that no allocation changed.
    /// Restore discovery before making the original replicas readable again.
    /// Any uncertain free or failed restoration remains quarantined.
    pub(super) async fn recover_busy_eviction(metadata:Option<&Arc<dyn ReplicaMetadata>>,result:Result<()>,rows:&[(PageIdentity,ReplicaKey,Allocation)])
        ->(Result<()>,ReplicaPhase) {
        if matches!(&result,Err(DataFlowError::Busy(_))) {
            if let Some(metadata)=metadata {
                // One original transaction may contain multiple physical
                // replicas of the same logical page (e.g. aligned pools).
                let restoration=match metadata.publish_requests(&[crate::global_param::metadata::Publication {
                    pages:rows.to_vec()}]).await {
                    Ok(mut results) if results.len()==1=>results.remove(0),
                    Ok(_)=>Err(DataFlowError::Metadata("eviction restoration receipt cardinality".into())),
                    Err(error)=>Err(error)};
                if let Err(error)=restoration {
                    return (Err(DataFlowError::Quarantined(format!("physical eviction refused; metadata restoration failed: {error}"))),ReplicaPhase::Quarantined);
                }
            }
            (result,ReplicaPhase::Ready)
        } else {(result,ReplicaPhase::Quarantined)}
    }


}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,memory::StorageMedium};

    #[test]
    fn slot_reuse_before_canonical_retirement_settlement_keeps_new_incarnation() {
        omni_native_runtime::task::block_on(async {
            for members in [1,2] {
                let transport=Arc::new(LocalTransport::default());
                let locations=(0..members).map(|rank|Location {endpoint:"local".into(),epoch:1,pool:format!("reuse-{rank}"),
                    storage:StorageMedium::Host {numa:None,pinned:false}}).collect::<Vec<_>>();
                for location in &locations {transport.register_location(location.clone(),1,8).unwrap();}
                if members>1 {transport.bind_aligned_group(&locations).unwrap();}
                let store=ReplicaStore::new(transport.clone());let keys=locations.iter().map(|location|ReplicaKey {layout:"full".into(),location:location.clone()}).collect::<Vec<_>>();
                let allocate=|page_id| {
                    let allocations=if members>1 {
                        transport.allocate_aligned_group(&locations.iter().map(|location|(location.clone(),8,1)).collect::<Vec<_>>()).unwrap()
                    } else {vec![transport.allocate_replicas(&locations[0],8,1).unwrap()]};
                    keys.iter().zip(allocations).enumerate().map(|(rank,(key,mut allocations))| {
                        let allocation=allocations.remove(0);
                        assert!(matches!(transport.write_replica(&allocation,&[page_id as u8;8]),Completion::Complete));
                        (PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),component:format!("field-{rank}").into(),page_id},key.clone(),allocation)
                    }).collect::<Vec<_>>()
                };
                let old=allocate(1);drop(store.adopt_completed(&old,||{}).await.unwrap());
                let mut claim=store.claim_retirement_slots(&[old[0].0.clone()],&keys[0],&locations,None).unwrap();
                // Exact production window: physical free finished, canonical
                // Removing records have not yet been settled by retire_owned.
                let data=claim.data.take().unwrap();
                transport.free_group(&old.iter().map(|row|row.2.clone()).collect::<Vec<_>>()).unwrap();
                let new=allocate(2);drop(store.adopt_completed(&new,||{}).await.unwrap());
                assert!(new.iter().zip(&old).all(|(new,old)|new.2.slot==old.2.slot && new.2.generation>old.2.generation));
                assert_eq!(store.slot_records(&new[0].0,&keys[0]).unwrap().len(),members);
                assert_eq!(store.idle_slot_records(&new[0].0,&keys[0]).unwrap().len(),members);
                // Delayed old settlement must leave the new locator and bytes.
                settle_rows(&data.rows,&data.wake.pages,None,None);drop(data);
                assert!(store.slot_records(&old[0].0,&keys[0]).is_err());
                for (id,key,_) in &new {assert_eq!(store.acquire(id,key).unwrap().read().unwrap(),vec![2;8]);}
                store.evict(&new[0].0,&keys[0]).await.unwrap();
                for location in &locations {assert_eq!(transport.pool_usage(location).unwrap().available,1);}
            }
        });
    }

    #[test]
    fn aligned_claim_rollback_and_late_settlement_preserve_original_incarnations() {
        omni_native_runtime::task::block_on(async {
            let transport=Arc::new(LocalTransport::default());
            let locations=(0..2).map(|rank|Location {endpoint:"local".into(),epoch:1,pool:format!("rank-{rank}"),
                storage:StorageMedium::Host {numa:None,pinned:false}}).collect::<Vec<_>>();
            for location in &locations {transport.register_location(location.clone(),1,8).unwrap();}
            transport.bind_aligned_group(&locations).unwrap();
            let store=ReplicaStore::new(transport.clone());let ids=(0..2).map(|rank|PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),
                component:format!("field-{rank}").into(),page_id:7}).collect::<Vec<_>>();
            let keys=locations.iter().map(|location|ReplicaKey {layout:"full".into(),location:location.clone()}).collect::<Vec<_>>();
            let allocate=|| {
                let allocations=transport.allocate_aligned_group(&locations.iter().map(|location|(location.clone(),8,1)).collect::<Vec<_>>()).unwrap();
                ids.iter().zip(&keys).zip(allocations).map(|((id,key),mut allocations)| {
                    let allocation=allocations.remove(0);
                    assert!(matches!(transport.write_replica(&allocation,&[7;8]),Completion::Complete));
                    (id.clone(),key.clone(),allocation)
                }).collect::<Vec<_>>()
            };
            let rows=allocate();drop(store.adopt_completed(&rows,||{}).await.unwrap());
            let claim=store.claim_retirement_slots(&ids[..1],&keys[0],&locations,None).unwrap();
            for (id,key) in ids.iter().zip(&keys) {
                assert_eq!(store.snapshot(id).unwrap()[0].phase,ReplicaPhase::Removing);
                assert!(store.acquire(id,key).is_err());
            }
            drop(claim);
            for (id,key) in ids.iter().zip(&keys) {assert_eq!(store.acquire(id,key).unwrap().read().unwrap(),vec![7;8]);}
            let claim=store.claim_retirement_slots(&ids[..1],&keys[0],&locations,None).unwrap();
            let stale_rows=claim.data.as_ref().unwrap().rows.clone();
            let stale_pages=claim.data.as_ref().unwrap().wake.pages.clone();
            claim.retire().await.unwrap();
            let replacement=allocate();
            assert!(replacement.iter().zip(&rows).all(|(new,old)|new.2.slot==old.2.slot && new.2.generation>old.2.generation));
            drop(store.adopt_completed(&replacement,||{}).await.unwrap());
            let current=store.claim_retirement_slots(&ids[..1],&keys[0],&locations,None).unwrap();
            for phase in [Some(ReplicaPhase::Ready),None,Some(ReplicaPhase::Quarantined)] {
                settle_rows(&stale_rows,&stale_pages,phase,None);
                for id in &ids {assert_eq!(store.snapshot(id).unwrap()[0].phase,ReplicaPhase::Removing);}
            }
            drop(current);
            for (id,key) in ids.iter().zip(&keys) {assert_eq!(store.acquire(id,key).unwrap().read().unwrap(),vec![7;8]);}
            store.evict(&ids[0],&keys[0]).await.unwrap();
            for location in &locations {assert_eq!(transport.pool_usage(location).unwrap().available,1);}
        });
    }

    #[test]
    fn single_row_retirement_uses_physical_owner_and_preserves_live_io() {
        omni_native_runtime::task::block_on(async {
            for aligned in [false,true] {
                let transport=Arc::new(LocalTransport::default());
                let location=Location {endpoint:"local".into(),epoch:1,pool:"owner".into(),
                    storage:StorageMedium::Host {numa:None,pinned:false}};
                transport.register_location(location.clone(),1,8).unwrap();
                let allocation=if aligned {
                    transport.bind_aligned_group(&[location.clone()]).unwrap();
                    transport.allocate_aligned_group(&[(location.clone(),8,1)]).unwrap().remove(0).remove(0)
                } else {transport.allocate_replicas(&location,8,1).unwrap().remove(0)};
                let store=ReplicaStore::new(transport.clone());let identity=PageIdentity {parameter:"resource".into(),revision:"r".into(),schema:"s".into(),
                    component:"field".into(),page_id:0};
                let key=ReplicaKey {layout:"full".into(),location:location.clone()};
                assert!(matches!(transport.write_replica(&allocation,&[7;8]),Completion::Complete));
                drop(store.adopt_completed(&[(identity.clone(),key.clone(),allocation.clone())],||{}).await.unwrap());
                let retained=transport.retain_allocations(&[allocation.clone()],&[0]).unwrap();
                assert!(matches!(store.evict(&identity,&key).await,Err(DataFlowError::Busy(_))));
                assert_eq!(store.acquire(&identity,&key).unwrap().allocation(),&allocation);
                assert_eq!(transport.pool_usage(&location).unwrap().available,0);
                drop(retained);
                store.evict(&identity,&key).await.unwrap();
                assert_eq!(transport.pool_usage(&location).unwrap().available,1);
                assert!(store.acquire(&identity,&key).is_err());
            }
        });
    }
}

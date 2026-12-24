//! Shared Host/File/registered Host group allocation. Repeated pool requests
//! coalesce before core's single decision; each caller gets its original slice.
use super::*;

impl MemoryPools {
    pub fn aligned_group_locations(&self,location:&Location)->Result<Vec<Location>> {
        let pool=self.pool(location)?;
        if pool.arena()?.aligned_group_id().is_none() {return Ok(Vec::new());}
        pool.members.get().map(|members|members.to_vec())
            .ok_or_else(||DataFlowError::Busy("slot owner registration is not committed".into()))
    }
    pub fn reserve_pool_prefix(&self,location:&Location,count:usize)->Result<()> {
        let pool=self.pool(location)?;pool.arena()?.reserve_prefix(count)?;
        self.events.reserved_prefix(location,pool.physical.slots-count);Ok(())
    }
    pub fn bind_aligned_group(&self,locations:&[Location])->Result<()> {
        let pools=locations.iter().map(|l|self.pool(l)).collect::<Result<Vec<_>>>()?;
        let mut binding=None;
        for pool in &pools {
            if let Some(current)=pool.authority.binding() {
                if binding.is_some_and(|previous|previous!=current) {
                    return Err(DataFlowError::Invalid("aligned slots span distinct management layouts".into()));
                }
                binding=Some(current);
            }
        }
        let mut members=locations.to_vec();members.sort();
        if pools.iter().any(|p|p.members.get().is_some_and(|old|old.as_ref()!=members.as_slice())) {
            return Err(DataFlowError::Invalid("registered slot owner membership changed".into()));
        }
        SlotArena::bind_aligned_group(&pools.iter().map(|p|p.arena()).collect::<Result<Vec<_>>>()?)?;
        self.events.bind_slot_owner(&members);
        let members:Arc<[Location]>=members.into();
        for pool in pools {
            // Concurrent identical startup registration is idempotent. The
            // immutable owner binding above rejects any different membership.
            let _=pool.members.set(members.clone());
        }
        Ok(())
    }
    pub fn allocate_aligned_group(&self,requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {
        let pools=requests.iter().map(|(l,_,_)|self.pool(l)).collect::<Result<Vec<_>>>()?;
        let specs:Vec<_>=requests.iter().zip(&pools).map(|((_,bytes,count),p)|Ok((p.arena()?,*count,*bytes))).collect::<Result<_>>()?;
        let items=SlotArena::reserve_aligned_group_with_content(&specs).map_err(|error| {
            if error==crate::core::memory::ArenaError::Invalid {
                let geometry:Vec<_>=requests.iter().zip(&pools).map(|((location,bytes,count),pool)|
                    format!("{location:?}: requested_bytes={bytes}, requested_slots={count}, pool_bytes={}, pool_slots={}, aligned_group={:?}",
                        pool.physical.bytes,pool.physical.slots,pool.authority.local().and_then(SlotArena::aligned_group_id))).collect();
                DataFlowError::Invalid(format!("aligned allocation geometry rejected: {}",geometry.join("; ")))
            } else {error.into()}
        })?;
        self.events.allocated();
        Ok(requests.iter().zip(items).map(|((location,_,_),items)|
            Allocation::from_slot_contents(location,items)).collect())
    }
    pub fn allocate_group(&self,requests:&[(Location,usize,usize)]) -> Result<Vec<Vec<Allocation>>> {
        let total=requests.iter().try_fold(0usize,|n,(_,_,count)|n.checked_add(*count));
        if requests.is_empty() || requests.len()>MAX_SLOTS || total.is_none_or(|n|n==0 || n>MAX_GROUP_RESERVATION_SLOTS)
            || requests.iter().any(|(_,_,count)|*count==0) {
            return Err(DataFlowError::Invalid("allocation group bounds".into()));
        }
        let mut indices=HashMap::new();let mut routes=Vec::with_capacity(requests.len());
        let mut groups:Vec<(Location,Arc<Pool>,usize)>=Vec::new();
        for (location,bytes,count) in requests {
            let index=if let Some(index)=indices.get(location) {*index} else {
                let pool=self.pool(location)?;
                let index=groups.len();groups.push((location.clone(),pool,0));indices.insert(location.clone(),index);index
            };
            let (_,pool,pages)=&mut groups[index];
            if *bytes!=pool.physical.bytes {return Err(DataFlowError::Invalid("allocation group page size".into()));}
            *pages+=count;routes.push(index);
        }
        // Allocate result buffers and resolve backing BEFORE taking arena locks.
        let mut results:Vec<_>=requests.iter().map(|(_,_,count)|Vec::with_capacity(*count)).collect();
        let specs:Vec<_>=groups.iter().map(|(_,pool,count)| {
            Ok((pool.arena()?,*count,pool.physical.bytes))
        }).collect::<Result<_>>()?;
        let keys=SlotArena::reserve_group(&specs)?;
        self.events.allocated();
        let mut allocations:Vec<_>=groups.iter().zip(keys).map(|((location,pool,_),keys)|
            Allocation::from_slots(location,pool.arena()?,keys).map(Vec::into_iter)).collect::<Result<_>>()?;
        for (((location,_,count),route),result) in requests.iter().zip(routes).zip(&mut results) {
            let _=location;
            result.extend(allocations[route].by_ref().take(*count));
        }
        Ok(results)
    }

    pub fn free_group(&self,allocations:&[Allocation])->Result<()> {
        if allocations.is_empty() || allocations.len()>MAX_GROUP_RESERVATION_SLOTS {
            return Err(DataFlowError::Invalid("free group bounds".into()));
        }
        let mut indices:HashMap<&Location,usize,ahash::RandomState>=HashMap::default();
        let mut groups:Vec<(Location,Arc<Pool>,Vec<SlotKey>)>=Vec::new();
        for allocation in allocations {
            let key=allocation.slot_key()?;
            let index=if let Some(index)=indices.get(&allocation.location) {*index} else {
                let pool=self.pool(&allocation.location)?;
                let index=groups.len();groups.push((allocation.location.clone(),pool,Vec::new()));
                indices.insert(&allocation.location,index);index
            };
            groups[index].2.push(key);
        }
        // Canonical lock order prevents free-group / pin-group lock inversions.
        groups.sort_by(|a,b|a.0.cmp(&b.0));
        let _physical:Vec<_>=groups.iter().filter(|(_,p,_)|p.physical.storage.device_io().is_some_and(|d|d.is_on_demand()))
            .map(|(_,p,_)|p.physical.gate.lock()).collect();
        let specs:Vec<_>=groups.iter().map(|(_,pool,keys)|Ok((pool.arena()?,keys.as_slice()))).collect::<Result<_>>()?;
        let locations:Vec<_>=groups.iter().map(|(location,_,_)|location.clone()).collect();
        let release=SlotArena::begin_free_group(&specs)?;
        let mut physical_error=None;
        for (_,pool,keys) in &groups {
            if let Some(device)=pool.physical.storage.device_io().filter(|d|d.is_on_demand()) {
                // Logical release is fenced across pools. Drain every independent
                // backing even if another device's physical free is uncertain.
                if let Err(error)=device.release_segments(keys) {physical_error.get_or_insert(error);}
            }
        }
        if let Some(error)=physical_error {return Err(error);}
        release.complete();
        // One notification wave, after ALL arena locks are gone. Failed free
        // does not move pool revisions and cannot induce capacity retry loops.
        self.events.freed_batch(&locations);Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_group_alloc_free_and_pin_drop_do_not_emit_capacity_but_success_notifies_once() {
        let dir=tempfile::tempdir().unwrap();let pools=MemoryPools::default();
        let a=Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let b=Location {pool:"file".into(),storage:StorageMedium::File {volume:"file".into()},..a.clone()};
        let c=Location {pool:"unrelated".into(),..a.clone()};
        pools.register_host(a.clone(),2,8).unwrap();pools.register_host(c.clone(),1,8).unwrap();
        pools.register_temporary_file(b.clone(),dir.path(),2,8,FileDurability::SyncData).unwrap();
        let events=pools.capacity_events();let before=events.observe();
        let tickets=[events.ticket(&a).unwrap(),events.ticket(&b).unwrap(),events.ticket(&c).unwrap()];
        let group=pools.allocate_group(&[(a.clone(),8,1),(b.clone(),8,2),(a.clone(),8,1)]).unwrap();
        let flat:Vec<_>=group.into_iter().flatten().collect();
        assert!(matches!(pools.allocate_group(&[(a.clone(),8,1),(b.clone(),8,1)]),Err(DataFlowError::Capacity(_))));
        let pin=pools.pin(&flat[1],Access::Read).unwrap();
        assert!(matches!(pools.free_group(&flat),Err(DataFlowError::Busy(_))));
        assert_eq!(events.observe(),before);assert!(tickets.iter().all(|t|t.unchanged()));
        assert!(pools.allocate_batch(&a,8,1).is_err());assert!(pools.allocate_batch(&b,8,1).is_err());
        drop(pin);assert_eq!(events.observe(),before);
        pools.free_group(&flat).unwrap();assert_eq!(events.observe(),before+1);
        assert!(!tickets[0].unchanged());assert!(!tickets[1].unchanged());assert!(tickets[2].unchanged());
        assert_eq!(events.pool_revision(&a),Some(1));assert_eq!(events.pool_revision(&b),Some(1));
        assert!(pools.free_group(&flat).is_err());assert_eq!(events.observe(),before+1);
        let all=pools.allocate_group(&[(a,8,2),(b,8,2)]).unwrap();pools.free_group(&all.into_iter().flatten().collect::<Vec<_>>()).unwrap();
    }

    #[test]
    fn registered_membership_survives_partial_retirement_and_does_not_rebind_live_views() {
        let pools=MemoryPools::default();
        let a=Location {endpoint:"local".into(),epoch:1,pool:"a".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let b=Location {pool:"b".into(),..a.clone()};
        pools.register_host(a.clone(),2,8).unwrap();pools.register_host(b.clone(),2,16).unwrap();
        pools.bind_aligned_group(&[b.clone(),a.clone()]).unwrap();
        assert_eq!(pools.aligned_group_locations(&a).unwrap(),vec![a.clone(),b.clone()]);
        pools.bind_aligned_group(&[a.clone(),b.clone()]).unwrap();
        assert!(pools.bind_aligned_group(std::slice::from_ref(&a)).is_err());
        pools.retire(&a).unwrap();
        // Retirement must not silently turn the surviving view into a smaller
        // allocation owner. Registry retires/rebuilds the full registration.
        assert_eq!(pools.aligned_group_locations(&b).unwrap(),vec![a.clone(),b.clone()]);
        assert!(pools.allocate_aligned_group(&[(b.clone(),16,1)]).is_err());
        pools.retire(&b).unwrap();
        pools.register_host(a.clone(),2,8).unwrap();pools.register_host(b.clone(),2,16).unwrap();
        pools.bind_aligned_group(&[a.clone(),b.clone()]).unwrap();
        let allocation=pools.allocate_aligned_group(&[(a,8,1),(b,16,1)]).unwrap();
        pools.free_group(&allocation.into_iter().flatten().collect::<Vec<_>>()).unwrap();
    }

    #[test]
    fn invalid_aligned_geometry_reports_layout_without_allocating() {
        let pools=MemoryPools::default();
        let location=Location {endpoint:"local".into(),epoch:1,pool:"geometry".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        pools.register_host(location.clone(),2,73728).unwrap();
        let error=pools.allocate_aligned_group(&[(location.clone(),131072,2)]).unwrap_err();
        let detail=error.to_string();
        assert!(detail.contains("requested_bytes=131072"),"{detail}");
        assert!(detail.contains("pool_bytes=73728"),"{detail}");
        let valid=pools.allocate_aligned_group(&[(location,73728,2)]).unwrap();
        pools.free_group(&valid.into_iter().flatten().collect::<Vec<_>>()).unwrap();
    }

    #[test]
    fn quarantined_member_prevents_freeing_healthy_members_without_a_fence() {
        let pools=MemoryPools::default();
        let a=Location {endpoint:"local".into(),epoch:1,pool:"a".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let b=Location {pool:"b".into(),..a.clone()};
        pools.register_host(a.clone(),1,8).unwrap();pools.register_host(b.clone(),1,8).unwrap();
        let group=pools.allocate_group(&[(a.clone(),8,1),(b.clone(),8,1)]).unwrap();
        let flat:Vec<_>=group.into_iter().flatten().collect();let events=pools.capacity_events();let before=events.observe();
        let pin=pools.pin(&flat[1],Access::Write).unwrap();pin.quarantine();drop(pin);
        assert!(matches!(pools.free_group(&flat),Err(DataFlowError::Quarantined(_))));
        assert_eq!(events.observe(),before);assert!(pools.allocate_batch(&a,8,1).is_err());
        // Independent known-safe allocation remains valid, not implicitly freed.
        assert!(matches!(pools.write(&flat[0],&[7;8]),Completion::Complete));
        pools.free_batch(&flat[..1]).unwrap();assert!(pools.allocate_batch(&b,8,1).is_err());
    }
}

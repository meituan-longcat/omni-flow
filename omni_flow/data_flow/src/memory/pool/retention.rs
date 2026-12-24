//! Physical retention of a preallocated request, independent of IO exclusion.
//! The request owner authorizes access; this capability only prevents reuse.
use super::*;
use crate::core::memory::SlotRetention;

struct RetainedBacking { _physical:Arc<PhysicalBacking>, slots:SlotRetention }

#[must_use = "an exposed request reservation needs its actual terminal fence"]
pub struct AllocationRetention { pools:Option<Vec<RetainedBacking>>, exposed:bool }
impl AllocationRetention {
    /// Call before exposing request-owned storage to a native compute peer.
    pub fn expose(&mut self)->Result<()> {
        if self.exposed || self.pools.is_none() {return Err(DataFlowError::Stale("request retention already exposed or retired".into()));}
        self.exposed=true;Ok(())
    }
    /// # Safety
    /// Every rank's actual terminal IO fence has completed, or the reservation
    /// was never exposed. A publication snapshot, cancellation or EOF is not a
    /// terminal fence: compute may still write other preallocated ranges.
    pub unsafe fn retire(&mut self) {
        self.exposed=false;self.pools.take();
    }
}
impl Drop for AllocationRetention {
    fn drop(&mut self) {
        if self.exposed {
            if let Some(pools)=self.pools.take() {
                for pool in &pools {pool.slots.quarantine();}
                // Preserve both the physical backing and allocation generations
                // when a peer disappears without a terminal completion proof.
                std::mem::forget(pools);
            }
        }
    }
}
impl MemoryPools {
    pub fn prepare_device_fence(&self,location:&Location)->Result<super::super::DeviceWrite> {
        let pool=self.pool(location)?;
        let device=pool.physical.storage.device_io().ok_or_else(||DataFlowError::Invalid("Device fence requires Device backing".into()))?;
        Ok(super::super::DeviceWrite::new(vec![],device.producer_event()?,vec![]))
    }

    /// Borrow selected descriptors only during preparation. The returned guard
    /// owns physical backing and generation-checked slot retention independently.
    pub fn retain_allocations(&self,allocations:&[Allocation],indices:&[usize])->Result<AllocationRetention> {
        if indices.is_empty() || indices.len()>MAX_GROUP_RESERVATION_SLOTS {
            return Err(DataFlowError::Invalid("request retention coverage".into()));
        }
        let mut groups:BTreeMap<&Location,Vec<SlotKey>>=BTreeMap::new();
        for index in indices {
            let allocation=allocations.get(*index).ok_or_else(||DataFlowError::Invalid("request retention index".into()))?;
            groups.entry(&allocation.location).or_default().push(allocation.slot_key()?);
        }
        let mut retained=Vec::with_capacity(groups.len());
        for (location,keys) in groups {
            let pool=self.pool(location)?;
            let device=pool.physical.storage.device_io().filter(|device|device.is_on_demand());
            let _physical=device.map(|_|pool.physical.gate.lock());
            let slots=pool.arena()?.retain_batch(&keys)?;
            // A persistent imported pool mapping may point at demand-mapped
            // device segments. Make them resident before exposing authority.
            if let Some(device)=device {device.ensure_segments(&keys)?;}
            drop(_physical);
            retained.push(RetainedBacking {_physical:pool.physical.clone(),slots});
        }
        Ok(AllocationRetention {pools:Some(retained),exposed:false})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn host(name:&str)->Location {Location {endpoint:"local".into(),epoch:1,pool:name.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}
    #[test]
    fn retention_keeps_backing_and_slots_without_pool_allocator() {
        let pools=MemoryPools::default();let location=host("retained");
        pools.register_host(location.clone(),1,8).unwrap();
        let allocation=pools.allocate_batch(&location,8,1).unwrap();
        let pool=pools.pool(&location).unwrap();let allocator=Arc::downgrade(&pool);
        let physical=Arc::downgrade(&pool.physical);
        let mut retained=pools.retain_allocations(&allocation,&[0]).unwrap();
        assert_eq!(Arc::strong_count(&pool),2);
        assert!(matches!(pools.free_batch(&allocation),Err(DataFlowError::Busy(_))));
        assert!(matches!(pools.retire(&location),Err(DataFlowError::Busy(_))));
        drop(pool);drop(pools);assert!(allocator.upgrade().is_none());
        assert!(physical.upgrade().is_some());
        // Unexposed retention has no outstanding importer or IO.
        unsafe {retained.retire();}
        assert!(physical.upgrade().is_none());
    }
    #[test]
    fn a_request_retains_multiple_pools_without_excluding_normal_io() {
        let pools=MemoryPools::default();let a=host("a");let b=host("b");
        pools.register_host(a.clone(),2,8).unwrap();pools.register_host(b.clone(),2,8).unwrap();
        let aa=pools.allocate_batch(&a,8,2).unwrap();let bb=pools.allocate_batch(&b,8,2).unwrap();
        let mut request=pools.retain_allocations(&[aa.clone(),bb.clone()].concat(),&[3,0,2,1]).unwrap();request.expose().unwrap();
        assert!(pools.free_batch(&aa).is_err());assert!(pools.free_batch(&bb).is_err());
        assert!(matches!(pools.write(&aa[0],&[7;8]),Completion::Complete));
        assert_eq!(pools.read(&aa[0]).unwrap(),vec![7;8]);
        assert!(pools.retire(&a).is_err());
        unsafe {request.retire();}
        pools.free_batch(&aa).unwrap();pools.free_batch(&bb).unwrap();pools.retire(&a).unwrap();pools.retire(&b).unwrap();
    }
    #[test]
    fn later_pool_failure_rolls_back_unexposed_retention() {
        let pools=MemoryPools::default();let a=host("a");let b=host("b");
        pools.register_host(a.clone(),1,8).unwrap();pools.register_host(b.clone(),1,8).unwrap();
        let aa=pools.allocate_batch(&a,8,1).unwrap();let bb=pools.allocate_batch(&b,8,1).unwrap();
        pools.free_batch(&bb).unwrap();
        assert!(pools.retain_allocations(&[aa.clone(),bb].concat(),&[0,1]).is_err());
        pools.free_batch(&aa).unwrap();
    }
    #[test]
    fn abandoning_an_exposed_request_quarantines_its_allocation() {
        let pools=MemoryPools::default();let a=host("a");pools.register_host(a.clone(),2,8).unwrap();
        let aa=pools.allocate_batch(&a,8,2).unwrap();let mut request=pools.retain_allocations(&aa,&[0]).unwrap();
        request.expose().unwrap();drop(request);
        assert!(matches!(pools.free_batch(&aa[..1]),Err(DataFlowError::Quarantined(_))));
        pools.free_batch(&aa[1..]).unwrap();
    }
    #[test]
    fn indexed_retention_rejects_invalid_selection_without_leaking_pins() {
        let pools=MemoryPools::default();let a=host("a");pools.register_host(a.clone(),2,8).unwrap();
        let aa=pools.allocate_batch(&a,8,2).unwrap();
        for indices in [vec![],vec![0,2],vec![0,0],vec![usize::MAX]] {
            assert!(pools.retain_allocations(&aa,&indices).is_err());
        }
        pools.free_batch(&aa).unwrap();
    }
    #[test]
    fn indexed_retention_ignores_unselected_stale_descriptors_and_owns_selected_slots() {
        let pools=MemoryPools::default();let a=host("a");pools.register_host(a.clone(),2,8).unwrap();
        let aa=pools.allocate_batch(&a,8,2).unwrap();pools.free_batch(&aa[..1]).unwrap();
        let mut retained={let descriptors=aa.clone();pools.retain_allocations(&descriptors,&[1]).unwrap()};
        assert!(pools.free_batch(&aa[1..]).is_err());
        retained.expose().unwrap();unsafe {retained.retire();}
        pools.free_batch(&aa[1..]).unwrap();
    }

}

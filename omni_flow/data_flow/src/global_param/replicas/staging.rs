//! Bounded staging uses the same registered physical arena and capabilities.
//! It is not a logical cache, allocator, or a parallel request inventory.
use super::*;
pub(crate) struct StagingBuffers {transport:Arc<dyn Transport>,allocations:Vec<Allocation>,packed_slices:Option<Vec<(usize,usize)>>,unknown:bool,sources:Vec<SourceLease>,releases:Arc<release::DeferredReleases>}
impl ReplicaStore {
    pub(crate) fn transport_page_bytes(&self,location:&Location)->Result<usize> {
        Ok(self.transport.pool_usage(location)?.page_bytes)
    }
    pub(crate) fn staging_bytes(&self,location:&Location,sizes:&[usize])->Result<usize> {
        if !matches!(location.storage,crate::memory::StorageMedium::Host {..}) || sizes.is_empty() || sizes.len()>65536 {return Err(DataFlowError::Invalid("registered Host staging geometry".into()));}
        let quantum=self.transport.pool_usage(location)?.page_bytes;
        sizes.iter().try_fold(0usize,|total,size|size.checked_add(quantum-1).and_then(|n|(n/quantum).checked_mul(quantum)).and_then(|n|total.checked_add(n))
            .ok_or_else(||DataFlowError::Exhausted("staging physical byte budget".into())))
    }
    #[cfg(test)]
    pub(crate) fn packed_staging_bytes(&self, location: &Location, sizes: &[usize]) -> Result<usize> {
        if !matches!(location.storage, crate::memory::StorageMedium::Host { .. })
            || sizes.is_empty()
            || sizes.len() > 65536
            || sizes.iter().any(|&bytes| bytes == 0)
        {
            return Err(DataFlowError::Invalid("registered Host packed staging geometry".into()));
        }
        let quantum = self.transport.pool_usage(location)?.page_bytes;
        let align = 256usize.min(quantum).max(1);
        let mut offset = 0usize;
        for &bytes in sizes {
            let aligned = offset
                .checked_add(align - 1)
                .and_then(|n| (n / align).checked_mul(align))
                .ok_or_else(|| DataFlowError::Exhausted("packed staging offset".into()))?;
            offset = aligned
                .checked_add(bytes)
                .ok_or_else(|| DataFlowError::Exhausted("packed staging total bytes".into()))?;
        }
        offset
            .checked_add(quantum - 1)
            .and_then(|n| (n / quantum).checked_mul(quantum))
            .ok_or_else(|| DataFlowError::Exhausted("packed staging physical byte budget".into()))
    }
    pub(crate) fn packed_staging_bytes_chunked(
        &self,
        location: &Location,
        sizes: &[usize],
        max_pages_per_wave: usize,
        max_bytes_per_wave: usize,
    ) -> Result<usize> {
        if !matches!(location.storage, crate::memory::StorageMedium::Host { .. })
            || sizes.is_empty()
            || sizes.len() > 65536
            || sizes.iter().any(|&bytes| bytes == 0)
        {
            return Err(DataFlowError::Invalid("registered Host packed staging geometry".into()));
        }
        let quantum = self.transport.pool_usage(location)?.page_bytes;
        let align = 256usize.min(quantum).max(1);
        let page_limit = max_pages_per_wave.max(1);
        let mut total = 0usize;
        let mut wave_pages = 0usize;
        let mut wave_bytes = 0usize;
        for &bytes in sizes {
            let next_aligned = wave_bytes
                .checked_add(align - 1)
                .and_then(|n| (n / align).checked_mul(align))
                .ok_or_else(|| DataFlowError::Exhausted("packed staging offset".into()))?;
            let next_end = next_aligned
                .checked_add(bytes)
                .ok_or_else(|| DataFlowError::Exhausted("packed staging total bytes".into()))?;
            if wave_pages > 0
                && (wave_pages >= page_limit
                    || (max_bytes_per_wave > 0 && next_end > max_bytes_per_wave))
            {
                let rounded = wave_bytes
                    .checked_add(quantum - 1)
                    .and_then(|n| (n / quantum).checked_mul(quantum))
                    .ok_or_else(|| DataFlowError::Exhausted("packed staging physical byte budget".into()))?;
                total = total
                    .checked_add(rounded)
                    .ok_or_else(|| DataFlowError::Exhausted("packed staging physical byte budget".into()))?;
                wave_pages = 0;
                wave_bytes = 0;
            }
            let aligned = wave_bytes
                .checked_add(align - 1)
                .and_then(|n| (n / align).checked_mul(align))
                .ok_or_else(|| DataFlowError::Exhausted("packed staging offset".into()))?;
            wave_bytes = aligned
                .checked_add(bytes)
                .ok_or_else(|| DataFlowError::Exhausted("packed staging total bytes".into()))?;
            wave_pages += 1;
        }
        if wave_pages > 0 {
            let rounded = wave_bytes
                .checked_add(quantum - 1)
                .and_then(|n| (n / quantum).checked_mul(quantum))
                .ok_or_else(|| DataFlowError::Exhausted("packed staging physical byte budget".into()))?;
            total = total
                .checked_add(rounded)
                .ok_or_else(|| DataFlowError::Exhausted("packed staging physical byte budget".into()))?;
        }
        Ok(total)
    }
    pub(crate) fn reserve_staging(&self,location:&Location,sizes:&[usize])->Result<StagingBuffers> {
        self.staging_bytes(location,sizes)?;
        let allocations=self.transport.allocate_buffers(location,&sizes.iter().map(|bytes|(*bytes,64)).collect::<Vec<_>>())?;
        Ok(StagingBuffers {transport:self.transport.clone(),allocations,packed_slices:None,unknown:false,sources:Vec::new(),releases:self.deferred_releases.clone()})
    }
    pub(crate) fn reserve_packed_staging(&self,location:&Location,sizes:&[usize])->Result<StagingBuffers> {
        if sizes.is_empty() || sizes.len()>65536 || sizes.iter().any(|&bytes|bytes==0) {
            return Err(DataFlowError::Invalid("packed staging geometry".into()));
        }
        match location.storage {
            crate::memory::StorageMedium::Host {..} => {},
            crate::memory::StorageMedium::Device {..} => {
                if !self.transport.remote_direct(location)? {
                    return Err(DataFlowError::Invalid("Device packed staging requires GPUDirect registration".into()));
                }
            }
            _ => return Err(DataFlowError::Invalid("packed staging requires Host or registered Device pool".into())),
        }
        let quantum = self.transport.pool_usage(location)?.page_bytes;
        let align = 256usize.min(quantum).max(1);
        let mut offset = 0usize;
        let mut slices = Vec::with_capacity(sizes.len());
        for &bytes in sizes {
            let aligned = offset
                .checked_add(align - 1)
                .and_then(|n| (n / align).checked_mul(align))
                .ok_or_else(|| DataFlowError::Exhausted("packed staging offset".into()))?;
            let end = aligned.checked_add(bytes).ok_or_else(|| DataFlowError::Exhausted("packed staging total bytes".into()))?;
            slices.push((aligned, bytes));
            offset = end;
        }
        let allocations = self.transport.allocate_buffers(location, &[(offset, align)])?;
        Ok(StagingBuffers {
            transport: self.transport.clone(),
            allocations,
            packed_slices: Some(slices),
            unknown: false,
            sources: Vec::new(),
            releases: self.deferred_releases.clone(),
        })
    }
}
impl StagingBuffers {
    pub fn allocations(&self)->&[Allocation] {&self.allocations}
    pub fn packed_spans(&self)->Option<(&Allocation, &[(usize,usize)])> {
        self.packed_slices.as_deref().map(|slices| (&self.allocations[0], slices))
    }
    pub fn arm(&mut self) {self.unknown=true;}
    pub fn fenced(&mut self) {self.unknown=false;}
    pub fn source(&self)->Result<crate::memory::RemoteSource> {
        if let Some((allocation, slices)) = self.packed_spans() {
            self.transport.prepare_remote_source_packed(allocation, slices)
        } else {
            self.transport.prepare_remote_source(&self.allocations)
        }
    }
    pub async fn copy_to(&mut self,targets:&[Allocation])->Result<()> {
        if let Some((slab, slices)) = self.packed_spans() {
            if targets.len() != slices.len() {
                return Err(DataFlowError::Invalid("staging target coverage".into()));
            }
            let sliced: Vec<(Allocation, usize, Allocation, usize, usize)> = slices
                .iter()
                .zip(targets)
                .map(|(&(offset, bytes), dst)| (slab.clone(), offset, dst.clone(), 0, bytes.min(dst.bytes)))
                .collect();
            return self.copy_sliced(sliced).await;
        }
        if targets.len()!=self.allocations.len() {return Err(DataFlowError::Invalid("staging target coverage".into()));}
        self.copy(self.allocations.iter().cloned().zip(targets.iter().cloned()).collect()).await
    }
    pub async fn copy_to_bounded(&mut self,targets:&[(Allocation,usize)])->Result<()> {
        if let Some((slab, slices)) = self.packed_spans() {
            if targets.len() != slices.len() {
                return Err(DataFlowError::Invalid("staging target coverage".into()));
            }
            let sliced: Vec<(Allocation, usize, Allocation, usize, usize)> = slices
                .iter()
                .zip(targets)
                .map(|(&(offset, slice_bytes), (dst, bytes))| {
                    (slab.clone(), offset, dst.clone(), 0, (*bytes).min(slice_bytes))
                })
                .collect();
            return self.copy_sliced(sliced).await;
        }
        if targets.len()!=self.allocations.len() {return Err(DataFlowError::Invalid("staging target coverage".into()));}
        let bounded: Vec<(Allocation, Allocation, usize)> = self
            .allocations
            .iter()
            .zip(targets)
            .map(|(src, (dst, bytes))| (src.clone(), dst.clone(), *bytes))
            .collect();
        self.unknown=true;
        for wave in bounded.chunks(128) {match self.transport.clone().copy_replicas_bounded_async(wave.to_vec()).await {
            Completion::Complete=>(),
            Completion::FailedSafe(reason)=>{self.unknown=false;return Err(DataFlowError::Transfer(reason));},
            Completion::Unavailable(ticket)=>{self.unknown=false;return Err(DataFlowError::DeviceCapacity(ticket));},
            Completion::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason)),
        }}
        self.unknown=false;
        super::layout::verify_transfer_copies_bounded(&self.transport,&bounded).await
    }
    async fn copy_sliced(&mut self, sliced: Vec<(Allocation, usize, Allocation, usize, usize)>) -> Result<()> {
        self.unknown = true;
        for wave in sliced.chunks(128) {
            match self.transport.clone().copy_replicas_sliced_async(wave.to_vec()).await {
                Completion::Complete => (),
                Completion::FailedSafe(reason) => { self.unknown = false; return Err(DataFlowError::Transfer(reason)); }
                Completion::Unavailable(ticket) => { self.unknown = false; return Err(DataFlowError::DeviceCapacity(ticket)); }
                Completion::Unknown(reason) => return Err(DataFlowError::Quarantined(reason)),
            }
        }
        self.unknown = false;
        super::layout::verify_transfer_copies_sliced(&self.transport, &sliced).await
    }
    pub(crate) async fn copy_from(&mut self,sources:Vec<Arc<ReplicaLease>>,copies:Vec<(Allocation,Allocation)>)->Result<()> {
        self.copy_from_source_leases(sources.into_iter().map(SourceLease::Replica).collect(), copies).await
    }
    pub(crate) async fn copy_from_source_leases(&mut self,sources:Vec<SourceLease>,copies:Vec<(Allocation,Allocation)>)->Result<()> {
        if self.unknown || !self.sources.is_empty() {return Err(DataFlowError::Quarantined("staging input copy has not retired".into()));}
        self.sources=sources;
        self.copy(copies).await?;
        for source in &self.sources {source.validate_read()?;}
        self.sources.clear();Ok(())
    }
    pub(crate) async fn copy_from_allocations(&mut self, copies: Vec<(Allocation, Allocation)>) -> Result<()> {
        if self.unknown || !self.sources.is_empty() {
            return Err(DataFlowError::Quarantined("staging input copy has not retired".into()));
        }
        self.copy(copies).await
    }
    async fn copy(&mut self,copies:Vec<(Allocation,Allocation)>)->Result<()> {
        self.unknown=true;
        for wave in copies.chunks(128) {match self.transport.clone().copy_replicas_async(wave.to_vec()).await {
            Completion::Complete=>(),
            Completion::FailedSafe(reason)=>{self.unknown=false;return Err(DataFlowError::Transfer(reason));},
            Completion::Unavailable(ticket)=>{self.unknown=false;return Err(DataFlowError::DeviceCapacity(ticket));},
            Completion::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason)),
        }}self.unknown=false;
        super::layout::verify_transfer_copies(&self.transport,&copies).await
    }
}
impl Drop for StagingBuffers {
    fn drop(&mut self) {
        if self.unknown {
            if !self.sources.is_empty() {self.releases.retain_unknown(release::DeferredOwner::SourceReaders(std::mem::take(&mut self.sources)));}
            self.releases.retain_unknown(release::DeferredOwner::Staging {
                transport:self.transport.clone(),allocations:std::mem::take(&mut self.allocations)});return;
        }
        match self.transport.free_group(&self.allocations) {
            Ok(())=>(),
            Err(DataFlowError::Busy(_))=>self.releases.retain_busy(release::DeferredOwner::Staging {
                transport:self.transport.clone(),allocations:std::mem::take(&mut self.allocations)}),
            Err(_)=>self.releases.retain_unknown(release::DeferredOwner::Staging {
                transport:self.transport.clone(),allocations:std::mem::take(&mut self.allocations)}),
        }
    }
}

#[cfg(test)]
mod deferred_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;
    #[test]
    fn fenced_staging_busy_uses_original_cleanup_without_releasing_active_pin() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(LocalTransport::default());let store=ReplicaStore::new(transport.clone());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"staging".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(location.clone(),4,64).unwrap();
        let mut staging=store.reserve_staging(&location,&[32,64]).unwrap();
        staging.arm();staging.fenced();
        let retained=transport.retain_allocations(staging.allocations(),&[0]).unwrap();
        drop(staging);
        assert_eq!(store.reap_publications().await.unwrap(),0);
        assert_eq!(transport.pool_usage(&location).unwrap().available,2);
        drop(retained);assert_eq!(store.drain_publications().await.unwrap(),1);
        assert_eq!(transport.pool_usage(&location).unwrap().available,4);
    })}
}

#[cfg(test)]
mod unknown_tests {
    use super::*;
    #[test]
    fn unknown_staging_cannot_report_successful_terminal_drain() {omni_native_runtime::task::block_on(async {
        let transport=Arc::new(crate::global_param::local_transport::LocalTransport::default());
        let store=ReplicaStore::new(transport.clone());
        let location=Location {endpoint:"local".into(),epoch:1,pool:"unknown-stage".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_location(location.clone(),1,64).unwrap();
        let mut stage=store.reserve_staging(&location,&[64]).unwrap();stage.arm();drop(stage);
        assert_eq!(store.reap_publications().await.unwrap(),0);
        assert!(matches!(store.drain_publications().await,Err(DataFlowError::Quarantined(_))));
        assert_eq!(transport.pool_usage(&location).unwrap().available,0);
    })}
}

#[cfg(test)]
mod packed_receiver_staging_tests {
    use super::*;
    use crate::global_param::local_transport::LocalTransport;

    #[test]
    fn packed_staging_eliminates_quantum_amplification_and_copies_sliced_bytes_exact() {
        omni_native_runtime::task::block_on(async {
            let transport = Arc::new(LocalTransport::default());
            let store = ReplicaStore::new(transport.clone());
            // Staging pool uses 1 MiB quantum (only 4 MiB total), while KV pages are 64 KiB.
            // Per-page staging of 32 pages would require 32 MiB (8x over pool capacity);
            // packed staging packs all 32 pages into 2 MiB (2 slots).
            let stage_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "cpu-tmp-1m".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let dst_loc = Location {
                endpoint: "local".into(),
                epoch: 1,
                pool: "dst-64k".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let quantum = 1024 * 1024;
            let page_bytes = 64 * 1024;
            let count = 32usize;
            transport.register_location(stage_loc.clone(), 4, quantum).unwrap();
            transport.register_location(dst_loc.clone(), count, page_bytes).unwrap();
            let sizes = vec![page_bytes; count];
            assert_eq!(store.staging_bytes(&stage_loc, &sizes).unwrap(), count * quantum);
            assert_eq!(store.packed_staging_bytes(&stage_loc, &sizes).unwrap(), 2 * quantum);
            assert_eq!(
                store.packed_staging_bytes_chunked(&stage_loc, &sizes, 16, 1024 * 1024).unwrap(),
                2 * quantum
            );

            let mut staging = store.reserve_packed_staging(&stage_loc, &sizes).unwrap();
            assert_eq!(transport.pool_usage(&stage_loc).unwrap().available, 2);
            let (slab, slices) = staging.packed_spans().expect("packed spans");
            assert_eq!(slices.len(), count);
            let mut slab_data = vec![0u8; slab.bytes];
            for (idx, &(off, len)) in slices.iter().enumerate() {
                assert_eq!(len, page_bytes);
                let fill = ((idx * 17 + 3) % 251) as u8;
                slab_data[off..off + len].fill(fill);
            }
            assert!(matches!(transport.write_replica(slab, &slab_data), Completion::Complete));

            let targets = transport.allocate_replicas(&dst_loc, page_bytes, count).unwrap();
            staging.copy_to(&targets).await.unwrap();
            for (idx, target) in targets.iter().enumerate() {
                let expected = vec![((idx * 17 + 3) % 251) as u8; page_bytes];
                assert_eq!(transport.read_replica(target).unwrap(), expected);
            }

            let bounded: Vec<(Allocation, usize)> = targets.iter().map(|a| (a.clone(), 4096)).collect();
            staging.copy_to_bounded(&bounded).await.unwrap();
            for (idx, target) in targets.iter().enumerate() {
                let expected = ((idx * 17 + 3) % 251) as u8;
                assert!(transport.read_replica(target).unwrap()[..4096].iter().all(|&b| b == expected));
            }

            drop(staging);
            assert_eq!(transport.pool_usage(&stage_loc).unwrap().available, 4);
            transport.free_replicas(&targets).unwrap();
        });
    }
}

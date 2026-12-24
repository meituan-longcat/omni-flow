//! Shared physical storage transport contract for all resource owners.
use crate::types::*;
use crate::memory::{Allocation, Completion, Location};

/// Coarse, asynchronous-engine boundary. Implementations must return only
/// after the device/RDMA completion fence is visible; page publication occurs
/// after this method returns. No Python callback is part of the contract.
pub trait Transport: Send + Sync + 'static {
    fn retire_pool(&self,_location:&Location)->Result<()> {Err(DataFlowError::Invalid("transport has no checked pool retirement".into()))}
    fn remote_protocol(&self)->Option<crate::transfer_engine::Protocol> {None}
    fn remote_device_allowed(&self)->bool {false}
    fn remote_direct(&self,_location:&Location)->Result<bool> {Ok(false)}
    fn transform_replicas(&self,_plan:&crate::core::layout::BoundPlan,_pages:&[crate::memory::LayoutPage])->Completion {
        Completion::FailedSafe("transport does not support typed layout batches".into())
    }
    fn transform_packed_replicas(&self,_plan:&crate::core::layout::BoundPlan,_pages:&[crate::memory::PackedLayoutPage])->Completion {
        Completion::FailedSafe("transport does not support packed typed layout batches".into())
    }
    fn transform_packed_state(
        &self,
        _plan: &crate::core::memory::PackedTransformPlan,
        _pages: &[(std::collections::BTreeMap<u32, Allocation>, std::collections::BTreeMap<u32, Allocation>)],
    ) -> Completion {
        Completion::FailedSafe("transport does not support packed state transform batches".into())
    }
    fn pool_load(&self,_location:&Location,_window:std::time::Duration)->Result<crate::memory::PoolLoad> {
        Err(DataFlowError::Invalid("transport has no physical pool load reporting".into()))
    }
    fn pool_usage(&self,_location:&Location)->Result<crate::memory::PoolUsage> {
        Err(DataFlowError::Invalid("transport has no physical pool usage".into()))
    }
    fn prepare_remote_source(&self,_allocations:&[Allocation])->Result<crate::memory::RemoteSource> {
        Err(DataFlowError::Invalid("transport has no registered remote source".into()))
    }
    fn prepare_remote_source_bounded(&self,allocations:&[Allocation],byte_limits:&[usize])->Result<crate::memory::RemoteSource> {
        if byte_limits.len() == allocations.len() && byte_limits.iter().zip(allocations).all(|(&b, a)| b == a.bytes) {
            return self.prepare_remote_source(allocations);
        }
        Err(DataFlowError::Invalid("transport has no bounded registered remote source".into()))
    }
    fn prepare_remote_source_ranges(&self,allocations:&[Allocation],byte_ranges:&[(usize,usize)])->Result<crate::memory::RemoteSource> {
        if byte_ranges.len() == allocations.len() && byte_ranges.iter().all(|&(offset, _)| offset == 0) {
            let limits: Vec<usize> = byte_ranges.iter().map(|&(_, bytes)| bytes).collect();
            return self.prepare_remote_source_bounded(allocations, &limits);
        }
        Err(DataFlowError::Invalid("transport has no ranged registered remote source".into()))
    }
    fn prepare_remote_source_packed(&self,_allocation:&Allocation,_slices:&[(usize,usize)])->Result<crate::memory::RemoteSource> {
        Err(DataFlowError::Invalid("transport has no packed registered remote source".into()))
    }
    /// # Safety
    /// Descriptor and channel are from an authenticated, pinned source grant
    /// whose exact epoch/allocation matches the selected published descriptor.
    unsafe fn prepare_remote_read(&self,_allocations:&[Allocation],_descriptor:crate::memory::RemoteDescriptor,
        _channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        Err(DataFlowError::Invalid("transport has no registered remote receiver".into()))
    }
    /// # Safety
    /// Full descriptor authenticated; omitted rows have native-proven immutable
    /// target equivalence retained by the original request through completion.
    unsafe fn prepare_remote_read_selected(&self,_allocations:&[Allocation],_descriptor:crate::memory::RemoteDescriptor,
        _source_indices:&[usize],_channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        Err(DataFlowError::Invalid("transport has no selected registered receiver".into()))
    }
    /// # Safety
    /// Descriptor and channel are from an authenticated, pinned source grant
    /// whose exact epoch/allocation matches the selected published descriptor.
    unsafe fn prepare_remote_read_packed(&self,_allocation:&Allocation,_slices:&[(usize,usize)],
        _descriptor:crate::memory::RemoteDescriptor,_channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        Err(DataFlowError::Invalid("transport has no packed registered remote receiver".into()))
    }
    /// # Safety
    /// Full descriptor authenticated; omitted rows have native-proven immutable
    /// target equivalence retained by the original request through completion.
    unsafe fn prepare_remote_read_packed_selected(&self,_allocation:&Allocation,_slices:&[(usize,usize)],
        _descriptor:crate::memory::RemoteDescriptor,_source_indices:&[usize],_channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        Err(DataFlowError::Invalid("transport has no selected packed registered receiver".into()))
    }
    /// Retention has no IO permissions; the original request owns authorization.
    fn retain_allocations(&self,_allocations:&[Allocation],_indices:&[usize])->Result<crate::memory::AllocationRetention> {
        Err(DataFlowError::Invalid("transport has no request retention".into()))
    }
    fn prepare_device_fence(&self,_location:&Location)->Result<crate::memory::DeviceWrite> {
        Err(DataFlowError::Invalid("transport has no independent Device fence".into()))
    }
    fn prepare_host_write(&self,_allocations:&[Allocation])->Result<crate::memory::HostWrite> {
        Err(DataFlowError::Invalid("transport does not support Host producers".into()))
    }
    fn prepare_host_read(&self,_allocations:&[Allocation])->Result<crate::memory::HostRead> {
        Err(DataFlowError::Invalid("transport does not support Host readers".into()))
    }
    fn register_pool(&self,_location:Location,_slots:usize,_page_bytes:usize,_config:crate::memory::PhysicalPoolConfig)->Result<()> {
        Err(DataFlowError::Invalid("transport does not support dynamic pools".into()))
    }
    fn register_packed_file_pool(
        &self,
        _location: Location,
        _slots: usize,
        _page_bytes: usize,
        _volume: std::sync::Arc<crate::memory::PackedFileVolume>,
        _comp_offset: usize,
    ) -> Result<()> {
        Err(DataFlowError::Invalid("transport does not support packed file pools".into()))
    }
    /// Original managed allocation capabilities only. The returned lease owns
    /// actual slot pins; its geometry is not a wire authorization. Dispatch is
    /// restricted to the native authenticated request path.
    #[cfg(test)]
    fn prepare_master_copy(&self,_ranges:&[(Allocation,crate::core::memory::Access)])->Result<crate::memory::RemoteCopyLease> {
        Err(DataFlowError::Invalid("transport does not support master copy pinning".into()))
    }
    /// Master-only logical capacity; no local physical memory or IO permission.
    fn register_remote_slots(&self,_location:Location,_slots:usize,_page_bytes:usize,_binding:crate::memory::CopyBackingBinding)->Result<()> {
        Err(DataFlowError::Invalid("transport does not support master-owned remote slots".into()))
    }
    /// Master-local backing retains its startup binding and one original arena.
    fn register_master_backing(&self,_location:Location,_slots:usize,_page_bytes:usize,_config:crate::memory::PhysicalPoolConfig,_binding:crate::memory::CopyBackingBinding)->Result<()> {
        Err(DataFlowError::Invalid("transport does not support master-local backing registration".into()))
    }
    /// Startup-only physical registration for a member with no slot allocator.
    /// This grants neither allocation nor copy access; typed master authority
    /// must be installed separately before any physical IO can use the backing.
    fn register_copy_backing(&self,_location:Location,_slots:usize,_page_bytes:usize,_config:crate::memory::PhysicalPoolConfig,_binding:crate::memory::CopyBackingBinding)->Result<()> {
        Err(DataFlowError::Invalid("transport does not support copy-only backing registration".into()))
    }
    fn map_pool(&self,_location:&Location)->Result<crate::memory::PoolMapping> {
        Err(DataFlowError::Invalid("transport does not support pool mapping".into()))
    }
    fn prepare_device_read(&self,_allocations:&[Allocation])->Result<crate::memory::DeviceRead> {
        Err(DataFlowError::Invalid("transport does not support Device readers".into()))
    }
    /// The same notification authority used by this transport's physical pools.
    /// A scheduler rejects transports without it instead of silently polling.
    fn capacity_events(&self) -> Option<std::sync::Arc<crate::memory::CapacityEvents>> { None }
    fn healthy(&self) -> bool { true }
    /// Owned native producer pin + single-use event, never a wire ready flag.
    fn prepare_device_write(&self, _allocations: &[Allocation]) -> Result<crate::memory::DeviceWrite> {
        Err(DataFlowError::Invalid("transport does not support Device producers".into()))
    }

    fn allocate_replica(&self, _location: &Location, _bytes: usize) -> Result<Allocation> {
        Err(DataFlowError::Invalid("transport does not support physical allocation".into()))
    }
    /// One physical pool transaction, never a default loop over single allocs.
    fn allocate_replicas(&self, _location: &Location, _bytes: usize, _count: usize) -> Result<Vec<Allocation>> {
        Err(DataFlowError::Invalid("transport does not support atomic batch allocation".into()))
    }
    /// Atomic variable-size buffers in the same physical arena. Each tuple is
    /// (actual bytes, power-of-two alignment); capability covers its whole run.
    fn allocate_buffers(&self,_location:&Location,_requests:&[(usize,usize)])->Result<Vec<Allocation>> {
        Err(DataFlowError::Invalid("transport does not support variable buffers".into()))
    }
    /// Busy must mean no allocation was freed or changed; partial or uncertain
    /// release must return Quarantined (never Busy).
    fn free_replicas(&self, _allocations: &[Allocation]) -> Result<()> {
        Err(DataFlowError::Invalid("transport does not support atomic batch free".into()))
    }
    /// One all-or-none physical decision across local pools. Tuple fields are
    /// location/page_bytes/count; ordered results preserve each request slice.
    /// Not independent per-request outcomes like allocate_requests. Never
    /// implement this by looping single-pool alloc and rolling back on failure.
    fn allocate_group(&self,_requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {
        Err(DataFlowError::Invalid("transport does not support atomic pool groups".into()))
    }
    fn bind_aligned_group(&self,_locations:&[Location])->Result<()> {
        Err(DataFlowError::Invalid("transport does not support aligned model groups".into()))
    }
    fn aligned_group_locations(&self,_location:&Location)->Result<Vec<Location>> {Ok(Vec::new())}
    fn reserve_pool_prefix(&self,_location:&Location,_count:usize)->Result<()> {
        Err(DataFlowError::Invalid("transport does not support reserved model prefix".into()))
    }
    fn allocate_aligned_group(&self,_requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {
        Err(DataFlowError::Invalid("transport does not support aligned model groups".into()))
    }
    /// All capabilities/pins/quarantine across every pool are checked before
    /// any slot is freed. This requires actual IO completion, not cancel intent.
    /// Busy must mean no allocation was freed or changed; partial or uncertain
    /// release must return Quarantined (never Busy).
    fn free_group(&self,_allocations:&[Allocation])->Result<()> {
        Err(DataFlowError::Invalid("transport does not support atomic group free".into()))
    }
    /// Coalesced execution, independent per-request reservation outcomes.
    /// Outer Err guarantees no reservations; otherwise exactly one result per count.
    fn allocate_requests(&self, _location: &Location, _bytes: usize, _counts: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> {
        Err(DataFlowError::Invalid("transport does not support independent reservation requests".into()))
    }
    fn write_replica(&self, _target: &Allocation, _bytes: &[u8]) -> Completion {
        Completion::FailedSafe("transport does not support physical writes".into())
    }
    /// Preflight every target before touching bytes; device writes share bounded
    /// staging waves and actual completion fences across the complete batch.
    /// Physical write Future retained by the original operation through its fence.
    fn write_replicas_async(self:std::sync::Arc<Self>,_writes:Vec<(Allocation,Vec<u8>)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async {Completion::FailedSafe("transport has no native async write contract".into())})
    }
    /// Nonblocking capability only; None has no outstanding IO. Callers retain
    /// the same lease when moving unsupported/cold reads to the native IO lane.
    fn try_read_replica(&self, _source: &Allocation) -> Result<Option<Vec<u8>>> { Ok(None) }
    fn read_replica(&self, _source: &Allocation) -> Result<Vec<u8>> {
        Err(DataFlowError::Invalid("transport does not support physical reads".into()))
    }
    /// Whole-batch identity/pin preflight before IO; partial bytes on failure
    /// are not publishable. This does not commit logical replicas or metadata.
    /// Owned native COW completion. No default synchronous-MM fallback.
    fn copy_replicas_async(self:std::sync::Arc<Self>,_copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async {Completion::FailedSafe("transport has no native async copy contract".into())})
    }
    /// Byte-bounded replica copy for partial pages (copies `[0, bytes)`).
    /// Defaults to full-page `copy_replicas_async` when callers copy full pages.
    fn copy_replicas_bounded_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,Allocation,usize)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        let pairs = copies.into_iter().map(|(s, t, _)| (s, t)).collect();
        self.copy_replicas_async(pairs)
    }
    /// Copy arbitrary contiguous sub-ranges `(source, source_offset, target, target_offset, bytes)`
    /// directly across Host/Device/File pools without full-allocation CPU readback.
    fn copy_replicas_sliced_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,usize,Allocation,usize,usize)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        if copies.iter().all(|(_, src_off, _, dst_off, _)| *src_off == 0 && *dst_off == 0) {
            let bounded = copies.into_iter().map(|(s, _, t, _, b)| (s, t, b)).collect();
            return self.copy_replicas_bounded_async(bounded);
        }
        Box::pin(async { Completion::FailedSafe("transport has no offset-sliced copy contract".into()) })
    }
    /// Copy bounded source allocations into non-overlapping slices `(source, target_offset, bytes)`
    /// of a single contiguous target slab (e.g., packed Host staging for SSD/File remote exports).
    fn copy_replicas_to_packed_async(self:std::sync::Arc<Self>, _target:Allocation, _copies:Vec<(Allocation,usize,usize)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async { Completion::FailedSafe("transport has no packed target copy contract".into()) })
    }
    /// Zero-copy async read of allocations (including GPU/NPU Device slots) into
    /// a caller-owned host buffer `[host_base, host_base + host_len)`.
    ///
    /// # Safety
    /// Caller guarantees `[host_base, host_base + host_len)` stays valid and
    /// exclusively writable for the entire lifetime of the returned Future
    /// (and is retained/quarantined on `Completion::Unknown`).
    unsafe fn read_replicas_to_host_buf_async(
        self: std::sync::Arc<Self>,
        _sources: Vec<(Allocation, usize, usize)>,
        _host_base: usize,
        _host_len: usize,
        _host_device_registered: bool,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Completion> + Send>> {
        Box::pin(async {
            Completion::FailedSafe("transport does not support direct host-buffer reads".into())
        })
    }

    /// Zero-copy async write from a caller-owned host buffer into target
    /// allocations (including GPU/NPU Device slots).
    ///
    /// # Safety
    /// Caller guarantees `[host_base, host_base + host_len)` stays valid and
    /// readable for the entire lifetime of the returned Future (and is
    /// retained/quarantined on `Completion::Unknown`).
    unsafe fn write_host_buf_to_replicas_async(
        self: std::sync::Arc<Self>,
        _targets: Vec<(Allocation, usize, usize)>,
        _host_base: usize,
        _host_len: usize,
        _host_device_registered: bool,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Completion> + Send>> {
        Box::pin(async {
            Completion::FailedSafe("transport does not support direct host-buffer writes".into())
        })
    }

    /// Zero-copy in-place exclusive takeover of an idle partial replica slot.
    fn reopen_exclusive_writable(&self, _allocation: &Allocation) -> Result<Allocation> {
        Err(DataFlowError::Invalid("transport does not support in-place slot takeover".into()))
    }
    /// Must never release an allocation with outstanding hardware access.
    /// Busy must mean no allocation was freed or changed; partial or uncertain
    /// release must return Quarantined (never Busy).
    fn free_replica(&self, _allocation: &Allocation) -> Result<()> {
        Err(DataFlowError::Invalid("transport does not support physical free".into()))
    }
}

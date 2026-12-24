//! TransferEngine configuration/health facade. Pool and IO lifecycles belong
//! to memory, not to a second native allocator or replica implementation.
use super::NativeEngine;
use crate::{memory::{MemoryPools, FileDurability, Allocation, Completion, Location},
    transport::Transport,
    types::{DataFlowError, Result}};
use std::{path::Path, time::Duration};

pub struct MooncakeTransport { native: NativeEngine, pools: MemoryPools }
impl MooncakeTransport {
    pub fn prepare_remote_source(&self,allocations:&[Allocation])->Result<crate::memory::RemoteSource> {
        self.check()?;self.pools.prepare_remote_source(allocations)
    }
    pub fn prepare_remote_source_bounded(&self,allocations:&[Allocation],byte_limits:&[usize])->Result<crate::memory::RemoteSource> {
        self.check()?;self.pools.prepare_remote_source_bounded(allocations, Some(byte_limits))
    }
    pub fn prepare_remote_source_ranges(&self,allocations:&[Allocation],byte_ranges:&[(usize,usize)])->Result<crate::memory::RemoteSource> {
        self.check()?;self.pools.prepare_remote_source_ranges(allocations, Some(byte_ranges))
    }
    pub fn prepare_remote_source_packed(&self,allocation:&Allocation,slices:&[(usize,usize)])->Result<crate::memory::RemoteSource> {
        self.check()?;self.pools.prepare_remote_source_packed(allocation,slices)
    }
    /// # Safety
    /// Remote descriptor/channel have been authenticated against the exact MM
    /// epoch and immutable published source allocation, with source pins held.
    pub unsafe fn prepare_remote_read(&self,allocations:&[Allocation],descriptor:crate::memory::RemoteDescriptor,
        channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        self.check()?;self.pools.prepare_remote_read(&self.native,allocations,descriptor,channel)
    }
    /// # Safety
    /// Full source descriptor is authenticated and the original native owner
    /// proves/retains immutable equivalence for every unselected source row.
    pub unsafe fn prepare_remote_read_selected(&self,allocations:&[Allocation],descriptor:crate::memory::RemoteDescriptor,
        source_indices:&[usize],channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        self.check()?;self.pools.prepare_remote_read_selected(&self.native,allocations,descriptor,source_indices,channel)
    }
    /// # Safety
    /// Remote descriptor/channel have been authenticated against the exact MM
    /// epoch and immutable published source allocation, with source pins held.
    pub unsafe fn prepare_remote_read_packed(&self,allocation:&Allocation,slices:&[(usize,usize)],
        descriptor:crate::memory::RemoteDescriptor,channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        self.check()?;self.pools.prepare_remote_read_packed(&self.native,allocation,slices,descriptor,channel)
    }
    /// # Safety
    /// Full source descriptor is authenticated and the original native owner
    /// proves/retains immutable equivalence for every unselected source row.
    pub unsafe fn prepare_remote_read_packed_selected(&self,allocation:&Allocation,slices:&[(usize,usize)],
        descriptor:crate::memory::RemoteDescriptor,source_indices:&[usize],channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        self.check()?;self.pools.prepare_remote_read_packed_selected(&self.native,allocation,slices,descriptor,source_indices,channel)
    }
    /// Owned source capability for the physical executor. Not a wire provider
    /// API: remote descriptors still require distributed lease authentication.
    pub fn prepare_registered_read(&self, source: &Self, copies: &[(Allocation, Allocation)])
        -> Result<crate::memory::RegisteredRead> {
        self.check()?; source.check()?;
        self.pools.prepare_registered_read(&source.pools, &self.native, copies)
    }
    pub fn new(native: NativeEngine, endpoint: String, epoch: u64, timeout: Duration) -> Result<Self> {
        if timeout.is_zero() || timeout > Duration::from_secs(600) {
            return Err(DataFlowError::Invalid("native transfer timeout".into()));
        }
        Ok(Self { native, pools: MemoryPools::new(endpoint, epoch)? })
    }
    fn check(&self) -> Result<()> {
        if !self.healthy() { return Err(DataFlowError::Quarantined("native transport".into())); }
        Ok(())
    }
    pub fn register_location(&self, location: Location, slots: usize, bytes: usize) -> Result<()> {
        self.check()?;
        self.pools.register_registered_host(location, slots, bytes, &self.native)
    }
    /// On-demand weights use individual IPC allocations and the existing
    /// staged remote route; they have no contiguous arena to register.
    pub fn register_weight_device_location(&self, location: Location, slots: usize, bytes: usize) -> Result<()> {
        self.check()?; self.pools.register_device_on_demand(location, slots, bytes)
    }
    pub fn register_weight_device_location_with_kind(&self, location: Location, slots: usize, bytes: usize, kind: crate::memory::DeviceKind) -> Result<()> {
        self.check()?; self.pools.register_device_on_demand_with_kind(location, slots, bytes, kind)
    }
    /// Eligible fixed Device pools register once for direct RDMA.
    pub fn register_device_location(&self, location: Location, slots: usize, bytes: usize) -> Result<()> {
        self.check()?; self.pools.register_device_remote(location, slots, bytes,&self.native)
    }
    pub fn register_device_location_with_kind(&self, location: Location, slots: usize, bytes: usize, kind: crate::memory::DeviceKind) -> Result<()> {
        self.check()?; self.pools.register_device_remote_with_kind(location, slots, bytes, &self.native, kind)
    }
    pub fn register_file_location(&self, location: Location, path: &Path, slots: usize, bytes: usize, durability: FileDurability) -> Result<()> {
        self.check()?;
        self.pools.register_file(location, path, slots, bytes, durability)
    }
    pub fn register_temporary_file_location(&self, location: Location, directory: &Path, slots: usize, bytes: usize, durability: FileDurability) -> Result<()> {
        self.check()?;
        self.pools.register_temporary_file(location, directory, slots, bytes, durability)
    }
}
impl Transport for MooncakeTransport {
    fn register_remote_slots(&self,location:Location,slots:usize,page_bytes:usize,binding:crate::memory::CopyBackingBinding)->Result<()> {
        self.check()?;
        self.pools.register_remote_slots(location,slots,page_bytes,binding)
    }

    #[cfg(test)]
    fn prepare_master_copy(&self,ranges:&[(Allocation,crate::core::memory::Access)])->Result<crate::memory::RemoteCopyLease> {
        self.check()?;
        self.pools.pin_remote_copy(ranges)
    }
    fn register_master_backing(&self,location:Location,slots:usize,page_bytes:usize,config:crate::memory::PhysicalPoolConfig,binding:crate::memory::CopyBackingBinding)->Result<()> {
        self.check()?;
        self.pools.register_master_backing(location,slots,page_bytes,config,binding,Some(&self.native))
    }
    fn register_copy_backing(&self,location:Location,slots:usize,page_bytes:usize,config:crate::memory::PhysicalPoolConfig,binding:crate::memory::CopyBackingBinding)->Result<()> {
        self.check()?;
        self.pools.register_copy_backing(location,slots,page_bytes,config,binding,Some(&self.native))
    }
    fn retire_pool(&self,location:&crate::memory::Location)->Result<()> {self.pools.retire(location)}
    fn remote_protocol(&self)->Option<super::Protocol> {Some(self.native.protocol())}
    fn remote_device_allowed(&self)->bool {self.native.device_registration_allowed()}
    fn remote_direct(&self,location:&Location)->Result<bool> {self.check()?;self.pools.remote_direct(location)}
    fn pool_load(&self,location:&Location,window:std::time::Duration)->Result<crate::memory::PoolLoad> {self.check()?;self.pools.load(location,window)}
    fn pool_usage(&self,location:&Location)->Result<crate::memory::PoolUsage> {self.check()?;self.pools.usage(location)}
    fn prepare_remote_source(&self,allocations:&[Allocation])->Result<crate::memory::RemoteSource> {Self::prepare_remote_source(self,allocations)}
    fn prepare_remote_source_bounded(&self,allocations:&[Allocation],byte_limits:&[usize])->Result<crate::memory::RemoteSource> {Self::prepare_remote_source_bounded(self,allocations,byte_limits)}
    fn prepare_remote_source_ranges(&self,allocations:&[Allocation],byte_ranges:&[(usize,usize)])->Result<crate::memory::RemoteSource> {Self::prepare_remote_source_ranges(self,allocations,byte_ranges)}
    fn prepare_remote_source_packed(&self,allocation:&Allocation,slices:&[(usize,usize)])->Result<crate::memory::RemoteSource> {Self::prepare_remote_source_packed(self,allocation,slices)}
    unsafe fn prepare_remote_read(&self,allocations:&[Allocation],descriptor:crate::memory::RemoteDescriptor,channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        Self::prepare_remote_read(self,allocations,descriptor,channel)
    }
    unsafe fn prepare_remote_read_selected(&self,allocations:&[Allocation],descriptor:crate::memory::RemoteDescriptor,source_indices:&[usize],channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        Self::prepare_remote_read_selected(self,allocations,descriptor,source_indices,channel)
    }
    unsafe fn prepare_remote_read_packed(&self,allocation:&Allocation,slices:&[(usize,usize)],descriptor:crate::memory::RemoteDescriptor,channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        Self::prepare_remote_read_packed(self,allocation,slices,descriptor,channel)
    }
    unsafe fn prepare_remote_read_packed_selected(&self,allocation:&Allocation,slices:&[(usize,usize)],descriptor:crate::memory::RemoteDescriptor,source_indices:&[usize],channel:std::net::TcpStream)->Result<crate::memory::RemoteRead> {
        Self::prepare_remote_read_packed_selected(self,allocation,slices,descriptor,source_indices,channel)
    }
    fn retain_allocations(&self,allocations:&[Allocation],indices:&[usize])->Result<crate::memory::AllocationRetention> {self.check()?;self.pools.retain_allocations(allocations,indices)}
    fn prepare_device_fence(&self,location:&Location)->Result<crate::memory::DeviceWrite> {self.check()?;self.pools.prepare_device_fence(location)}
    fn prepare_host_write(&self,allocations:&[Allocation])->Result<crate::memory::HostWrite> {self.check()?;self.pools.prepare_host_write(allocations)}
    fn prepare_host_read(&self,allocations:&[Allocation])->Result<crate::memory::HostRead> {self.check()?;self.pools.prepare_host_read(allocations)}
    fn register_pool(&self,location:Location,slots:usize,page_bytes:usize,config:crate::memory::PhysicalPoolConfig)->Result<()> {
        use crate::memory::PhysicalPoolConfig;
        match config {
            PhysicalPoolConfig::Host=>self.register_location(location,slots,page_bytes),
            PhysicalPoolConfig::Device { kind }=>self.register_device_location_with_kind(location,slots,page_bytes,kind),
            PhysicalPoolConfig::DeviceOnDemand { kind }=>self.register_weight_device_location_with_kind(location,slots,page_bytes,kind),
            PhysicalPoolConfig::File {directory,durability}=>self.register_temporary_file_location(location,&directory,slots,page_bytes,durability),
        }
    }
    fn register_packed_file_pool(
        &self,
        location: Location,
        slots: usize,
        page_bytes: usize,
        volume: std::sync::Arc<crate::memory::PackedFileVolume>,
        comp_offset: usize,
    ) -> Result<()> {
        self.check()?;
        self.pools.register_packed_file_pool(location, slots, page_bytes, volume, comp_offset)
    }
    fn map_pool(&self,location:&Location)->Result<crate::memory::PoolMapping> {self.check()?;self.pools.map_pool(location)}
    fn transform_replicas(&self,plan:&crate::core::layout::BoundPlan,pages:&[crate::memory::LayoutPage])->Completion {self.pools.transform_batch(plan,pages)}
    fn transform_packed_replicas(&self,plan:&crate::core::layout::BoundPlan,pages:&[crate::memory::PackedLayoutPage])->Completion {self.pools.transform_packed_batch(plan,pages)}
    fn transform_packed_state(
        &self,
        plan: &crate::core::memory::PackedTransformPlan,
        pages: &[(std::collections::BTreeMap<u32, Allocation>, std::collections::BTreeMap<u32, Allocation>)],
    ) -> Completion {
        self.pools.transform_packed_state_batch(plan, pages)
    }
    fn prepare_device_write(&self, allocations: &[Allocation]) -> Result<crate::memory::DeviceWrite> {
        self.check()?; self.pools.prepare_device_write(allocations)
    }
    fn prepare_device_read(&self,allocations:&[Allocation])->Result<crate::memory::DeviceRead> {
        self.check()?;self.pools.prepare_device_read(allocations)
    }
    fn capacity_events(&self) -> Option<std::sync::Arc<crate::memory::CapacityEvents>> { Some(self.pools.capacity_events()) }
    fn allocate_group(&self,requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {
        self.check()?;self.pools.allocate_group(requests)
    }
    fn free_group(&self,allocations:&[Allocation])->Result<()> {self.check()?;self.pools.free_group(allocations)}
    fn bind_aligned_group(&self,locations:&[Location])->Result<()> {self.check()?;self.pools.bind_aligned_group(locations)}
    fn aligned_group_locations(&self,location:&Location)->Result<Vec<Location>> {self.check()?;self.pools.aligned_group_locations(location)}
    fn reserve_pool_prefix(&self,location:&Location,count:usize)->Result<()> {self.check()?;self.pools.reserve_pool_prefix(location,count)}
    fn allocate_aligned_group(&self,requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {self.check()?;self.pools.allocate_aligned_group(requests)}
    fn allocate_requests(&self, location: &Location, bytes: usize, counts: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> {
        self.check()?;
        self.pools.allocate_requests(location, bytes, counts)
    }
    fn healthy(&self) -> bool { self.native.healthy() }
    fn allocate_replica(&self, location: &Location, bytes: usize) -> Result<Allocation> {
        Ok(self.allocate_replicas(location, bytes, 1)?.remove(0))
    }
    fn allocate_replicas(&self, location: &Location, bytes: usize, count: usize) -> Result<Vec<Allocation>> {
        self.check()?;
        self.pools.allocate_batch(location, bytes, count)
    }
    fn allocate_buffers(&self,location:&Location,requests:&[(usize,usize)])->Result<Vec<Allocation>> {self.check()?;self.pools.allocate_buffers(location,requests)}
    fn free_replica(&self, allocation: &Allocation) -> Result<()> {
        self.free_replicas(std::slice::from_ref(allocation))
    }
    fn free_replicas(&self, allocations: &[Allocation]) -> Result<()> {
        self.check()?;
        self.pools.free_batch(allocations)
    }
    fn write_replica(&self, allocation: &Allocation, bytes: &[u8]) -> Completion {
        if let Err(error) = self.check() { return Completion::FailedSafe(error.to_string()); }
        self.pools.write(allocation, bytes)
    }
    fn write_replicas_async(self:std::sync::Arc<Self>,writes:Vec<(Allocation,Vec<u8>)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            if let Err(error)=self.check() {return Completion::FailedSafe(error.to_string());}
            self.pools.write_batch_async(&writes).await
        })
    }
    fn try_read_replica(&self, source: &Allocation) -> Result<Option<Vec<u8>>> { self.check()?;self.pools.try_read(source) }
    fn read_replica(&self, allocation: &Allocation) -> Result<Vec<u8>> {
        self.check()?;
        self.pools.read(allocation)
    }
    fn copy_replicas_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
        if let Err(error)=self.check() {return Completion::FailedSafe(error.to_string());}
            self.pools.copy_batch_async(&copies).await
        })
    }
    fn copy_replicas_bounded_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,Allocation,usize)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            if let Err(error)=self.check() {return Completion::FailedSafe(error.to_string());}
            self.pools.copy_batch_bounded_async(&copies).await
        })
    }
    fn copy_replicas_sliced_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,usize,Allocation,usize,usize)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            if let Err(error)=self.check() {return Completion::FailedSafe(error.to_string());}
            self.pools.copy_batch_sliced_async(&copies).await
        })
    }
    fn copy_replicas_to_packed_async(self:std::sync::Arc<Self>, target:Allocation, copies:Vec<(Allocation,usize,usize)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            if let Err(error)=self.check() {return Completion::FailedSafe(error.to_string());}
            self.pools.copy_batch_to_packed_async(&target, &copies).await
        })
    }
    unsafe fn read_replicas_to_host_buf_async(
        self: std::sync::Arc<Self>,
        sources: Vec<(Allocation, usize, usize)>,
        host_base: usize,
        host_len: usize,
        host_device_registered: bool,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Completion> + Send>> {
        Box::pin(async move {
            if let Err(error) = self.check() {
                return Completion::FailedSafe(error.to_string());
            }
            unsafe {
                self.pools
                    .read_allocations_to_host_buf_async(&sources, host_base, host_len, host_device_registered)
                    .await
            }
        })
    }
    unsafe fn write_host_buf_to_replicas_async(
        self: std::sync::Arc<Self>,
        targets: Vec<(Allocation, usize, usize)>,
        host_base: usize,
        host_len: usize,
        host_device_registered: bool,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Completion> + Send>> {
        Box::pin(async move {
            if let Err(error) = self.check() {
                return Completion::FailedSafe(error.to_string());
            }
            unsafe {
                self.pools
                    .write_host_buf_to_allocations_async(&targets, host_base, host_len, host_device_registered)
                    .await
            }
        })
    }
    fn reopen_exclusive_writable(&self, allocation: &Allocation) -> Result<Allocation> {
        self.check()?;
        self.pools.reopen_exclusive_writable(allocation)
    }
}

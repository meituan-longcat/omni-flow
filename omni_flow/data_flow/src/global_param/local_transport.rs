//! Local Host/File/Device adapter for a common physical replica lifecycle.
//! CUDA is explicitly registered; no device or network path is simulated.
use crate::{transport::Transport, types::*};
use std::sync::Arc;
use crate::memory::{MemoryPools, FileDurability};
use super::replicas::{Allocation, Completion, Location};

#[derive(Default)]
pub struct LocalTransport { pools: MemoryPools }
impl LocalTransport {
    pub fn for_endpoint(endpoint: &str, epoch: u64) -> Result<Self> {
        Ok(Self { pools: MemoryPools::new(endpoint.into(), epoch)? })
    }
    pub fn register_file_location(&self, location: Location, path: &std::path::Path,
        slots: usize, page_bytes: usize, durability: FileDurability) -> Result<()> {
        self.pools.register_file(location, path, slots, page_bytes, durability)
    }
    pub fn register_location(&self, location: Location, slots: usize, page_bytes: usize) -> Result<()> {
        self.pools.register_host(location, slots, page_bytes)
    }
    pub fn register_weight_device_location(&self, location: Location, slots: usize, bytes: usize) -> Result<()> {
        self.pools.register_device_on_demand(location, slots, bytes)
    }
    pub fn register_weight_device_location_with_kind(&self, location: Location, slots: usize, bytes: usize, kind: crate::memory::DeviceKind) -> Result<()> {
        self.pools.register_device_on_demand_with_kind(location, slots, bytes, kind)
    }
    pub fn register_device_location(&self, location: Location, slots: usize, page_bytes: usize) -> Result<()> {
        self.pools.register_device(location, slots, page_bytes)
    }
    pub fn register_device_location_with_kind(&self, location: Location, slots: usize, page_bytes: usize, kind: crate::memory::DeviceKind) -> Result<()> {
        self.pools.register_device_with_kind(location, slots, page_bytes, kind)
    }
    pub fn register_temporary_file_location(&self, location: Location, directory: &std::path::Path,
        slots: usize, page_bytes: usize, durability: FileDurability) -> Result<()> {
        self.pools.register_temporary_file(location, directory, slots, page_bytes, durability)
    }
    #[cfg(test)]
    pub(crate) fn pools(&self) -> &MemoryPools { &self.pools }

}
impl Transport for LocalTransport {
    fn register_remote_slots(&self,location:Location,slots:usize,page_bytes:usize,binding:crate::memory::CopyBackingBinding)->Result<()> {
        self.pools.register_remote_slots(location,slots,page_bytes,binding)
    }

    #[cfg(test)]
    fn prepare_master_copy(&self,ranges:&[(Allocation,crate::core::memory::Access)])->Result<crate::memory::RemoteCopyLease> {
        self.pools.pin_remote_copy(ranges)
    }
    fn register_master_backing(&self,location:Location,slots:usize,page_bytes:usize,config:crate::memory::PhysicalPoolConfig,binding:crate::memory::CopyBackingBinding)->Result<()> {
        self.pools.register_master_backing(location,slots,page_bytes,config,binding,None)
    }
    fn register_copy_backing(&self,location:Location,slots:usize,page_bytes:usize,config:crate::memory::PhysicalPoolConfig,binding:crate::memory::CopyBackingBinding)->Result<()> {
        self.pools.register_copy_backing(location,slots,page_bytes,config,binding,None)
    }
    fn retire_pool(&self,location:&Location)->Result<()> {self.pools.retire(location)}
    fn pool_load(&self,location:&Location,window:std::time::Duration)->Result<crate::memory::PoolLoad> {self.pools.load(location,window)}
    fn pool_usage(&self,location:&Location)->Result<crate::memory::PoolUsage> {self.pools.usage(location)}
    fn retain_allocations(&self,allocations:&[Allocation],indices:&[usize])->Result<crate::memory::AllocationRetention> {self.pools.retain_allocations(allocations,indices)}
    fn prepare_device_fence(&self,location:&Location)->Result<crate::memory::DeviceWrite> {self.pools.prepare_device_fence(location)}
    fn prepare_host_write(&self,allocations:&[Allocation])->Result<crate::memory::HostWrite> {self.pools.prepare_host_write(allocations)}
    fn prepare_host_read(&self,allocations:&[Allocation])->Result<crate::memory::HostRead> {self.pools.prepare_host_read(allocations)}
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
        self.pools.register_packed_file_pool(location, slots, page_bytes, volume, comp_offset)
    }
    fn map_pool(&self,location:&Location)->Result<crate::memory::PoolMapping> {self.pools.map_pool(location)}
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
        self.pools.prepare_device_write(allocations)
    }
    fn prepare_device_read(&self,allocations:&[Allocation])->Result<crate::memory::DeviceRead> {self.pools.prepare_device_read(allocations)}
    fn capacity_events(&self) -> Option<Arc<crate::memory::CapacityEvents>> { Some(self.pools.capacity_events()) }
    fn allocate_group(&self,requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {
        self.pools.allocate_group(requests)
    }
    fn free_group(&self,allocations:&[Allocation])->Result<()> {self.pools.free_group(allocations)}
    fn bind_aligned_group(&self,locations:&[Location])->Result<()> {self.pools.bind_aligned_group(locations)}
    fn aligned_group_locations(&self,location:&Location)->Result<Vec<Location>> {self.pools.aligned_group_locations(location)}
    fn reserve_pool_prefix(&self,location:&Location,count:usize)->Result<()> {self.pools.reserve_pool_prefix(location,count)}
    fn allocate_aligned_group(&self,requests:&[(Location,usize,usize)])->Result<Vec<Vec<Allocation>>> {self.pools.allocate_aligned_group(requests)}
    fn allocate_requests(&self, location: &Location, bytes: usize, counts: &[usize]) -> Result<Vec<Result<Vec<Allocation>>>> {
        self.pools.allocate_requests(location, bytes, counts)
    }
    fn allocate_replica(&self, location: &Location, bytes: usize) -> Result<Allocation> {
        Ok(self.pools.allocate_batch(location, bytes, 1)?.remove(0))
    }
    fn allocate_replicas(&self, location: &Location, bytes: usize, count: usize) -> Result<Vec<Allocation>> {
        self.pools.allocate_batch(location, bytes, count)
    }
    fn allocate_buffers(&self,location:&Location,requests:&[(usize,usize)])->Result<Vec<Allocation>> {self.pools.allocate_buffers(location,requests)}
    fn free_replica(&self, allocation: &Allocation) -> Result<()> {
        self.pools.free_batch(std::slice::from_ref(allocation))
    }
    fn free_replicas(&self, allocations: &[Allocation]) -> Result<()> {
        self.pools.free_batch(allocations)
    }
    fn write_replica(&self, target: &Allocation, bytes: &[u8]) -> Completion {
        self.pools.write(target, bytes)
    }
    fn write_replicas_async(self:std::sync::Arc<Self>,writes:Vec<(Allocation,Vec<u8>)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            self.pools.write_batch_async(&writes).await
        })
    }
    fn try_read_replica(&self, source: &Allocation) -> Result<Option<Vec<u8>>> { self.pools.try_read(source) }
    fn read_replica(&self, source: &Allocation) -> Result<Vec<u8>> {
        self.pools.read(source)
    }
    fn copy_replicas_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,Allocation)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            self.pools.copy_batch_async(&copies).await
        })
    }
    fn copy_replicas_bounded_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,Allocation,usize)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            self.pools.copy_batch_bounded_async(&copies).await
        })
    }
    fn copy_replicas_sliced_async(self:std::sync::Arc<Self>,copies:Vec<(Allocation,usize,Allocation,usize,usize)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
            self.pools.copy_batch_sliced_async(&copies).await
        })
    }
    fn copy_replicas_to_packed_async(self:std::sync::Arc<Self>, target:Allocation, copies:Vec<(Allocation,usize,usize)>)->std::pin::Pin<Box<dyn std::future::Future<Output=Completion>+Send>> {
        Box::pin(async move {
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
            unsafe {
                self.pools
                    .write_host_buf_to_allocations_async(&targets, host_base, host_len, host_device_registered)
                    .await
            }
        })
    }
    fn reopen_exclusive_writable(&self, allocation: &Allocation) -> Result<Allocation> {
        self.pools.reopen_exclusive_writable(allocation)
    }
}

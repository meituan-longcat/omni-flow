//! Shared physical storage. Resource facades do not own backend allocators.
pub(crate) mod session_ref;
mod backend;
pub mod external_kv;
mod external_tensor;
pub use external_kv::{ExternalKvConfig, ExternalKvDriver, ExternalKvGcReport, ExternalKvKey, ExternalKvStats, ExternalKvStorageMode, ExternalKvStore, ExternalKvWritePolicy};
pub use external_tensor::{TensorReadPlan,ExternalTensorRead,ExternalTensorWrite};
mod backends;
pub(crate) use backends::device::{device_can_access_peer, device_numa_node};
mod io;
mod pool;
mod types;
mod load;
pub use load::{PoolLoad,PoolLoadRow,PoolLoadSnapshot,PoolLoadScope};
mod transfer;
mod capacity;
mod producer;
mod completed;
pub(crate) use completed::CompletedRead;
mod host_mapping;
mod host_access;
mod remote;
pub use remote::{RemoteDescriptor,RemoteSpan,RemoteSource,RemoteRead};
pub(crate) use remote::verify_remote_bytes;
pub use host_access::{HostWrite,HostRead,HostView,HostIpcDescriptor,HostIpcView,ImportedHostWrite,ImportedHostRead};
pub use host_mapping::{ImportedHostPool,RetainedHostMapping};
pub use producer::{DeviceWrite, DeviceWriteView, DeviceRead, DeviceReadView, ProducerOutcome};
pub use backends::device::{DeviceIpcDescriptor, ImportedDeviceWrite, ImportedDeviceRead, RetainedDeviceMappings};

pub use backends::file::FileDurability;
pub use backends::file::PackedFileVolume;
pub(crate) use backends::file::resolve_stripe_directories;
pub use types::{Allocation, Completion, DeviceKind, DeviceTarget, Location, StorageMedium, PhysicalPoolConfig, CopyBackingBinding, PoolUsage};
pub use backends::device::{ASCEND_ACL_LIBRARY, AscendAclSymbols, CudaDeviceRuntime, DeviceCapabilities, DeviceIpcHandleKind, DeviceRuntime, NpuDeviceRuntime, runtime_for};
pub(crate) use backends::device::runtime::{authorize_device_ipc_peer, authorize_device_pool_peer, current_ipc_peer_id};
pub use pool::{LayoutPage, LayoutSpan, PackedLayoutPage};
pub(crate) use pool::{MemoryPools,MAX_COPY_BATCH_PAIRS,MAX_PIN_SLOTS};
#[cfg(test)]
pub(crate) use pool::{CopyBackingRange,CopyMemberBatch};
pub use pool::{PoolMapping,PoolDescriptor,PoolGrant};
pub use pool::AllocationRetention;
#[cfg(test)]
pub use pool::RemoteCopyLease;
pub use backends::device::{DevicePoolDescriptor,ImportedDevicePool};
pub use transfer::{RegisteredRead, ReadOutcome};
pub use capacity::CapacityEvents;
pub(crate) use capacity::PersistentWorkspaceCharge;
pub use capacity::CapacityTicket;

#[cfg(test)]
pub(crate) fn await_poll<T>(mut poll:impl FnMut()->std::task::Poll<T>)->T {
    let deadline=std::time::Instant::now()+std::time::Duration::from_secs(3);
    loop {match poll() {
        std::task::Poll::Ready(value)=>return value,
        std::task::Poll::Pending=>{assert!(std::time::Instant::now()<deadline,"physical completion did not arrive");std::thread::yield_now();}
    }}
}

/// Native completion polling distinguishes task-wakeable IO from hardware
/// engines that expose only a query API. Only the latter request sampling.
pub(crate) struct PollContext<'a> {pub waker:&'a std::task::Waker,pub sampling:bool}
impl PollContext<'_> {
    pub fn sample<T>(&mut self,value:std::task::Poll<T>)->std::task::Poll<T> {
        if value.is_pending() {self.sampling=true;}value
    }
    pub fn future<F:std::future::Future+Unpin>(&mut self,future:&mut F)->std::task::Poll<F::Output> {
        std::pin::Pin::new(future).poll(&mut std::task::Context::from_waker(self.waker))
    }
}
pub(crate) fn poll_unobserved<T>(poll:impl FnOnce(&mut PollContext<'_>)->std::task::Poll<T>)->std::task::Poll<T> {
    poll(&mut PollContext {waker:std::task::Waker::noop(),sampling:false})
}

pub use backends::device::{ComputeStreamProof,ComputeDependency,prepare_compute_dependency,record_compute_stream,record_compute_wait,wait_compute_stream,enqueue_device_to_device_copies,ComputeCopy,ComputeCopyLane};

// Test schedulers use real MemoryPools without a network engine. Production
// adapters remain LocalTransport/MooncakeTransport; no alternate slot state.
#[cfg(test)]
impl crate::Transport for MemoryPools {
    fn capacity_events(&self)->Option<std::sync::Arc<CapacityEvents>> {Some(self.capacity_events())}
    fn prepare_master_copy(&self,ranges:&[(Allocation,crate::core::memory::Access)])->crate::types::Result<RemoteCopyLease> {self.pin_remote_copy(ranges)}
    fn retain_allocations(&self,allocations:&[Allocation],indices:&[usize])->crate::types::Result<AllocationRetention> {self.retain_allocations(allocations,indices)}
}

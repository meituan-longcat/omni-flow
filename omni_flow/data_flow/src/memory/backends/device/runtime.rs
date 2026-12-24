//! Accelerator-neutral runtime contract separating Data Flow slot/transfer/fence
//! orchestration from concrete driver ABIs (CUDA `libcuda.so.1`, Ascend CANN
//! `libascendcl.so`).
use crate::memory::DeviceKind;
use crate::types::{DataFlowError, Result};
use omni_native_runtime::promise::Promise;
use std::sync::OnceLock;

/// Cross-process IPC handle format exported by a device backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceIpcHandleKind {
    /// Fixed 64-byte CUDA IPC memory/event handle (`CUipcMemHandle` / `CUipcEventHandle`).
    CudaFixed64,
    /// Variable-length Ascend VMM / ACL shareable handle (`aclrtMemExportToShareableHandle`
    /// with optional per-PID authorization via `aclrtMemSetPidToShareableHandle`).
    AscendShareableVmm,
}

/// Hardware and driver capability matrix exposed by an accelerator backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceCapabilities {
    pub kind: DeviceKind,
    pub ipc_handle_kind: DeviceIpcHandleKind,
    pub requires_ipc_peer_pid_auth: bool,
    pub host_pin_registration: bool,
    pub host_devicemap_ptr: bool,
    pub peer_dma: bool,
    pub async_stream_callback: bool,
    pub direct_rdma: bool,
    pub strided_copy_kernel: bool,
    pub huge_page_align_bytes: usize,
}

/// Accelerator driver contract implemented per hardware backend.
///
/// Ownership of slot arenas, generation checks, request grants, and quarantine
/// remains in `MemoryPools` and `ReplicaStore`; implementations provide only
/// driver-level allocation, DMA/fence, IPC, and RDMA visibility primitives.
pub trait DeviceRuntime: Send + Sync {
    fn kind(&self) -> DeviceKind;

    fn library_name(&self) -> &'static str;

    fn probe_available(&self) -> bool;

    fn capabilities(&self, ordinal: u32) -> Result<DeviceCapabilities>;

    fn device_uuid(&self, ordinal: u32) -> Result<[u8; 16]> {
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let _current = context.enter()?;
        let mut uuid = super::abi::Uuid { bytes: [0; 16] };
        super::abi::check(unsafe { (context.api.uuid)(&mut uuid, context.device) }, "device UUID")?;
        Ok(uuid.bytes)
    }

    fn validate_stream(&self, ordinal: u32, stream: u64) -> Result<()> {
        super::completion::compute_context_for_kind(self.kind(), ordinal, stream).map(drop)
    }

    fn allocate_arena(&self, ordinal: u32, bytes: usize) -> Result<u64> {
        if bytes == 0 {
            return Err(DataFlowError::Invalid("device arena size".into()));
        }
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let _current = context.enter()?;
        let mut address = 0;
        super::abi::check(unsafe { (context.api.allocate)(&mut address, bytes) }, "arena allocation")?;
        Ok(address)
    }

    fn free_arena(&self, ordinal: u32, address: u64) -> Result<()> {
        if address == 0 {
            return Ok(());
        }
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let _current = context.enter()?;
        super::abi::check(unsafe { (context.api.free)(address) }, "arena free")
    }

    fn register_host_memory(&self, ordinal: u32, address: usize, bytes: usize) -> Result<Option<u64>> {
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let api = context
            .api
            .host_register_api()
            .ok_or_else(|| DataFlowError::Invalid("device host register API unavailable".into()))?;
        let _current = context.enter()?;
        const HOST_REGISTER_PORTABLE: u32 = 1;
        const HOST_REGISTER_DEVICEMAP: u32 = 2;
        if self.capabilities(ordinal)?.host_devicemap_ptr {
            let mapped_code = unsafe {
                (api.register)(address as super::abi::Handle, bytes, HOST_REGISTER_PORTABLE | HOST_REGISTER_DEVICEMAP)
            };
            if mapped_code == 0 {
                if let Some(peer_api) = context.api.strided_peer_api() {
                    let mut device_ptr = 0u64;
                    if unsafe { (peer_api.host_device_ptr)(&mut device_ptr, address as super::abi::Handle, 0) } == 0
                        && device_ptr != 0
                    {
                        return Ok(Some(device_ptr));
                    }
                }
                return Ok(None);
            }
        }
        super::abi::check(
            unsafe { (api.register)(address as super::abi::Handle, bytes, HOST_REGISTER_PORTABLE) },
            "host register",
        )?;
        Ok(None)
    }

    fn unregister_host_memory(&self, ordinal: u32, address: usize) -> Result<()> {
        if address == 0 {
            return Ok(());
        }
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let api = context
            .api
            .host_register_api()
            .ok_or_else(|| DataFlowError::Invalid("device host register API unavailable".into()))?;
        let _current = context.enter()?;
        super::abi::check(unsafe { (api.unregister)(address as super::abi::Handle) }, "host unregister")
    }

    fn export_memory_handle(&self, ordinal: u32, address: u64, _bytes: usize) -> Result<Vec<u8>> {
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let _current = context.enter()?;
        let mut handle = super::abi::IpcHandle { bytes: [0; 64] };
        super::abi::check(unsafe { (context.api.memory_export)(&mut handle, address) }, "memory export")?;
        Ok(handle.bytes.to_vec())
    }

    fn authorize_memory_handle_peer(&self, _ordinal: u32, _handle: &[u8], _peer_pid: i32) -> Result<()> {
        Ok(())
    }

    fn import_memory_handle(&self, ordinal: u32, handle: &[u8], _bytes: usize) -> Result<u64> {
        let raw = super::abi::IpcHandle {
            bytes: handle.try_into().map_err(|_| DataFlowError::Invalid("device IPC handle size".into()))?,
        };
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let _current = context.enter()?;
        let mut address = 0u64;
        super::abi::check(unsafe { (context.api.memory_import)(&mut address, raw, 1) }, "memory import")?;
        Ok(address)
    }

    fn close_imported_memory(&self, ordinal: u32, address: u64) -> Result<()> {
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let _current = context.enter()?;
        super::abi::check(unsafe { (context.api.memory_close)(address) }, "memory close")
    }

    fn export_event_handle(&self, ordinal: u32, event: u64) -> Result<Vec<u8>> {
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let _current = context.enter()?;
        let mut handle = super::abi::IpcHandle { bytes: [0; 64] };
        super::abi::check(
            unsafe { (context.api.event_export)(&mut handle, event as usize as super::abi::Handle) },
            "event export",
        )?;
        Ok(handle.bytes.to_vec())
    }

    fn import_event_handle(&self, ordinal: u32, handle: &[u8]) -> Result<u64> {
        let raw = super::abi::IpcHandle {
            bytes: handle.try_into().map_err(|_| DataFlowError::Invalid("device IPC event handle size".into()))?,
        };
        let context = super::Context::shared_for_kind(self.kind(), ordinal)?;
        let _current = context.enter()?;
        let mut event = std::ptr::null_mut();
        super::abi::check(unsafe { (context.api.event_import)(&mut event, raw) }, "event import")?;
        Ok(event as usize as u64)
    }

    fn record_stream_completion(&self, ordinal: u32, stream: u64) -> Result<Promise<Result<()>>> {
        let wait_future = super::completion::record_compute_wait_for_kind(self.kind(), ordinal, stream)?;
        let (resolver, pending) = omni_native_runtime::promise::promise();
        omni_native_runtime::task::Task::spawn_background(async move {
            resolver.resolve(wait_future.await);
        });
        Ok(pending)
    }

    fn prepare_direct_rdma(&self, _ordinal: u32, _address: u64, _bytes: usize) -> Result<bool> {
        Ok(false)
    }

    fn flush_remote_write_visibility(&self, _ordinal: u32) -> Result<()> {
        Err(DataFlowError::Invalid("device direct RDMA visibility API unavailable".into()))
    }

    fn transfer_engine_location(&self, ordinal: u32) -> String {
        self.kind().transfer_engine_location(ordinal)
    }

    fn current_ipc_peer_id(&self) -> Option<i32> {
        None
    }

    fn authorize_pool_descriptor_peer(
        &self,
        _descriptor: &super::DevicePoolDescriptor,
        _peer_id: Option<i32>,
    ) -> Result<()> {
        Ok(())
    }

    fn authorize_ipc_descriptor_peer(
        &self,
        _descriptor: &super::DeviceIpcDescriptor,
        _peer_id: Option<i32>,
    ) -> Result<()> {
        Ok(())
    }
}

pub struct CudaDeviceRuntime;

impl CudaDeviceRuntime {
    pub const CAPABILITIES: DeviceCapabilities = DeviceCapabilities {
        kind: DeviceKind::Cuda,
        ipc_handle_kind: DeviceIpcHandleKind::CudaFixed64,
        requires_ipc_peer_pid_auth: false,
        host_pin_registration: true,
        host_devicemap_ptr: true,
        peer_dma: true,
        async_stream_callback: true,
        direct_rdma: true,
        strided_copy_kernel: true,
        huge_page_align_bytes: 2 * 1024 * 1024,
    };
}

impl DeviceRuntime for CudaDeviceRuntime {
    fn kind(&self) -> DeviceKind {
        DeviceKind::Cuda
    }

    fn library_name(&self) -> &'static str {
        "libcuda.so.1"
    }

    fn probe_available(&self) -> bool {
        super::abi::Api::load().is_ok()
    }

    fn capabilities(&self, _ordinal: u32) -> Result<DeviceCapabilities> {
        Ok(Self::CAPABILITIES)
    }

    fn prepare_direct_rdma(&self, ordinal: u32, address: u64, _bytes: usize) -> Result<bool> {
        if !std::path::Path::new("/sys/module/nvidia_peermem").is_dir() {
            return Ok(false);
        }
        let context = super::Context::shared(ordinal)?;
        let Some(api) = context.api.direct_api() else {
            return Ok(false);
        };
        let _current = context.enter()?;
        let mut values = [0; 3];
        for (value, attribute) in values.iter_mut().zip([116, 118, 117]) {
            let code = unsafe { (api.attribute)(value, attribute, context.device) };
            if code == 1 || code == 801 {
                return Ok(false);
            }
            super::abi::check(code, "GPUDirect capability query")?;
        }
        if !(values[0] != 0 && (values[1] >= 200 || values[2] & 1 != 0)) {
            return Ok(false);
        }
        let enabled: u32 = 1;
        super::abi::check(
            unsafe { (api.sync_memops)((&enabled as *const u32).cast(), 6, address) },
            "GPUDirect synchronous memory ordering",
        )?;
        Ok(true)
    }

    fn flush_remote_write_visibility(&self, ordinal: u32) -> Result<()> {
        let context = super::Context::shared(ordinal)?;
        let api = context
            .api
            .direct_api()
            .ok_or_else(|| DataFlowError::Invalid("CUDA direct RDMA API unavailable".into()))?;
        let _current = context.enter()?;
        super::abi::check(unsafe { (api.flush)(0, 200) }, "GPUDirect remote write visibility")
    }
}

/// Resolve the shared runtime implementation for a configured accelerator family.
pub fn runtime_for(kind: DeviceKind) -> &'static dyn DeviceRuntime {
    static CUDA: OnceLock<CudaDeviceRuntime> = OnceLock::new();
    static NPU: OnceLock<super::npu::NpuDeviceRuntime> = OnceLock::new();
    match kind {
        DeviceKind::Cuda => CUDA.get_or_init(|| CudaDeviceRuntime),
        DeviceKind::Npu => NPU.get_or_init(super::npu::NpuDeviceRuntime::default),
    }
}

pub(super) fn load_driver_api(kind: DeviceKind) -> Result<super::abi::Api> {
    match kind {
        DeviceKind::Cuda => super::abi::Api::load(),
        DeviceKind::Npu => super::npu::load_api(),
    }
}

/// Select the active accelerator family available in the current process.
pub fn active_device_kind() -> DeviceKind {
    if runtime_for(DeviceKind::Cuda).probe_available() {
        DeviceKind::Cuda
    } else if runtime_for(DeviceKind::Npu).probe_available() {
        DeviceKind::Npu
    } else {
        DeviceKind::Cuda
    }
}

/// Return the backend-specific cross-process IPC peer identity when required.
pub(crate) fn current_ipc_peer_id() -> Option<i32> {
    runtime_for(active_device_kind()).current_ipc_peer_id()
}

/// Authorize a peer process to import an exported device pool descriptor.
pub(crate) fn authorize_device_pool_peer(
    descriptor: &super::DevicePoolDescriptor,
    peer_id: Option<i32>,
) -> Result<()> {
    runtime_for(descriptor.kind).authorize_pool_descriptor_peer(descriptor, peer_id)
}

/// Authorize a peer process to import an exported per-grant device IPC descriptor.
pub(crate) fn authorize_device_ipc_peer(
    descriptor: &super::DeviceIpcDescriptor,
    peer_id: Option<i32>,
) -> Result<()> {
    runtime_for(descriptor.kind).authorize_ipc_descriptor_peer(descriptor, peer_id)
}

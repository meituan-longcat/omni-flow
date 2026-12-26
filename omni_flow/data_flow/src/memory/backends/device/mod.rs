//! Device backing and owned DMA waves. Slot ownership stays in MemoryPools.
//! No ByteStorage implementation, device-wide synchronization, raw wire pointer,
//! producer-ready flag or implicit cross-device/peer fallback.
mod abi;
pub mod runtime;
pub mod npu;
mod on_demand;
mod event;
mod kernel;
mod staging;
mod ipc_mappings;
mod ipc_events;
mod pool_mapping;
mod registered;
mod external;
mod completion;
mod compute_copy;
pub(in crate::memory) mod batch_copy;
pub use compute_copy::{ComputeCopy,ComputeCopyLane};
pub use runtime::{CudaDeviceRuntime, DeviceCapabilities, DeviceIpcHandleKind, DeviceRuntime, runtime_for};
pub use npu::{ASCEND_ACL_LIBRARY, AscendAclSymbols, NpuDeviceRuntime};
pub(in crate::memory) use external::ExternalDeviceRead;
pub(in crate::memory) use registered::RegisteredDevice;
pub use pool_mapping::{DevicePoolDescriptor,ImportedDevicePool};
pub(in crate::memory) mod ipc;
pub use ipc::{DeviceIpcDescriptor, ImportedDeviceWrite, ImportedDeviceRead, RetainedDeviceMappings};
use staging::WavePool;
pub(in crate::memory) use staging::Wave;
pub(in crate::memory) use kernel::StridedDescriptor;
pub(in crate::memory) use event::ProducerEvent;
use abi::{check, Api, Handle};
use crate::types::{DataFlowError, Result};
use crate::memory::backend::Backing;
use std::{collections::HashMap, sync::{Arc, Mutex, OnceLock, Weak, atomic::{AtomicBool, Ordering}}};

struct Context {
    kind: crate::memory::DeviceKind,
    api: Arc<Api>,
    handle: Handle,
    ordinal: u32,
    device: i32,
    healthy: AtomicBool,
    pool_events: bool,
    cached_uuid: OnceLock<[u8; 16]>,
    completion_streams: Mutex<Vec<usize>>,
    pooled_local_events: Mutex<Vec<usize>>,
    pooled_exported_events: Mutex<Vec<(usize, abi::IpcHandle)>>,
}
// CUDA primary contexts can be used on multiple threads with scoped push/pop.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}
impl Context {
    // Imported grants share the process's primary CUDA context. Creating a
    // fresh wrapper for every page also repeats driver initialization, API
    // loading and primary-context retain/release in the forward hot path.
    // Weak entries preserve the previous release-on-last-user lifetime.
    fn shared(ordinal: u32) -> Result<Arc<Self>> {
        Self::shared_for_kind(crate::memory::DeviceKind::Cuda, ordinal)
    }
    fn shared_for_kind(kind: crate::memory::DeviceKind, ordinal: u32) -> Result<Arc<Self>> {
        static CONTEXTS: OnceLock<Mutex<HashMap<(crate::memory::DeviceKind, u32), Weak<Context>>>> = OnceLock::new();
        let mut contexts = CONTEXTS.get_or_init(|| Mutex::new(HashMap::new()))
            .lock().map_err(|_| DataFlowError::Quarantined("device context cache lock poisoned".into()))?;
        if let Some(context) = contexts.get(&(kind, ordinal)).and_then(Weak::upgrade) {
            return Ok(context);
        }
        let context = Self::new_with_kind_pooled(kind, Arc::new(runtime::load_driver_api(kind)?), ordinal, true)?;
        contexts.insert((kind, ordinal), Arc::downgrade(&context));
        Ok(context)
    }
    fn shared_auto(ordinal: u32) -> Result<Arc<Self>> {
        Self::shared_for_kind(runtime::active_device_kind(), ordinal)
    }
    fn new(api: Arc<Api>, ordinal: u32) -> Result<Arc<Self>> {
        Self::new_with_kind(crate::memory::DeviceKind::Cuda, api, ordinal)
    }
    fn new_with_kind(kind: crate::memory::DeviceKind, api: Arc<Api>, ordinal: u32) -> Result<Arc<Self>> {
        Self::new_with_kind_pooled(kind, api, ordinal, false)
    }
    fn new_with_kind_pooled(kind: crate::memory::DeviceKind, api: Arc<Api>, ordinal: u32, pool_events: bool) -> Result<Arc<Self>> {
        let index = i32::try_from(ordinal).map_err(|_| DataFlowError::Invalid("device ordinal".into()))?;
        let mut device = 0; let mut handle = std::ptr::null_mut();
        unsafe {
            check((api.init)(0), "init")?;
            check((api.device)(&mut device, index), "device")?;
            check((api.retain)(&mut handle, device), "primary retain")?;
        }
        Ok(Arc::new(Self {
            kind,
            api,
            handle,
            ordinal,
            device,
            healthy: AtomicBool::new(true),
            pool_events,
            cached_uuid: OnceLock::new(),
            completion_streams: Mutex::new(Vec::new()),
            pooled_local_events: Mutex::new(Vec::new()),
            pooled_exported_events: Mutex::new(Vec::new()),
        }))
    }
    fn device_kind(&self) -> crate::memory::DeviceKind {
        self.kind
    }
    fn pci_numa_node(&self) -> Option<i32> {
        const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: i32 = 33;
        const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: i32 = 34;
        const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: i32 = 50;
        let direct = self.api.direct_api()?;
        let mut domain = 0i32;
        let mut bus = 0i32;
        let mut dev = 0i32;
        unsafe {
            if (direct.attribute)(&mut domain, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, self.device) != 0 {
                domain = 0;
            }
            if (direct.attribute)(&mut bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, self.device) != 0 {
                return None;
            }
            if (direct.attribute)(&mut dev, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, self.device) != 0 {
                return None;
            }
        }
        let path = format!("/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{dev:02x}.0/numa_node");
        std::fs::read_to_string(path)
            .ok()
            .and_then(|raw| raw.trim().parse::<i32>().ok())
            .filter(|&node| node >= 0)
    }
    fn device_uuid(&self) -> Result<[u8; 16]> {
        if self.pool_events {
            if let Some(uuid_bytes) = self.cached_uuid.get() {
                return Ok(*uuid_bytes);
            }
        }
        let mut uuid = abi::Uuid { bytes: [0; 16] };
        {
            let _current = self.enter()?;
            check(unsafe { (self.api.uuid)(&mut uuid, self.device) }, "device UUID")?;
        }
        if self.pool_events {
            let _ = self.cached_uuid.set(uuid.bytes);
        }
        Ok(uuid.bytes)
    }
    fn take_local_event(&self) -> Result<Handle> {
        if self.pool_events {
            if let Ok(mut pool) = self.pooled_local_events.lock() {
                if let Some(event_handle) = pool.pop() {
                    return Ok(event_handle as Handle);
                }
            }
        }
        let mut handle = std::ptr::null_mut();
        {
            let _current = self.enter()?;
            check(unsafe { (self.api.event_create)(&mut handle, 6) }, "producer event create")?;
        }
        Ok(handle)
    }
    fn return_local_event(&self, event_handle: Handle) -> bool {
        const MAX_POOLED_LOCAL_EVENTS: usize = 64;
        if self.pool_events && self.healthy.load(Ordering::Acquire) {
            if let Ok(mut pool) = self.pooled_local_events.lock() {
                if pool.len() < MAX_POOLED_LOCAL_EVENTS {
                    pool.push(event_handle as usize);
                    return true;
                }
            }
        }
        false
    }
    fn take_exported_event(&self) -> Option<(Handle, abi::IpcHandle)> {
        if !self.pool_events {
            return None;
        }
        self.pooled_exported_events
            .lock()
            .ok()
            .and_then(|mut pool| pool.pop())
            .map(|(event_handle, ipc_handle)| (event_handle as Handle, ipc_handle))
    }
    fn return_exported_event(&self, event_handle: Handle, ipc_handle: abi::IpcHandle) -> bool {
        const MAX_POOLED_EXPORTED_EVENTS: usize = 64;
        if self.pool_events && self.healthy.load(Ordering::Acquire) {
            if let Ok(mut pool) = self.pooled_exported_events.lock() {
                if pool.len() < MAX_POOLED_EXPORTED_EVENTS {
                    pool.push((event_handle as usize, ipc_handle));
                    return true;
                }
            }
        }
        false
    }
    fn take_completion_stream(&self) -> Result<usize> {
        if let Ok(mut pool) = self.completion_streams.lock() {
            if let Some(stream) = pool.pop() {
                return Ok(stream);
            }
        }
        let mut completion = std::ptr::null_mut();
        {
            let _current = self.enter()?;
            check(unsafe { (self.api.stream)(&mut completion, 1) }, "completion-only stream create")?;
        }
        Ok(completion as usize)
    }
    fn return_completion_stream(&self, stream: usize) {
        const MAX_POOLED_COMPLETION_STREAMS: usize = 64;
        if self.healthy.load(Ordering::Acquire) {
            if let Ok(mut pool) = self.completion_streams.lock() {
                if pool.len() < MAX_POOLED_COMPLETION_STREAMS {
                    pool.push(stream);
                    return;
                }
            }
        }
        let result = (|| {
            let _current = self.enter()?;
            check(unsafe { (self.api.stream_free)(stream as Handle) }, "completion-only stream close")
        })();
        if result.is_err() {
            self.healthy.store(false, Ordering::Release);
        }
    }
    fn enter(&self) -> Result<Current<'_>> {
        if !self.healthy.load(Ordering::Acquire) { return Err(DataFlowError::Quarantined("CUDA context".into())); }
        check(unsafe { (self.api.push)(self.handle) }, "context push")?;
        Ok(Current(self))
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        if self.healthy.load(Ordering::Acquire) {
            let streams = self.completion_streams.get_mut().map(std::mem::take).unwrap_or_default();
            let local_events = self.pooled_local_events.get_mut().map(std::mem::take).unwrap_or_default();
            let exported_events = self.pooled_exported_events.get_mut().map(std::mem::take).unwrap_or_default();
            if !streams.is_empty() || !local_events.is_empty() || !exported_events.is_empty() {
                let result = (|| {
                    let _current = self.enter()?;
                    for stream in streams {
                        check(unsafe { (self.api.stream_free)(stream as Handle) }, "completion-only stream close")?;
                    }
                    for event_handle in local_events {
                        check(unsafe { (self.api.event_free)(event_handle as Handle) }, "pooled event close")?;
                    }
                    for (event_handle, _) in exported_events {
                        check(unsafe { (self.api.event_free)(event_handle as Handle) }, "pooled exported event close")?;
                    }
                    Ok::<_, DataFlowError>(())
                })();
                if result.is_err() {
                    self.healthy.store(false, Ordering::Release);
                }
            }
        }
        if !self.healthy.load(Ordering::Acquire) || unsafe { (self.api.release)(self.device) } != 0 {
            // Never reset the primary context shared with a model runtime.
            std::mem::forget(self.api.clone());
        }
    }
}
struct Current<'a>(&'a Context);
impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut popped = std::ptr::null_mut();
        if unsafe { (self.0.api.pop)(&mut popped) } != 0 || popped != self.0.handle {
            self.0.healthy.store(false, Ordering::Release);
        }
    }
}

/// Return the Linux NUMA node of a local GPU ordinal by resolving its CUDA PCI
/// BDF (`domain:bus:device.0`) against sysfs. Cached per ordinal; returns `None`
/// on non-Linux or driverless environments.
pub(crate) fn device_numa_node(ordinal: u32) -> Option<i32> {
    static CACHE: OnceLock<Mutex<HashMap<u32, Option<i32>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&cached) = guard.get(&ordinal) {
            return cached;
        }
    }
    let resolved = Context::shared_auto(ordinal)
        .ok()
        .and_then(|ctx| ctx.pci_numa_node());
    if let Ok(mut guard) = cache.lock() {
        guard.insert(ordinal, resolved);
    }
    resolved
}

/// Return whether `dst_ordinal` has direct GPU P2P access to `src_ordinal`.
/// Cached per `(dst_ordinal, src_ordinal)`; returns `false` on non-P2P PCIe
/// topologies or environments without peer-access APIs.
pub(crate) fn device_can_access_peer(dst_ordinal: u32, src_ordinal: u32) -> bool {
    if dst_ordinal == src_ordinal {
        return true;
    }
    static CACHE: OnceLock<Mutex<HashMap<(u32, u32), bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&cached) = guard.get(&(dst_ordinal, src_ordinal)) {
            return cached;
        }
    }
    let resolved = (|| -> Option<bool> {
        let dst = Context::shared_auto(dst_ordinal).ok()?;
        let src = Context::shared_auto(src_ordinal).ok()?;
        let api = dst.api.strided_peer_api()?;
        let can_peer = api.can_access_peer?;
        let mut can = 0i32;
        let ok = unsafe { can_peer(&mut can, dst.device, src.device) == 0 && can != 0 };
        Some(ok)
    })()
    .unwrap_or(false);
    if let Ok(mut guard) = cache.lock() {
        guard.insert((dst_ordinal, src_ordinal), resolved);
    }
    resolved
}

pub(in crate::memory) struct Device { context: Arc<Context>, address: u64, page_bytes: usize, waves: Arc<WavePool>, strided_waves: parking_lot::Mutex<Option<Arc<WavePool>>>, direct:Option<(abi::DirectApi,bool)>, on_demand:Option<on_demand::Segments> }
impl Device {
    #[allow(dead_code)]
    pub fn new(ordinal: u32, slots: usize, page_bytes: usize) -> Result<Self> {
        Self::new_with_kind(crate::memory::DeviceKind::Cuda, ordinal, slots, page_bytes)
    }
    pub fn new_with_kind(kind: crate::memory::DeviceKind, ordinal: u32, slots: usize, page_bytes: usize) -> Result<Self> {
        Self::create(Context::shared_for_kind(kind, ordinal)?, slots, page_bytes)
    }
    pub fn kind(&self) -> crate::memory::DeviceKind { self.context.device_kind() }
    pub fn set_events(&mut self, events: Arc<crate::memory::CapacityEvents>) { self.waves.set_events(events); }
    fn create(context: Arc<Context>, slots: usize, page_bytes: usize) -> Result<Self> {
        let bytes = slots.checked_mul(page_bytes).filter(|n| *n > 0)
            .ok_or_else(|| DataFlowError::Invalid("CUDA arena size".into()))?;
        let waves = WavePool::shared_for_context(context.clone(), DEVICE_WAVE_LANES, crate::memory::pool::device_staging_bytes(), 0)?;
        let mut address = 0;
        { let _current = context.enter()?;
            check(unsafe { (context.api.allocate)(&mut address, bytes) }, "arena allocation")?; }
        Ok(Self { context, address, page_bytes, waves, strided_waves: parking_lot::Mutex::new(None), direct:None, on_demand:None })
    }
    pub fn ordinal(&self) -> u32 { self.context.ordinal }
    pub(in crate::memory) fn context_handle(&self) -> Handle { self.context.handle }
    // Only the common pool's validated pin may choose slot/range.
    pub fn address(&self, slot: usize, offset: usize) -> u64 {
        if let Some(segments)=&self.on_demand {return segments.address(slot, offset, self.page_bytes);}
        self.address + (slot * self.page_bytes + offset) as u64
    }
    pub fn address_at_byte(&self, byte_offset: usize, offset: usize) -> u64 {
        debug_assert!(self.on_demand.is_none());
        self.address + (byte_offset + offset) as u64
    }
    pub fn wave(&self, staging_bytes: usize) -> Result<Wave> { self.waves.checkout(staging_bytes) }
    /// Execute zero-staging direct Host <-> Device copies on a dedicated lane
    /// (works uniformly on both CUDA GPU and Ascend NPU).
    pub(in crate::memory) async fn execute_direct_host_copies_async(&self, copies: &[Copy]) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let mut wave = self.waves.checkout(0)?;
        wave.execute_async(copies).await
    }
    pub fn producer_event(&self) -> Result<ProducerEvent> { ProducerEvent::new(self.context.clone()) }
    pub fn ipc_view(&self, slot: usize) -> Result<ipc::IpcView> {
        if let Some(segments)=&self.on_demand {return segments.ipc_view(self, slot);}
        let _current = self.context.enter()?;
        let mut handle = abi::IpcHandle {bytes: [0; 64]};
        check(unsafe {(self.context.api.memory_export)(&mut handle, self.address)}, "memory export")?;
        Ok(ipc::IpcView {handle: handle.bytes.to_vec(), offset: slot * self.page_bytes, bytes: self.page_bytes})
    }
    pub fn ipc_view_at_byte(&self, byte_offset: usize, bytes: usize) -> Result<ipc::IpcView> {
        if self.on_demand.is_some() {
            return Err(DataFlowError::Invalid("byte-offset IPC unsupported for on-demand device".into()));
        }
        let _current = self.context.enter()?;
        let mut handle = abi::IpcHandle {bytes: [0; 64]};
        check(unsafe {(self.context.api.memory_export)(&mut handle, self.address)}, "memory export")?;
        Ok(ipc::IpcView {handle: handle.bytes.to_vec(), offset: byte_offset, bytes})
    }
}

/// Owns a portable `cuMemHostRegister_v2` pin over an existing host mapping.
/// Must be retired/dropped before the underlying mapping is unmapped.
pub(in crate::memory) struct CudaHostPin {
    context: Arc<Context>,
    api: abi::HostRegisterApi,
    address: usize,
    device_ptr: Option<u64>,
}
unsafe impl Send for CudaHostPin {}
unsafe impl Sync for CudaHostPin {}
impl CudaHostPin {
    pub(in crate::memory) fn try_register(ordinal: u32, address: usize, bytes: usize) -> Option<Self> {
        Self::try_register_for_kind(runtime::active_device_kind(), ordinal, address, bytes)
    }
    pub(in crate::memory) fn try_register_for_kind(
        kind: crate::memory::DeviceKind,
        ordinal: u32,
        address: usize,
        bytes: usize,
    ) -> Option<Self> {
        if address == 0 || bytes == 0 { return None; }
        let context = match Context::shared_for_kind(kind, ordinal) {
            Ok(c) => c,
            Err(err) => {
                if crate::util::ttft_diagnostics_enabled() {
                    eprintln!("[ttft.v2.cuda.host_pin] ordinal={ordinal} bytes={bytes} context_err={err}");
                }
                return None;
            }
        };
        let Some(api) = context.api.host_register_api() else {
            if crate::util::ttft_diagnostics_enabled() {
                eprintln!("[ttft.v2.cuda.host_pin] ordinal={ordinal} bytes={bytes} api_missing");
            }
            return None;
        };
        let mut device_ptr = None;
        {
            let _current = match context.enter() {
                Ok(c) => c,
                Err(err) => {
                    if crate::util::ttft_diagnostics_enabled() {
                        eprintln!("[ttft.v2.cuda.host_pin] ordinal={ordinal} bytes={bytes} enter_err={err}");
                    }
                    return None;
                }
            };
            const CU_MEMHOSTREGISTER_PORTABLE: u32 = 1;
            const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 2;
            let rc_mapped = unsafe {
                (api.register)(address as Handle, bytes, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP)
            };
            if rc_mapped == 0 {
                if let Some(peer_api) = context.api.strided_peer_api() {
                    let mut dev = 0u64;
                    if unsafe { (peer_api.host_device_ptr)(&mut dev, address as Handle, 0) } == 0 && dev != 0 {
                        device_ptr = Some(dev);
                    }
                }
            } else {
                let rc = unsafe { (api.register)(address as Handle, bytes, CU_MEMHOSTREGISTER_PORTABLE) };
                if rc != 0 {
                    if crate::util::ttft_diagnostics_enabled() {
                        eprintln!("[ttft.v2.cuda.host_pin] ordinal={ordinal} bytes={bytes} register_rc={rc} mapped_rc={rc_mapped}");
                    }
                    return None;
                }
            }
        }
        if crate::util::ttft_diagnostics_enabled() {
            eprintln!("[ttft.v2.cuda.host_pin] ordinal={ordinal} bytes={bytes} devicemap={} ok", device_ptr.is_some());
        }
        Some(Self { context, api, address, device_ptr })
    }
    pub(in crate::memory) fn device_ptr(&self) -> Option<u64> { self.device_ptr }
    pub(in crate::memory) fn retire(&mut self) -> Result<()> {
        if self.address == 0 { return Ok(()); }
        let address = self.address;
        let result = (|| -> Result<()> {
            let _current = self.context.enter()?;
            check(unsafe { (self.api.unregister)(address as Handle) }, "host unregister")
        })();
        self.address = 0;
        if let Err(error) = result {
            self.context.healthy.store(false, Ordering::Release);
            return Err(DataFlowError::Quarantined(error.to_string()));
        }
        Ok(())
    }
}
impl Drop for CudaHostPin {
    fn drop(&mut self) {
        if self.address == 0 { return; }
        let address = self.address;
        self.address = 0;
        let released = self.context.healthy.load(Ordering::Acquire)
            && self.context.enter().is_ok_and(|_current| unsafe { (self.api.unregister)(address as Handle) } == 0);
        if !released {
            self.context.healthy.store(false, Ordering::Release);
            std::mem::forget(self.context.clone());
        }
    }
}

impl Device {
    pub(in crate::memory) fn strided_kernel_available(&self) -> bool {
        kernel::strided_available() && self.context.api.strided_peer_api().is_some()
    }

    pub(in crate::memory) fn ensure_peer_access(&self, peer: &Device) -> bool {
        if self.ordinal() == peer.ordinal() { return true; }
        let Some(api) = self.context.api.strided_peer_api() else { return false; };
        let (Some(can_peer), Some(enable_peer)) = (api.can_access_peer, api.enable_peer_access) else { return false; };
        static PEER_CACHE: OnceLock<Mutex<HashMap<(u32, u32), bool>>> = OnceLock::new();
        let cache = PEER_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(&allowed) = guard.get(&(self.ordinal(), peer.ordinal())) {
                return allowed;
            }
        }
        let mut can = 0i32;
        let ok = unsafe { can_peer(&mut can, self.context.device, peer.context.device) == 0 && can != 0 } && {
            match self.context.enter() {
                Ok(_cur) => {
                    let rc = unsafe { enable_peer(peer.context.handle, 0) };
                    rc == 0 || rc == 704
                }
                Err(_) => false,
            }
        };
        if let Ok(mut guard) = cache.lock() {
            guard.insert((self.ordinal(), peer.ordinal()), ok);
        }
        ok
    }

    fn strided_wave_pool(&self) -> Result<Arc<WavePool>> {
        if let Some(pool) = self.strided_waves.lock().as_ref() {
            return Ok(Arc::clone(pool));
        }
        let pool = WavePool::shared_for_context(self.context.clone(), 16, crate::memory::pool::STAGING_BYTES, 3)?;
        let mut slot = self.strided_waves.lock();
        Ok(Arc::clone(slot.get_or_insert(pool)))
    }

    fn checkout_strided_bounded(&self, pool: &Arc<WavePool>, bytes: usize, timeout: std::time::Duration) -> Result<Wave> {
        let deadline = std::time::Instant::now() + timeout;
        let mut spins: u32 = 0;
        loop {
            if !self.healthy() {
                return Err(DataFlowError::Quarantined("device context unhealthy during strided wave checkout".into()));
            }
            match pool.checkout(bytes) {
                Ok(w) => return Ok(w),
                Err(DataFlowError::DeviceCapacity(ticket)) => {
                    if std::time::Instant::now() >= deadline {
                        return Err(DataFlowError::DeviceCapacity(ticket));
                    }
                    spins = spins.saturating_add(1);
                    if spins <= 16 {
                        std::thread::yield_now();
                    } else {
                        let backoff_us = (50u64 << (spins - 16).min(4)).min(500);
                        std::thread::sleep(std::time::Duration::from_micros(backoff_us));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Execute arbitrary batched 2D strided Device->Device (or Peer-accessible Device->Device)
    /// copies in a single GPU kernel launch per chunk of descriptors.
    pub(in crate::memory) fn execute_strided_device(&self, descriptors: &[StridedDescriptor]) -> Result<bool> {
        if descriptors.is_empty() { return Ok(true); }
        let Some(api) = self.context.api.strided_peer_api() else { return Ok(false); };
        if !kernel::strided_available() { return Ok(false); }
        let pool = self.strided_wave_pool()?;
        let mut wave = self.checkout_strided_bounded(&pool, crate::memory::pool::STAGING_BYTES, std::time::Duration::from_secs(30))?;
        let desc_size = std::mem::size_of::<StridedDescriptor>();
        let max_per_launch = (crate::memory::pool::STAGING_BYTES / desc_size).max(1);
        let mut dev_ptr = 0u64;
        {
            let _current = self.context.enter()?;
            check(unsafe { (api.host_device_ptr)(&mut dev_ptr, wave.staging, 0) }, "strided descriptor device ptr")?;
        }
        for chunk in descriptors.chunks(max_per_launch) {
            let bytes = chunk.len() * desc_size;
            unsafe {
                std::ptr::copy_nonoverlapping(chunk.as_ptr().cast::<u8>(), wave.staging().as_mut_ptr(), bytes);
            }
            let submission = {
                let _current = self.context.enter()?;
                wave.pending = true;
                match kernel::submit_strided(dev_ptr, chunk.len(), wave.stream) {
                    Some(status) => check(status, "strided copy kernel launch"),
                    None => { wave.pending = false; return Ok(false); }
                }
            };
            let fence = {
                let _current = self.context.enter()?;
                check(unsafe { (self.context.api.synchronize)(wave.stream) }, "strided copy stream fence")
            };
            if let Err(error) = fence { return Err(DataFlowError::Quarantined(error.to_string())); }
            wave.pending = false;
            if !self.context.healthy.load(Ordering::Acquire) {
                return Err(DataFlowError::Quarantined("CUDA context restore".into()));
            }
            submission?;
        }
        Ok(true)
    }

    pub(in crate::memory) fn checkout_strided_wave(&self) -> Result<(Wave, u64)> {
        let api = self.context.api.strided_peer_api()
            .ok_or_else(|| DataFlowError::Invalid("strided host device ptr API unavailable".into()))?;
        let pool = self.strided_wave_pool()?;
        let wave = self.checkout_strided_bounded(&pool, crate::memory::pool::STAGING_BYTES, std::time::Duration::from_secs(30))?;
        let mut dev_ptr = 0u64;
        {
            let _current = self.context.enter()?;
            check(unsafe { (api.host_device_ptr)(&mut dev_ptr, wave.staging, 0) }, "strided wave device ptr")?;
        }
        Ok((wave, dev_ptr))
    }

    pub(in crate::memory) fn launch_strided_in_wave(&self, wave: &mut Wave, dev_base: u64, descriptors: &[StridedDescriptor]) -> Result<()> {
        if descriptors.is_empty() { return Ok(()); }
        let desc_bytes = descriptors.len() * std::mem::size_of::<StridedDescriptor>();
        if desc_bytes > wave.bytes {
            return Err(DataFlowError::Invalid("strided descriptor table exceeds wave".into()));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(descriptors.as_ptr().cast::<u8>(), wave.staging().as_mut_ptr(), desc_bytes);
        }
        let submission = {
            let _current = self.context.enter()?;
            wave.pending = true;
            match kernel::submit_strided(dev_base, descriptors.len(), wave.stream) {
                Some(status) => check(status, "strided staged kernel launch"),
                None => { wave.pending = false; return Err(DataFlowError::Invalid("strided kernel unavailable".into())); }
            }
        };
        let fence = {
            let _current = self.context.enter()?;
            check(unsafe { (self.context.api.synchronize)(wave.stream) }, "strided staged stream fence")
        };
        if let Err(error) = fence { return Err(DataFlowError::Quarantined(error.to_string())); }
        wave.pending = false;
        if !self.context.healthy.load(Ordering::Acquire) {
            return Err(DataFlowError::Quarantined("CUDA context restore".into()));
        }
        submission
    }

    pub(in crate::memory) fn execute_peer_copies(&self, copies: &[Copy]) -> Result<()> {
        if copies.is_empty() { return Ok(()); }
        let pool = self.strided_wave_pool()?;
        let mut wave = self.checkout_strided_bounded(&pool, 0, std::time::Duration::from_secs(30))?;
        wave.execute(copies)
    }
}

impl Backing for Device {
    fn retire(&mut self)->Result<()> {
        if !self.healthy() {return Err(DataFlowError::Quarantined("Device teardown".into()));}
        if let Some(segments)=&self.on_demand {segments.retire(self)?;}
        if self.address==0 {return Ok(());}
        let current=self.context.enter()?;
        if unsafe {(self.context.api.free)(self.address)}!=0 {
            self.context.healthy.store(false,Ordering::Release);
            return Err(DataFlowError::Quarantined("CUDA backing free unconfirmed".into()));
        }
        self.address=0;drop(current);
        if !self.healthy() {return Err(DataFlowError::Quarantined("Device teardown context restore".into()));}
        Ok(())
    }
    fn healthy(&self) -> bool { self.context.healthy.load(Ordering::Acquire) }
    fn device_io(&self) -> Option<&Device> { Some(self) }
}
impl Drop for Device {
    fn drop(&mut self) {
        if self.on_demand.is_some() {
            if self.retire().is_err() {std::mem::forget(self.context.clone());}
            return;
        }
        if self.address==0 {return;}
        if !self.context.healthy.load(Ordering::Acquire) {std::mem::forget(self.context.clone());return;}
        let freed = self.context.enter().is_ok_and(|_current|
            unsafe { (self.context.api.free)(self.address) } == 0);
        if !freed { std::mem::forget(self.context.clone()); }
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::memory) enum Copy {
    Upload { target: u64, staging: usize, bytes: usize },
    Download { source: u64, staging: usize, bytes: usize },
    DirectUpload { target: u64, host: usize, bytes: usize },
    DirectDownload { source: u64, host: usize, bytes: usize },
    Device { source: u64, target: u64, bytes: usize },
    Peer { source: u64, source_context: usize, target: u64, bytes: usize },
}
/// Owns pinned staging and nonblocking stream until a real completion fence.
/// If submission/synchronize is uncertain, Drop retains both AND the context.
pub(in crate::memory) struct NativeWave {
    context: Arc<Context>, stream: Handle, staging: Handle, bytes: usize, pending: bool,
    staging_mmap_bytes: usize,
    observation:Option<crate::diagnostics::Identity>,
}
unsafe impl Send for NativeWave {}

const OS_STAGING_PAGE_ALIGN: usize = 4096;
const OS_STAGING_HUGEPAGE_THRESHOLD: usize = 2 * 1024 * 1024;

fn allocate_os_aligned_staging(bytes: usize) -> Option<(Handle, usize)> {
    let aligned = bytes.checked_add(OS_STAGING_PAGE_ALIGN - 1)? & !(OS_STAGING_PAGE_ALIGN - 1);
    if aligned == 0 {
        return None;
    }
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            aligned,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        return None;
    }
    if aligned >= OS_STAGING_HUGEPAGE_THRESHOLD {
        let _ = unsafe { libc::madvise(ptr, aligned, libc::MADV_HUGEPAGE) };
    }
    // Prefault every OS page once before registering with GPU/NPU so later
    // O_DIRECT + DMA touches incur zero minor page faults.
    unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, aligned); }
    Some((ptr, aligned))
}

impl NativeWave {
    fn new(context: Arc<Context>, bytes: usize) -> Result<Self> {
        Self::new_flags(context,bytes,0)
    }
    fn new_flags(context: Arc<Context>, bytes: usize, flags:u32) -> Result<Self> {
        Self::new_flags_observed(context,bytes,flags,None)
    }
    fn new_flags_observed(context:Arc<Context>,bytes:usize,flags:u32,observation:Option<crate::diagnostics::Identity>)->Result<Self> {
        use crate::diagnostics::Timer;
        let id=observation.unwrap_or_default();
        let mut result = Self { context, stream: std::ptr::null_mut(), staging: std::ptr::null_mut(), bytes, pending: false, staging_mmap_bytes: 0, observation };
        { let _current = result.context.enter()?;
            // These synchronous driver scopes capture CPU and wall separately;
            // they contain no await and are not reported as pure GPU work.
            let diagnostic=Timer::sync(id.request,id.operation,"wave.stream_create");
            let created=check(unsafe { (result.context.api.stream)(&mut result.stream, 1) }, "stream create");
            diagnostic.finish(created.is_ok());created?;
            if bytes > 0 {
                let diagnostic=Timer::sync(id.request,id.operation,"wave.host_allocate").with_work_bytes(bytes);
                let mut os_registered = false;
                // On Ascend NPU, prefer OS-aligned anonymous pages +
                // aclrtHostRegister so staging buffers avoid VM_PFNMAP
                // attributes that break Linux O_DIRECT / io_uring direct I/O.
                // On CUDA GPU, `cuMemHostRegister_v2` / `cuMemHostUnregister`
                // synchronize all pending work on the context and can deadlock
                // blocked stream callbacks (`cuLaunchHostFunc`), so CUDA waves
                // keep `cuMemHostAlloc` (`host_allocate`).
                if flags == 0 && result.context.device_kind() == crate::memory::DeviceKind::Npu {
                    if let Some(reg_api) = result.context.api.host_register_api() {
                        if let Some((ptr, mmap_bytes)) = allocate_os_aligned_staging(bytes) {
                            const CU_MEMHOSTREGISTER_PORTABLE: u32 = 1;
                            let rc = unsafe { (reg_api.register)(ptr, mmap_bytes, CU_MEMHOSTREGISTER_PORTABLE) };
                            if rc == 0 {
                                result.staging = ptr;
                                result.staging_mmap_bytes = mmap_bytes;
                                os_registered = true;
                            } else {
                                unsafe { libc::munmap(ptr, mmap_bytes); }
                            }
                        }
                    }
                }
                if os_registered {
                    diagnostic.finish(true);
                } else {
                    let allocated=check(unsafe { (result.context.api.host_allocate)(&mut result.staging, bytes, flags) }, "pinned staging");
                    diagnostic.finish(allocated.is_ok());allocated?;
                    let diagnostic=Timer::sync(id.request,id.operation,"wave.initial_zero").with_work_bytes(bytes);
                    unsafe { std::ptr::write_bytes(result.staging.cast::<u8>(), 0, bytes); }
                    diagnostic.finish(true);
                }
            }
        }
        Ok(result)
    }
    pub fn staging(&mut self) -> &mut [u8] {
        assert!(!self.pending, "staging is owned by outstanding DMA");
        if self.bytes == 0 { return &mut []; }
        unsafe { std::slice::from_raw_parts_mut(self.staging.cast(), self.bytes) }
    }
    pub(in crate::memory) fn staging_ptr_mut(&self) -> *mut u8 {
        assert!(!self.pending, "staging is owned by outstanding DMA");
        self.staging.cast()
    }
    pub(in crate::memory) fn staging_bytes(&self) -> usize {
        self.bytes
    }
    pub(in crate::memory) fn device_kind(&self) -> crate::memory::DeviceKind {
        self.context.device_kind()
    }
    fn submit(&mut self, copies: &[Copy]) -> Result<()> {
        self.submit_on_stream(copies,self.stream)
    }
    fn submit_on_stream(&mut self, copies: &[Copy], stream:Handle) -> Result<()> {
        if self.pending { return Err(DataFlowError::Quarantined("CUDA wave has an unresolved fence".into())); }
        self.append_on_stream(copies,stream)
    }
    // Only the compute batch lane calls this while pending. It retains every
    // stream fence and proves staging ranges disjoint before each append.
    fn append_on_stream(&mut self, copies: &[Copy], stream:Handle) -> Result<()> {
        for copy in copies {
            let (offset, bytes) = match copy {
                Copy::Upload { staging, bytes, .. } | Copy::Download { staging, bytes, .. } => (*staging, *bytes),
                Copy::DirectUpload { .. } | Copy::DirectDownload { .. } | Copy::Device { .. } | Copy::Peer { .. } => continue,
            };
            if offset.checked_add(bytes).is_none_or(|end| end > self.bytes) {
                return Err(DataFlowError::Invalid("CUDA staging range".into()));
            }
        }
        let current = self.context.enter()?;
        self.pending = true; // arm BEFORE the first possible driver access
        let mut submission = Ok(());
        let batched=kernel::submit_batch(copies,self.staging,stream);
        if let Some(status)=batched {submission=check(status,"shared CUDA memcpy batch");}
        if batched.is_none() {for copy in copies {
            let result = unsafe { match *copy {
                Copy::Upload { target, staging, bytes } => (self.context.api.h2d)(target, self.staging.cast::<u8>().add(staging).cast(), bytes, stream),
                Copy::Download { source, staging, bytes } => (self.context.api.d2h)(self.staging.cast::<u8>().add(staging).cast(), source, bytes, stream),
                Copy::DirectUpload { target, host, bytes } => (self.context.api.h2d)(target, host as *const std::ffi::c_void, bytes, stream),
                Copy::DirectDownload { source, host, bytes } => (self.context.api.d2h)(host as Handle, source, bytes, stream),
                Copy::Device { source, target, bytes } => (self.context.api.d2d)(target, source, bytes, stream),
                Copy::Peer { source, source_context, target, bytes } =>
                    (self.context.api.peer)(target, self.context.handle, source, source_context as Handle, bytes, stream),
            }};
            if let Err(error) = check(result, "batch submit") { submission = Err(error); break; }
        }}
        drop(current);
        submission
    }
    pub fn execute(&mut self, copies: &[Copy]) -> Result<()> {
        if self.pending {return Err(DataFlowError::Quarantined("CUDA wave has an unresolved fence".into()));}
        let submission=self.submit(copies);
        if !self.pending {return submission;}
        let current=self.context.enter()?;
        // Even a partial submit error must drain previously accepted copies.
        let fence = check(unsafe { (self.context.api.synchronize)(self.stream) }, "stream fence");
        drop(current);
        if let Err(error) = fence { return Err(DataFlowError::Quarantined(error.to_string())); }
        self.pending = false;
        if !self.context.healthy.load(Ordering::Acquire) { return Err(DataFlowError::Quarantined("CUDA context restore".into())); }
        submission
    }
    /// Same DMA/quarantine owner, with nonblocking completion observation.
    pub async fn execute_async(&mut self,copies:&[Copy])->Result<()> {
        if self.pending {return Err(DataFlowError::Quarantined("CUDA wave has an unresolved fence".into()));}
        let submission=self.submit(copies);
        if !self.pending {return submission;}
        completion::wait(self.context.clone(),self.stream as usize).await?;
        self.pending=false;
        submission
    }
}
impl Drop for NativeWave {
    fn drop(&mut self) {
        let id=self.observation.unwrap_or_default();
        let diagnostic=crate::diagnostics::Timer::sync(id.request,id.operation,"wave.retire").with_work_bytes(self.bytes);
        if self.pending { diagnostic.finish(false);std::mem::forget(self.context.clone()); return; }
        let released = self.context.enter().is_ok_and(|_current| unsafe {
            let stream = self.stream.is_null() || (self.context.api.stream_free)(self.stream) == 0;
            let staging = if self.staging.is_null() {
                true
            } else if self.staging_mmap_bytes > 0 {
                let unreg = self
                    .context
                    .api
                    .host_register_api()
                    .is_some_and(|reg_api| (reg_api.unregister)(self.staging) == 0);
                if unreg {
                    libc::munmap(self.staging, self.staging_mmap_bytes) == 0
                } else {
                    false
                }
            } else {
                (self.context.api.host_free)(self.staging) == 0
            };
            stream && staging
        });
        diagnostic.finish(released);
        if !released { std::mem::forget(self.context.clone()); }
    }
}

#[cfg(test)]
pub(in crate::memory) mod tests;
#[cfg(test)]
pub(in crate::memory) use abi::faults;

pub use completion::{ComputeStreamProof,ComputeDependency,prepare_compute_dependency,record_compute_stream,record_compute_wait,wait_compute_stream,enqueue_device_to_device_copies};
pub(in crate::memory) const DEVICE_WAVE_LANES: usize = 16;

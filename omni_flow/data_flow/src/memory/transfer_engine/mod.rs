//! Native Mooncake public-C-API integration. This low-level layer owns registered
//! host buffers and never calls Python. Peer reads remain unsafe until the caller
//! supplies a distributed lifetime/identity lease; a raw address is not a lease.
mod abi;
pub mod transport;
mod read;
mod buffer;
pub use read::{NativeRead, TargetReadSpan};
pub use buffer::{NativeBuffer, ReadExport};
pub(crate) use buffer::{DeviceMemory, NativePin};
use crate::{memory::Completion, types::{DataFlowError, Result}};
use parking_lot::Mutex;
use std::{ffi::{c_void, CString}, path::Path, sync::{Arc, OnceLock, atomic::{AtomicBool, AtomicUsize, Ordering}},
    thread, time::{Duration, Instant}};

fn parse_online_numa_nodes(spec: &str) -> Vec<u32> {
    let mut nodes = Vec::new();
    for part in spec.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start_s, end_s)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (start_s.trim().parse::<u32>(), end_s.trim().parse::<u32>()) {
                if start <= end && end.saturating_sub(start) < 256 {
                    for node in start..=end {
                        if !nodes.contains(&node) {
                            nodes.push(node);
                        }
                    }
                }
            }
        } else if let Ok(node) = part.parse::<u32>() {
            if !nodes.contains(&node) {
                nodes.push(node);
            }
        }
    }
    if nodes.is_empty() {
        nodes.push(0);
    }
    nodes
}

fn online_numa_nodes() -> &'static [u32] {
    static NODES: OnceLock<Vec<u32>> = OnceLock::new();
    NODES.get_or_init(|| {
        std::fs::read_to_string("/sys/devices/system/node/online")
            .map(|raw| parse_online_numa_nodes(&raw))
            .unwrap_or_else(|_| vec![0])
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Protocol { Tcp, Rdma }

struct Inner {
    api: abi::Api, handle: *mut c_void, calls: Mutex<()>, poisoned: AtomicBool,
    endpoint: String, protocol:Protocol,
    segments: Mutex<std::collections::HashMap<String, i32>>,
    host_numa_cursor: AtomicUsize,
}
// All calls into the C API are serialized by calls, not entire transfers.
// Buffer guards separately exclude overlapping local memory operations.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}
impl Drop for Inner {
    fn drop(&mut self) { unsafe { (self.api.destroy)(self.handle); } }
}

#[derive(Clone)]
pub struct NativeEngine { inner: Arc<Inner> }
#[derive(Clone, Copy, Debug)]
pub struct ReadSpan { pub local_offset: usize, pub remote_address: u64, pub bytes: usize }

fn text(value: &str) -> Result<CString> {
    if value.is_empty() || value.len() > 4096 { return Err(DataFlowError::Invalid("invalid native engine string".into())); }
    CString::new(value).map_err(|_| DataFlowError::Invalid("NUL in native engine string".into()))
}
fn retain_engine(engine: &Arc<Inner>) { std::mem::forget(engine.clone()); }

impl NativeEngine {
    /// The administrator-provided library must implement Mooncake v0.3.14's
    /// public C ABI. Uses P2P metadata, independently of authoritative Redis.
    pub fn new(library: &Path, host: &str, port: u16, protocol: Protocol) -> Result<Self> {
        if matches!(protocol, Protocol::Rdma) && std::env::var_os("MC_FORCE_TCP").is_some() {
            return Err(DataFlowError::Invalid("RDMA configuration conflicts with MC_FORCE_TCP".into()));
        }
        let api = abi::Api::load(library)?;
        api.validate_contracts()?;
        let host = text(host)?;
        let metadata = text("P2PHANDSHAKE")?;
        let name = text(&format!("{}:{port}", host.to_string_lossy()))?;
        // TCP tests must not silently exercise an auto-discovered RDMA path.
        // RDMA needs topology discovery; explicit install below must succeed.
        let discover = i32::from(matches!(protocol, Protocol::Rdma));
        let handle = unsafe { (api.create)(metadata.as_ptr(), name.as_ptr(), host.as_ptr(), port as u64, discover) };
        if handle.is_null() { return Err(DataFlowError::Transfer("createTransferEngine failed".into())); }
        let mut inner = Inner { api, handle, calls: Mutex::new(()), poisoned: AtomicBool::new(false), endpoint: String::new(), protocol, segments: Mutex::default(), host_numa_cursor: AtomicUsize::new(0) };
        let protocol = text(match protocol { Protocol::Tcp => "tcp", Protocol::Rdma => "rdma" })?;
        if unsafe { (inner.api.install)(handle, protocol.as_ptr(), std::ptr::null_mut()) }.is_null() {
            return Err(DataFlowError::Transfer("installTransport failed".into()));
        }
        // Upstream strncpy does not guarantee NUL termination on truncation.
        let mut endpoint = [0u8; 4096];
        let code = unsafe { (inner.api.endpoint)(handle, endpoint.as_mut_ptr().cast(), endpoint.len()) };
        let end = endpoint.iter().position(|b| *b == 0).filter(|end| *end > 0);
        if code != 0 || end.is_none() { return Err(DataFlowError::Transfer("invalid native endpoint".into())); }
        inner.endpoint = String::from_utf8(endpoint[..end.unwrap()].to_vec())
            .map_err(|_| DataFlowError::Transfer("native endpoint is not UTF-8".into()))?;
        Ok(Self { inner: Arc::new(inner) })
    }
    pub fn endpoint(&self) -> &str { &self.inner.endpoint }
    pub fn protocol(&self)->Protocol {self.inner.protocol}
    pub fn healthy(&self) -> bool { !self.inner.poisoned.load(Ordering::Acquire) }
    pub fn device_registration_allowed(&self)->bool {matches!(self.inner.protocol,Protocol::Rdma)}
    fn select_host_location(&self, explicit_numa: Option<u32>) -> String {
        if let Some(node) = explicit_numa {
            return format!("cpu:{node}");
        }
        if let Ok(override_loc) = std::env::var("OMNI_FLOW_RDMA_HOST_LOCATION") {
            let trimmed = override_loc.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
        if matches!(self.inner.protocol, Protocol::Rdma) {
            let nodes = online_numa_nodes();
            if nodes.len() > 1 {
                let idx = self.inner.host_numa_cursor.fetch_add(1, Ordering::Relaxed);
                return format!("cpu:{}", nodes[idx % nodes.len()]);
            }
        }
        "cpu:0".to_owned()
    }
    /// # Safety
    /// Owner retains the actual CUDA allocation/context and establishes remote
    /// write visibility. The region is never exposed to Host byte operations.
    #[allow(dead_code)]
    pub(crate) unsafe fn register_device_owned(&self,address:usize,bytes:usize,ordinal:u32,owner:Arc<dyn DeviceMemory>)->Result<NativeBuffer> {
        self.register_device_owned_with_kind(address, bytes, crate::memory::DeviceKind::Cuda, ordinal, owner)
    }
    /// # Safety
    /// Owner retains the actual accelerator allocation/context and establishes
    /// remote write visibility. The region is never exposed to Host byte operations.
    pub(crate) unsafe fn register_device_owned_with_kind(&self,address:usize,bytes:usize,kind:crate::memory::DeviceKind,ordinal:u32,owner:Arc<dyn DeviceMemory>)->Result<NativeBuffer> {
        if !self.device_registration_allowed() {return Err(DataFlowError::Invalid("Device direct transfer requires RDMA, not TCP".into()));}
        if address==0 || bytes==0 || bytes>isize::MAX as usize || address.checked_add(bytes).is_none() {
            return Err(DataFlowError::Invalid("native Device mapping bounds".into()));
        }
        let _calls=self.inner.calls.lock();
        if !self.healthy() {return Err(DataFlowError::Quarantined("native engine".into()));}
        let location=text(&kind.transfer_engine_location(ordinal))?;
        let code=(self.inner.api.register)(self.inner.handle,address as *mut c_void,bytes,location.as_ptr(),1);
        if code!=0 {
            self.inner.poisoned.store(true,Ordering::Release);retain_engine(&self.inner);std::mem::forget(owner);
            return Err(DataFlowError::Quarantined(format!("native Device registration unconfirmed ({code}); no staging retry")));
        }
        Ok(NativeBuffer::with_memory(self.inner.clone(),buffer::BufferMemory::Device {address,bytes,owner}))
    }
    /// # Safety
    /// The stable CPU region is owned by `owner`, remains mapped at this exact
    /// address until owner drops, and all access uses this buffer's leases or
    /// the common physical slot pins. No alias may mutate during a native read.
    pub unsafe fn register_host_owned(&self,address:usize,bytes:usize,owner:Arc<dyn Send+Sync>)->Result<NativeBuffer> {
        self.register_host_owned_with_numa(address, bytes, owner, None)
    }
    /// # Safety
    /// Same ownership and aliasing contract as `register_host_owned`, binding
    /// RDMA registration to an explicit NUMA socket when provided or distributing
    /// across discovered online NUMA sockets for multi-rail RDMA throughput.
    pub unsafe fn register_host_owned_with_numa(&self,address:usize,bytes:usize,owner:Arc<dyn Send+Sync>,explicit_numa:Option<u32>)->Result<NativeBuffer> {
        if address==0 || bytes==0 || bytes>isize::MAX as usize || address.checked_add(bytes).is_none() {
            return Err(DataFlowError::Invalid("native owned mapping bounds".into()));
        }
        let _calls=self.inner.calls.lock();
        if !self.healthy() {return Err(DataFlowError::Quarantined("native engine has unconfirmed operations".into()));}
        let location=text(&self.select_host_location(explicit_numa))?;
        let result=(self.inner.api.register)(self.inner.handle,address as *mut c_void,bytes,location.as_ptr(),1);
        if result!=0 {
            self.inner.poisoned.store(true,Ordering::Release);retain_engine(&self.inner);std::mem::forget(owner);
            return Err(DataFlowError::Quarantined(format!("native mapped registration unconfirmed ({result})")));
        }
        Ok(NativeBuffer::with_memory(self.inner.clone(),buffer::BufferMemory::Mapped {address,bytes,_owner:owner}))
    }
    pub fn allocate_host(&self, bytes: usize) -> Result<NativeBuffer> {
        if bytes == 0 || bytes > isize::MAX as usize { return Err(DataFlowError::Invalid("invalid native buffer size".into())); }
        let mut memory = Vec::new();
        memory.try_reserve_exact(bytes).map_err(|_| DataFlowError::Exhausted("native host allocation".into()))?;
        memory.resize(bytes, 0); let mut memory = memory.into_boxed_slice();
        let _calls = self.inner.calls.lock();
        if !self.healthy() { return Err(DataFlowError::Quarantined("native engine has unconfirmed operations".into())); }
        let location = text(&self.select_host_location(None))?;
        let result = unsafe { (self.inner.api.register)(self.inner.handle, memory.as_mut_ptr().cast(), bytes, location.as_ptr(), 1) };
        if result != 0 {
            // Registration errors may occur after partial MR installation.
            self.inner.poisoned.store(true, Ordering::Release);
            retain_engine(&self.inner); std::mem::forget(memory);
            return Err(DataFlowError::Quarantined(format!("native registration unconfirmed ({result})")));
        }
        Ok(NativeBuffer::new(self.inner.clone(), memory))
    }

    /// Synchronous diagnostic adapter over submit_read/poll. The watchdog does
    /// not cancel DMA; expiry quarantines. Runtime submit_read has no deadline.
    ///
    /// # Safety
    /// Same remote lifetime/identity obligations as submit_read.
    pub unsafe fn read_batch(&self, target: &NativeBuffer, peer: &str, spans: &[ReadSpan], timeout: Duration) -> Completion {
        if timeout.is_zero() || timeout > Duration::from_secs(600) {
            return Completion::FailedSafe("invalid native diagnostic deadline".into());
        }
        let mut operation = match self.submit_read(target, peer, spans) {
            Ok(operation) => operation, Err(outcome) => return outcome,
        };
        let start = Instant::now();
        loop {
            if let std::task::Poll::Ready(outcome) = operation.poll() { return outcome; }
            if start.elapsed() >= timeout {
                return operation.quarantine("native transfer watchdog expired; not cancelled".into());
            }
            thread::sleep(Duration::from_micros(50));
        }
    }
}

fn validate_spans(capacity: usize, spans: &[ReadSpan]) -> Result<()> {
    if spans.is_empty() || spans.len() > 4096 {
        return Err(DataFlowError::Invalid("invalid native batch count".into()));
    }
    let mut ranges = Vec::with_capacity(spans.len());
    for span in spans {
        let end = span.local_offset.checked_add(span.bytes).filter(|end| *end <= capacity);
        if span.bytes == 0 || end.is_none() || span.remote_address == 0 || span.remote_address.checked_add(span.bytes as u64).is_none() {
            return Err(DataFlowError::Invalid("native batch range overflow".into()));
        }
        ranges.push((span.local_offset, end.unwrap()));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) { return Err(DataFlowError::Invalid("overlapping native batch writes".into())); }
    Ok(())
}

#[cfg(test)]
mod tests;

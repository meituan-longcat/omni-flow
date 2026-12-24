//! Trusted persistent Host tensor mappings; slot access requires separate pins.
use crate::types::{DataFlowError,Result};
use std::{fs::File,os::{fd::AsRawFd,unix::fs::MetadataExt},sync::{Arc,atomic::{AtomicBool,Ordering}}};

const MAX_POPULATE_BYTES: usize = 16 * 1024 * 1024 * 1024;

struct RetainedHostEntry {
    pid: u32,
    address: usize,
    bytes: usize,
    closed: AtomicBool,
    pin_attempted: AtomicBool,
    pin_ok: AtomicBool,
    pin: parking_lot::Mutex<Option<super::backends::device::CudaHostPin>>,
}

fn retained_registry() -> Option<&'static parking_lot::RwLock<Vec<Arc<RetainedHostEntry>>>> {
    static REGISTRY: omni_native_runtime::process::ProcessOnce<parking_lot::RwLock<Vec<Arc<RetainedHostEntry>>>> =
        omni_native_runtime::process::ProcessOnce::new();
    REGISTRY.get_or_init(|| parking_lot::RwLock::new(Vec::new())).ok()
}

fn register_retained_entry(address: usize, bytes: usize) -> Option<Arc<RetainedHostEntry>> {
    let registry = retained_registry()?;
    let entry = Arc::new(RetainedHostEntry {
        pid: std::process::id(),
        address,
        bytes,
        closed: AtomicBool::new(false),
        pin_attempted: AtomicBool::new(false),
        pin_ok: AtomicBool::new(false),
        pin: parking_lot::Mutex::new(None),
    });
    let mut list = registry.write();
    let pos = list.partition_point(|e| e.address < address);
    list.insert(pos, entry.clone());
    Some(entry)
}

fn unregister_retained_entry(entry: &Arc<RetainedHostEntry>) -> Result<()> {
    entry.closed.store(true, Ordering::Release);
    if let Some(registry) = retained_registry() {
        let mut list = registry.write();
        list.retain(|item| !Arc::ptr_eq(item, entry));
    }
    let mut pin_guard = entry.pin.lock();
    entry.pin_ok.store(false, Ordering::Release);
    entry.pin_attempted.store(true, Ordering::Release);
    if entry.pid == std::process::id() {
        if let Some(mut pin) = pin_guard.take() {
            pin.retire()?;
        }
    } else if let Some(pin) = pin_guard.take() {
        std::mem::forget(pin);
    }
    Ok(())
}

pub(in crate::memory) fn ensure_host_range_pinned(ordinal: u32, address: usize, bytes: usize) -> bool {
    #[cfg(test)]
    {
        let _ = (ordinal, address, bytes);
        return false;
    }
    #[cfg(not(test))]
    {
    let Some(end) = address.checked_add(bytes).filter(|_| address != 0 && bytes != 0) else {
        return false;
    };
    let Some(registry) = retained_registry() else {
        return false;
    };
    let candidate = {
        let list = registry.read();
        let idx = list.partition_point(|e| e.address <= address);
        if idx == 0 {
            return false;
        }
        let entry = &list[idx - 1];
        if entry.closed.load(Ordering::Acquire)
            || entry.pid != std::process::id()
            || entry.bytes > MAX_POPULATE_BYTES
            || entry.address.checked_add(entry.bytes).is_none_or(|limit| end > limit)
        {
            return false;
        }
        if entry.pin_attempted.load(Ordering::Acquire) {
            return entry.pin_ok.load(Ordering::Acquire);
        }
        entry.clone()
    };
    let mut pin_guard = candidate.pin.lock();
    if candidate.closed.load(Ordering::Acquire) || candidate.pid != std::process::id() {
        return false;
    }
    if candidate.pin_attempted.load(Ordering::Acquire) {
        return candidate.pin_ok.load(Ordering::Acquire);
    }
    let registered = super::backends::device::CudaHostPin::try_register(
        ordinal,
        candidate.address,
        candidate.bytes,
    );
    let ok = registered.is_some();
    *pin_guard = registered;
    candidate.pin_ok.store(ok, Ordering::Release);
    candidate.pin_attempted.store(true, Ordering::Release);
    ok
    }
}

/// A retained original pool mapping, never a slot access capability. The owner
/// must keep the exporting MM mapping operation alive through every borrower.
pub struct RetainedHostMapping {pub address:usize,pub bytes:usize,pub device:u64,pub inode:u64,pub owner:Arc<dyn std::any::Any+Send+Sync>}

pub struct ImportedHostPool {
    _file: File,
    address: usize,
    bytes: usize,
    closed: bool,
    exposed: AtomicBool,
    retained_entry: Option<Arc<RetainedHostEntry>>,
}
impl ImportedHostPool {
    /// # Safety
    /// File comes from the live MM's retained PoolMapping. All tensor accesses
    /// must hold separate slot read/write grants. A bare mapping never authorizes
    /// DMA; native batch access additionally retains the imported grant through
    /// its actual device completion fence.
    pub unsafe fn open(file:File,bytes:usize)->Result<Self> {
        Self::open_with_options(file, bytes, false)
    }
    /// # Safety
    /// Same safety contract as `open`. Intended for process-retained pool
    /// mappings owned by `NativePoolOwner`, enabling hugepage/populate hints
    /// and lazy one-time GPU host pinning for zero-staging direct DMA.
    pub unsafe fn open_retained(file: File, bytes: usize) -> Result<Self> {
        Self::open_with_options(file, bytes, true)
    }
    unsafe fn open_with_options(file: File, bytes: usize, retained: bool) -> Result<Self> {
        if bytes==0 || bytes>isize::MAX as usize || file.metadata()?.len()!=bytes as u64 {
            return Err(DataFlowError::Invalid("Host pool mapping size".into()));
        }
        let seals=libc::fcntl(file.as_raw_fd(),libc::F_GET_SEALS);
        if seals<0 || seals&(libc::F_SEAL_GROW|libc::F_SEAL_SHRINK)!=(libc::F_SEAL_GROW|libc::F_SEAL_SHRINK) {
            return Err(DataFlowError::Invalid("Host pool mapping requires immutable geometry".into()));
        }
        let mut address = if retained && bytes <= MAX_POPULATE_BYTES {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                file.as_raw_fd(),
                0,
            )
        } else {
            libc::MAP_FAILED
        };
        if address == libc::MAP_FAILED {
            address = libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            );
        }
        if address==libc::MAP_FAILED {return Err(std::io::Error::last_os_error().into());}
        if retained {
            let _ = libc::madvise(address, bytes, libc::MADV_HUGEPAGE);
        }
        let retained_entry = if retained {
            register_retained_entry(address as usize, bytes)
        } else {
            None
        };
        Ok(Self {
            _file: file,
            address: address as usize,
            bytes,
            closed: false,
            exposed: AtomicBool::new(false),
            retained_entry,
        })
    }
    /// # Safety
    /// Constructing a tensor grants no access. Every access requires current
    /// slot capabilities, and all derived tensors must die before close/drop.
    pub unsafe fn address(&self)->Result<usize> {
        if self.closed {return Err(DataFlowError::Stale("closed Host mapping".into()));}
        self.exposed.store(true,Ordering::Release);Ok(self.address)
    }
    pub fn bytes(&self)->usize {self.bytes}
    pub fn identity(&self)->Result<(u64,u64)> {let metadata=self._file.metadata()?;Ok((metadata.dev(),metadata.ino()))}
    /// # Safety
    /// All derived views are dead and all CPU/native device users have physically
    /// joined under their original slot grants. On success a
    /// paired rank can acknowledge mapping closure to the exporting MM.
    pub unsafe fn close(&mut self)->Result<()> {
        if !self.closed {
            if let Some(entry) = self.retained_entry.take() {
                unregister_retained_entry(&entry)?;
            }
            if libc::munmap(self.address as *mut libc::c_void,self.bytes)!=0 {return Err(std::io::Error::last_os_error().into());}
            self.closed=true;
        }
        Ok(())
    }
}
impl Drop for ImportedHostPool {
    fn drop(&mut self) {
        // A dropped wrapper does not prove that externally derived tensors are
        // dead. Preserve the mapping on uncertain retirement until process exit.
        if !self.exposed.load(Ordering::Acquire) {let _=unsafe {self.close()};}
    }
}

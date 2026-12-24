//! Pageable and registered Host share the pool lifecycle. Only byte operations
//! and registration differ; registration is setup work, never per allocation.
use crate::{transfer_engine::{NativeBuffer, NativeEngine}, types::{DataFlowError,Result}};
use super::super::backend::{Backing, ByteStorage};
use super::device::CudaHostPin;
use parking_lot::RwLock;
use std::any::Any;
use std::{fs::File,os::fd::FromRawFd,sync::OnceLock};

pub(in crate::memory) struct Host {
    file: File,
    address: usize,
    bytes: usize,
    page_bytes: usize,
    locks: Vec<RwLock<()>>,
    cuda_pin: OnceLock<parking_lot::Mutex<Option<CudaHostPin>>>,
}
impl Host {
    #[cfg(test)]
    pub fn new(slots: usize, bytes: usize) -> Self {
        Self::try_new(slots,bytes).unwrap()
    }
    pub fn try_new(slots:usize,page_bytes:usize)->Result<Self> {
        let bytes=slots.checked_mul(page_bytes).filter(|n|*n>0 && *n<=isize::MAX as usize)
            .ok_or_else(||DataFlowError::Invalid("Host mapping size".into()))?;
        let fd=unsafe {libc::memfd_create(c"omni-flow-host".as_ptr(),libc::MFD_CLOEXEC|libc::MFD_ALLOW_SEALING)};
        if fd<0 {return Err(std::io::Error::last_os_error().into());}
        let file=unsafe {File::from_raw_fd(fd)};file.set_len(bytes as u64)?;
        // Importers cannot shrink/re-size a live shared arena.
        if unsafe {libc::fcntl(fd,libc::F_ADD_SEALS,libc::F_SEAL_GROW|libc::F_SEAL_SHRINK|libc::F_SEAL_SEAL)}<0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let address=unsafe {libc::mmap(std::ptr::null_mut(),bytes,libc::PROT_READ|libc::PROT_WRITE,libc::MAP_SHARED,fd,0)};
        if address==libc::MAP_FAILED {return Err(std::io::Error::last_os_error().into());}
        if bytes >= 2 * 1024 * 1024 {
            let _ = unsafe { libc::madvise(address, bytes, libc::MADV_HUGEPAGE) };
        }
        Ok(Self {
            file,
            address: address as usize,
            bytes,
            page_bytes,
            locks: (0..slots).map(|_| RwLock::new(())).collect(),
            cuda_pin: OnceLock::new(),
        })
    }
    fn ensure_cuda_pinned_info(&self, ordinal: u32) -> Option<(usize, Option<u64>)> {
        if self.address == 0 { return None; }
        #[cfg(test)]
        {
            // Deterministic unit tests without a CUDA driver keep the staged
            // path unless a test explicitly tests CudaHostPin / DirectCopy.
            let _ = ordinal;
            return None;
        }
        #[cfg(not(test))]
        let cell = self.cuda_pin.get_or_init(|| {
            parking_lot::Mutex::new(CudaHostPin::try_register(ordinal, self.address, self.bytes))
        });
        #[cfg(not(test))]
        cell.lock().as_ref().map(|pin| (self.address, pin.device_ptr()))
    }
    fn ensure_cuda_pinned(&self, ordinal: u32) -> Option<usize> {
        self.ensure_cuda_pinned_info(ordinal).map(|(addr, _)| addr)
    }
    fn ensure_cuda_mapped_device_ptr(&self, ordinal: u32) -> Option<u64> {
        self.ensure_cuda_pinned_info(ordinal).and_then(|(_, dev_ptr)| dev_ptr)
    }
}
impl Drop for Host {
    fn drop(&mut self) {
        if let Some(cell) = self.cuda_pin.get_mut() {
            drop(cell.get_mut().take());
        }
        if self.address != 0 {
            unsafe { libc::munmap(self.address as *mut libc::c_void, self.bytes); }
        }
    }
}
impl Backing for Host {
    fn retire(&mut self)->Result<()> {
        if let Some(cell) = self.cuda_pin.get_mut() {
            if let Some(mut pin) = cell.get_mut().take() {
                pin.retire()?;
            }
        }
        if self.address!=0 {
            if unsafe {libc::munmap(self.address as *mut libc::c_void,self.bytes)}!=0 {return Err(DataFlowError::Quarantined("Host munmap unconfirmed".into()));}
            self.address=0;
        }Ok(())
    }
    fn byte_io(&self) -> Option<&dyn ByteStorage> { Some(self) }
    fn host_file(&self)->Option<&File> {Some(&self.file)}
    fn host_address(&self)->Option<usize> {Some(self.address)}
    fn cuda_pinned_host_address(&self, ordinal: u32) -> Option<usize> { self.ensure_cuda_pinned(ordinal) }
    fn cuda_mapped_host_device_ptr(&self, ordinal: u32) -> Option<u64> { self.ensure_cuda_mapped_device_ptr(ordinal) }
    fn total_bytes(&self)->Option<usize> {Some(self.bytes)}
}
impl ByteStorage for Host {
    fn as_any(&self) -> &dyn Any { self }
    fn blocking_io(&self)->bool {false}
    fn read(&self, slot: usize, offset: usize, bytes: &mut [u8]) -> Result<()> {
        let _guard=self.locks[slot].read();
        unsafe {std::ptr::copy_nonoverlapping((self.address+slot*self.page_bytes+offset) as *const u8,bytes.as_mut_ptr(),bytes.len());}
        Ok(())
    }
    fn try_read(&self, slot: usize, offset: usize, bytes: &mut [u8]) -> Result<bool> {
        self.read(slot, offset, bytes)?; Ok(true)
    }
    fn write(&self, slot: usize, offset: usize, bytes: &[u8]) -> Result<()> {
        let _guard=self.locks[slot].write();
        unsafe {std::ptr::copy_nonoverlapping(bytes.as_ptr(),(self.address+slot*self.page_bytes+offset) as *mut u8,bytes.len());}
        Ok(())
    }
    fn flush(&self) -> Result<()> { Ok(()) }
    fn read_at_byte(&self, byte_offset: usize, bytes: &mut [u8]) -> Result<()> {
        if byte_offset.checked_add(bytes.len()).is_none_or(|end| end > self.bytes) {
            return Err(DataFlowError::Invalid("Host byte-offset read overflow".into()));
        }
        let first_lock = byte_offset / self.page_bytes;
        let _guard = self.locks[first_lock].read();
        unsafe {
            std::ptr::copy_nonoverlapping(
                (self.address + byte_offset) as *const u8,
                bytes.as_mut_ptr(),
                bytes.len(),
            );
        }
        Ok(())
    }
    fn try_read_at_byte(&self, byte_offset: usize, bytes: &mut [u8]) -> Result<bool> {
        self.read_at_byte(byte_offset, bytes)?;
        Ok(true)
    }
    fn write_at_byte(&self, byte_offset: usize, bytes: &[u8]) -> Result<()> {
        if byte_offset.checked_add(bytes.len()).is_none_or(|end| end > self.bytes) {
            return Err(DataFlowError::Invalid("Host byte-offset write overflow".into()));
        }
        let first_lock = byte_offset / self.page_bytes;
        let _guard = self.locks[first_lock].write();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                (self.address + byte_offset) as *mut u8,
                bytes.len(),
            );
        }
        Ok(())
    }
    fn copy_to(&self, source: usize, target: &dyn ByteStorage, slot: usize) -> Option<Result<()>> {
        let target = target.as_any().downcast_ref::<Self>()?;
        // Common pins exclude conflicting writers before either data lock.
        let _source=self.locks[source].read();let _target=target.locks[slot].write();
        unsafe {std::ptr::copy_nonoverlapping((self.address+source*self.page_bytes) as *const u8,
            (target.address+slot*target.page_bytes) as *mut u8,self.page_bytes);}
        Some(Ok(()))
    }
}

pub(in crate::memory) struct RegisteredHost { whole:NativeBuffer,engine: NativeEngine,host:std::sync::Arc<Host> }
impl RegisteredHost {
    pub fn new(engine: &NativeEngine, slots: usize, bytes: usize) -> Result<Self> {
        Self::new_with_numa(engine, slots, bytes, None)
    }
    pub fn new_with_numa(engine: &NativeEngine, slots: usize, bytes: usize, numa: Option<u32>) -> Result<Self> {
        let host=std::sync::Arc::new(Host::try_new(slots,bytes)?);
        let whole=unsafe {engine.register_host_owned_with_numa(host.address,host.bytes,host.clone(),numa)}?;
        Ok(Self { whole, engine: engine.clone(),host })
    }
}
impl Backing for RegisteredHost {
    fn retire(&mut self)->Result<()> {
        self.whole.retire()?;
        std::sync::Arc::get_mut(&mut self.host).ok_or_else(||DataFlowError::Busy("Host backing owner".into()))?.retire()
    }
    fn healthy(&self) -> bool { self.engine.healthy() }
    fn byte_io(&self) -> Option<&dyn ByteStorage> { Some(self) }
    fn registered_host(&self, slot: usize) -> Option<NativeBuffer> {self.whole.slice(slot.checked_mul(self.host.page_bytes)?,self.host.page_bytes).ok()}
    fn registered_range(&self,slot:usize,bytes:usize)->Option<NativeBuffer> {self.whole.slice(slot.checked_mul(self.host.page_bytes)?,bytes).ok()}
    fn registered_range_at(&self, byte_offset: usize, bytes: usize) -> Option<NativeBuffer> {
        self.whole.slice(byte_offset, bytes).ok()
    }
    fn host_file(&self)->Option<&File> {Some(&self.host.file)}
    fn host_address(&self)->Option<usize> {Some(self.host.address)}
    fn cuda_pinned_host_address(&self, ordinal: u32) -> Option<usize> { self.host.ensure_cuda_pinned(ordinal) }
    fn cuda_mapped_host_device_ptr(&self, ordinal: u32) -> Option<u64> { self.host.ensure_cuda_mapped_device_ptr(ordinal) }
    fn total_bytes(&self)->Option<usize> {Some(self.host.bytes)}
}
impl ByteStorage for RegisteredHost {
    fn as_any(&self) -> &dyn Any { self }
    fn blocking_io(&self)->bool {false}
    fn read(&self, slot: usize, offset: usize, bytes: &mut [u8]) -> Result<()> {
        self.registered_host(slot).unwrap().read_into(offset, bytes)
    }
    fn try_read(&self, slot: usize, offset: usize, bytes: &mut [u8]) -> Result<bool> {
        self.read(slot, offset, bytes)?; Ok(true)
    }
    fn write(&self, slot: usize, offset: usize, bytes: &[u8]) -> Result<()> {
        self.registered_host(slot).unwrap().write(offset, bytes)
    }
    fn flush(&self) -> Result<()> { Ok(()) }
    fn read_at_byte(&self, byte_offset: usize, bytes: &mut [u8]) -> Result<()> {
        self.whole
            .slice(byte_offset, bytes.len())
            .map_err(|e| DataFlowError::Invalid(e.to_string()))?
            .read_into(0, bytes)
    }
    fn try_read_at_byte(&self, byte_offset: usize, bytes: &mut [u8]) -> Result<bool> {
        self.read_at_byte(byte_offset, bytes)?;
        Ok(true)
    }
    fn write_at_byte(&self, byte_offset: usize, bytes: &[u8]) -> Result<()> {
        self.whole
            .slice(byte_offset, bytes.len())
            .map_err(|e| DataFlowError::Invalid(e.to_string()))?
            .write(0, bytes)
    }
    fn copy_to(&self, source: usize, target: &dyn ByteStorage, slot: usize) -> Option<Result<()>> {
        let target = target.as_any().downcast_ref::<Self>()?;
        Some(self.registered_host(source).unwrap().copy_local_to(&target.registered_host(slot).unwrap()))
    }
}

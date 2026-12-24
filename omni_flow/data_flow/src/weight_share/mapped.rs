//! Read-only, file-backed CPU weights. The file must be an immutable,
//! revision-specific artifact: truncating a live mapping is not permitted.
use crate::types::{DataFlowError, Result};
use std::{fs::File, io::Write, os::fd::{AsRawFd, FromRawFd}, path::Path, ptr::NonNull};

pub struct MappedWeight { address: NonNull<u8>, len: usize, _file: File }
// The mapping is read-only and stays mapped until the last owner drops it.
unsafe impl Send for MappedWeight {}
unsafe impl Sync for MappedWeight {}
impl MappedWeight {
    /// memfd storage consumes whole host pages even for a small tensor.
    pub fn reservation_bytes(bytes: usize) -> Result<usize> {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 || !(page as usize).is_power_of_two() {
            return Err(DataFlowError::Invalid("invalid host page size".into()));
        }
        let page = page as usize;
        bytes.checked_add(page - 1).map(|n| n & !(page - 1))
            .ok_or_else(|| DataFlowError::Invalid("weight page reservation overflow".into()))
    }
    /// Build an immutable kernel-backed artifact. Seals, not caller promises,
    /// prevent truncation and mutation of any subsequently opened mapping.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() { return Err(DataFlowError::Invalid("empty weight".into())); }
        let fd = unsafe { libc::memfd_create(c"omni-flow-v2-weight".as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING) };
        if fd < 0 { return Err(DataFlowError::Transfer(format!("memfd_create: {}", std::io::Error::last_os_error()))); }
        // SAFETY: memfd_create returned a fresh descriptor owned by this File.
        let mut file = unsafe { File::from_raw_fd(fd) };
        file.write_all(bytes)?;
        let seals = libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } < 0 {
            return Err(DataFlowError::Transfer(format!("memfd F_ADD_SEALS: {}", std::io::Error::last_os_error())));
        }
        // Use a read-only open-file description: a shared mmap of an O_RDWR
        // descriptor can retain VM_MAYWRITE even with PROT_READ on some kernels.
        // The original owned fd stays alive throughout this reopen.
        let readonly = File::open(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
        drop(file);
        // SAFETY: all writes/truncations are now prohibited by the kernel.
        unsafe { Self::map_file(readonly) }
    }
    /// # Safety
    /// The backing file must not be modified or truncated while any mapping
    /// exists, including by other processes. Use versioned immutable files.
    pub unsafe fn open_immutable(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        unsafe { Self::map_file(file) }
    }
    /// Safe import only for kernel-sealed artifacts; ordinary mutable files fail.
    pub fn open_sealed(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        let required = libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW;
        if seals < 0 || seals & required != required {
            return Err(DataFlowError::Invalid("weight backing is not immutable/sealed".into()));
        }
        unsafe { Self::map_file(file) }
    }
    /// Diagnostic export while this object is alive. This path is NOT a remote
    /// lease or authenticated production IPC descriptor and is not served by RPC.
    pub fn sealed_process_path(&self) -> std::path::PathBuf {
        format!("/proc/{}/fd/{}", std::process::id(), self._file.as_raw_fd()).into()
    }
    unsafe fn map_file(file: File) -> Result<Self> {
        let metadata = file.metadata()?;
        if !metadata.is_file() { return Err(DataFlowError::Invalid("weight path is not a regular file".into())); }
        let len = usize::try_from(metadata.len()).ok().filter(|len| *len > 0 && *len <= isize::MAX as usize)
            .ok_or_else(|| DataFlowError::Invalid("invalid weight file size".into()))?;
        // SAFETY: valid file descriptor, nonzero validated length, read-only
        // mapping. Ownership is transferred into this RAII object.
        let pointer = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), 0) };
        if pointer == libc::MAP_FAILED { return Err(DataFlowError::Transfer(format!("weight mmap: {}", std::io::Error::last_os_error()))); }
        let Some(address) = NonNull::new(pointer.cast::<u8>()) else {
            unsafe { libc::munmap(pointer, len); }
            return Err(DataFlowError::Transfer("mmap returned null address".into()));
        };
        Ok(Self { address, len, _file: file })
    }
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: self owns a read-only mapping, with immutable backing as
        // required by open_immutable. The slice cannot outlive self.
        unsafe { std::slice::from_raw_parts(self.address.as_ptr(), self.len) }
    }
}
impl Drop for MappedWeight {
    fn drop(&mut self) {
        // SAFETY: mapping is uniquely owned by this object and all borrows
        // have ended before Drop; Arc users defer this until the final reader.
        unsafe { libc::munmap(self.address.as_ptr().cast(), self.len); }
    }
}

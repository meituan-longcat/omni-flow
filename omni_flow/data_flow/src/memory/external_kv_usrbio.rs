//! Dynamic (`dlopen`) DeepSeek 3FS USRBIO C ABI loader and zero-copy driver.
//!
//! Strictly matches `deepseek-ai/3FS/src/lib/api/hf3fs_fuse_io.h` (`vnext` and
//! `main` ABI), including:
//! - Full `struct hf3fs_iov` (312 B) and `struct hf3fs_ior` (600 B) layouts
//! - `hf3fs_iorcreate4` with `HF3FS_IOR_FORBID_READ_HOLES` (fallback to 6-arg `hf3fs_iorcreate`)
//! - `hf3fs_iovunlink` to avoid leaked `/dev/shm` entries on crash
//! - `hf3fs_iovwrap` zero-copy registration over externally prefaulted OS/CUDA/NPU slabs
//! - Resident registered-fd LRU cache for append-only segment files
//! - Strict ring quarantine on uncertain/timed-out DMA completions

use super::external_kv_slab::{BackingSlab, SlabTransportRegistration};
use crate::types::{DataFlowError, Result};
use parking_lot::Mutex;
use std::{
    collections::{BTreeMap, VecDeque},
    ffi::{c_char, c_int, c_void, CStr, CString, OsStr},
    fs::{self, File, OpenOptions},
    io::Read,
    os::{
        fd::AsRawFd,
        unix::{ffi::OsStrExt, fs::OpenOptionsExt},
    },
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

const HF3FS_IOR_FORBID_READ_HOLES: u64 = 2;
const HF3FS_REG_FD_NO_DUPFD: u64 = 1;
const IO_DEPTH_ASAP: c_int = 0;
const RING_TIMEOUT_UNUSED: c_int = 0;
const NUMA_ANY: c_int = -1;
const REGISTERED_FD_CACHE_CAP: usize = 256;

#[repr(C)]
pub(super) struct Hf3fsIov {
    pub base: *mut u8,
    pub iovh: *mut c_void,
    pub id: [u8; 16],
    pub mount_point: [c_char; 256],
    pub size: usize,
    pub block_size: usize,
    pub numa: c_int,
}

#[repr(C)]
pub(super) struct Hf3fsIor {
    pub iov: Hf3fsIov,
    pub iorh: *mut c_void,
    pub mount_point: [c_char; 256],
    pub for_read: bool,
    pub io_depth: c_int,
    pub priority: c_int,
    pub timeout: c_int,
    pub flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Hf3fsCqe {
    pub index: i32,
    pub reserved: i32,
    pub result: i64,
    pub userdata: *const c_void,
}

// Compile-time ABI guards matching `deepseek-ai/3FS/src/lib/api/hf3fs_fuse_io.h` on 64-bit Linux.
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<Hf3fsIov>() == 312);
    assert!(std::mem::size_of::<Hf3fsIor>() == 600);
    assert!(std::mem::size_of::<Hf3fsCqe>() == 24);
};

struct Library(*mut c_void);
unsafe impl Send for Library {}
unsafe impl Sync for Library {}
impl Drop for Library {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { libc::dlclose(self.0); }
        }
    }
}

fn dl_error() -> String {
    let err = unsafe { libc::dlerror() };
    if err.is_null() {
        "unknown loader error".into()
    } else {
        unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned()
    }
}

type ExtractMountFn = unsafe extern "C" fn(*mut c_char, c_int, *const c_char) -> c_int;
type RegFdFn = unsafe extern "C" fn(c_int, u64) -> c_int;
type DeregFdFn = unsafe extern "C" fn(c_int);
type IovCreateFn = unsafe extern "C" fn(*mut Hf3fsIov, *const c_char, usize, usize, c_int) -> c_int;
type IovUnlinkFn = unsafe extern "C" fn(*mut Hf3fsIov);
type IovDestroyFn = unsafe extern "C" fn(*mut Hf3fsIov);
type IovWrapFn = unsafe extern "C" fn(*mut Hf3fsIov, *mut c_void, *const u8, *const c_char, usize, usize, c_int) -> c_int;
type IorCreateFn = unsafe extern "C" fn(*mut Hf3fsIor, *const c_char, c_int, bool, c_int, c_int) -> c_int;
type IorCreate4Fn = unsafe extern "C" fn(*mut Hf3fsIor, *const c_char, c_int, bool, c_int, c_int, c_int, u64) -> c_int;
type IorDestroyFn = unsafe extern "C" fn(*mut Hf3fsIor);
type PrepIoFn = unsafe extern "C" fn(*const Hf3fsIor, *const Hf3fsIov, bool, *mut c_void, c_int, usize, u64, *const c_void) -> c_int;
type SubmitIosFn = unsafe extern "C" fn(*const Hf3fsIor) -> c_int;
type WaitForIosFn = unsafe extern "C" fn(*const Hf3fsIor, *mut Hf3fsCqe, c_int, c_int, *const libc::timespec) -> c_int;

pub(super) struct UsrbioApi {
    extract_mount_point: ExtractMountFn,
    reg_fd: RegFdFn,
    dereg_fd: DeregFdFn,
    iovcreate: IovCreateFn,
    iovunlink: Option<IovUnlinkFn>,
    iovdestroy: IovDestroyFn,
    iovwrap: Option<IovWrapFn>,
    iorcreate: Option<IorCreateFn>,
    iorcreate4: Option<IorCreate4Fn>,
    iordestroy: IorDestroyFn,
    prep_io: PrepIoFn,
    submit_ios: SubmitIosFn,
    wait_for_ios: WaitForIosFn,
    _library: Library,
}

unsafe impl Send for UsrbioApi {}
unsafe impl Sync for UsrbioApi {}

unsafe fn load_req<T>(handle: *mut c_void, name: &'static [u8]) -> Result<T> {
    libc::dlerror();
    let sym = libc::dlsym(handle, name.as_ptr().cast());
    if sym.is_null() {
        let label = CStr::from_bytes_with_nul(name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        return Err(DataFlowError::Transfer(format!(
            "missing 3FS USRBIO symbol {label}: {}",
            dl_error()
        )));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&sym))
}

unsafe fn load_opt<T>(handle: *mut c_void, name: &'static [u8]) -> Option<T> {
    let sym = libc::dlsym(handle, name.as_ptr().cast());
    if sym.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&sym))
    }
}

impl UsrbioApi {
    fn load(path: &Path) -> Result<Arc<Self>> {
        if !path.is_absolute() {
            return Err(DataFlowError::Invalid(
                "external_kv.usrbio_library must be an absolute path".into(),
            ));
        }
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| DataFlowError::Invalid("NUL in usrbio_library path".into()))?;
        let flags = libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_DEEPBIND;
        let mut handle = unsafe { libc::dlopen(c_path.as_ptr(), flags) };
        if handle.is_null() {
            handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        }
        if handle.is_null() {
            return Err(DataFlowError::Transfer(format!(
                "failed to load 3FS USRBIO library {}: {}",
                path.display(),
                dl_error()
            )));
        }
        let library = Library(handle);
        unsafe {
            let iorcreate4 = load_opt::<IorCreate4Fn>(handle, b"hf3fs_iorcreate4\0");
            let iorcreate = load_opt::<IorCreateFn>(handle, b"hf3fs_iorcreate\0");
            if iorcreate4.is_none() && iorcreate.is_none() {
                return Err(DataFlowError::Transfer(
                    "missing 3FS USRBIO symbol hf3fs_iorcreate4/hf3fs_iorcreate".into(),
                ));
            }
            Ok(Arc::new(Self {
                extract_mount_point: load_req(handle, b"hf3fs_extract_mount_point\0")?,
                reg_fd: load_req(handle, b"hf3fs_reg_fd\0")?,
                dereg_fd: load_req(handle, b"hf3fs_dereg_fd\0")?,
                iovcreate: load_req(handle, b"hf3fs_iovcreate\0")?,
                iovunlink: load_opt(handle, b"hf3fs_iovunlink\0"),
                iovdestroy: load_req(handle, b"hf3fs_iovdestroy\0")?,
                iovwrap: load_opt(handle, b"hf3fs_iovwrap\0"),
                iorcreate,
                iorcreate4,
                iordestroy: load_req(handle, b"hf3fs_iordestroy\0")?,
                prep_io: load_req(handle, b"hf3fs_prep_io\0")?,
                submit_ios: load_req(handle, b"hf3fs_submit_ios\0")?,
                wait_for_ios: load_req(handle, b"hf3fs_wait_for_ios\0")?,
                _library: library,
            }))
        }
    }

    fn create_ior(&self, ior: &mut Hf3fsIor, mount: *const c_char, entries: usize, for_read: bool) -> c_int {
        if let Some(create4) = self.iorcreate4 {
            let flags = if for_read { HF3FS_IOR_FORBID_READ_HOLES } else { 0 };
            return unsafe {
                create4(
                    ior,
                    mount,
                    entries as c_int,
                    for_read,
                    IO_DEPTH_ASAP,
                    RING_TIMEOUT_UNUSED,
                    NUMA_ANY,
                    flags,
                )
            };
        }
        let create = self.iorcreate.expect("validated iorcreate");
        unsafe { create(ior, mount, entries as c_int, for_read, IO_DEPTH_ASAP, NUMA_ANY) }
    }

    fn register_fd(&self, fd: c_int) -> Result<()> {
        let rc = unsafe { (self.reg_fd)(fd, HF3FS_REG_FD_NO_DUPFD) };
        // Per hf3fs_fuse_io.h: <= 0 indicates usable fd (0 or negated dupfd), > 0 is errno.
        if rc > 0 {
            return Err(DataFlowError::Transfer(format!(
                "hf3fs_reg_fd failed: {} ({rc})",
                std::io::Error::from_raw_os_error(rc)
            )));
        }
        Ok(())
    }

    fn deregister_fd(&self, fd: c_int) {
        unsafe { (self.dereg_fd)(fd) };
    }
}

/// Retain `<mount>/3fs-virt/iovs` directory descriptor per thread so FUSE
/// keeps wrapped IOV registrations alive for the process lifetime (matching
/// `deepseek-ai/3FS` §3.3.2 process-scoped lease semantics).
fn retain_iov_directory(dir: &Path) -> Result<()> {
    type Owners = BTreeMap<(libc::pid_t, PathBuf), File>;
    static OWNERS: Mutex<Owners> = Mutex::new(BTreeMap::new());
    let mut owners = OWNERS.lock();
    let tid = unsafe { libc::gettid() };
    if let std::collections::btree_map::Entry::Vacant(slot) = owners.entry((tid, dir.to_owned())) {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY)
            .open(dir)
            .map_err(|e| DataFlowError::Transfer(format!("3FS open {}: {e}", dir.display())))?;
        slot.insert(file);
    }
    Ok(())
}

fn random_uuid() -> Result<([u8; 16], String)> {
    let mut id = [0u8; 16];
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut id))
        .map_err(|e| DataFlowError::Transfer(format!("3FS IOV UUID entropy: {e}")))?;
    id[6] = (id[6] & 0x0f) | 0x40;
    id[8] = (id[8] & 0x3f) | 0x80;
    let s = format!("{:032x}", u128::from_be_bytes(id));
    let uuid = format!("{}-{}-{}-{}-{}", &s[..8], &s[8..12], &s[12..16], &s[16..20], &s[20..]);
    Ok((id, uuid))
}

/// Externally owned 3FS USRBIO IOV wrapped around a prefaulted `/dev/shm` slab
/// (`hf3fs_iovwrap` + `3fs-virt/iovs` registration symlink). Never passed to
/// `hf3fs_iovdestroy`.
pub(super) struct WrappedUsrbioSlab {
    iov: Box<Hf3fsIov>,
    registration: PathBuf,
    _api: Arc<UsrbioApi>,
}

unsafe impl Send for WrappedUsrbioSlab {}
unsafe impl Sync for WrappedUsrbioSlab {}

impl SlabTransportRegistration for WrappedUsrbioSlab {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Drop for WrappedUsrbioSlab {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.registration);
    }
}

/// Owned file descriptor kept registered with 3FS USRBIO (`hf3fs_reg_fd`) across
/// multiple segment reads/writes.
pub(super) struct RegisteredUsrbioFile {
    pub(super) file: File,
    api: Arc<UsrbioApi>,
}

impl RegisteredUsrbioFile {
    pub(super) fn raw_fd(&self) -> c_int {
        self.file.as_raw_fd()
    }
}

impl Drop for RegisteredUsrbioFile {
    fn drop(&mut self) {
        self.api.deregister_fd(self.file.as_raw_fd());
    }
}

struct UsrbioChannel {
    ior: Box<Hf3fsIor>,
    iov: Box<Hf3fsIov>,
    entries: usize,
    buffer_bytes: usize,
    poisoned: bool,
}
unsafe impl Send for UsrbioChannel {}

/// Runtime 3FS USRBIO driver owning separate read/write ring pools, mount info,
/// and a bounded LRU cache of persistently registered segment file handles.
pub(super) struct UsrbioDriver {
    api: Arc<UsrbioApi>,
    mount: CString,
    read_rings: Vec<Mutex<UsrbioChannel>>,
    write_rings: Vec<Mutex<UsrbioChannel>>,
    read_cursor: AtomicUsize,
    write_cursor: AtomicUsize,
    fd_cache: Mutex<VecDeque<(PathBuf, Arc<RegisteredUsrbioFile>)>>,
    timeout_ms: u64,
}

impl UsrbioDriver {
    pub(super) fn open(
        library_path: &Path,
        base_dir: &Path,
        entries: usize,
        buffer_bytes: usize,
        timeout_ms: u64,
    ) -> Result<Self> {
        let api = UsrbioApi::load(library_path)?;
        let c_dir = CString::new(base_dir.as_os_str().as_bytes())
            .map_err(|_| DataFlowError::Invalid("NUL in external_kv base_dir".into()))?;
        let mut mount_buf = [0 as c_char; 256];
        let len = unsafe {
            (api.extract_mount_point)(mount_buf.as_mut_ptr(), mount_buf.len() as c_int, c_dir.as_ptr())
        };
        if len <= 0 || len as usize > mount_buf.len() {
            return Err(DataFlowError::Transfer(format!(
                "3FS USRBIO could not resolve mount point for {}",
                base_dir.display()
            )));
        }
        let mount = unsafe { CStr::from_ptr(mount_buf.as_ptr()) }.to_owned();
        let ring_count = std::env::var("OMNI_FLOW_3FS_USRBIO_RINGS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 16);
        let mut read_rings: Vec<Mutex<UsrbioChannel>> = Vec::with_capacity(ring_count);
        let mut write_rings: Vec<Mutex<UsrbioChannel>> = Vec::with_capacity(ring_count);
        for _ in 0..ring_count {
            match Self::create_channel(&api, mount.as_ptr(), entries, buffer_bytes, true) {
                Ok(ch) => read_rings.push(Mutex::new(ch)),
                Err(err) => {
                    for r in read_rings { Self::destroy_channel(&api, r.into_inner()); }
                    for w in write_rings { Self::destroy_channel(&api, w.into_inner()); }
                    return Err(err);
                }
            }
            match Self::create_channel(&api, mount.as_ptr(), entries, buffer_bytes, false) {
                Ok(ch) => write_rings.push(Mutex::new(ch)),
                Err(err) => {
                    for r in read_rings { Self::destroy_channel(&api, r.into_inner()); }
                    for w in write_rings { Self::destroy_channel(&api, w.into_inner()); }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            api,
            mount,
            read_rings,
            write_rings,
            read_cursor: AtomicUsize::new(0),
            write_cursor: AtomicUsize::new(0),
            fd_cache: Mutex::new(VecDeque::with_capacity(REGISTERED_FD_CACHE_CAP)),
            timeout_ms,
        })
    }

    pub(super) fn supports_wrapped_slabs(&self) -> bool {
        self.api.iovwrap.is_some()
    }

    /// Register an already-prefaulted `/dev/shm` `BackingSlab` with 3FS FUSE via
    /// `hf3fs_iovwrap` so USRBIO reads/writes land directly in GPU/NPU-pinned
    /// memory with zero staging copy.
    pub(super) fn register_wrapped_slab(&self, slab: &mut BackingSlab) -> Result<()> {
        let Some(wrap) = self.api.iovwrap else {
            return Ok(());
        };
        let Some(shm_file) = slab.shm_file() else {
            return Ok(());
        };
        let mount_path = Path::new(OsStr::from_bytes(self.mount.as_bytes()));
        let iovs_dir = mount_path.join("3fs-virt/iovs");
        retain_iov_directory(&iovs_dir)?;
        let (id, uuid) = random_uuid()?;
        let bytes = slab.capacity();
        let span = bytes.min(512 * 1024 * 1024);
        let mut iov: Box<Hf3fsIov> = Box::new(unsafe { std::mem::zeroed() });
        let rc = unsafe {
            wrap(
                &mut *iov,
                slab.base_addr() as *mut c_void,
                id.as_ptr(),
                self.mount.as_ptr(),
                bytes,
                span,
                NUMA_ANY,
            )
        };
        if rc != 0 {
            return Err(DataFlowError::Transfer(format!(
                "hf3fs_iovwrap failed: {} ({rc})",
                std::io::Error::from_raw_os_error(rc.abs())
            )));
        }
        let tmp_name = format!("/dev/shm/hf3fs-iov-{uuid}");
        let link_path = iovs_dir.join(format!("{uuid}.b{span}"));
        let source = CString::new(format!("/proc/self/fd/{}", shm_file.as_raw_fd()))
            .map_err(|_| DataFlowError::Invalid("NUL in proc fd path".into()))?;
        let dest = CString::new(tmp_name.as_str())
            .map_err(|_| DataFlowError::Invalid("NUL in /dev/shm link path".into()))?;
        if unsafe { libc::linkat(libc::AT_FDCWD, source.as_ptr(), libc::AT_FDCWD, dest.as_ptr(), libc::AT_SYMLINK_FOLLOW) } != 0 {
            return Err(DataFlowError::Transfer(format!(
                "3FS direct slab linkat: {}",
                std::io::Error::last_os_error()
            )));
        }
        let sym_res = std::os::unix::fs::symlink(&tmp_name, &link_path);
        let unlink_res = fs::remove_file(&tmp_name);
        sym_res.map_err(|e| DataFlowError::Transfer(format!("3FS register wrapped IOV symlink: {e}")))?;
        if let Err(e) = unlink_res {
            let _ = fs::remove_file(&link_path);
            return Err(DataFlowError::Transfer(format!("3FS unlink temp shm name: {e}")));
        }
        slab.set_transport_registration(Box::new(WrappedUsrbioSlab {
            iov,
            registration: link_path,
            _api: Arc::clone(&self.api),
        }));
        Ok(())
    }

    pub(super) fn register_file(&self, file: File) -> Result<Arc<RegisteredUsrbioFile>> {
        self.api.register_fd(file.as_raw_fd())?;
        Ok(Arc::new(RegisteredUsrbioFile {
            file,
            api: Arc::clone(&self.api),
        }))
    }

    /// Open (or reuse from LRU cache) a read-only segment file already registered
    /// with 3FS USRBIO.
    pub(super) fn open_cached_read_file(&self, path: &Path) -> Result<Option<Arc<RegisteredUsrbioFile>>> {
        {
            let mut cache = self.fd_cache.lock();
            if let Some(pos) = cache.iter().position(|(p, _)| p == path) {
                let entry = cache.remove(pos).unwrap();
                let handle = Arc::clone(&entry.1);
                cache.push_back(entry);
                return Ok(Some(handle));
            }
        }
        let file = match File::open(path) {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err.into()),
        };
        let reg = self.register_file(file)?;
        let mut cache = self.fd_cache.lock();
        if cache.len() >= REGISTERED_FD_CACHE_CAP {
            cache.pop_front();
        }
        cache.push_back((path.to_path_buf(), Arc::clone(&reg)));
        Ok(Some(reg))
    }

    pub(super) fn evict_cached_file(&self, path: &Path) {
        let mut cache = self.fd_cache.lock();
        cache.retain(|(p, _)| p != path);
    }

    fn pick_ring<'a>(
        rings: &'a [Mutex<UsrbioChannel>],
        cursor: &AtomicUsize,
    ) -> Result<parking_lot::MutexGuard<'a, UsrbioChannel>> {
        let n = rings.len();
        let start = cursor.fetch_add(1, Ordering::Relaxed) % n;
        for offset in 0..n {
            if let Some(guard) = rings[(start + offset) % n].try_lock() {
                if !guard.poisoned {
                    return Ok(guard);
                }
            }
        }
        for offset in 0..n {
            let guard = rings[(start + offset) % n].lock();
            if !guard.poisoned {
                return Ok(guard);
            }
        }
        Err(DataFlowError::Quarantined(
            "all 3FS USRBIO rings are quarantined after unresolved completions".into(),
        ))
    }

    fn create_channel(
        api: &UsrbioApi,
        mount: *const c_char,
        entries: usize,
        buffer_bytes: usize,
        for_read: bool,
    ) -> Result<UsrbioChannel> {
        let mut ior: Box<Hf3fsIor> = Box::new(unsafe { std::mem::zeroed() });
        let mut iov: Box<Hf3fsIov> = Box::new(unsafe { std::mem::zeroed() });
        let rc = api.create_ior(&mut *ior, mount, entries, for_read);
        if rc != 0 {
            return Err(DataFlowError::Transfer(format!(
                "hf3fs_iorcreate failed (for_read={for_read}, rc={rc})"
            )));
        }
        let rc = unsafe { (api.iovcreate)(&mut *iov, mount, buffer_bytes, 0, NUMA_ANY) };
        if rc != 0 {
            unsafe { (api.iordestroy)(&mut *ior) };
            return Err(DataFlowError::Transfer(format!(
                "hf3fs_iovcreate failed (for_read={for_read}, bytes={buffer_bytes}, rc={rc})"
            )));
        }
        if let Some(unlink) = api.iovunlink {
            unsafe { unlink(&mut *iov) };
        }
        Ok(UsrbioChannel {
            ior,
            iov,
            entries,
            buffer_bytes,
            poisoned: false,
        })
    }

    fn destroy_channel(api: &UsrbioApi, mut channel: UsrbioChannel) {
        if channel.poisoned {
            std::mem::forget(channel.ior);
            std::mem::forget(channel.iov);
            return;
        }
        unsafe {
            (api.iovdestroy)(&mut *channel.iov);
            (api.iordestroy)(&mut *channel.ior);
        }
    }

    fn deadline_timespec(&self) -> libc::timespec {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts); }
        let add_sec = (self.timeout_ms / 1000) as libc::time_t;
        let add_nsec = ((self.timeout_ms % 1000) * 1_000_000) as libc::c_long;
        ts.tv_sec += add_sec;
        ts.tv_nsec += add_nsec;
        if ts.tv_nsec >= 1_000_000_000 {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1_000_000_000;
        }
        ts
    }

    fn submit_and_wait_batch(
        &self,
        channel: &mut UsrbioChannel,
        iov: &Hf3fsIov,
        for_read: bool,
        items: &[(c_int, u64, usize, usize)],
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let mut indexes = Vec::with_capacity(items.len());
        for (idx, &(fd, file_off, iov_off, len)) in items.iter().enumerate() {
            let prep = unsafe {
                (self.api.prep_io)(
                    &*channel.ior,
                    iov,
                    for_read,
                    iov.base.add(iov_off).cast(),
                    fd,
                    file_off as usize,
                    len as u64,
                    (idx + 1) as *const c_void,
                )
            };
            if prep < 0 {
                if !indexes.is_empty() {
                    channel.poisoned = true;
                    return Err(DataFlowError::Quarantined(format!(
                        "hf3fs_prep_io partial failure after {} preps: {prep}",
                        indexes.len()
                    )));
                }
                return Err(DataFlowError::Transfer(format!("hf3fs_prep_io failed: {prep}")));
            }
            indexes.push(prep);
        }
        let rc = unsafe { (self.api.submit_ios)(&*channel.ior) };
        if rc != 0 {
            channel.poisoned = true;
            return Err(DataFlowError::Quarantined(format!(
                "hf3fs_submit_ios failed with live preps: {rc}"
            )));
        }
        let mut results: Vec<Option<i64>> = vec![None; items.len()];
        let mut remaining = items.len();
        let mut cqes = vec![Hf3fsCqe::default(); items.len()];
        let deadline = self.deadline_timespec();
        while remaining > 0 {
            let got = unsafe {
                (self.api.wait_for_ios)(
                    &*channel.ior,
                    cqes.as_mut_ptr(),
                    remaining as c_int,
                    1,
                    &deadline,
                )
            };
            if got == -(libc::EINTR) {
                continue;
            }
            if got <= 0 || got as usize > remaining {
                channel.poisoned = true;
                return Err(DataFlowError::Quarantined(format!(
                    "hf3fs_wait_for_ios timed out/failed with {remaining} unresolved IOs (rc={got})"
                )));
            }
            for cqe in &cqes[..got as usize] {
                let Some(slot) = (cqe.userdata as usize).checked_sub(1).filter(|&i| i < items.len()) else {
                    channel.poisoned = true;
                    return Err(DataFlowError::Quarantined("3FS invalid CQE userdata".into()));
                };
                if results[slot].is_some() || cqe.index != indexes[slot] {
                    channel.poisoned = true;
                    return Err(DataFlowError::Quarantined("3FS mismatched CQE index".into()));
                }
                results[slot] = Some(cqe.result);
                remaining -= 1;
            }
        }
        for (idx, res) in results.into_iter().enumerate() {
            let expected = items[idx].3 as i64;
            let got = res.unwrap_or(-1);
            if got != expected {
                return Err(DataFlowError::Transfer(format!(
                    "3FS USRBIO short/failed transfer: got={got} expected={expected}"
                )));
            }
        }
        Ok(())
    }

    /// Zero-copy direct transfer between registered 3FS file(s) and a
    /// `WrappedUsrbioSlab` (`hf3fs_iovwrap`), eliminating staging `memcpy`.
    pub(super) fn try_direct_slab_io(
        &self,
        slab: &BackingSlab,
        for_read: bool,
        ops: &[(c_int, u64, usize, usize)],
    ) -> Result<bool> {
        let Some(wrapped) = slab
            .transport_registration()
            .and_then(|r| r.as_any().downcast_ref::<WrappedUsrbioSlab>())
        else {
            return Ok(false);
        };
        if ops.is_empty() {
            return Ok(true);
        }
        let mut channel = if for_read {
            Self::pick_ring(&self.read_rings, &self.read_cursor)?
        } else {
            Self::pick_ring(&self.write_rings, &self.write_cursor)?
        };
        let max_entries = channel.entries.max(1);
        for chunk in ops.chunks(max_entries) {
            self.submit_and_wait_batch(&mut channel, &wrapped.iov, for_read, chunk)?;
        }
        Ok(true)
    }

    pub(super) fn read_exact_registered(&self, fd: c_int, offset: u64, dst: &mut [u8]) -> Result<()> {
        let mut channel = Self::pick_ring(&self.read_rings, &self.read_cursor)?;
        let cap = channel.buffer_bytes;
        let mut done = 0usize;
        while done < dst.len() {
            let chunk = (dst.len() - done).min(cap);
            let iov_ptr: *const Hf3fsIov = &*channel.iov;
            let iov_base = channel.iov.base;
            self.submit_and_wait_batch(
                &mut channel,
                unsafe { &*iov_ptr },
                true,
                &[(fd, offset + done as u64, 0, chunk)],
            )?;
            unsafe {
                std::ptr::copy_nonoverlapping(iov_base, dst[done..done + chunk].as_mut_ptr(), chunk);
            }
            done += chunk;
        }
        Ok(())
    }

    pub(super) fn write_all_registered(&self, fd: c_int, offset: u64, src: &[u8]) -> Result<()> {
        let mut channel = Self::pick_ring(&self.write_rings, &self.write_cursor)?;
        let cap = channel.buffer_bytes;
        let mut done = 0usize;
        while done < src.len() {
            let chunk = (src.len() - done).min(cap);
            let iov_ptr: *const Hf3fsIov = &*channel.iov;
            let iov_base = channel.iov.base;
            unsafe {
                std::ptr::copy_nonoverlapping(src[done..done + chunk].as_ptr(), iov_base, chunk);
            }
            self.submit_and_wait_batch(
                &mut channel,
                unsafe { &*iov_ptr },
                false,
                &[(fd, offset + done as u64, 0, chunk)],
            )?;
            done += chunk;
        }
        Ok(())
    }

    pub(super) fn read_exact(&self, fd: c_int, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.api.register_fd(fd)?;
        let res = self.read_exact_registered(fd, offset, dst);
        self.api.deregister_fd(fd);
        res
    }

    pub(super) fn write_all(&self, fd: c_int, offset: u64, src: &[u8]) -> Result<()> {
        self.api.register_fd(fd)?;
        let res = self.write_all_registered(fd, offset, src);
        self.api.deregister_fd(fd);
        res
    }

    pub(super) fn batch_read(&self, ops: &mut [(c_int, u64, &mut [u8])], already_registered: bool) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let mut registered = Vec::new();
        if !already_registered {
            for &(fd, _, _) in ops.iter() {
                if !registered.contains(&fd) {
                    if let Err(err) = self.api.register_fd(fd) {
                        for reg in registered { self.api.deregister_fd(reg); }
                        return Err(err);
                    }
                    registered.push(fd);
                }
            }
        }
        let res = (|| -> Result<()> {
            let mut channel = Self::pick_ring(&self.read_rings, &self.read_cursor)?;
            let max_entries = channel.entries.max(1);
            let cap = channel.buffer_bytes;
            let iov_ptr: *const Hf3fsIov = &*channel.iov;
            let iov_base = channel.iov.base;
            let mut idx = 0usize;
            while idx < ops.len() {
                if ops[idx].2.len() > cap {
                    let (fd, base_off, ref mut dst) = ops[idx];
                    let mut done = 0usize;
                    while done < dst.len() {
                        let chunk = (dst.len() - done).min(cap);
                        self.submit_and_wait_batch(
                            &mut channel,
                            unsafe { &*iov_ptr },
                            true,
                            &[(fd, base_off + done as u64, 0, chunk)],
                        )?;
                        unsafe {
                            std::ptr::copy_nonoverlapping(iov_base, dst[done..done + chunk].as_mut_ptr(), chunk);
                        }
                        done += chunk;
                    }
                    idx += 1;
                    continue;
                }
                let mut wave_end = idx;
                let mut used = 0usize;
                let mut batch = Vec::new();
                while wave_end < ops.len() && batch.len() < max_entries {
                    let len = ops[wave_end].2.len();
                    if used + len > cap {
                        break;
                    }
                    batch.push((ops[wave_end].0, ops[wave_end].1, used, len));
                    used += len;
                    wave_end += 1;
                }
                self.submit_and_wait_batch(&mut channel, unsafe { &*iov_ptr }, true, &batch)?;
                for (local_i, &(_, _, buf_off, len)) in batch.iter().enumerate() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            iov_base.add(buf_off),
                            ops[idx + local_i].2.as_mut_ptr(),
                            len,
                        );
                    }
                }
                idx = wave_end;
            }
            Ok(())
        })();
        for reg in registered {
            self.api.deregister_fd(reg);
        }
        res
    }
}

impl Drop for UsrbioDriver {
    fn drop(&mut self) {
        self.fd_cache.lock().clear();
        for ring in std::mem::take(&mut self.read_rings) {
            Self::destroy_channel(&self.api, ring.into_inner());
        }
        for ring in std::mem::take(&mut self.write_rings) {
            Self::destroy_channel(&self.api, ring.into_inner());
        }
    }
}

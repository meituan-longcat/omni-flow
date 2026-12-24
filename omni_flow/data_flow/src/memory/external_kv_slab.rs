//! Dual-registered OS-aligned staging slab pool for zero-copy direct
//! `GPU/NPU <-> ExternalKv (3FS USRBIO / 3FS vnext KVCache / POSIX O_DIRECT)`.
//!
//! Each slab is backed by 4 KiB-aligned, prefaulted OS pages (anonymous `mmap`
//! or `/dev/shm` `O_TMPFILE` when 3FS USRBIO `hf3fs_iovwrap` is active) and can
//! be registered simultaneously with:
//! 1. The active accelerator driver (`cuMemHostRegister_v2` on CUDA GPU or
//!    `aclrtHostRegister` on Ascend NPU via `DeviceHostPin`), AND
//! 2. The external 3FS transport (`hf3fs_iovwrap` or `KvCacheLib::register_io_buf`).
//!
//! Safety invariant: if either Device DMA or 3FS I/O fails to prove retirement
//! (timeout / `Completion::Unknown`), the slab is marked quarantined and leaked
//! for the process lifetime so live hardware DMA can never corrupt recycled memory.

use crate::memory::backends::device::CudaHostPin as DeviceHostPin;
use crate::memory::DeviceKind;
use crate::types::{DataFlowError, Result};
use parking_lot::{Condvar, Mutex};
use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

const SLAB_PAGE_ALIGN: usize = 4096;
const SLAB_HUGEPAGE_THRESHOLD: usize = 2 * 1024 * 1024;

/// Optional transport-level registration handle bound to a slab's backing memory
/// (e.g. a 3FS `hf3fs_iovwrap` registration or 3FS `vnext` KVCache RDMA `IoBufHandle`).
pub(super) trait SlabTransportRegistration: Send + Sync {
    fn as_any(&self) -> &dyn std::any::Any;
}

pub(super) struct BackingSlab {
    pub(super) _id: usize,
    base: *mut u8,
    bytes: usize,
    _shm_file: Option<File>,
    device_pin: Option<DeviceHostPin>,
    transport_reg: Option<Box<dyn SlabTransportRegistration>>,
    quarantined: bool,
}

unsafe impl Send for BackingSlab {}
unsafe impl Sync for BackingSlab {}

impl BackingSlab {
    fn allocate(
        id: usize,
        bytes: usize,
        use_shm_tmpfile: bool,
        device_target: Option<(DeviceKind, u32)>,
    ) -> Result<Self> {
        let aligned = bytes
            .checked_add(SLAB_PAGE_ALIGN - 1)
            .map(|v| v & !(SLAB_PAGE_ALIGN - 1))
            .filter(|&v| v > 0 && v <= isize::MAX as usize)
            .ok_or_else(|| DataFlowError::Invalid("external_kv passthrough slab size overflow".into()))?;
        let (base, shm_file) = if use_shm_tmpfile {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .mode(0o600)
                .custom_flags(libc::O_TMPFILE)
                .open("/dev/shm")
                .map_err(|err| DataFlowError::Transfer(format!("external_kv slab /dev/shm O_TMPFILE: {err}")))?;
            let fd = file.as_raw_fd();
            if unsafe { libc::fallocate(fd, 0, 0, aligned as libc::off_t) } != 0 {
                return Err(DataFlowError::Transfer(format!(
                    "external_kv slab /dev/shm fallocate({aligned}): {}",
                    std::io::Error::last_os_error()
                )));
            }
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    aligned,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err(DataFlowError::Transfer(format!(
                    "external_kv slab /dev/shm mmap({aligned}): {}",
                    std::io::Error::last_os_error()
                )));
            }
            (ptr.cast::<u8>(), Some(file))
        } else {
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
                return Err(DataFlowError::Transfer(format!(
                    "external_kv slab anonymous mmap({aligned}): {}",
                    std::io::Error::last_os_error()
                )));
            }
            if aligned >= SLAB_HUGEPAGE_THRESHOLD {
                let _ = unsafe { libc::madvise(ptr, aligned, libc::MADV_HUGEPAGE) };
            }
            (ptr.cast::<u8>(), None)
        };
        // Prefault every OS page in the worker before any FUSE / RDMA / CUDA /
        // Ascend NPU registration so first-touch charges our process cgroup and
        // avoids page faults on the hot DMA / O_DIRECT path.
        for offset in (0..aligned).step_by(SLAB_PAGE_ALIGN) {
            unsafe { base.add(offset).write_volatile(0); }
        }
        let device_pin = device_target.and_then(|(kind, ordinal)| {
            DeviceHostPin::try_register_for_kind(kind, ordinal, base as usize, aligned)
        });
        Ok(Self {
            _id: id,
            base,
            bytes: aligned,
            _shm_file: shm_file,
            device_pin,
            transport_reg: None,
            quarantined: false,
        })
    }

    #[inline]
    pub(super) fn base_addr(&self) -> usize {
        self.base as usize
    }

    #[inline]
    pub(super) fn capacity(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub(super) fn device_registered(&self) -> bool {
        self.device_pin.is_some()
    }

    #[inline]
    pub(super) fn shm_file(&self) -> Option<&File> {
        self._shm_file.as_ref()
    }

    #[inline]
    pub(super) fn as_slice(&self, len: usize) -> &[u8] {
        assert!(len <= self.bytes);
        unsafe { std::slice::from_raw_parts(self.base, len) }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.bytes);
        unsafe { std::slice::from_raw_parts_mut(self.base, len) }
    }

    pub(super) fn set_transport_registration(&mut self, reg: Box<dyn SlabTransportRegistration>) {
        self.transport_reg = Some(reg);
    }

    pub(super) fn transport_registration(&self) -> Option<&dyn SlabTransportRegistration> {
        self.transport_reg.as_deref()
    }
}

impl Drop for BackingSlab {
    fn drop(&mut self) {
        if self.quarantined {
            // Retain OS mapping, device pin, and transport registration for the
            // process lifetime so unconfirmed DMA/RDMA cannot hit unmapped pages.
            std::mem::forget(self.transport_reg.take());
            std::mem::forget(self.device_pin.take());
            std::mem::forget(self._shm_file.take());
            return;
        }
        drop(self.transport_reg.take());
        if let Some(mut pin) = self.device_pin.take() {
            if pin.retire().is_err() {
                std::mem::forget(pin);
                return;
            }
        }
        if !self.base.is_null() {
            unsafe { libc::munmap(self.base.cast(), self.bytes); }
            self.base = std::ptr::null_mut();
        }
    }
}

struct PoolState {
    idle: VecDeque<BackingSlab>,
    closed: bool,
}

pub(super) struct PassthroughSlabPool {
    state: Mutex<PoolState>,
    available: Condvar,
    slab_bytes: usize,
    slab_count: usize,
    quarantined_count: AtomicU64,
}

impl PassthroughSlabPool {
    pub(super) fn new<F>(
        slab_count: usize,
        slab_bytes: usize,
        use_shm_tmpfile: bool,
        device_target: Option<(DeviceKind, u32)>,
        mut register_transport: F,
    ) -> Result<Arc<Self>>
    where
        F: FnMut(&mut BackingSlab) -> Result<()>,
    {
        if slab_count == 0 || slab_bytes < SLAB_PAGE_ALIGN {
            return Err(DataFlowError::Invalid("invalid external_kv passthrough slab pool geometry".into()));
        }
        let mut idle = VecDeque::with_capacity(slab_count);
        for id in 0..slab_count {
            let mut slab = BackingSlab::allocate(id, slab_bytes, use_shm_tmpfile, device_target)?;
            register_transport(&mut slab)?;
            idle.push_back(slab);
        }
        let actual_bytes = idle.front().map_or(slab_bytes, BackingSlab::capacity);
        Ok(Arc::new(Self {
            state: Mutex::new(PoolState { idle, closed: false }),
            available: Condvar::new(),
            slab_bytes: actual_bytes,
            slab_count,
            quarantined_count: AtomicU64::new(0),
        }))
    }

    #[inline]
    pub(super) fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    #[inline]
    #[allow(dead_code)]
    pub(super) fn slab_count(&self) -> usize {
        self.slab_count
    }

    #[inline]
    pub(super) fn quarantined_count(&self) -> u64 {
        self.quarantined_count.load(Ordering::Relaxed)
    }

    pub(super) fn close(&self) {
        let mut state = self.state.lock();
        state.closed = true;
        self.available.notify_all();
    }

    pub(super) fn checkout_blocking(self: &Arc<Self>) -> Option<SlabLease> {
        let mut state = self.state.lock();
        loop {
            if state.closed {
                return None;
            }
            if let Some(slab) = state.idle.pop_front() {
                return Some(SlabLease {
                    slab: Some(slab),
                    pool: Arc::clone(self),
                });
            }
            if self.quarantined_count.load(Ordering::Acquire) as usize >= self.slab_count {
                return None;
            }
            self.available.wait(&mut state);
        }
    }

    #[allow(dead_code)]
    pub(super) fn try_checkout(self: &Arc<Self>) -> Option<SlabLease> {
        let mut state = self.state.lock();
        if state.closed {
            return None;
        }
        state.idle.pop_front().map(|slab| SlabLease {
            slab: Some(slab),
            pool: Arc::clone(self),
        })
    }
}

pub(super) struct SlabLease {
    slab: Option<BackingSlab>,
    pool: Arc<PassthroughSlabPool>,
}

impl SlabLease {
    #[inline]
    pub(super) fn slab(&self) -> &BackingSlab {
        self.slab.as_ref().expect("active slab lease")
    }

    #[inline]
    pub(super) fn slab_mut(&mut self) -> &mut BackingSlab {
        self.slab.as_mut().expect("active slab lease")
    }

    /// Permanently quarantine this slab after an uncertain DMA or 3FS completion.
    pub(super) fn quarantine(mut self) {
        if let Some(mut slab) = self.slab.take() {
            slab.quarantined = true;
            self.pool.quarantined_count.fetch_add(1, Ordering::AcqRel);
            self.pool.available.notify_all();
            drop(slab);
        }
    }
}

impl Drop for SlabLease {
    fn drop(&mut self) {
        if let Some(slab) = self.slab.take() {
            let mut state = self.pool.state.lock();
            if state.closed {
                drop(state);
                drop(slab);
            } else {
                state.idle.push_back(slab);
                self.pool.available.notify_one();
            }
        }
    }
}

use crate::types::{DataFlowError, Result};
use super::super::backend::{Backing, ByteStorage};
use std::{
    alloc::{alloc_zeroed, dealloc, Layout},
    any::Any,
    fs::{File, OpenOptions},
    os::fd::AsRawFd,
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use parking_lot::Mutex;

use super::{DIRECT_IO_ALIGNMENT, MAX_IOV_COUNT};

/// Resolve primary directory plus any optional extra NVMe stripe directories
/// configured via `OMNI_FLOW_SSD_EXTRA_DIRS` (comma- or colon-separated
/// absolute paths). Deduplicates paths and skips non-existent entries safely.
pub(crate) fn resolve_stripe_directories(primary: &Path) -> Vec<PathBuf> {
    #[allow(unused_mut)]
    let mut dirs = vec![primary.to_path_buf()];
    #[cfg(not(test))]
    if let Ok(raw) = std::env::var("OMNI_FLOW_SSD_EXTRA_DIRS") {
        for token in raw.split([',', ':']) {
            let trimmed = token.trim();
            if trimmed.is_empty() {
                continue;
            }
            let candidate = PathBuf::from(trimmed);
            if candidate.is_absolute() && candidate.is_dir() && !dirs.contains(&candidate) {
                dirs.push(candidate);
            }
        }
    }
    dirs
}

/// Shards (independent preallocated files) per NVMe directory, inspired by
/// 3FS ChunkEngine multi-file slabs to break per-inode lock contention on
/// Linux ext4/XFS. Because each shard uses a single `O_DIRECT` fd via
/// `fcntl(F_SETFL, O_DIRECT)`, 2 shards per directory keep total open fds at 2.
fn resolve_shards_per_dir() -> usize {
    if let Ok(raw) = std::env::var("OMNI_FLOW_SSD_FILES_PER_DIR") {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            return parsed.clamp(1, 32);
        }
    }
    #[cfg(test)]
    {
        1
    }
    #[cfg(not(test))]
    {
        2
    }
}

fn expand_shard_directories(directories: &[PathBuf], slots: usize) -> Vec<PathBuf> {
    let shards_per_dir = resolve_shards_per_dir();
    let total_wanted = directories.len().saturating_mul(shards_per_dir).min(slots.max(1));
    let mut out = Vec::with_capacity(total_wanted);
    for round in 0..shards_per_dir {
        for dir in directories {
            if out.len() >= total_wanted {
                break;
            }
            let _ = round;
            out.push(dir.clone());
        }
    }
    if out.is_empty() && !directories.is_empty() {
        out.push(directories[0].clone());
    }
    out
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DirectIoMode {
    Auto,
    On,
    Off,
}

fn direct_io_mode() -> DirectIoMode {
    match std::env::var("OMNI_FLOW_FILE_DIRECT_IO")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "off" | "false" | "disabled") => DirectIoMode::Off,
        Some("1" | "on" | "true" | "enabled") => DirectIoMode::On,
        _ => DirectIoMode::Auto,
    }
}

#[inline]
fn is_direct_aligned(offset: u64, ptr: usize, len: usize) -> bool {
    let mask = DIRECT_IO_ALIGNMENT - 1;
    len > 0 && (offset as usize & mask) == 0 && (ptr & mask) == 0 && (len & mask) == 0
}

#[inline]
fn align_up_4k(value: usize) -> Option<usize> {
    value
        .checked_add(DIRECT_IO_ALIGNMENT - 1)
        .map(|v| v & !(DIRECT_IO_ALIGNMENT - 1))
}

#[inline]
fn align_down_4k_u64(value: u64) -> u64 {
    value & !((DIRECT_IO_ALIGNMENT as u64) - 1)
}

struct DirectBounce {
    ptr: *mut u8,
    layout: Layout,
}

impl DirectBounce {
    fn zeroed(len: usize) -> std::io::Result<Self> {
        let layout = Layout::from_size_align(len, DIRECT_IO_ALIGNMENT)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "direct bounce layout"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(std::io::Error::new(std::io::ErrorKind::OutOfMemory, "direct bounce alloc"));
        }
        Ok(Self { ptr, layout })
    }
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for DirectBounce {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout); }
    }
}

fn try_enable_direct_on_fd(file: &File, align_unit: usize) -> bool {
    let mode = direct_io_mode();
    if mode == DirectIoMode::Off {
        return false;
    }
    if align_unit < DIRECT_IO_ALIGNMENT || !align_unit.is_multiple_of(DIRECT_IO_ALIGNMENT) {
        return false;
    }
    let fd = file.as_raw_fd();
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return false;
    }
    if (flags & libc::O_DIRECT) != 0 {
        return true;
    }
    unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_DIRECT) == 0 }
}

fn pread_exact_direct(fd: libc::c_int, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let read = unsafe {
            libc::pread(
                fd,
                buf.as_mut_ptr().cast(),
                buf.len(),
                offset as libc::off_t,
            )
        };
        if read < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
        if read == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short O_DIRECT read",
            ));
        }
        let n = read as usize;
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

fn pwrite_all_direct(fd: libc::c_int, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let written = unsafe {
            libc::pwrite(
                fd,
                buf.as_ptr().cast(),
                buf.len(),
                offset as libc::off_t,
            )
        };
        if written < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
        if written == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "zero-length O_DIRECT write",
            ));
        }
        let n = written as usize;
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

fn preadv_exact_direct(fd: libc::c_int, slices: &mut [&mut [u8]], mut offset: u64) -> std::io::Result<()> {
    let mut idx = 0usize;
    let mut inner_off = 0usize;
    while idx < slices.len() {
        let mut iovs: Vec<libc::iovec> = Vec::with_capacity((slices.len() - idx).min(MAX_IOV_COUNT));
        let mut expected = 0usize;
        let mut cur = idx;
        let mut first_off = inner_off;
        while cur < slices.len() && iovs.len() < MAX_IOV_COUNT {
            let slice = &mut slices[cur][first_off..];
            first_off = 0;
            if !slice.is_empty() {
                iovs.push(libc::iovec {
                    iov_base: slice.as_mut_ptr().cast(),
                    iov_len: slice.len(),
                });
                expected += slice.len();
            }
            cur += 1;
        }
        if iovs.is_empty() {
            break;
        }
        let n = unsafe {
            libc::preadv(
                fd,
                iovs.as_ptr(),
                iovs.len() as libc::c_int,
                offset as libc::off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short O_DIRECT preadv",
            ));
        }
        let mut consumed = n as usize;
        offset += consumed as u64;
        if consumed == expected {
            idx = cur;
            inner_off = 0;
        } else {
            while idx < slices.len() && consumed > 0 {
                let avail = slices[idx].len() - inner_off;
                if consumed >= avail {
                    consumed -= avail;
                    idx += 1;
                    inner_off = 0;
                } else {
                    inner_off += consumed;
                    consumed = 0;
                }
            }
        }
    }
    Ok(())
}

fn pwritev_all_direct(fd: libc::c_int, slices: &[&[u8]], mut offset: u64) -> std::io::Result<()> {
    let mut idx = 0usize;
    let mut inner_off = 0usize;
    while idx < slices.len() {
        let mut iovs: Vec<libc::iovec> = Vec::with_capacity((slices.len() - idx).min(MAX_IOV_COUNT));
        let mut expected = 0usize;
        let mut cur = idx;
        let mut first_off = inner_off;
        while cur < slices.len() && iovs.len() < MAX_IOV_COUNT {
            let slice = &slices[cur][first_off..];
            first_off = 0;
            if !slice.is_empty() {
                iovs.push(libc::iovec {
                    iov_base: slice.as_ptr() as *mut libc::c_void,
                    iov_len: slice.len(),
                });
                expected += slice.len();
            }
            cur += 1;
        }
        if iovs.is_empty() {
            break;
        }
        let n = unsafe {
            libc::pwritev(
                fd,
                iovs.as_ptr(),
                iovs.len() as libc::c_int,
                offset as libc::off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "zero-length O_DIRECT pwritev",
            ));
        }
        let mut consumed = n as usize;
        offset += consumed as u64;
        if consumed == expected {
            idx = cur;
            inner_off = 0;
        } else {
            while idx < slices.len() && consumed > 0 {
                let avail = slices[idx].len() - inner_off;
                if consumed >= avail {
                    consumed -= avail;
                    idx += 1;
                    inner_off = 0;
                } else {
                    inner_off += consumed;
                    consumed = 0;
                }
            }
        }
    }
    Ok(())
}

struct FileStripe {
    file: File,
    direct_enabled: bool,
    file_bytes: u64,
    rmw_lock: Mutex<()>,
}

impl Drop for FileStripe {
    fn drop(&mut self) {
        if self.direct_enabled {
            let fd = self.file.as_raw_fd();
            super::gds::deregister_fd_if_active(fd);
            super::io_uring::deregister_fd_if_active(fd);
        }
    }
}

impl FileStripe {
    fn initialize(file: File, size: u64, align_unit: usize, durability: FileDurability) -> Result<Self> {
        file.set_len(size)?;
        if size > 0 && align_unit >= DIRECT_IO_ALIGNMENT && align_unit.is_multiple_of(DIRECT_IO_ALIGNMENT) {
            let _ = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, size as libc::off_t) };
        }
        if durability == FileDurability::SyncData {
            file.sync_data()?;
        }
        let direct_enabled = try_enable_direct_on_fd(&file, align_unit);
        Ok(Self {
            file,
            direct_enabled,
            file_bytes: size,
            rmw_lock: Mutex::new(()),
        })
    }
    #[inline]
    fn direct_fd(&self) -> Option<std::os::fd::RawFd> {
        self.direct_enabled.then(|| self.file.as_raw_fd())
    }
    fn read_unaligned_direct(&self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| DataFlowError::Invalid("direct bounce read overflow".into()))?;
        let aligned_start = align_down_4k_u64(offset);
        let aligned_end = ((end + (DIRECT_IO_ALIGNMENT as u64) - 1) & !((DIRECT_IO_ALIGNMENT as u64) - 1))
            .min(align_down_4k_u64(self.file_bytes).max(end));
        let span = (aligned_end - aligned_start) as usize;
        let span_aligned = align_up_4k(span)
            .ok_or_else(|| DataFlowError::Invalid("direct bounce span overflow".into()))?;
        let bounce = DirectBounce::zeroed(span_aligned)?;
        let read = unsafe {
            libc::pread(
                self.file.as_raw_fd(),
                bounce.ptr.cast(),
                span_aligned,
                aligned_start as libc::off_t,
            )
        };
        if read < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let head = (offset - aligned_start) as usize;
        if (read as usize) < head + bytes.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short unaligned O_DIRECT read",
            )
            .into());
        }
        bytes.copy_from_slice(&bounce.as_slice()[head..head + bytes.len()]);
        Ok(())
    }
    fn write_unaligned_direct(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| DataFlowError::Invalid("direct bounce write overflow".into()))?;
        let aligned_start = align_down_4k_u64(offset);
        let aligned_end = (end + (DIRECT_IO_ALIGNMENT as u64) - 1) & !((DIRECT_IO_ALIGNMENT as u64) - 1);
        let span = (aligned_end - aligned_start) as usize;
        let head = (offset - aligned_start) as usize;
        let mut bounce = DirectBounce::zeroed(span)?;
        // Serialize unaligned read-modify-write edges on the same stripe.
        let _guard = self.rmw_lock.lock();
        let partial_head = head != 0;
        let partial_tail = end != aligned_end;
        if partial_head || partial_tail {
            let read = unsafe {
                libc::pread(
                    self.file.as_raw_fd(),
                    bounce.ptr.cast(),
                    span,
                    aligned_start as libc::off_t,
                )
            };
            if read < 0 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
        bounce.as_mut_slice()[head..head + bytes.len()].copy_from_slice(bytes);
        pwrite_all_direct(self.file.as_raw_fd(), bounce.as_slice(), aligned_start)?;
        Ok(())
    }
    fn read_at_offset(&self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        if self.direct_enabled {
            if is_direct_aligned(offset, bytes.as_ptr() as usize, bytes.len()) {
                match pread_exact_direct(self.file.as_raw_fd(), bytes, offset) {
                    Ok(()) => return Ok(()),
                    Err(err) if matches!(err.raw_os_error(), Some(libc::EINVAL | libc::EFAULT)) => {}
                    Err(err) => return Err(err.into()),
                }
            }
            return self.read_unaligned_direct(offset, bytes);
        }
        self.file.read_exact_at(bytes, offset)?;
        Ok(())
    }
    fn write_at_offset(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        if self.direct_enabled {
            if is_direct_aligned(offset, bytes.as_ptr() as usize, bytes.len()) {
                match pwrite_all_direct(self.file.as_raw_fd(), bytes, offset) {
                    Ok(()) => return Ok(()),
                    Err(err) if matches!(err.raw_os_error(), Some(libc::EINVAL | libc::EFAULT)) => {}
                    Err(err) => return Err(err.into()),
                }
            }
            return self.write_unaligned_direct(offset, bytes);
        }
        self.file.write_all_at(bytes, offset)?;
        Ok(())
    }
    fn read_vectored_at(&self, offset: u64, slices: &mut [&mut [u8]]) -> Result<()> {
        if self.direct_enabled {
            let all_aligned = (offset as usize & (DIRECT_IO_ALIGNMENT - 1)) == 0
                && !slices.is_empty()
                && slices.iter().all(|s| {
                    !s.is_empty()
                        && (s.as_ptr() as usize & (DIRECT_IO_ALIGNMENT - 1)) == 0
                        && (s.len() & (DIRECT_IO_ALIGNMENT - 1)) == 0
                });
            if all_aligned {
                match preadv_exact_direct(self.file.as_raw_fd(), slices, offset) {
                    Ok(()) => return Ok(()),
                    Err(err) if matches!(err.raw_os_error(), Some(libc::EINVAL | libc::EFAULT)) => {}
                    Err(err) => return Err(err.into()),
                }
            }
            let mut cur = offset;
            for slice in slices.iter_mut() {
                self.read_at_offset(cur, slice)?;
                cur += slice.len() as u64;
            }
            return Ok(());
        }
        let mut cur = offset;
        for slice in slices.iter_mut() {
            self.file.read_exact_at(slice, cur)?;
            cur += slice.len() as u64;
        }
        Ok(())
    }
    fn write_vectored_at(&self, offset: u64, slices: &[&[u8]]) -> Result<()> {
        if self.direct_enabled {
            let all_aligned = (offset as usize & (DIRECT_IO_ALIGNMENT - 1)) == 0
                && !slices.is_empty()
                && slices.iter().all(|s| {
                    !s.is_empty()
                        && (s.as_ptr() as usize & (DIRECT_IO_ALIGNMENT - 1)) == 0
                        && (s.len() & (DIRECT_IO_ALIGNMENT - 1)) == 0
                });
            if all_aligned {
                match pwritev_all_direct(self.file.as_raw_fd(), slices, offset) {
                    Ok(()) => return Ok(()),
                    Err(err) if matches!(err.raw_os_error(), Some(libc::EINVAL | libc::EFAULT)) => {}
                    Err(err) => return Err(err.into()),
                }
            }
            let mut cur = offset;
            for slice in slices {
                self.write_at_offset(cur, slice)?;
                cur += slice.len() as u64;
            }
            return Ok(());
        }
        let mut cur = offset;
        for slice in slices {
            self.file.write_all_at(slice, cur)?;
            cur += slice.len() as u64;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileDurability {
    /// OS visibility only; this is not restartable metadata.
    Buffered,
    /// sync_data must finish before successful completion.
    SyncData,
}

pub(in crate::memory) struct FileStorage {
    stripes: Vec<FileStripe>,
    page_bytes: usize,
    total_bytes: usize,
    durability: FileDurability,
    nowait_unsupported: AtomicBool,
}
impl FileStorage {
    pub fn new(path: &Path, slots: usize, page_bytes: usize, durability: FileDurability) -> Result<Self> {
        let file = OpenOptions::new().read(true).write(true).create_new(true).mode(0o600).open(path)?;
        Self::initialize(file, slots, page_bytes, durability)
    }
    pub fn temporary(directory: &Path, slots: usize, page_bytes: usize, durability: FileDurability) -> Result<Self> {
        let dirs = resolve_stripe_directories(directory);
        Self::temporary_striped(&dirs, slots, page_bytes, durability)
    }
    pub fn temporary_striped(
        directories: &[PathBuf],
        slots: usize,
        page_bytes: usize,
        durability: FileDurability,
    ) -> Result<Self> {
        if directories.is_empty() {
            return Err(DataFlowError::Invalid("file pool requires at least one directory".into()));
        }
        let size = (slots as u64).checked_mul(page_bytes as u64).filter(|n| *n <= i64::MAX as u64)
            .ok_or_else(|| DataFlowError::Invalid("file pool size overflow".into()))?;
        let shard_dirs = expand_shard_directories(directories, slots);
        let stripe_count = shard_dirs.len();
        let mut stripes = Vec::with_capacity(stripe_count);
        for (idx, dir) in shard_dirs.iter().enumerate() {
            let file = tempfile::tempfile_in(dir)?;
            if file.metadata()?.nlink() != 0 {
                return Err(DataFlowError::Invalid("temporary cache backing could not be unlinked".into()));
            }
            let stripe_slots = slots.div_ceil(stripe_count).saturating_sub(usize::from(idx >= (slots % stripe_count) && (slots % stripe_count) != 0));
            let stripe_bytes = (stripe_slots as u64)
                .checked_mul(page_bytes as u64)
                .filter(|n| *n <= i64::MAX as u64)
                .ok_or_else(|| DataFlowError::Invalid("file stripe size overflow".into()))?;
            stripes.push(FileStripe::initialize(file, stripe_bytes, page_bytes, durability)?);
        }
        Ok(Self {
            stripes,
            page_bytes,
            total_bytes: size as usize,
            durability,
            nowait_unsupported: AtomicBool::new(false),
        })
    }
    fn initialize(file: File, slots: usize, page_bytes: usize, durability: FileDurability) -> Result<Self> {
        let size = (slots as u64).checked_mul(page_bytes as u64).filter(|n| *n <= i64::MAX as u64)
            .ok_or_else(|| DataFlowError::Invalid("file pool size overflow".into()))?;
        let stripe = FileStripe::initialize(file, size, page_bytes, durability)?;
        Ok(Self {
            stripes: vec![stripe],
            page_bytes,
            total_bytes: size as usize,
            durability,
            nowait_unsupported: AtomicBool::new(false),
        })
    }
    #[inline]
    fn locate_slot(&self, slot: usize, offset: usize) -> (&FileStripe, u64) {
        let n = self.stripes.len();
        let stripe_idx = slot % n;
        let local_slot = slot / n;
        (&self.stripes[stripe_idx], (local_slot * self.page_bytes + offset) as u64)
    }
}
impl Backing for FileStorage {
    fn byte_io(&self) -> Option<&dyn ByteStorage> { Some(self) }
    fn total_bytes(&self) -> Option<usize> { Some(self.total_bytes) }
}
impl ByteStorage for FileStorage {
    fn as_any(&self) -> &dyn Any { self }
    fn read(&self, slot: usize, offset: usize, bytes: &mut [u8]) -> Result<()> {
        let (stripe, off) = self.locate_slot(slot, offset);
        stripe.read_at_offset(off, bytes)
    }
    fn try_read(&self, slot: usize, offset: usize, bytes: &mut [u8]) -> Result<bool> {
        if bytes.is_empty() { return Ok(true); }
        if self.nowait_unsupported.load(Ordering::Relaxed) { return Ok(false); }
        let (stripe, off) = self.locate_slot(slot, offset);
        if stripe.direct_enabled {
            return Ok(false);
        }
        let mut vector=libc::iovec {iov_base:bytes.as_mut_ptr().cast(),iov_len:bytes.len()};
        // The buffer/pin lives through this syscall. RWF_NOWAIT never submits
        // deferred IO; unsupported/cold/partial reads use the owned IO lane.
        let read=unsafe {libc::preadv2(stripe.file.as_raw_fd(), &mut vector, 1,
            off as libc::off_t, libc::RWF_NOWAIT)};
        if read>=0 { return Ok(read as usize == bytes.len()); }
        let error=std::io::Error::last_os_error();
        match error.raw_os_error() {
            Some(libc::EAGAIN | libc::EINTR) => Ok(false),
            Some(libc::EOPNOTSUPP | libc::ENOSYS | libc::EINVAL) => {
                self.nowait_unsupported.store(true,Ordering::Relaxed); Ok(false)
            },
            _ => Err(error.into()),
        }
    }
    fn write(&self, slot: usize, offset: usize, bytes: &[u8]) -> Result<()> {
        let (stripe, off) = self.locate_slot(slot, offset);
        stripe.write_at_offset(off, bytes)
    }
    fn flush(&self) -> Result<()> {
        if self.durability == FileDurability::SyncData {
            for stripe in &self.stripes {
                stripe.file.sync_data()?;
            }
        }
        Ok(())
    }
    fn read_at_byte(&self, byte_offset: usize, bytes: &mut [u8]) -> Result<()> {
        if byte_offset.checked_add(bytes.len()).is_none_or(|end| end > self.total_bytes) {
            return Err(DataFlowError::Invalid("file byte-offset read overflow".into()));
        }
        if self.stripes.len() == 1 {
            return self.stripes[0].read_at_offset(byte_offset as u64, bytes);
        }
        let mut done = 0usize;
        while done < bytes.len() {
            let pos = byte_offset + done;
            let slot = pos / self.page_bytes;
            let off = pos % self.page_bytes;
            let len = (self.page_bytes - off).min(bytes.len() - done);
            let (stripe, soff) = self.locate_slot(slot, off);
            stripe.read_at_offset(soff, &mut bytes[done..done + len])?;
            done += len;
        }
        Ok(())
    }
    fn try_read_at_byte(&self, byte_offset: usize, bytes: &mut [u8]) -> Result<bool> {
        if bytes.is_empty() { return Ok(true); }
        if byte_offset.checked_add(bytes.len()).is_none_or(|end| end > self.total_bytes) {
            return Err(DataFlowError::Invalid("file byte-offset try_read overflow".into()));
        }
        if self.stripes.len() > 1 || self.nowait_unsupported.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let stripe = &self.stripes[0];
        if stripe.direct_enabled {
            return Ok(false);
        }
        let mut vector = libc::iovec { iov_base: bytes.as_mut_ptr().cast(), iov_len: bytes.len() };
        let read = unsafe {
            libc::preadv2(
                stripe.file.as_raw_fd(),
                &mut vector,
                1,
                byte_offset as libc::off_t,
                libc::RWF_NOWAIT,
            )
        };
        if read >= 0 { return Ok(read as usize == bytes.len()); }
        let error = std::io::Error::last_os_error();
        match error.raw_os_error() {
            Some(libc::EAGAIN | libc::EINTR) => Ok(false),
            Some(libc::EOPNOTSUPP | libc::ENOSYS | libc::EINVAL) => {
                self.nowait_unsupported.store(true, Ordering::Relaxed);
                Ok(false)
            }
            _ => Err(error.into()),
        }
    }
    fn write_at_byte(&self, byte_offset: usize, bytes: &[u8]) -> Result<()> {
        if byte_offset.checked_add(bytes.len()).is_none_or(|end| end > self.total_bytes) {
            return Err(DataFlowError::Invalid("file byte-offset write overflow".into()));
        }
        if self.stripes.len() == 1 {
            return self.stripes[0].write_at_offset(byte_offset as u64, bytes);
        }
        let mut done = 0usize;
        while done < bytes.len() {
            let pos = byte_offset + done;
            let slot = pos / self.page_bytes;
            let off = pos % self.page_bytes;
            let len = (self.page_bytes - off).min(bytes.len() - done);
            let (stripe, soff) = self.locate_slot(slot, off);
            stripe.write_at_offset(soff, &bytes[done..done + len])?;
            done += len;
        }
        Ok(())
    }
    fn direct_fd_at(&self, slot: usize, offset: usize, len: usize) -> Option<(std::os::fd::RawFd, u64)> {
        if slot.checked_mul(self.page_bytes).is_none_or(|start| start >= self.total_bytes)
            || offset.checked_add(len).is_none_or(|end| end > self.page_bytes)
        {
            return None;
        }
        let (stripe, off) = self.locate_slot(slot, offset);
        let fd = stripe.direct_fd()?;
        let mask = DIRECT_IO_ALIGNMENT - 1;
        if len > 0 && (off as usize & mask) == 0 && (len & mask) == 0 {
            Some((fd, off))
        } else {
            None
        }
    }
}

/// Slot-Major Block-Outer packed NVMe/File volume shared across all aligned
/// components of a cold storage tier (e.g. 64 layers × K/V = 128 components).
///
/// Each logical slot `s` lays out `[comp_0 | comp_1 | ... | comp_{L-1}]`
/// contiguously on one NVMe stripe (`s % stripes.len()`), turning 128 tiny
/// 32 KiB random IOs + 128 `fdatasync`s into ONE contiguous multi-MB vectored
/// `O_DIRECT` `preadv`/`pwritev` + ONE `fdatasync` per stripe — while keeping
/// per-component `Backing`/`ByteStorage` views 100% transparent to upper layers.
pub struct PackedFileVolume {
    stripes: Vec<FileStripe>,
    slots: usize,
    slot_stride: usize,
    durability: FileDurability,
}

impl PackedFileVolume {
    pub(crate) fn new(
        directories: &[PathBuf],
        slots: usize,
        component_sizes: &[usize],
        durability: FileDurability,
    ) -> Result<(Arc<Self>, Vec<usize>)> {
        if directories.is_empty() || slots == 0 || component_sizes.is_empty() {
            return Err(DataFlowError::Invalid("packed file volume geometry".into()));
        }
        let mut offsets = Vec::with_capacity(component_sizes.len());
        let mut cursor = 0usize;
        // Enable O_DIRECT with per-component 4 KiB extent padding whenever at
        // least one component is 4 KiB-aligned (e.g. hybrid models mixing 64 KiB
        // KV layers with sub-4K/non-4K recurrent state). Every component lives
        // on its own 4 KiB-aligned disk extent on the same O_DIRECT fd, so
        // aligned KV components never lose zero-copy O_DIRECT / io_uring / GDS
        // and mixed direct/page-cache coherency hazards cannot occur.
        let any_component_direct_aligned = direct_io_mode() != DirectIoMode::Off
            && component_sizes
                .iter()
                .any(|&bytes| bytes >= DIRECT_IO_ALIGNMENT && bytes.is_multiple_of(DIRECT_IO_ALIGNMENT));
        for &bytes in component_sizes {
            if bytes == 0 {
                return Err(DataFlowError::Invalid("packed file component size".into()));
            }
            offsets.push(cursor);
            let extent = if any_component_direct_aligned {
                align_up_4k(bytes)
                    .ok_or_else(|| DataFlowError::Invalid("packed file component alignment overflow".into()))?
            } else {
                bytes
            };
            cursor = cursor
                .checked_add(extent)
                .ok_or_else(|| DataFlowError::Invalid("packed file slot stride overflow".into()))?;
        }
        let slot_stride = if any_component_direct_aligned && cursor >= DIRECT_IO_ALIGNMENT {
            align_up_4k(cursor)
                .ok_or_else(|| DataFlowError::Invalid("packed file slot stride alignment overflow".into()))?
        } else {
            cursor
        };
        let direct_align_unit = if any_component_direct_aligned { slot_stride } else { 0 };
        let shard_dirs = expand_shard_directories(directories, slots);
        let stripe_count = shard_dirs.len();
        let mut stripes = Vec::with_capacity(stripe_count);
        for (idx, dir) in shard_dirs.iter().enumerate() {
            let file = tempfile::tempfile_in(dir)?;
            if file.metadata()?.nlink() != 0 {
                return Err(DataFlowError::Invalid("packed temporary cache backing could not be unlinked".into()));
            }
            let stripe_slots = slots.div_ceil(stripe_count).saturating_sub(usize::from(idx >= (slots % stripe_count) && (slots % stripe_count) != 0));
            let stripe_bytes = (stripe_slots as u64)
                .checked_mul(slot_stride as u64)
                .filter(|n| *n <= i64::MAX as u64)
                .ok_or_else(|| DataFlowError::Invalid("packed file stripe size overflow".into()))?;
            stripes.push(FileStripe::initialize(file, stripe_bytes, direct_align_unit, durability)?);
        }
        Ok((
            Arc::new(Self {
                stripes,
                slots,
                slot_stride,
                durability,
            }),
            offsets,
        ))
    }
    #[inline]
    pub(in crate::memory) fn volume_id(&self) -> usize {
        self as *const Self as usize
    }
    #[inline]
    fn locate(&self, slot: usize, in_slot_offset: usize) -> Result<(&FileStripe, u64)> {
        if slot >= self.slots || in_slot_offset > self.slot_stride {
            return Err(DataFlowError::Invalid("packed file slot bounds".into()));
        }
        let n = self.stripes.len();
        let stripe = &self.stripes[slot % n];
        let local_slot = slot / n;
        Ok((stripe, (local_slot * self.slot_stride + in_slot_offset) as u64))
    }
    pub(in crate::memory) fn read_component(
        &self,
        slot: usize,
        comp_offset: usize,
        offset: usize,
        bytes: &mut [u8],
    ) -> Result<()> {
        let (stripe, off) = self.locate(slot, comp_offset + offset)?;
        stripe.read_at_offset(off, bytes)
    }
    pub(in crate::memory) fn write_component(
        &self,
        slot: usize,
        comp_offset: usize,
        offset: usize,
        bytes: &[u8],
    ) -> Result<()> {
        let (stripe, off) = self.locate(slot, comp_offset + offset)?;
        stripe.write_at_offset(off, bytes)
    }
    pub(in crate::memory) fn read_vectored_slot(
        &self,
        slot: usize,
        start_offset: usize,
        slices: &mut [&mut [u8]],
    ) -> Result<()> {
        let (stripe, off) = self.locate(slot, start_offset)?;
        stripe.read_vectored_at(off, slices)
    }
    pub(in crate::memory) fn write_vectored_slot(
        &self,
        slot: usize,
        start_offset: usize,
        slices: &[&[u8]],
    ) -> Result<()> {
        let (stripe, off) = self.locate(slot, start_offset)?;
        stripe.write_vectored_at(off, slices)
    }
    pub(in crate::memory) fn flush_all(&self) -> Result<()> {
        if self.durability == FileDurability::SyncData {
            for stripe in &self.stripes {
                stripe.file.sync_data()?;
            }
        }
        Ok(())
    }
    pub(in crate::memory) fn direct_fd_at(
        &self,
        slot: usize,
        in_slot_offset: usize,
        len: usize,
    ) -> Option<(std::os::fd::RawFd, u64)> {
        if in_slot_offset.checked_add(len).is_none_or(|end| end > self.slot_stride) {
            return None;
        }
        let (stripe, off) = self.locate(slot, in_slot_offset).ok()?;
        let fd = stripe.direct_fd()?;
        let mask = DIRECT_IO_ALIGNMENT - 1;
        if len > 0 && (off as usize & mask) == 0 && (len & mask) == 0 {
            Some((fd, off))
        } else {
            None
        }
    }
}

pub(in crate::memory) struct PackedFileView {
    volume: Arc<PackedFileVolume>,
    comp_offset: usize,
    page_bytes: usize,
    total_bytes: usize,
}

impl PackedFileView {
    pub(in crate::memory) fn new(
        volume: Arc<PackedFileVolume>,
        comp_offset: usize,
        page_bytes: usize,
    ) -> Result<Self> {
        let total_bytes = volume
            .slots
            .checked_mul(page_bytes)
            .ok_or_else(|| DataFlowError::Invalid("packed file view size overflow".into()))?;
        if comp_offset.checked_add(page_bytes).is_none_or(|end| end > volume.slot_stride) {
            return Err(DataFlowError::Invalid("packed file view exceeds slot stride".into()));
        }
        Ok(Self {
            volume,
            comp_offset,
            page_bytes,
            total_bytes,
        })
    }
}

impl Backing for PackedFileView {
    fn byte_io(&self) -> Option<&dyn ByteStorage> {
        Some(self)
    }
    fn total_bytes(&self) -> Option<usize> {
        Some(self.total_bytes)
    }
}

impl ByteStorage for PackedFileView {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn read(&self, slot: usize, offset: usize, bytes: &mut [u8]) -> Result<()> {
        self.volume.read_component(slot, self.comp_offset, offset, bytes)
    }
    fn write(&self, slot: usize, offset: usize, bytes: &[u8]) -> Result<()> {
        self.volume.write_component(slot, self.comp_offset, offset, bytes)
    }
    fn flush(&self) -> Result<()> {
        self.volume.flush_all()
    }
    fn read_at_byte(&self, byte_offset: usize, bytes: &mut [u8]) -> Result<()> {
        if byte_offset.checked_add(bytes.len()).is_none_or(|end| end > self.total_bytes) {
            return Err(DataFlowError::Invalid("packed file byte-offset read overflow".into()));
        }
        let mut done = 0usize;
        while done < bytes.len() {
            let pos = byte_offset + done;
            let slot = pos / self.page_bytes;
            let off = pos % self.page_bytes;
            let len = (self.page_bytes - off).min(bytes.len() - done);
            self.volume.read_component(slot, self.comp_offset, off, &mut bytes[done..done + len])?;
            done += len;
        }
        Ok(())
    }
    fn write_at_byte(&self, byte_offset: usize, bytes: &[u8]) -> Result<()> {
        if byte_offset.checked_add(bytes.len()).is_none_or(|end| end > self.total_bytes) {
            return Err(DataFlowError::Invalid("packed file byte-offset write overflow".into()));
        }
        let mut done = 0usize;
        while done < bytes.len() {
            let pos = byte_offset + done;
            let slot = pos / self.page_bytes;
            let off = pos % self.page_bytes;
            let len = (self.page_bytes - off).min(bytes.len() - done);
            self.volume.write_component(slot, self.comp_offset, off, &bytes[done..done + len])?;
            done += len;
        }
        Ok(())
    }
    fn flush_identity(&self) -> Option<usize> {
        Some(self.volume.volume_id())
    }
    fn packed_file_slice(&self) -> Option<(&PackedFileVolume, usize)> {
        Some((&self.volume, self.comp_offset))
    }
    fn direct_fd_at(&self, slot: usize, offset: usize, len: usize) -> Option<(std::os::fd::RawFd, u64)> {
        if offset.checked_add(len).is_none_or(|end| end > self.page_bytes) {
            return None;
        }
        self.volume.direct_fd_at(slot, self.comp_offset + offset, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    #[test]
    fn nowait_or_fallback_preserves_data_and_short_reads_are_not_success() {
        let dir=tempfile::tempdir().unwrap();
        let storage=FileStorage::temporary(dir.path(),2,64,FileDurability::Buffered).unwrap();
        storage.write(1,0,&[37;64]).unwrap();
        let mut bytes=[0;64];
        if !storage.try_read(1,0,&mut bytes).unwrap() {storage.read(1,0,&mut bytes).unwrap();}
        assert_eq!(bytes,[37;64]);
        // A finite short read must fall back and surface read_exact's EOF.
        storage.stripes[0].file.set_len(80).unwrap();
        assert!(!storage.try_read(1,0,&mut bytes).unwrap());
        assert!(storage.read(1,0,&mut bytes).is_err());
        storage.nowait_unsupported.store(true,Ordering::Relaxed);
        bytes.fill(91);
        assert!(!storage.try_read(0,0,&mut bytes).unwrap());
        assert_eq!(bytes,[91;64]);
    }

    #[test]
    fn aligned_direct_io_and_unaligned_fallback_preserve_exact_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let page_bytes = 64 * 1024;
        let storage = FileStorage::temporary(dir.path(), 4, page_bytes, FileDurability::Buffered).unwrap();
        let layout = Layout::from_size_align(page_bytes, DIRECT_IO_ALIGNMENT).unwrap();
        let src_ptr = unsafe { alloc_zeroed(layout) };
        let dst_ptr = unsafe { alloc_zeroed(layout) };
        assert!(!src_ptr.is_null() && !dst_ptr.is_null());
        let src = unsafe { std::slice::from_raw_parts_mut(src_ptr, page_bytes) };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, page_bytes) };
        for (idx, byte) in src.iter_mut().enumerate() {
            *byte = ((idx * 31 + 7) & 0xff) as u8;
        }
        storage.write(2, 0, src).unwrap();
        storage.read(2, 0, dst).unwrap();
        assert_eq!(src, dst);

        // Unaligned sub-range fallback must remain coherent with aligned writes.
        let mut tail = vec![0u8; 137];
        storage.read(2, 13, &mut tail).unwrap();
        assert_eq!(&tail[..], &src[13..13 + 137]);

        unsafe {
            dealloc(src_ptr, layout);
            dealloc(dst_ptr, layout);
        }
    }

    #[test]
    fn packed_file_volume_vectored_direct_io_and_multi_dir_striping_preserve_exact_bytes() {
        let dir0 = tempfile::tempdir().unwrap();
        let dir1 = tempfile::tempdir().unwrap();
        let comps = 16usize;
        let comp_bytes = 32 * 1024;
        let slots = 6usize;
        let sizes = vec![comp_bytes; comps];
        let (vol, offsets) = PackedFileVolume::new(
            &[dir0.path().to_path_buf(), dir1.path().to_path_buf()],
            slots,
            &sizes,
            FileDurability::SyncData,
        )
        .unwrap();
        let views: Vec<_> = offsets
            .iter()
            .map(|&off| PackedFileView::new(vol.clone(), off, comp_bytes).unwrap())
            .collect();
        assert_eq!(views[0].flush_identity(), views[comps - 1].flush_identity());

        let layout = Layout::from_size_align(comp_bytes, DIRECT_IO_ALIGNMENT).unwrap();
        let src_ptrs: Vec<*mut u8> = (0..comps).map(|_| unsafe { alloc_zeroed(layout) }).collect();
        let dst_ptrs: Vec<*mut u8> = (0..comps).map(|_| unsafe { alloc_zeroed(layout) }).collect();
        for slot in [0usize, 1, 4, 5] {
            for c in 0..comps {
                let s = unsafe { std::slice::from_raw_parts_mut(src_ptrs[c], comp_bytes) };
                let tag = ((slot * 17 + c * 31 + 3) & 0xff) as u8;
                s.fill(tag);
            }
            let src_slices: Vec<&[u8]> = src_ptrs
                .iter()
                .map(|&p| unsafe { std::slice::from_raw_parts(p, comp_bytes) })
                .collect();
            vol.write_vectored_slot(slot, 0, &src_slices).unwrap();
            vol.flush_all().unwrap();

            let mut dst_slices: Vec<&mut [u8]> = dst_ptrs
                .iter()
                .map(|&p| unsafe { std::slice::from_raw_parts_mut(p, comp_bytes) })
                .collect();
            vol.read_vectored_slot(slot, 0, &mut dst_slices).unwrap();
            for c in 0..comps {
                assert_eq!(src_slices[c], dst_slices[c]);
                // Also verify transparent per-component view read matches exact bytes.
                let mut single = vec![0u8; 128];
                views[c].read(slot, 64, &mut single).unwrap();
                assert_eq!(&single[..], &src_slices[c][64..192]);
            }
        }
        for p in src_ptrs.into_iter().chain(dst_ptrs) {
            unsafe { dealloc(p, layout); }
        }
    }

    #[test]
    fn host_file_and_packed_volume_io_uring_copy_roundtrip_preserves_exact_bytes() {
        use crate::memory::{Location, MemoryPools, StorageMedium};
        use std::sync::Arc;
        omni_native_runtime::task::block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let pools = MemoryPools::new("test-ep".into(), 1).unwrap();
            let host_big = Location {
                endpoint: "test-ep".into(),
                epoch: 1,
                pool: "host_big".into(),
                storage: StorageMedium::Host { numa: None, pinned: false },
            };
            let file_big = Location {
                endpoint: "test-ep".into(),
                epoch: 1,
                pool: "file_big".into(),
                storage: StorageMedium::File { volume: "ssd0".into() },
            };
            let big_bytes = 2 * 1024 * 1024usize;
            pools.register_host(host_big.clone(), 4, big_bytes).unwrap();
            pools.register_temporary_file(file_big.clone(), dir.path(), 4, big_bytes, FileDurability::SyncData).unwrap();

            let h_src = pools.allocate_batch(&host_big, big_bytes, 2).unwrap();
            let f_mid = pools.allocate_batch(&file_big, big_bytes, 2).unwrap();
            let h_dst = pools.allocate_batch(&host_big, big_bytes, 2).unwrap();
            let mut payloads = Vec::new();
            for idx in 0..2usize {
                let data: Vec<u8> = (0..big_bytes).map(|i| ((i * 7 + idx * 53 + 11) & 0xff) as u8).collect();
                assert!(matches!(pools.write(&h_src[idx], &data), crate::memory::Completion::Complete));
                payloads.push(data);
            }
            let w_pairs: Vec<_> = h_src.iter().cloned().zip(f_mid.iter().cloned()).collect();
            assert!(matches!(pools.copy_batch_async(&w_pairs).await, crate::memory::Completion::Complete));
            let r_pairs: Vec<_> = f_mid.iter().cloned().zip(h_dst.iter().cloned()).collect();
            assert!(matches!(pools.copy_batch_async(&r_pairs).await, crate::memory::Completion::Complete));
            for idx in 0..2usize {
                let got = pools.read(&h_dst[idx]).unwrap();
                assert_eq!(got, payloads[idx], "large Host<->File io_uring slot {idx} mismatch");
            }

            let comps = 8usize;
            let comp_bytes = 16 * 1024usize;
            let (vol, offsets) = PackedFileVolume::new(
                &[dir.path().to_path_buf()],
                4,
                &vec![comp_bytes; comps],
                FileDurability::SyncData,
            )
            .unwrap();
            let mut h_src_allocs = Vec::new();
            let mut f_allocs = Vec::new();
            let mut h_dst_allocs = Vec::new();
            let mut expected = Vec::new();
            for c in 0..comps {
                let h_loc = Location {
                    endpoint: "test-ep".into(),
                    epoch: 1,
                    pool: format!("h_c{c}"),
                    storage: StorageMedium::Host { numa: None, pinned: false },
                };
                let f_loc = Location {
                    endpoint: "test-ep".into(),
                    epoch: 1,
                    pool: format!("f_c{c}"),
                    storage: StorageMedium::File { volume: "ssd0".into() },
                };
                pools.register_host(h_loc.clone(), 4, comp_bytes).unwrap();
                pools.register_packed_file_pool(f_loc.clone(), 4, comp_bytes, Arc::clone(&vol), offsets[c]).unwrap();
                let hs = pools.allocate_batch(&h_loc, comp_bytes, 1).unwrap().pop().unwrap();
                let fm = pools.allocate_batch(&f_loc, comp_bytes, 1).unwrap().pop().unwrap();
                let hd = pools.allocate_batch(&h_loc, comp_bytes, 1).unwrap().pop().unwrap();
                let data: Vec<u8> = (0..comp_bytes).map(|i| ((i * 17 + c * 31 + 3) & 0xff) as u8).collect();
                assert!(matches!(pools.write(&hs, &data), crate::memory::Completion::Complete));
                h_src_allocs.push(hs);
                f_allocs.push(fm);
                h_dst_allocs.push(hd);
                expected.push(data);
            }
            let pw: Vec<_> = h_src_allocs.iter().cloned().zip(f_allocs.iter().cloned()).collect();
            assert!(matches!(pools.copy_batch_async(&pw).await, crate::memory::Completion::Complete));
            let pr: Vec<_> = f_allocs.iter().cloned().zip(h_dst_allocs.iter().cloned()).collect();
            assert!(matches!(pools.copy_batch_async(&pr).await, crate::memory::Completion::Complete));
            for c in 0..comps {
                let got = pools.read(&h_dst_allocs[c]).unwrap();
                assert_eq!(got, expected[c], "packed Host<->File io_uring component {c} mismatch");
            }
        });
    }

    #[test]
    fn packed_file_volume_non_4k_components_avoid_mixed_direct_and_buffered_io_hazards() {
        let dir = tempfile::tempdir().unwrap();
        // Two 6 KiB components sum to 12 KiB (a multiple of 4 KiB) while
        // component 1 starts at offset 6144 (not 4K-aligned). The volume must
        // disable `direct_file` so whole-slot writes and single-component reads
        // never mix O_DIRECT with Linux page-cache buffered IO across slot reuse.
        let (vol, offsets) = PackedFileVolume::new(
            &[dir.path().to_path_buf()],
            2,
            &[6144, 6144],
            FileDurability::Buffered,
        )
        .unwrap();
        assert_eq!(offsets, vec![0, 6144]);
        assert!(vol.direct_fd_at(0, 0, 12288).is_none());
        let a0 = vec![0x11u8; 6144];
        let a1 = vec![0x22u8; 6144];
        vol.write_vectored_slot(0, 0, &[&a0, &a1]).unwrap();
        let mut out = vec![0u8; 6144];
        vol.read_component(0, offsets[1], 0, &mut out).unwrap();
        assert_eq!(out, a1);
        // Overwrite recycled slot 0 and verify single-component read sees fresh bytes.
        let b0 = vec![0x33u8; 6144];
        let b1 = vec![0x44u8; 6144];
        vol.write_vectored_slot(0, 0, &[&b0, &b1]).unwrap();
        vol.read_component(0, offsets[1], 0, &mut out).unwrap();
        assert_eq!(out, b1);
    }

    #[test]
    fn packed_file_volume_mixed_4k_and_non_4k_components_preserve_direct_io_and_coherency() {
        let dir = tempfile::tempdir().unwrap();
        // Mix 4 KiB-aligned KV tensors (4096, 8192) with a small non-4K metadata/tail
        // component (1500): each component gets 4 KiB extent padding so the large 4K
        // components retain O_DIRECT while the 1500B component uses coherent 4K bounce.
        let (vol, offsets) = PackedFileVolume::new(
            &[dir.path().to_path_buf()],
            4,
            &[4096, 1500, 8192],
            FileDurability::Buffered,
        )
        .unwrap();
        assert_eq!(offsets, vec![0, 4096, 8192]);
        assert!(vol.direct_fd_at(0, offsets[0], 4096).is_some());
        assert!(vol.direct_fd_at(0, offsets[2], 8192).is_some());
        let c0 = vec![0xA1u8; 4096];
        let c1 = vec![0xB2u8; 1500];
        let c2 = vec![0xC3u8; 8192];
        vol.write_component(2, offsets[0], 0, &c0).unwrap();
        vol.write_component(2, offsets[1], 0, &c1).unwrap();
        vol.write_component(2, offsets[2], 0, &c2).unwrap();
        let mut o0 = vec![0u8; 4096];
        let mut o1 = vec![0u8; 1500];
        let mut o2 = vec![0u8; 8192];
        vol.read_component(2, offsets[0], 0, &mut o0).unwrap();
        vol.read_component(2, offsets[1], 0, &mut o1).unwrap();
        vol.read_component(2, offsets[2], 0, &mut o2).unwrap();
        assert_eq!(o0, c0);
        assert_eq!(o1, c1);
        assert_eq!(o2, c2);
    }

    #[test]
    fn io_uring_sliding_window_handles_more_than_64_ops_per_batch() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sliding_window.bin");
        let slots = 96usize;
        let page_bytes = 8192usize;
        let file = FileStorage::new(&path, slots, page_bytes, FileDurability::Buffered).unwrap();
        let mut payloads = Vec::with_capacity(slots);
        for slot in 0..slots {
            let data: Vec<u8> = (0..page_bytes).map(|i| ((slot * 29 + i * 7) & 0xff) as u8).collect();
            file.write(slot, 0, &data).unwrap();
            payloads.push(data);
        }
        let Some((fd, _)) = file.direct_fd_at(0, 0, page_bytes) else {
            return;
        };
        let total_bytes = slots * page_bytes;
        let layout = std::alloc::Layout::from_size_align(total_bytes, 4096).unwrap();
        let base_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!base_ptr.is_null());
        let mut ops: Vec<crate::memory::backends::io_uring::BatchIoOp> = Vec::with_capacity(slots);
        for slot in 0..slots {
            let (_, off) = file.direct_fd_at(slot, 0, page_bytes).unwrap();
            ops.push(crate::memory::backends::io_uring::BatchIoOp::Read {
                fd,
                offset: off,
                ptr: unsafe { base_ptr.add(slot * page_bytes) },
                len: page_bytes,
            });
        }
        let outcome = crate::memory::backends::io_uring::try_execute_batch(&ops);
        let flat = unsafe { std::slice::from_raw_parts(base_ptr, total_bytes) };
        match outcome {
            crate::memory::backends::io_uring::BatchIoOutcome::Executed => {
                for slot in 0..slots {
                    assert_eq!(
                        &flat[slot * page_bytes..(slot + 1) * page_bytes],
                        payloads[slot].as_slice(),
                        "sliding window read mismatch at slot {slot}"
                    );
                }
            }
            crate::memory::backends::io_uring::BatchIoOutcome::Fallback { .. } => {}
            other => {
                unsafe { std::alloc::dealloc(base_ptr, layout) };
                panic!("unexpected io_uring sliding window outcome: {:?}", std::mem::discriminant(&other));
            }
        }
        unsafe { std::alloc::dealloc(base_ptr, layout) };
    }
}

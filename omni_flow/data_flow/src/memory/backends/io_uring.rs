//! Zero-dependency Linux `io_uring` sliding-window batch executor + dedicated
//! SSD I/O thread pool for aligned `O_DIRECT` file transfers (`READ` / `WRITE`
//! / `READV` / `WRITEV` with `IORING_REGISTER_FILES` fixed-file fast path).
//!
//! Uses the stable Linux kernel UAPI (`SYS_io_uring_setup = 425`,
//! `SYS_io_uring_enter = 426`, `SYS_io_uring_register = 427`, identical on
//! x86_64 and aarch64). Controlled via `OMNI_FLOW_FILE_IO_ENGINE=auto|io_uring|pread`
//! (default `auto`).

use crossbeam_channel::{unbounded, Sender};
use parking_lot::Mutex;
use std::io;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

const SYS_IO_URING_SETUP: libc::c_long = 425;
const SYS_IO_URING_ENTER: libc::c_long = 426;
const SYS_IO_URING_REGISTER: libc::c_long = 427;

const IORING_OFF_SQ_RING: libc::off_t = 0;
const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
const IORING_OFF_SQES: libc::off_t = 0x1000_0000;

const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;

const IORING_ENTER_GETEVENTS: u32 = 1;
const IOSQE_FIXED_FILE: u8 = 1 << 0;

const IORING_REGISTER_FILES: libc::c_uint = 2;
const IORING_UNREGISTER_FILES: libc::c_uint = 3;

const IORING_OP_READV: u8 = 1;
const IORING_OP_WRITEV: u8 = 2;
const IORING_OP_READ: u8 = 22;
const IORING_OP_WRITE: u8 = 23;

const RING_ENTRIES: u32 = 256;
const MAX_POOLED_RINGS: usize = 32;
const MAX_REGISTERED_FILES: usize = 64;
use super::MAX_IOV_COUNT;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    resv2: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    resv2: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    op_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    pad2: [u64; 2],
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

const _: () = assert!(std::mem::size_of::<IoUringSqe>() == 64);
const _: () = assert!(std::mem::size_of::<IoUringCqe>() == 16);
const _: () = assert!(std::mem::size_of::<IoUringParams>() == 120);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IoEngineMode {
    Auto,
    IoUring,
    Pread,
}

fn engine_mode() -> IoEngineMode {
    match std::env::var("OMNI_FLOW_FILE_IO_ENGINE")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("pread" | "posix" | "off" | "0") => IoEngineMode::Pread,
        Some("io_uring" | "uring" | "on" | "1") => IoEngineMode::IoUring,
        _ => IoEngineMode::Auto,
    }
}

fn parse_kernel_major_minor(release: &str) -> Option<(u32, u32)> {
    let mut parts = release.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor_str = parts.next()?.split(|c: char| !c.is_ascii_digit()).next()?;
    let minor = minor_str.parse::<u32>().ok()?;
    Some((major, minor))
}

fn kernel_supports_fast_direct_io_uring() -> bool {
    unsafe {
        let mut uts: libc::utsname = std::mem::zeroed();
        if libc::uname(&mut uts) != 0 {
            return false;
        }
        let rel = std::ffi::CStr::from_ptr(uts.release.as_ptr()).to_string_lossy();
        matches!(parse_kernel_major_minor(&rel), Some((maj, min)) if maj > 5 || (maj == 5 && min >= 15))
    }
}

pub(in crate::memory) enum BatchIoOp {
    Read {
        fd: RawFd,
        offset: u64,
        ptr: *mut u8,
        len: usize,
    },
    Write {
        fd: RawFd,
        offset: u64,
        ptr: *const u8,
        len: usize,
    },
    ReadV {
        fd: RawFd,
        offset: u64,
        iovs: Vec<libc::iovec>,
        expected_bytes: usize,
    },
    WriteV {
        fd: RawFd,
        offset: u64,
        iovs: Vec<libc::iovec>,
        expected_bytes: usize,
    },
}

// Caller guarantees backing buffers and file descriptors stay pinned/alive for
// the entire synchronous duration of `submit_batch`.
unsafe impl Send for BatchIoOp {}

type SsdWork = Box<dyn FnOnce() + Send + 'static>;

struct SsdIoPool {
    sender: Sender<SsdWork>,
    workers: usize,
}

fn ssd_io_worker_count() -> usize {
    if let Ok(raw) = std::env::var("OMNI_FLOW_FILE_IO_CONCURRENCY") {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            return parsed.clamp(1, 64);
        }
    }
    #[cfg(test)]
    {
        8
    }
    #[cfg(not(test))]
    {
        std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(8, 32))
            .unwrap_or(16)
    }
}

fn ssd_pool() -> &'static SsdIoPool {
    static POOL: OnceLock<SsdIoPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let workers = ssd_io_worker_count();
        let (sender, receiver) = unbounded::<SsdWork>();
        for idx in 0..workers {
            let rx = receiver.clone();
            let _ = std::thread::Builder::new()
                .name(format!("omni-ssd-io-{idx}"))
                .spawn(move || {
                    while let Ok(task) = rx.recv() {
                        task();
                    }
                });
        }
        SsdIoPool { sender, workers }
    })
}

pub(in crate::memory) fn ssd_worker_count() -> usize {
    ssd_pool().workers
}

/// Submit a blocking NVMe/SSD operation to the dedicated SSD I/O worker pool,
/// isolated from Tokio's generic `spawn_blocking` lane while returning the
/// shared `omni_native_runtime::promise::Promise<T>`.
pub(in crate::memory) fn submit_ssd_blocking<F, T>(
    operation: F,
) -> io::Result<omni_native_runtime::promise::Promise<T>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let (complete, result) = omni_native_runtime::promise::promise();
    let work: SsdWork = Box::new(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation));
        if let Ok(value) = outcome {
            complete.resolve(value);
        }
    });
    ssd_pool()
        .sender
        .send(work)
        .map_err(|_| io::Error::other("SSD I/O executor stopped"))?;
    Ok(result)
}

impl BatchIoOp {
    fn fd(&self) -> RawFd {
        match self {
            Self::Read { fd, .. }
            | Self::Write { fd, .. }
            | Self::ReadV { fd, .. }
            | Self::WriteV { fd, .. } => *fd,
        }
    }
    fn expected_bytes(&self) -> usize {
        match self {
            Self::Read { len, .. } | Self::Write { len, .. } => *len,
            Self::ReadV { expected_bytes, .. } | Self::WriteV { expected_bytes, .. } => *expected_bytes,
        }
    }
    fn to_sqe(&self, user_data: u64, fixed_index: Option<i32>) -> IoUringSqe {
        let mut sqe = IoUringSqe {
            user_data,
            ..Default::default()
        };
        match self {
            Self::Read { fd, offset, ptr, len } => {
                sqe.opcode = IORING_OP_READ;
                sqe.fd = *fd;
                sqe.off = *offset;
                sqe.addr = *ptr as u64;
                sqe.len = *len as u32;
            }
            Self::Write { fd, offset, ptr, len } => {
                sqe.opcode = IORING_OP_WRITE;
                sqe.fd = *fd;
                sqe.off = *offset;
                sqe.addr = *ptr as u64;
                sqe.len = *len as u32;
            }
            Self::ReadV { fd, offset, iovs, .. } => {
                sqe.opcode = IORING_OP_READV;
                sqe.fd = *fd;
                sqe.off = *offset;
                sqe.addr = iovs.as_ptr() as u64;
                sqe.len = iovs.len() as u32;
            }
            Self::WriteV { fd, offset, iovs, .. } => {
                sqe.opcode = IORING_OP_WRITEV;
                sqe.fd = *fd;
                sqe.off = *offset;
                sqe.addr = iovs.as_ptr() as u64;
                sqe.len = iovs.len() as u32;
            }
        }
        if let Some(idx) = fixed_index {
            sqe.flags |= IOSQE_FIXED_FILE;
            sqe.fd = idx;
        }
        sqe
    }
}

struct Ring {
    fd: RawFd,
    sq_ring: *mut u8,
    sq_ring_len: usize,
    cq_ring: *mut u8,
    cq_ring_len: usize,
    sqes: *mut IoUringSqe,
    sqes_len: usize,
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
    sq_mask: u32,
    cq_mask: u32,
    sq_entries: u32,
    registered_fds: Vec<(RawFd, u64, u64)>,
    fixed_files_supported: bool,
}

unsafe impl Send for Ring {}

impl Drop for Ring {
    fn drop(&mut self) {
        unsafe {
            if !self.registered_fds.is_empty() && self.fd >= 0 {
                let _ = libc::syscall(
                    SYS_IO_URING_REGISTER,
                    self.fd,
                    IORING_UNREGISTER_FILES,
                    std::ptr::null::<libc::c_void>(),
                    0u32,
                );
                self.registered_fds.clear();
            }
            if !self.sqes.is_null() {
                libc::munmap(self.sqes.cast(), self.sqes_len);
            }
            if !self.cq_ring.is_null() {
                libc::munmap(self.cq_ring.cast(), self.cq_ring_len);
            }
            if !self.sq_ring.is_null() {
                libc::munmap(self.sq_ring.cast(), self.sq_ring_len);
            }
            if self.fd >= 0 {
                libc::close(self.fd);
            }
        }
    }
}

fn fd_identity(fd: RawFd) -> Option<(RawFd, u64, u64)> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return None;
    }
    Some((fd, st.st_dev as u64, st.st_ino as u64))
}

impl Ring {
    fn new(entries: u32) -> io::Result<Self> {
        let mut params = IoUringParams::default();
        // Probe modern low-overhead ring flags on >= 5.19/6.0 kernels, falling
        // back cleanly to `flags = 0` on 5.10 / 5.15 kernels.
        let mut fd = -1 as libc::c_long;
        for flags in [
            IORING_SETUP_COOP_TASKRUN | IORING_SETUP_SINGLE_ISSUER,
            IORING_SETUP_COOP_TASKRUN,
            0u32,
        ] {
            params = IoUringParams {
                flags,
                ..Default::default()
            };
            fd = unsafe {
                libc::syscall(
                    SYS_IO_URING_SETUP,
                    entries as libc::c_uint,
                    &mut params as *mut IoUringParams,
                )
            };
            if fd >= 0 {
                break;
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::EINVAL) {
                return Err(err);
            }
        }
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = fd as RawFd;
        if params.sq_entries == 0 || params.cq_entries < params.sq_entries {
            unsafe { libc::close(fd); }
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        let sq_ring_len = params.sq_off.array as usize + (params.sq_entries as usize) * 4;
        let cq_ring_len = params.cq_off.cqes as usize + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
        let sqes_len = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
        let mmap_flags = libc::MAP_SHARED | libc::MAP_POPULATE;
        let sq_ring = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                sq_ring_len,
                libc::PROT_READ | libc::PROT_WRITE,
                mmap_flags,
                fd,
                IORING_OFF_SQ_RING,
            )
        };
        if sq_ring == libc::MAP_FAILED {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd); }
            return Err(err);
        }
        let cq_ring = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                cq_ring_len,
                libc::PROT_READ | libc::PROT_WRITE,
                mmap_flags,
                fd,
                IORING_OFF_CQ_RING,
            )
        };
        if cq_ring == libc::MAP_FAILED {
            let err = io::Error::last_os_error();
            unsafe {
                libc::munmap(sq_ring, sq_ring_len);
                libc::close(fd);
            }
            return Err(err);
        }
        let sqes = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                sqes_len,
                libc::PROT_READ | libc::PROT_WRITE,
                mmap_flags,
                fd,
                IORING_OFF_SQES,
            )
        };
        if sqes == libc::MAP_FAILED {
            let err = io::Error::last_os_error();
            unsafe {
                libc::munmap(cq_ring, cq_ring_len);
                libc::munmap(sq_ring, sq_ring_len);
                libc::close(fd);
            }
            return Err(err);
        }
        let sq_mask = unsafe { *(sq_ring.cast::<u8>().add(params.sq_off.ring_mask as usize).cast::<u32>()) };
        let cq_mask = unsafe { *(cq_ring.cast::<u8>().add(params.cq_off.ring_mask as usize).cast::<u32>()) };
        Ok(Self {
            fd,
            sq_ring: sq_ring.cast(),
            sq_ring_len,
            cq_ring: cq_ring.cast(),
            cq_ring_len,
            sqes: sqes.cast(),
            sqes_len,
            sq_off: params.sq_off,
            cq_off: params.cq_off,
            sq_mask,
            cq_mask,
            sq_entries: params.sq_entries,
            registered_fds: Vec::new(),
            fixed_files_supported: true,
        })
    }

    fn prepare_fixed_files(&mut self, ops: &[BatchIoOp]) -> bool {
        if !self.fixed_files_supported || ops.len() < 8 {
            return false;
        }
        let mut unique: Vec<RawFd> = Vec::with_capacity(8);
        for op in ops {
            let fd = op.fd();
            if !unique.contains(&fd) {
                unique.push(fd);
                if unique.len() > MAX_REGISTERED_FILES {
                    return false;
                }
            }
        }
        unique.sort_unstable();
        let mut ident: Vec<(RawFd, u64, u64)> = Vec::with_capacity(unique.len());
        for &fd in &unique {
            let Some(id) = fd_identity(fd) else {
                return false;
            };
            ident.push(id);
        }
        if ident == self.registered_fds {
            return true;
        }
        if !self.registered_fds.is_empty() {
            let _ = unsafe {
                libc::syscall(
                    SYS_IO_URING_REGISTER,
                    self.fd,
                    IORING_UNREGISTER_FILES,
                    std::ptr::null::<libc::c_void>(),
                    0u32,
                )
            };
            self.registered_fds.clear();
        }
        let rc = unsafe {
            libc::syscall(
                SYS_IO_URING_REGISTER,
                self.fd,
                IORING_REGISTER_FILES,
                unique.as_ptr() as *const libc::c_void,
                unique.len() as u32,
            )
        };
        if rc == 0 {
            self.registered_fds = ident;
            true
        } else {
            let err = io::Error::last_os_error();
            if matches!(err.raw_os_error(), Some(libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP | libc::EPERM)) {
                self.fixed_files_supported = false;
            }
            false
        }
    }

    fn reap_cqes(
        &self,
        chunk: &[BatchIoOp],
        completed: &mut usize,
        first_err: &mut Option<io::Error>,
    ) {
        unsafe {
            let cq_head = &*(self.cq_ring.add(self.cq_off.head as usize) as *const AtomicU32);
            let cq_tail = &*(self.cq_ring.add(self.cq_off.tail as usize) as *const AtomicU32);
            let cqes = self.cq_ring.add(self.cq_off.cqes as usize) as *const IoUringCqe;
            let mut head = cq_head.load(Ordering::Relaxed);
            let tail = cq_tail.load(Ordering::Acquire);
            while head != tail {
                let cqe = *cqes.add((head & self.cq_mask) as usize);
                head = head.wrapping_add(1);
                *completed += 1;
                let idx = cqe.user_data as usize;
                if cqe.res < 0 {
                    if first_err.is_none() {
                        *first_err = Some(io::Error::from_raw_os_error(-cqe.res));
                    }
                } else if let Some(op) = chunk.get(idx) {
                    if (cqe.res as usize) != op.expected_bytes() && first_err.is_none() {
                        *first_err = Some(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!(
                                "short io_uring transfer: got {} expected {}",
                                cqe.res,
                                op.expected_bytes()
                            ),
                        ));
                    }
                }
            }
            cq_head.store(head, Ordering::Release);
        }
    }

    /// Drain all kernel-accepted SQEs after an `io_uring_enter` failure so
    /// callers never free or recycle buffers while kernel DMA is still live.
    fn drain_consumed_sqes(
        &self,
        ops: &[BatchIoOp],
        start_sq_head: u32,
        queued_total: usize,
        completed: &mut usize,
        first_err: &mut Option<io::Error>,
    ) -> bool {
        let sq_head = unsafe {
            &*(self.sq_ring.add(self.sq_off.head as usize) as *const AtomicU32)
        };
        self.reap_cqes(ops, completed, first_err);
        loop {
            let consumed = (sq_head.load(Ordering::Acquire).wrapping_sub(start_sq_head) as usize).min(queued_total);
            if *completed >= consumed {
                return true;
            }
            let remaining = (consumed - *completed) as u32;
            let rc = unsafe {
                libc::syscall(
                    SYS_IO_URING_ENTER,
                    self.fd,
                    0u32,
                    remaining,
                    IORING_ENTER_GETEVENTS,
                    std::ptr::null::<libc::sigset_t>(),
                    std::mem::size_of::<libc::sigset_t>(),
                )
            };
            self.reap_cqes(ops, completed, first_err);
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                let final_consumed = (sq_head.load(Ordering::Acquire).wrapping_sub(start_sq_head) as usize).min(queued_total);
                return *completed >= final_consumed;
            }
        }
    }

    /// Sliding-window continuous batch execution: keeps up to `sq_entries`
    /// requests in flight simultaneously and refills freed SQ slots as CQEs
    /// complete without inter-chunk drain barriers.
    /// Returns `(outcome, ring_clean)`. When `ring_clean` is false, the caller
    /// must drop the ring instead of returning it to the idle pool.
    fn execute_batch(&mut self, ops: &[BatchIoOp]) -> (BatchIoOutcome, bool) {
        let total = ops.len();
        if total == 0 {
            return (BatchIoOutcome::Executed, true);
        }
        let use_fixed = self.prepare_fixed_files(ops);
        let max_inflight = self.sq_entries as usize;
        let sq_head = unsafe {
            &*(self.sq_ring.add(self.sq_off.head as usize) as *const AtomicU32)
        };
        let sq_tail = unsafe {
            &*(self.sq_ring.add(self.sq_off.tail as usize) as *const AtomicU32)
        };
        let sq_array = unsafe { self.sq_ring.add(self.sq_off.array as usize) as *mut u32 };
        let start_sq_head = sq_head.load(Ordering::Acquire);
        let mut queued = 0usize;
        let mut submitted = 0usize;
        let mut completed = 0usize;
        let mut first_err: Option<io::Error> = None;

        while completed < total {
            let consumed_now = (sq_head.load(Ordering::Acquire).wrapping_sub(start_sq_head) as usize).min(queued);
            if consumed_now > submitted {
                submitted = consumed_now;
            }
            let inflight = queued - completed;
            if queued < total && inflight < max_inflight {
                let can_queue = (max_inflight - inflight).min(total - queued);
                unsafe {
                    let mut tail = sq_tail.load(Ordering::Relaxed);
                    for offset in 0..can_queue {
                        let idx = queued + offset;
                        let op = &ops[idx];
                        let fixed_idx = if use_fixed {
                            self.registered_fds
                                .binary_search_by_key(&op.fd(), |&(fd, _, _)| fd)
                                .ok()
                                .map(|i| i as i32)
                        } else {
                            None
                        };
                        let slot = (tail & self.sq_mask) as usize;
                        std::ptr::write(self.sqes.add(slot), op.to_sqe(idx as u64, fixed_idx));
                        *sq_array.add(slot) = slot as u32;
                        tail = tail.wrapping_add(1);
                    }
                    sq_tail.store(tail, Ordering::Release);
                }
                queued += can_queue;
            }
            let to_submit = (queued - submitted) as u32;
            let min_complete = if queued < total {
                // More operations remain to feed the window; wake as soon as
                // at least 1 completion frees an SQ slot (or batch of 8).
                1u32
            } else if to_submit > 0 && submitted > 0 {
                1u32
            } else {
                (total - completed) as u32
            };
            let rc = unsafe {
                libc::syscall(
                    SYS_IO_URING_ENTER,
                    self.fd,
                    to_submit,
                    min_complete,
                    IORING_ENTER_GETEVENTS,
                    std::ptr::null::<libc::sigset_t>(),
                    std::mem::size_of::<libc::sigset_t>(),
                )
            };
            if rc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EINTR) {
                    let consumed_after = (sq_head.load(Ordering::Acquire).wrapping_sub(start_sq_head) as usize).min(queued);
                    if consumed_after > submitted {
                        submitted = consumed_after;
                    }
                    self.reap_cqes(ops, &mut completed, &mut first_err);
                    continue;
                }
                let drained = self.drain_consumed_sqes(
                    ops,
                    start_sq_head,
                    queued,
                    &mut completed,
                    &mut first_err,
                );
                return if drained {
                    (BatchIoOutcome::FailedSafe(err), false)
                } else {
                    (BatchIoOutcome::Quarantined(err), false)
                };
            }
            let prev_submitted = submitted;
            let prev_completed = completed;
            let consumed_after = (sq_head.load(Ordering::Acquire).wrapping_sub(start_sq_head) as usize).min(queued);
            submitted = submitted.saturating_add(rc as usize).max(consumed_after).min(queued);
            self.reap_cqes(ops, &mut completed, &mut first_err);
            if submitted == prev_submitted && completed == prev_completed {
                let stall_err = io::Error::other("io_uring_enter made zero forward progress");
                let drained = self.drain_consumed_sqes(
                    ops,
                    start_sq_head,
                    queued,
                    &mut completed,
                    &mut first_err,
                );
                return if drained {
                    (BatchIoOutcome::FailedSafe(stall_err), false)
                } else {
                    (BatchIoOutcome::Quarantined(stall_err), false)
                };
            }
        }
        if let Some(err) = first_err {
            return (BatchIoOutcome::FailedSafe(err), true);
        }
        (BatchIoOutcome::Executed, true)
    }
}

struct RingPool {
    idle: Mutex<Vec<Ring>>,
}

fn pool() -> Option<&'static RingPool> {
    static POOL: OnceLock<Option<RingPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        match engine_mode() {
            IoEngineMode::Pread => return None,
            IoEngineMode::Auto if !kernel_supports_fast_direct_io_uring() => return None,
            IoEngineMode::Auto | IoEngineMode::IoUring => {}
        }
        // Probe once at startup; if kernel/seccomp rejects io_uring, disable cleanly.
        let first = Ring::new(RING_ENTRIES).ok()?;
        Some(RingPool {
            idle: Mutex::new(vec![first]),
        })
    })
    .as_ref()
}

/// Returns true when Linux `io_uring` is enabled and supported on this host.
pub(in crate::memory) fn is_available() -> bool {
    pool().is_some()
}

/// Release any cached `IORING_REGISTER_FILES` pin referencing `fd` in idle
/// rings so unlinked temporary SSD files reclaim disk space immediately on drop.
pub(in crate::memory) fn deregister_fd_if_active(fd: RawFd) {
    let Some(pool) = pool() else {
        return;
    };
    let mut idle = pool.idle.lock();
    for ring in idle.iter_mut() {
        if ring.registered_fds.iter().any(|&(rfd, _, _)| rfd == fd) {
            let _ = unsafe {
                libc::syscall(
                    SYS_IO_URING_REGISTER,
                    ring.fd,
                    IORING_UNREGISTER_FILES,
                    std::ptr::null::<libc::c_void>(),
                    0u32,
                )
            };
            ring.registered_fds.clear();
        }
    }
}

/// Result of attempting a batched Linux `io_uring` transfer.
pub(in crate::memory) enum BatchIoOutcome {
    Executed,
    Fallback { mem_rejected: bool },
    FailedSafe(io::Error),
    Quarantined(io::Error),
}

/// Submit a batch of aligned file IO operations through a pooled `io_uring`
/// ring in a single kernel submission.
pub(in crate::memory) fn try_execute_batch(ops: &[BatchIoOp]) -> BatchIoOutcome {
    if ops.is_empty() {
        return BatchIoOutcome::Executed;
    }
    if ops.iter().any(|op| match op {
        BatchIoOp::Read { len, .. } | BatchIoOp::Write { len, .. } => *len > u32::MAX as usize,
        BatchIoOp::ReadV { iovs, expected_bytes, .. }
        | BatchIoOp::WriteV { iovs, expected_bytes, .. } => {
            iovs.is_empty() || iovs.len() > MAX_IOV_COUNT || *expected_bytes > u32::MAX as usize
        }
    }) {
        return BatchIoOutcome::Fallback { mem_rejected: false };
    }
    let Some(pool) = pool() else {
        return BatchIoOutcome::Fallback { mem_rejected: false };
    };
    let mut ring = match pool.idle.lock().pop() {
        Some(r) => r,
        None => match Ring::new(RING_ENTRIES) {
            Ok(r) => r,
            Err(_) => return BatchIoOutcome::Fallback { mem_rejected: false },
        },
    };
    let (outcome, ring_clean) = ring.execute_batch(ops);
    if ring_clean {
        let mut idle = pool.idle.lock();
        if idle.len() < MAX_POOLED_RINGS {
            idle.push(ring);
        }
    }
    match outcome {
        BatchIoOutcome::Executed => BatchIoOutcome::Executed,
        BatchIoOutcome::FailedSafe(err)
            if ring_clean
                && matches!(
                    err.raw_os_error(),
                    Some(libc::EINVAL | libc::EFAULT | libc::EOPNOTSUPP | libc::ENOSYS)
                ) =>
        {
            BatchIoOutcome::Fallback {
                mem_rejected: matches!(err.raw_os_error(), Some(libc::EINVAL | libc::EFAULT)),
            }
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;

    #[test]
    fn io_uring_batch_direct_read_write_and_vectored_preserve_exact_bytes() {
        assert_eq!(parse_kernel_major_minor("5.10.0-136.71.0"), Some((5, 10)));
        assert_eq!(parse_kernel_major_minor("5.15.0-generic"), Some((5, 15)));
        assert_eq!(parse_kernel_major_minor("6.6.12"), Some((6, 6)));
        let Ok(mut ring) = Ring::new(RING_ENTRIES) else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let file = tempfile::tempfile_in(dir.path()).unwrap();
        let blk = 64 * 1024usize;
        let count = 8usize;
        let total = blk * count;
        file.set_len(total as u64).unwrap();
        let _ = unsafe { libc::posix_fallocate(file.as_raw_fd(), 0, total as libc::off_t) };
        let direct = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_DIRECT)
            .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
            .ok();
        let fd = direct.as_ref().map_or(file.as_raw_fd(), AsRawFd::as_raw_fd);

        let layout = Layout::from_size_align(total, 4096).unwrap();
        let src = unsafe { alloc_zeroed(layout) };
        let dst = unsafe { alloc_zeroed(layout) };
        assert!(!src.is_null() && !dst.is_null());
        let src_slice = unsafe { std::slice::from_raw_parts_mut(src, total) };
        for (idx, b) in src_slice.iter_mut().enumerate() {
            *b = ((idx * 13 + 5) & 0xff) as u8;
        }

        let w_ops: Vec<BatchIoOp> = (0..count)
            .map(|i| BatchIoOp::Write {
                fd,
                offset: (i * blk) as u64,
                ptr: unsafe { src.add(i * blk) },
                len: blk,
            })
            .collect();
        let (w_res, w_clean) = ring.execute_batch(&w_ops);
        assert!(matches!(w_res, BatchIoOutcome::Executed));
        assert!(w_clean);

        let r_ops: Vec<BatchIoOp> = (0..count)
            .map(|i| BatchIoOp::Read {
                fd,
                offset: (i * blk) as u64,
                ptr: unsafe { dst.add(i * blk) },
                len: blk,
            })
            .collect();
        let (r_res, r_clean) = ring.execute_batch(&r_ops);
        assert!(matches!(r_res, BatchIoOutcome::Executed));
        assert!(r_clean);
        let dst_slice = unsafe { std::slice::from_raw_parts(dst, total) };
        assert_eq!(src_slice, dst_slice);

        // Vectored READV / WRITEV batch verification
        let dst2 = unsafe { alloc_zeroed(layout) };
        let iovs: Vec<libc::iovec> = (0..count)
            .map(|i| libc::iovec {
                iov_base: unsafe { dst2.add(i * blk).cast() },
                iov_len: blk,
            })
            .collect();
        let rv_ops = vec![BatchIoOp::ReadV {
            fd,
            offset: 0,
            iovs,
            expected_bytes: total,
        }];
        let (rv_res, rv_clean) = ring.execute_batch(&rv_ops);
        assert!(matches!(rv_res, BatchIoOutcome::Executed));
        assert!(rv_clean);
        let dst2_slice = unsafe { std::slice::from_raw_parts(dst2, total) };
        assert_eq!(src_slice, dst2_slice);

        let mut broken_ring = Ring::new(RING_ENTRIES).unwrap();
        unsafe {
            libc::close(broken_ring.fd);
            broken_ring.fd = -1;
        }
        let (err_res, err_clean) = broken_ring.execute_batch(&r_ops[..1]);
        assert!(matches!(err_res, BatchIoOutcome::FailedSafe(_)));
        assert!(!err_clean);

        unsafe {
            dealloc(src, layout);
            dealloc(dst, layout);
            dealloc(dst2, layout);
        }
    }
}

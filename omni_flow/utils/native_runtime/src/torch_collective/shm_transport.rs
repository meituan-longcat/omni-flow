use super::{header, number, put, Error, Identity, GATHER, LIMIT, MAX};
use std::{
    ffi::CString,
    fs::OpenOptions,
    io::Read,
    os::unix::{fs::MetadataExt, io::AsRawFd},
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

const SHM_HEADER_MAGIC: u64 = 0x4f46_5348_4d54_4331;
const PROBE_MAGIC: u64 = 0x4f46_5348_4d50_5242;
pub(super) const PROBE_BYTES: usize = 128;
pub(super) const CONFIRM_BYTES: usize = 8;
pub(super) const MAX_SHM_RANKS: usize = 64;
const SLOT_HEADER_BYTES: usize = 64;
const SLOT_DATA_CAP: usize = 4224;
const SLOT_STRIDE: usize = SLOT_HEADER_BYTES + SLOT_DATA_CAP;
const SHM_HEADER_BYTES: usize = 64;
const INLINE_SPIN_ITERS: usize = 2048;
const INLINE_YIELD_BUDGET_US: u64 = 1000;
const INLINE_YIELD_BATCH_ITERS: usize = 256;
const WAIT_TIMEOUT_SECS: u64 = 120;
const LIVENESS_POLL_INTERVAL_MS: u64 = 50;

static SHM_NAME_COUNTER: AtomicU64 = AtomicU64::new(1);

#[repr(C, align(64))]
struct ShmHeader {
    magic: u64,
    world_size: u32,
    slot_stride: u32,
    nonce: [u8; 16],
    aborted: AtomicU32,
    notify_seq: AtomicU32,
    waiters: AtomicU32,
    reserved: [u8; 20],
}

const _: () = assert!(std::mem::size_of::<ShmHeader>() == SHM_HEADER_BYTES);

#[cfg(target_os = "linux")]
fn futex_wake_all(word: &AtomicU32) {
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word as *const AtomicU32 as *const u32,
            libc::FUTEX_WAKE,
            i32::MAX,
            std::ptr::null::<libc::timespec>(),
            std::ptr::null::<u32>(),
            0u32,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn futex_wake_all(_word: &AtomicU32) {}

#[cfg(target_os = "linux")]
fn futex_wait_timeout(word: &AtomicU32, expected: u32, timeout: Duration) {
    let ts = libc::timespec {
        tv_sec: timeout.as_secs() as libc::time_t,
        tv_nsec: timeout.subsec_nanos() as libc::c_long,
    };
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word as *const AtomicU32 as *const u32,
            libc::FUTEX_WAIT,
            expected,
            &ts as *const libc::timespec,
            std::ptr::null::<u32>(),
            0u32,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn futex_wait_timeout(_word: &AtomicU32, _expected: u32, timeout: Duration) {
    std::thread::sleep(timeout.min(Duration::from_micros(500)));
}

fn notify_shm_waiters(header: &ShmHeader) {
    header.notify_seq.fetch_add(1, Ordering::SeqCst);
    if header.waiters.load(Ordering::SeqCst) > 0 {
        futex_wake_all(&header.notify_seq);
    }
}

#[repr(C, align(64))]
struct SlotHeader {
    generation: AtomicU64,
    row_len: u32,
    reserved: [u8; 52],
}

pub(super) fn shm_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OMNI_FLOW_TORCH_COLLECTIVE_SHM")
            .ok()
            .map(|raw| {
                !matches!(
                    raw.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(true)
    })
}

fn read_boot_id() -> Option<[u8; 16]> {
    let text = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
    let hex: Vec<u8> = text
        .bytes()
        .filter(|byte| byte.is_ascii_hexdigit())
        .collect();
    if hex.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for idx in 0..16 {
        let high = hex_nibble(hex[idx * 2])?;
        let low = hex_nibble(hex[idx * 2 + 1])?;
        out[idx] = (high << 4) | low;
    }
    Some(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn read_pid_ns_inode() -> u64 {
    std::fs::metadata("/proc/self/ns/pid")
        .map(|meta| meta.ino())
        .unwrap_or(0)
}

fn generate_nonce() -> [u8; 16] {
    let mut out = [0u8; 16];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        if file.read_exact(&mut out).is_ok() {
            return out;
        }
    }
    let counter = SHM_NAME_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id() as u64;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|dur| dur.as_nanos() as u64)
        .unwrap_or(0);
    out[..8].copy_from_slice(&(nanos ^ (pid << 32)).to_le_bytes());
    out[8..16].copy_from_slice(&(counter.wrapping_mul(0x9e37_79b9_7f4a_7c15)).to_le_bytes());
    out
}

fn shm_byte_len(world_size: usize) -> usize {
    SHM_HEADER_BYTES + world_size * 2 * SLOT_STRIDE
}

pub(super) struct ShmMapping {
    base: *mut u8,
    len: usize,
}

unsafe impl Send for ShmMapping {}
unsafe impl Sync for ShmMapping {}

impl Drop for ShmMapping {
    fn drop(&mut self) {
        if !self.base.is_null() {
            unsafe {
                let header_ptr = self.base as *const ShmHeader;
                (*header_ptr).aborted.store(1, Ordering::Release);
                notify_shm_waiters(&*header_ptr);
                libc::munmap(self.base.cast(), self.len);
            }
        }
    }
}

impl ShmMapping {
    fn create_segment(world_size: usize, nonce: [u8; 16]) -> Option<(String, Self)> {
        let total_len = shm_byte_len(world_size);
        let pid = std::process::id();
        let seq = SHM_NAME_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nonce_tag = u64::from_le_bytes(nonce[..8].try_into().ok()?);
        let path = format!("/dev/shm/omni_tc_{pid}_{seq}_{nonce_tag:016x}");
        if path.len() > 68 {
            return None;
        }
        let c_path = CString::new(path.as_str()).ok()?;
        let fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC,
                0o600,
            )
        };
        if fd < 0 {
            return None;
        }
        let trunc_rc = unsafe { libc::ftruncate(fd, total_len as libc::off_t) };
        if trunc_rc != 0 {
            unsafe {
                libc::close(fd);
                libc::unlink(c_path.as_ptr());
            }
            return None;
        }
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        unsafe {
            libc::close(fd);
        }
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            unsafe {
                libc::unlink(c_path.as_ptr());
            }
            return None;
        }
        let base = mapped as *mut u8;
        unsafe {
            let header_ptr = base as *mut ShmHeader;
            (*header_ptr).magic = SHM_HEADER_MAGIC;
            (*header_ptr).world_size = world_size as u32;
            (*header_ptr).slot_stride = SLOT_STRIDE as u32;
            (*header_ptr).nonce = nonce;
            (*header_ptr).aborted.store(0, Ordering::Release);
            (*header_ptr).notify_seq.store(0, Ordering::Release);
            (*header_ptr).waiters.store(0, Ordering::Release);
        }
        Some((path, Self { base, len: total_len }))
    }

    fn open_segment(path: &str, world_size: usize, expected_nonce: [u8; 16]) -> Option<Self> {
        let total_len = shm_byte_len(world_size);
        let file = OpenOptions::new().read(true).write(true).open(path).ok()?;
        let meta = file.metadata().ok()?;
        if meta.len() != total_len as u64 {
            return None;
        }
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        drop(file);
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            return None;
        }
        let base = mapped as *mut u8;
        let valid = unsafe {
            let header_ptr = base as *const ShmHeader;
            (*header_ptr).magic == SHM_HEADER_MAGIC
                && (*header_ptr).world_size == world_size as u32
                && (*header_ptr).slot_stride == SLOT_STRIDE as u32
                && (*header_ptr).nonce == expected_nonce
        };
        if !valid {
            unsafe {
                libc::munmap(base.cast(), total_len);
            }
            return None;
        }
        Some(Self { base, len: total_len })
    }

    fn header(&self) -> &ShmHeader {
        unsafe { &*(self.base as *const ShmHeader) }
    }

    fn slot_ptr(&self, bank: usize, rank: usize, world_size: usize) -> *mut u8 {
        let offset = SHM_HEADER_BYTES + (bank * world_size + rank) * SLOT_STRIDE;
        unsafe { self.base.add(offset) }
    }
}

pub(super) struct ProbeContext {
    pub(super) rank: usize,
    pub(super) world_size: usize,
    pub(super) my_pid_ns: u64,
    pub(super) created_path: Option<String>,
    pub(super) mapping: Option<ShmMapping>,
    pub(super) peer_pids: Vec<i32>,
    pub(super) same_pid_ns: Vec<bool>,
}

impl Drop for ProbeContext {
    fn drop(&mut self) {
        self.unlink_if_owner();
    }
}

impl ProbeContext {
    pub(super) fn unlink_if_owner(&mut self) {
        if let Some(path) = self.created_path.take() {
            if let Ok(c_path) = CString::new(path) {
                unsafe {
                    libc::unlink(c_path.as_ptr());
                }
            }
        }
    }

    pub(super) fn prepare(rank: usize, world_size: usize) -> (Vec<u8>, Self) {
        let boot_id = read_boot_id();
        let my_pid_ns = read_pid_ns_inode();
        let my_pid = std::process::id() as i32;
        let mut nonce = [0u8; 16];
        let mut created_path = None;
        let mut mapping = None;
        let mut status = 0u32;
        if let Some(host_boot) = boot_id {
            if rank == 0 {
                nonce = generate_nonce();
                if let Some((path, mapped)) = ShmMapping::create_segment(world_size, nonce) {
                    created_path = Some(path);
                    mapping = Some(mapped);
                    status = 1;
                }
            } else {
                status = 1;
            }
            let mut frame = vec![0u8; PROBE_BYTES];
            frame[0..8].copy_from_slice(&PROBE_MAGIC.to_le_bytes());
            frame[8..24].copy_from_slice(&host_boot);
            frame[24..32].copy_from_slice(&my_pid_ns.to_le_bytes());
            frame[32..36].copy_from_slice(&my_pid.to_le_bytes());
            frame[36..40].copy_from_slice(&status.to_le_bytes());
            frame[40..56].copy_from_slice(&nonce);
            if let Some(path) = &created_path {
                let path_bytes = path.as_bytes();
                frame[56..60].copy_from_slice(&(path_bytes.len() as u32).to_le_bytes());
                frame[60..60 + path_bytes.len()].copy_from_slice(path_bytes);
            }
            return (
                frame,
                Self {
                    rank,
                    world_size,
                    my_pid_ns,
                    created_path,
                    mapping,
                    peer_pids: Vec::new(),
                    same_pid_ns: Vec::new(),
                },
            );
        }
        let mut frame = vec![0u8; PROBE_BYTES];
        frame[0..8].copy_from_slice(&PROBE_MAGIC.to_le_bytes());
        (
            frame,
            Self {
                rank,
                world_size,
                my_pid_ns,
                created_path: None,
                mapping: None,
                peer_pids: Vec::new(),
                same_pid_ns: Vec::new(),
            },
        )
    }

    pub(super) fn process_probe_rows(&mut self, rows: &[u8]) -> [u8; CONFIRM_BYTES] {
        let fail = 0u64.to_le_bytes();
        if rows.len() != self.world_size * PROBE_BYTES {
            self.mapping = None;
            return fail;
        }
        let rank0 = &rows[0..PROBE_BYTES];
        let r0_magic = u64::from_le_bytes(rank0[0..8].try_into().unwrap());
        let r0_boot: [u8; 16] = rank0[8..24].try_into().unwrap();
        let r0_status = u32::from_le_bytes(rank0[36..40].try_into().unwrap());
        let r0_nonce: [u8; 16] = rank0[40..56].try_into().unwrap();
        let name_len = u32::from_le_bytes(rank0[56..60].try_into().unwrap()) as usize;
        if r0_magic != PROBE_MAGIC || r0_status != 1 || name_len == 0 || name_len > 68 {
            self.mapping = None;
            return fail;
        }
        let Ok(path) = std::str::from_utf8(&rank0[60..60 + name_len]) else {
            self.mapping = None;
            return fail;
        };
        let mut peer_pids = Vec::with_capacity(self.world_size);
        let mut same_pid_ns = Vec::with_capacity(self.world_size);
        for rank_idx in 0..self.world_size {
            let row = &rows[rank_idx * PROBE_BYTES..(rank_idx + 1) * PROBE_BYTES];
            let row_magic = u64::from_le_bytes(row[0..8].try_into().unwrap());
            let row_boot: [u8; 16] = row[8..24].try_into().unwrap();
            let row_ns = u64::from_le_bytes(row[24..32].try_into().unwrap());
            let row_pid = i32::from_le_bytes(row[32..36].try_into().unwrap());
            let row_status = u32::from_le_bytes(row[36..40].try_into().unwrap());
            if row_magic != PROBE_MAGIC || row_boot != r0_boot || row_status != 1 || row_pid <= 0 {
                self.mapping = None;
                return fail;
            }
            peer_pids.push(row_pid);
            same_pid_ns.push(self.my_pid_ns != 0 && row_ns == self.my_pid_ns);
        }
        if self.rank != 0 {
            self.mapping = ShmMapping::open_segment(path, self.world_size, r0_nonce);
        }
        if self.mapping.is_none() {
            return fail;
        }
        self.peer_pids = peer_pids;
        self.same_pid_ns = same_pid_ns;
        1u64.to_le_bytes()
    }

    pub(super) fn finalize_confirm(mut self, rows: &[u8]) -> Option<Arc<ShmTransport>> {
        self.unlink_if_owner();
        if rows.len() != self.world_size * CONFIRM_BYTES {
            return None;
        }
        for chunk in rows.chunks_exact(CONFIRM_BYTES) {
            if u64::from_le_bytes(chunk.try_into().unwrap()) != 1 {
                return None;
            }
        }
        let mapping = self.mapping.take()?;
        Some(Arc::new(ShmTransport {
            mapping,
            rank: self.rank,
            world_size: self.world_size,
            peer_pids: std::mem::take(&mut self.peer_pids),
            same_pid_ns: std::mem::take(&mut self.same_pid_ns),
            next_generation: AtomicU64::new(1),
        }))
    }
}

pub(super) struct ShmTransport {
    mapping: ShmMapping,
    rank: usize,
    world_size: usize,
    peer_pids: Vec<i32>,
    same_pid_ns: Vec<bool>,
    next_generation: AtomicU64,
}

#[derive(Debug)]
pub(super) enum ShmOutcome {
    Resolved(Vec<u8>),
    NeedGlooWave2 { lengths: Vec<usize> },
}

pub(super) struct PendingShmWait {
    pub(super) generation: u64,
    pub(super) bank: usize,
    pub(super) kind: u8,
    pub(super) sequence: u64,
    pub(super) header_width: usize,
    pub(super) inline_cap: usize,
}

impl ShmTransport {
    pub(super) fn mark_aborted(&self) {
        let header = self.mapping.header();
        header.aborted.store(1, Ordering::Release);
        notify_shm_waiters(header);
    }

    fn max_inline_cap(&self, header_width: usize) -> usize {
        SLOT_DATA_CAP.saturating_sub(header_width)
    }

    pub(super) fn begin_op(
        &self,
        identity: &Identity,
        kind: u8,
        sequence: u64,
        payload: &[u8],
    ) -> Result<PendingShmWait, Error> {
        let header_buf = header(identity, kind, sequence, payload.len());
        let header_width = header_buf.len();
        let inline_cap = self.max_inline_cap(header_width);
        if header_width > SLOT_DATA_CAP {
            return Err(Error::unknown("shm collective header exceeds slot capacity"));
        }
        let generation = self.next_generation.fetch_add(1, Ordering::AcqRel);
        let bank = (generation & 1) as usize;
        let copy_len = payload.len().min(inline_cap);
        let row_len = header_width + copy_len;
        let slot_ptr = self.mapping.slot_ptr(bank, self.rank, self.world_size);
        unsafe {
            let data_ptr = slot_ptr.add(SLOT_HEADER_BYTES);
            std::ptr::copy_nonoverlapping(header_buf.as_ptr(), data_ptr, header_width);
            if copy_len > 0 {
                std::ptr::copy_nonoverlapping(
                    payload.as_ptr(),
                    data_ptr.add(header_width),
                    copy_len,
                );
            }
            let slot_hdr = slot_ptr as *mut SlotHeader;
            (*slot_hdr).row_len = row_len as u32;
            (*slot_hdr).generation.store(generation, Ordering::Release);
        }
        notify_shm_waiters(self.mapping.header());
        Ok(PendingShmWait {
            generation,
            bank,
            kind,
            sequence,
            header_width,
            inline_cap,
        })
    }

    fn all_peers_ready(&self, bank: usize, generation: u64) -> bool {
        for rank_idx in 0..self.world_size {
            if rank_idx == self.rank {
                continue;
            }
            let slot_ptr = self.mapping.slot_ptr(bank, rank_idx, self.world_size);
            let observed = unsafe { (*(slot_ptr as *const SlotHeader)).generation.load(Ordering::Acquire) };
            if observed < generation {
                return false;
            }
        }
        true
    }

    fn check_liveness(&self) -> Result<(), Error> {
        if self.mapping.header().aborted.load(Ordering::Acquire) != 0 {
            return Err(Error::unknown("shm collective peer closed or quarantined"));
        }
        for rank_idx in 0..self.world_size {
            if rank_idx == self.rank || !self.same_pid_ns[rank_idx] {
                continue;
            }
            let peer_pid = self.peer_pids[rank_idx];
            let rc = unsafe { libc::kill(peer_pid, 0) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ESRCH) {
                    self.mark_aborted();
                    return Err(Error::unknown(format!(
                        "shm collective peer rank {rank_idx} (pid {peer_pid}) exited"
                    )));
                }
            }
        }
        Ok(())
    }

    pub(super) fn try_poll_inline(
        &self,
        identity: &Identity,
        wait: &PendingShmWait,
    ) -> Option<Result<ShmOutcome, Error>> {
        for _ in 0..INLINE_SPIN_ITERS {
            if self.all_peers_ready(wait.bank, wait.generation) {
                return Some(self.read_and_validate(identity, wait));
            }
            if self.mapping.header().aborted.load(Ordering::Acquire) != 0 {
                return Some(Err(Error::unknown(
                    "shm collective peer closed or quarantined",
                )));
            }
            std::hint::spin_loop();
        }
        if tokio::runtime::Handle::try_current().is_err() {
            let deadline = Instant::now() + Duration::from_micros(INLINE_YIELD_BUDGET_US);
            while Instant::now() < deadline {
                std::thread::yield_now();
                for _ in 0..INLINE_YIELD_BATCH_ITERS {
                    if self.all_peers_ready(wait.bank, wait.generation) {
                        return Some(self.read_and_validate(identity, wait));
                    }
                    if self.mapping.header().aborted.load(Ordering::Acquire) != 0 {
                        return Some(Err(Error::unknown(
                            "shm collective peer closed or quarantined",
                        )));
                    }
                    std::hint::spin_loop();
                }
            }
        }
        None
    }

    pub(super) fn wait_futex_blocking(
        &self,
        identity: &Identity,
        wait: &PendingShmWait,
    ) -> Result<ShmOutcome, Error> {
        let header = self.mapping.header();
        let started = Instant::now();
        let mut last_liveness = started;
        loop {
            if self.all_peers_ready(wait.bank, wait.generation) {
                return self.read_and_validate(identity, wait);
            }
            if header.aborted.load(Ordering::Acquire) != 0 {
                return Err(Error::unknown(
                    "shm collective peer closed or quarantined",
                ));
            }
            let now = Instant::now();
            if now.duration_since(last_liveness) >= Duration::from_millis(LIVENESS_POLL_INTERVAL_MS)
            {
                self.check_liveness()?;
                last_liveness = now;
            }
            if now.duration_since(started) >= Duration::from_secs(WAIT_TIMEOUT_SECS) {
                self.mark_aborted();
                return Err(Error::unknown("shm collective wait timed out"));
            }
            let observed_seq = header.notify_seq.load(Ordering::Acquire);
            header.waiters.fetch_add(1, Ordering::SeqCst);
            let ready_or_aborted = self.all_peers_ready(wait.bank, wait.generation)
                || header.aborted.load(Ordering::Acquire) != 0;
            if !ready_or_aborted && header.notify_seq.load(Ordering::SeqCst) == observed_seq {
                let remaining_liveness = Duration::from_millis(LIVENESS_POLL_INTERVAL_MS)
                    .saturating_sub(now.duration_since(last_liveness))
                    .max(Duration::from_millis(1));
                futex_wait_timeout(&header.notify_seq, observed_seq, remaining_liveness);
            }
            header.waiters.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[cfg(test)]
    pub(super) fn wait_blocking(
        &self,
        identity: &Identity,
        wait: &PendingShmWait,
    ) -> Result<ShmOutcome, Error> {
        self.wait_futex_blocking(identity, wait)
    }

    fn read_and_validate(
        &self,
        identity: &Identity,
        wait: &PendingShmWait,
    ) -> Result<ShmOutcome, Error> {
        let expected = header(identity, wait.kind, wait.sequence, 0);
        if wait.header_width != expected.len() {
            return Err(Error::unknown("collective header width mismatch"));
        }
        let mut lengths = Vec::with_capacity(self.world_size);
        for rank_idx in 0..self.world_size {
            let slot_ptr = self.mapping.slot_ptr(wait.bank, rank_idx, self.world_size);
            let (row_len, data_slice) = unsafe {
                let slot_hdr = &*(slot_ptr as *const SlotHeader);
                let len = slot_hdr.row_len as usize;
                if len < wait.header_width || len > SLOT_DATA_CAP {
                    return Err(Error::unknown("shm collective slot length invalid"));
                }
                let data_ptr = slot_ptr.add(SLOT_HEADER_BYTES);
                (len, std::slice::from_raw_parts(data_ptr, len))
            };
            let row_hdr = &data_slice[..wait.header_width];
            if row_hdr[..24] != expected[..24] || row_hdr[40..] != expected[40..] {
                return Err(Error::unknown(
                    "collective sequence/kind/member identity differs across ranks",
                ));
            }
            let mut len_src = &row_hdr[24..32];
            let length = number(&mut len_src)?;
            let mut rank_src = &row_hdr[32..40];
            if number(&mut rank_src)? != rank_idx {
                return Err(Error::unknown("collective original rank order differs"));
            }
            if length > LIMIT - 14 || (wait.kind == MAX && length % 8 != 0) {
                return Err(Error::invalid("collective payload count exceeds contract"));
            }
            let expected_copied = wait.header_width + length.min(wait.inline_cap);
            if row_len != expected_copied {
                return Err(Error::unknown("shm collective row payload length mismatch"));
            }
            lengths.push(length);
        }
        if wait.kind == MAX && lengths.iter().any(|len| *len != lengths[0]) {
            return Err(Error::invalid("collective MAX shapes differ across ranks"));
        }
        if wait.kind == GATHER
            && lengths
                .iter()
                .try_fold(6usize, |total, length| {
                    total.checked_add(8)?.checked_add(*length)
                })
                .is_none_or(|total| total > LIMIT)
        {
            return Err(Error::invalid(
                "gathered rank frames exceed service response bound",
            ));
        }
        if lengths.iter().all(|&length| length <= wait.inline_cap) {
            if wait.kind == GATHER {
                let total_bytes: usize = lengths.iter().map(|&len| 8 + len).sum();
                if total_bytes > LIMIT - 6 {
                    return Err(Error::invalid(
                        "collective result frame exceeds contract",
                    ));
                }
                let mut out = Vec::with_capacity(total_bytes);
                for (rank_idx, &length) in lengths.iter().enumerate() {
                    put(&mut out, length as u64);
                    if length > 0 {
                        let slot_ptr = self.mapping.slot_ptr(wait.bank, rank_idx, self.world_size);
                        let payload_slice = unsafe {
                            std::slice::from_raw_parts(
                                slot_ptr.add(SLOT_HEADER_BYTES + wait.header_width),
                                length,
                            )
                        };
                        out.extend_from_slice(payload_slice);
                    }
                }
                return Ok(ShmOutcome::Resolved(out));
            }
            let byte_len = lengths[0];
            if byte_len == 0 {
                return Ok(ShmOutcome::Resolved(Vec::new()));
            }
            let count = byte_len / 8;
            let mut reduced = vec![i64::MIN; count];
            for rank_idx in 0..self.world_size {
                let slot_ptr = self.mapping.slot_ptr(wait.bank, rank_idx, self.world_size);
                let payload_slice = unsafe {
                    std::slice::from_raw_parts(
                        slot_ptr.add(SLOT_HEADER_BYTES + wait.header_width),
                        byte_len,
                    )
                };
                for (elem_idx, chunk) in payload_slice.chunks_exact(8).enumerate() {
                    let val = i64::from_le_bytes(chunk.try_into().unwrap());
                    if val > reduced[elem_idx] {
                        reduced[elem_idx] = val;
                    }
                }
            }
            let mut out = Vec::with_capacity(byte_len);
            for val in reduced {
                out.extend_from_slice(&val.to_le_bytes());
            }
            return Ok(ShmOutcome::Resolved(out));
        }
        Ok(ShmOutcome::NeedGlooWave2 { lengths })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pair() -> (Arc<ShmTransport>, Arc<ShmTransport>) {
        let (probe0, mut ctx0) = ProbeContext::prepare(0, 2);
        let (probe1, mut ctx1) = ProbeContext::prepare(1, 2);
        let combined = [probe0, probe1].concat();
        let confirm0 = ctx0.process_probe_rows(&combined);
        let confirm1 = ctx1.process_probe_rows(&combined);
        let confirm_all = [confirm0.as_slice(), confirm1.as_slice()].concat();
        let t0 = ctx0.finalize_confirm(&confirm_all).expect("rank 0 shm");
        let t1 = ctx1.finalize_confirm(&confirm_all).expect("rank 1 shm");
        (t0, t1)
    }

    #[test]
    fn shm_transport_gather_and_max_ping_pong_across_generations() {
        let (t0, t1) = make_pair();
        let id0 = Identity {
            rank: 0,
            members: vec![0, 1],
        };
        let id1 = Identity {
            rank: 1,
            members: vec![0, 1],
        };
        let handle0 = std::thread::spawn(move || {
            for seq in 1..=200u64 {
                let payload = format!("rank0-seq-{seq}");
                let wait = t0.begin_op(&id0, GATHER, seq, payload.as_bytes()).unwrap();
                let outcome = t0
                    .try_poll_inline(&id0, &wait)
                    .unwrap_or_else(|| t0.wait_blocking(&id0, &wait))
                    .unwrap();
                let ShmOutcome::Resolved(bytes) = outcome else {
                    panic!("expected inline gather resolution");
                };
                let mut cursor = bytes.as_slice();
                let len0 = number(&mut cursor).unwrap();
                assert_eq!(&cursor[..len0], payload.as_bytes());
                cursor = &cursor[len0..];
                let len1 = number(&mut cursor).unwrap();
                assert_eq!(&cursor[..len1], format!("rank1-seq-{seq}").as_bytes());
                assert_eq!(cursor.len(), len1);
            }
            let max_in = [10i64, -5, 42]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>();
            let wait = t0.begin_op(&id0, MAX, 201, &max_in).unwrap();
            let ShmOutcome::Resolved(out) = t0
                .try_poll_inline(&id0, &wait)
                .unwrap_or_else(|| t0.wait_blocking(&id0, &wait))
                .unwrap()
            else {
                panic!("expected inline max resolution");
            };
            let vals: Vec<i64> = out
                .chunks_exact(8)
                .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            assert_eq!(vals, vec![10, 7, 100]);
        });
        let handle1 = std::thread::spawn(move || {
            for seq in 1..=200u64 {
                let payload = format!("rank1-seq-{seq}");
                let wait = t1.begin_op(&id1, GATHER, seq, payload.as_bytes()).unwrap();
                let outcome = t1
                    .try_poll_inline(&id1, &wait)
                    .unwrap_or_else(|| t1.wait_blocking(&id1, &wait))
                    .unwrap();
                let ShmOutcome::Resolved(bytes) = outcome else {
                    panic!("expected inline gather resolution");
                };
                let mut cursor = bytes.as_slice();
                let len0 = number(&mut cursor).unwrap();
                assert_eq!(&cursor[..len0], format!("rank0-seq-{seq}").as_bytes());
                cursor = &cursor[len0..];
                let len1 = number(&mut cursor).unwrap();
                assert_eq!(&cursor[..len1], payload.as_bytes());
                assert_eq!(cursor.len(), len1);
            }
            let max_in = [-3i64, 7, 100]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect::<Vec<_>>();
            let wait = t1.begin_op(&id1, MAX, 201, &max_in).unwrap();
            let ShmOutcome::Resolved(out) = t1
                .try_poll_inline(&id1, &wait)
                .unwrap_or_else(|| t1.wait_blocking(&id1, &wait))
                .unwrap()
            else {
                panic!("expected inline max resolution");
            };
            let vals: Vec<i64> = out
                .chunks_exact(8)
                .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            assert_eq!(vals, vec![10, 7, 100]);
        });
        handle0.join().unwrap();
        handle1.join().unwrap();
    }

    #[test]
    fn shm_transport_signals_wave2_for_oversized_payload_and_rejects_mismatched_sequence() {
        let (t0, t1) = make_pair();
        let id0 = Identity {
            rank: 0,
            members: vec![0, 1],
        };
        let id1 = Identity {
            rank: 1,
            members: vec![0, 1],
        };
        let big = vec![7u8; 5000];
        let small = vec![3u8; 16];
        let w0 = t0.begin_op(&id0, GATHER, 1, &big).unwrap();
        let w1 = t1.begin_op(&id1, GATHER, 1, &small).unwrap();
        let o0 = t0.try_poll_inline(&id0, &w0).unwrap().unwrap();
        let o1 = t1.try_poll_inline(&id1, &w1).unwrap().unwrap();
        match (o0, o1) {
            (ShmOutcome::NeedGlooWave2 { lengths: l0 }, ShmOutcome::NeedGlooWave2 { lengths: l1 }) => {
                assert_eq!(l0, vec![5000, 16]);
                assert_eq!(l1, vec![5000, 16]);
            }
            _ => panic!("expected wave2 fallback"),
        }
        let m0 = t0.begin_op(&id0, GATHER, 2, &small).unwrap();
        let m1 = t1.begin_op(&id1, GATHER, 3, &small).unwrap();
        assert!(t0.try_poll_inline(&id0, &m0).unwrap().unwrap_err().unconfirmed);
        assert!(t1.try_poll_inline(&id1, &m1).unwrap().unwrap_err().unconfirmed);
    }

    #[test]
    fn shm_probe_disables_cleanly_on_different_boot_id() {
        let (probe0, mut ctx0) = ProbeContext::prepare(0, 2);
        let (mut probe1, mut ctx1) = ProbeContext::prepare(1, 2);
        probe1[8] ^= 0xff;
        let combined = [probe0, probe1].concat();
        let confirm0 = ctx0.process_probe_rows(&combined);
        let confirm1 = ctx1.process_probe_rows(&combined);
        assert_eq!(confirm0, 0u64.to_le_bytes());
        assert_eq!(confirm1, 0u64.to_le_bytes());
        let confirm_all = [confirm0.as_slice(), confirm1.as_slice()].concat();
        assert!(ctx0.finalize_confirm(&confirm_all).is_none());
        assert!(ctx1.finalize_confirm(&confirm_all).is_none());
    }

    #[test]
    fn shm_transport_futex_wakes_asynchronously_on_peer_arrival_and_abort() {
        let (t0, t1) = make_pair();
        let id0 = Identity {
            rank: 0,
            members: vec![0, 1],
        };
        let id1 = Identity {
            rank: 1,
            members: vec![0, 1],
        };
        let wait0 = t0.begin_op(&id0, GATHER, 1, b"early").unwrap();
        assert!(t0.try_poll_inline(&id0, &wait0).is_none());
        let t0_wait = t0.clone();
        let id0_wait = id0.clone();
        let waiter = crate::io::submit_blocking(move || {
            t0_wait.wait_futex_blocking(&id0_wait, &wait0)
        })
        .unwrap();
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while t0.mapping.header().waiters.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < wait_deadline, "waiter never registered in futex");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(2));
        let arrived_at = Instant::now();
        let wait1 = t1.begin_op(&id1, GATHER, 1, b"late").unwrap();
        let outcome1 = t1.wait_blocking(&id1, &wait1).unwrap();
        let outcome0 = crate::task::block_on(waiter).unwrap().unwrap();
        assert!(
            arrived_at.elapsed() < Duration::from_millis(25),
            "futex wakeup took {:?}",
            arrived_at.elapsed()
        );
        assert!(matches!(outcome0, ShmOutcome::Resolved(_)));
        assert!(matches!(outcome1, ShmOutcome::Resolved(_)));

        let wait_abort = t0.begin_op(&id0, GATHER, 2, b"orphan").unwrap();
        let t0_abort = t0.clone();
        let id0_abort = id0.clone();
        let abort_waiter = crate::io::submit_blocking(move || {
            t0_abort.wait_futex_blocking(&id0_abort, &wait_abort)
        })
        .unwrap();
        let abort_deadline = Instant::now() + Duration::from_secs(5);
        while t0.mapping.header().waiters.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < abort_deadline, "abort waiter never registered in futex");
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(2));
        let abort_at = Instant::now();
        drop(t1);
        let abort_err = crate::task::block_on(abort_waiter).unwrap().unwrap_err();
        assert!(abort_err.unconfirmed);
        assert!(
            abort_at.elapsed() < Duration::from_millis(25),
            "abort futex wakeup took {:?}",
            abort_at.elapsed()
        );
    }
}

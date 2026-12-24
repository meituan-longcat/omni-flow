//! Typed local device routes. All common pins are acquired before route checks;
//! all route checks precede writes. DMA uses bounded, owned pinned staging.
use super::*;
use crate::memory::backends::device::{Copy, Device};
use crate::memory::backends::{gds, io_uring};
use crate::memory::DeviceKind;
use std::alloc::{alloc, dealloc, Layout};
use std::future::Future;

use crate::memory::backends::{DIRECT_IO_ALIGNMENT as DIRECT_IO_ALIGN, MAX_IOV_COUNT};

const ALIGNED_POOL_MAX_BYTES: usize = 64 * 1024 * 1024;
const SUB_IO_STRIPE_BYTES: usize = 512 * 1024;
const MAX_PIPELINED_DEVICE_WAVES: usize = 6;
const MIN_IDLE_WAVES_RESERVE: usize = 4;

/// Flipped once if the host/accelerator driver rejects `O_DIRECT` directly into
/// accelerator-pinned staging memory (e.g. `VM_PFNMAP` / `EINVAL` / `EFAULT`),
/// tracked independently per accelerator kind (CUDA vs Ascend NPU).
static CUDA_DIRECT_PINNED_IO_REJECTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static NPU_DIRECT_PINNED_IO_REJECTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[inline]
fn direct_pinned_rejected(kind: DeviceKind) -> bool {
    match kind {
        DeviceKind::Cuda => CUDA_DIRECT_PINNED_IO_REJECTED.load(std::sync::atomic::Ordering::Acquire),
        DeviceKind::Npu => NPU_DIRECT_PINNED_IO_REJECTED.load(std::sync::atomic::Ordering::Acquire),
    }
}

#[inline]
fn mark_direct_pinned_rejected(kind: DeviceKind) {
    match kind {
        DeviceKind::Cuda => CUDA_DIRECT_PINNED_IO_REJECTED.store(true, std::sync::atomic::Ordering::Release),
        DeviceKind::Npu => NPU_DIRECT_PINNED_IO_REJECTED.store(true, std::sync::atomic::Ordering::Release),
    }
}

fn max_concurrent_blocking_copies() -> usize {
    io_uring::ssd_worker_count()
}

/// 4 KiB-aligned owned byte buffer so blocking File <-> Device transfers hit
/// `O_DIRECT` without falling back to page-cache double-copies. Reuses a small
/// bounded pool of pre-faulted buffers so waves avoid per-wave `mmap`/`munmap`
/// TLB shootdowns and minor page faults.
struct PooledBlock {
    ptr: *mut u8,
    cap: usize,
    layout: Layout,
}
unsafe impl Send for PooledBlock {}

struct AlignedPoolState {
    blocks: Vec<PooledBlock>,
    total_bytes: usize,
}

fn aligned_pool() -> &'static parking_lot::Mutex<AlignedPoolState> {
    static POOL: std::sync::OnceLock<parking_lot::Mutex<AlignedPoolState>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        parking_lot::Mutex::new(AlignedPoolState {
            blocks: Vec::new(),
            total_bytes: 0,
        })
    })
}

fn pooled_bucket_cap(len: usize) -> Option<usize> {
    let staging_cap = device_staging_bytes();
    if len < 64 * 1024 || len > staging_cap {
        return None;
    }
    if len <= SUB_IO_STRIPE_BYTES {
        Some(SUB_IO_STRIPE_BYTES)
    } else {
        Some(staging_cap)
    }
}

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    cap: usize,
    layout: Option<Layout>,
}
unsafe impl Send for AlignedBuf {}
impl AlignedBuf {
    fn uninit(len: usize) -> Result<Self> {
        if len == 0 {
            return Ok(Self { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0, cap: 0, layout: None });
        }
        if let Some(bucket) = pooled_bucket_cap(len) {
            let mut pool = aligned_pool().lock();
            if let Some(pos) = pool.blocks.iter().position(|b| b.cap == bucket) {
                let blk = pool.blocks.swap_remove(pos);
                pool.total_bytes = pool.total_bytes.saturating_sub(blk.cap);
                return Ok(Self {
                    ptr: blk.ptr,
                    len,
                    cap: blk.cap,
                    layout: Some(blk.layout),
                });
            }
            drop(pool);
            let layout = Layout::from_size_align(bucket, DIRECT_IO_ALIGN)
                .map_err(|_| DataFlowError::Invalid("aligned staging buffer layout".into()))?;
            let ptr = unsafe { alloc(layout) };
            if ptr.is_null() {
                return Err(DataFlowError::Exhausted("aligned staging buffer allocation".into()));
            }
            return Ok(Self { ptr, len, cap: bucket, layout: Some(layout) });
        }
        let align = if len >= DIRECT_IO_ALIGN && len.is_multiple_of(DIRECT_IO_ALIGN) {
            DIRECT_IO_ALIGN
        } else {
            64
        };
        let layout = Layout::from_size_align(len, align)
            .map_err(|_| DataFlowError::Invalid("aligned staging buffer layout".into()))?;
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err(DataFlowError::Exhausted("aligned staging buffer allocation".into()));
        }
        Ok(Self { ptr, len, cap: len, layout: Some(layout) })
    }
    fn from_slice(data: &[u8]) -> Result<Self> {
        let mut buf = Self::uninit(data.len())?;
        if !data.is_empty() {
            buf.as_mut_slice().copy_from_slice(data);
        }
        Ok(buf)
    }
    fn as_slice(&self) -> &[u8] {
        if self.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) } }
    }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if let Some(layout) = self.layout.take() {
            let staging_cap = device_staging_bytes();
            if layout.align() == DIRECT_IO_ALIGN
                && (self.cap == SUB_IO_STRIPE_BYTES || self.cap == staging_cap)
            {
                let mut pool = aligned_pool().lock();
                if pool.total_bytes.saturating_add(self.cap) <= ALIGNED_POOL_MAX_BYTES {
                    pool.total_bytes += self.cap;
                    pool.blocks.push(PooledBlock {
                        ptr: self.ptr,
                        cap: self.cap,
                        layout,
                    });
                    return;
                }
            }
            unsafe { dealloc(self.ptr, layout); }
        }
    }
}

fn device(pin: &StoragePin) -> Option<&Device> { pin.group.physical.storage.device_io() }

fn flush_id(pin: &StoragePin) -> usize {
    pin.byte_storage()
        .ok()
        .and_then(|s| s.flush_identity())
        .unwrap_or_else(|| Arc::as_ptr(&pin.group.physical) as usize)
}

fn pin_direct_fd(pin: &StoragePin, offset: usize, len: usize) -> Option<(std::os::fd::RawFd, u64)> {
    if len == 0 || pin.check(offset, len).is_err() {
        return None;
    }
    let unit = pin.group.physical.bytes;
    let (slot, in_slot_off) = if let Some(base_off) = pin.byte_offset {
        let abs = base_off.checked_add(offset)?;
        (abs / unit, abs % unit)
    } else {
        (pin.slot.checked_add(offset / unit)?, offset % unit)
    };
    if in_slot_off.checked_add(len).is_none_or(|end| end > unit) {
        return None;
    }
    pin.byte_storage().ok()?.direct_fd_at(slot, in_slot_off, len)
}

pub(super) async fn write_batch_async(pins:&[StoragePin],writes:&[(Allocation,Vec<u8>)])->Result<()> {
    let Some(executor)=pins.iter().find_map(device) else {return Ok(());};
    if pins.iter().filter_map(device).any(|d|d.ordinal()!=executor.ordinal()) {
        return Err(DataFlowError::Invalid("write batch spans devices".into()));
    }
    let indices:Vec<_>=pins.iter().enumerate().filter_map(|(i,p)|device(p).map(|_|i)).collect();
    let size=indices.iter().fold(0usize,|n,i|n.saturating_add(writes[*i].1.len()).min(STAGING_BYTES));
    let mut wave=executor.wave(size)?;
    let (mut cursor,mut offset)=(0,0);
    while cursor<indices.len() {
        let mut used=0;let mut operations=Vec::new();
        while cursor<indices.len() && used<size {
            let index=indices[cursor];let pin=&pins[index];let bytes=&writes[index].1;
            let len=(bytes.len()-offset).min(size-used);
            wave.staging()[used..used+len].copy_from_slice(&bytes[offset..offset+len]);
            operations.push(Copy::Upload {target:pin.device_address(device(pin).unwrap(),offset),staging:used,bytes:len});
            used+=len;offset+=len;
            if offset==bytes.len() {cursor+=1;offset=0;}
        }
        wave.execute_async(&operations).await?;
    }
    Ok(())
}

pub(super) fn write(pin: &StoragePin, bytes: &[u8]) -> Result<()> {
    pin.check(0, bytes.len())?;
    if pin.access != Access::Write { return Err(DataFlowError::Invalid("read-only device pin".into())); }
    let device = device(pin).unwrap();
    let mut wave = device.wave(bytes.len().min(STAGING_BYTES))?;
    for (index, chunk) in bytes.chunks(STAGING_BYTES).enumerate() {
        wave.staging()[..chunk.len()].copy_from_slice(chunk);
        wave.execute(&[Copy::Upload { target: pin.device_address(device, index * STAGING_BYTES), staging: 0, bytes: chunk.len() }])?;
    }
    Ok(())
}
pub(super) fn read(pin: &StoragePin, bytes: &mut [u8]) -> Result<()> {
    pin.check(0, bytes.len())?;
    let device = device(pin).unwrap();
    let mut wave = device.wave(bytes.len().min(STAGING_BYTES))?;
    for (index, chunk) in bytes.chunks_mut(STAGING_BYTES).enumerate() {
        wave.execute(&[Copy::Download { source: pin.device_address(device, index * STAGING_BYTES), staging: 0, bytes: chunk.len() }])?;
        chunk.copy_from_slice(&wave.staging()[..chunk.len()]);
    }
    Ok(())
}

pub(super) async fn content_digest_range(pin: &StoragePin, device: &Device, start: usize, size: usize) -> Result<[u8; 32]> {
    let mut digest = blake3::Hasher::new();
    let mut wave = device.wave(size.min(STAGING_BYTES))?;
    for offset in (0..size).step_by(STAGING_BYTES) {
        let bytes = (size - offset).min(STAGING_BYTES);
        wave.execute_async(&[Copy::Download {
            source: pin.device_address(device, start + offset), staging: 0, bytes,
        }]).await?;
        digest.update(&wave.staging()[..bytes]);
    }
    Ok(*digest.finalize().as_bytes())
}

#[derive(Default)]
struct Work {
    direct: Vec<Copy>,
    direct_pins: Vec<crate::transfer_engine::NativePin>,
    staged: Vec<(usize, usize, usize, usize, usize)>,
    bytes: usize,
}

fn direct_host_pin_and_address(
    pin: &StoragePin,
    ordinal: u32,
    pin_offset: usize,
    copy_bytes: usize,
    access: Access,
) -> Result<Option<(usize, Option<crate::transfer_engine::NativePin>)>> {
    if pin.byte_storage()?.blocking_io() {
        return Ok(None);
    }
    let Some(base) = pin.group.physical.storage.cuda_pinned_host_address(ordinal) else {
        return Ok(None);
    };
    let host_addr = base.checked_add(pin.byte_offset()).and_then(|addr| addr.checked_add(pin_offset))
        .ok_or_else(|| DataFlowError::Invalid("host DMA address overflow".into()))?;
    let reg_pin = if let Ok(buf) = pin.registered_remote() {
        let slice = if pin_offset == 0 && copy_bytes == pin.key.bytes() {
            buf
        } else {
            buf.slice(pin_offset, copy_bytes)?
        };
        Some(slice.pin(access)?)
    } else {
        None
    };
    Ok(Some((host_addr, reg_pin)))
}
struct GdsRoute {
    copy_bytes: usize,
    kind: DeviceKind,
    device_ordinal: u32,
    is_device_to_file: bool,
    fd: std::os::fd::RawFd,
    file_offset: u64,
    dev_addr: u64,
    fallbacks: Vec<CopyRoute>,
}

fn coalesce_gds_routes(mut routes: Vec<GdsRoute>) -> Vec<GdsRoute> {
    if routes.len() < 2 {
        return routes;
    }
    routes.sort_unstable_by_key(|r| (r.is_device_to_file, r.device_ordinal, r.fd, r.file_offset));
    let mut merged: Vec<GdsRoute> = Vec::with_capacity(routes.len());
    for route in routes {
        let can_merge = merged.last().is_some_and(|prev| {
            prev.is_device_to_file == route.is_device_to_file
                && prev.kind == route.kind
                && prev.device_ordinal == route.device_ordinal
                && prev.fd == route.fd
                && prev.file_offset.checked_add(prev.copy_bytes as u64) == Some(route.file_offset)
                && prev.dev_addr.checked_add(prev.copy_bytes as u64) == Some(route.dev_addr)
                && prev.copy_bytes.checked_add(route.copy_bytes).is_some()
        });
        if can_merge {
            let prev = merged.last_mut().unwrap();
            prev.copy_bytes += route.copy_bytes;
            prev.fallbacks.extend(route.fallbacks);
        } else {
            merged.push(route);
        }
    }
    merged
}
struct DirectEntry {
    src_backing: usize,
    dst_backing: usize,
    copy: Copy,
}
fn direct_entry_sort_key(entry: &DirectEntry) -> (u8, usize, usize, usize, u64) {
    let (tag, ctx, src_addr) = match entry.copy {
        Copy::Device { source, .. } => (0u8, 0usize, source),
        Copy::Peer { source, source_context, .. } => (1u8, source_context, source),
        Copy::DirectDownload { source, .. } => (2u8, 0usize, source),
        Copy::DirectUpload { host, .. } => (3u8, 0usize, host as u64),
        Copy::Upload { target, .. } => (4u8, 0usize, target),
        Copy::Download { source, .. } => (5u8, 0usize, source),
    };
    (tag, entry.src_backing, entry.dst_backing, ctx, src_addr)
}
fn coalesce_direct_entries(mut entries: Vec<DirectEntry>) -> Vec<Copy> {
    if entries.len() < 2 {
        return entries.into_iter().map(|entry| entry.copy).collect();
    }
    entries.sort_unstable_by_key(direct_entry_sort_key);
    let mut merged: Vec<DirectEntry> = Vec::with_capacity(entries.len());
    for entry in entries {
        if let Some(prev) = merged.last_mut() {
            if prev.src_backing == entry.src_backing && prev.dst_backing == entry.dst_backing {
                let combined = match (prev.copy, entry.copy) {
                    (
                        Copy::Device { source: psrc, target: pt, bytes: pb },
                        Copy::Device { source: csrc, target: ct, bytes: cb },
                    ) if psrc.checked_add(pb as u64) == Some(csrc)
                        && pt.checked_add(pb as u64) == Some(ct)
                        && pb.checked_add(cb).is_some() =>
                    {
                        Some(Copy::Device { source: psrc, target: pt, bytes: pb + cb })
                    }
                    (
                        Copy::Peer { source: psrc, source_context: pctx, target: pt, bytes: pb },
                        Copy::Peer { source: csrc, source_context: cctx, target: ct, bytes: cb },
                    ) if pctx == cctx
                        && psrc.checked_add(pb as u64) == Some(csrc)
                        && pt.checked_add(pb as u64) == Some(ct)
                        && pb.checked_add(cb).is_some() =>
                    {
                        Some(Copy::Peer { source: psrc, source_context: pctx, target: pt, bytes: pb + cb })
                    }
                    (
                        Copy::DirectDownload { source: psrc, host: ph, bytes: pb },
                        Copy::DirectDownload { source: csrc, host: ch, bytes: cb },
                    ) if psrc.checked_add(pb as u64) == Some(csrc)
                        && ph.checked_add(pb) == Some(ch)
                        && pb.checked_add(cb).is_some() =>
                    {
                        Some(Copy::DirectDownload { source: psrc, host: ph, bytes: pb + cb })
                    }
                    (
                        Copy::DirectUpload { target: pt, host: ph, bytes: pb },
                        Copy::DirectUpload { target: ct, host: ch, bytes: cb },
                    ) if pt.checked_add(pb as u64) == Some(ct)
                        && ph.checked_add(pb) == Some(ch)
                        && pb.checked_add(cb).is_some() =>
                    {
                        Some(Copy::DirectUpload { target: pt, host: ph, bytes: pb + cb })
                    }
                    _ => None,
                };
                if let Some(next) = combined {
                    prev.copy = next;
                    continue;
                }
            }
        }
        merged.push(entry);
    }
    merged.into_iter().map(|entry| entry.copy).collect()
}
struct CopyPlan {
    waves: Vec<(Work, crate::memory::backends::device::Wave)>,
    gds: Vec<GdsRoute>,
    host: Vec<(usize, usize, usize, usize, usize)>,
    flush: BTreeSet<usize>,
}
pub(super) type CopyRoute = (usize, usize, Option<usize>, usize, usize);
fn plan(pins:&[StoragePin],routes:&[CopyRoute],allow_gds:bool)->Result<CopyPlan> {
    for pin in pins {
        pin.check(0, 0)?;
        if device(pin).is_none() { pin.byte_storage()?; }
    }
    let mut by_device: BTreeMap<u32, Work> = BTreeMap::new();
    let mut direct_by_device: BTreeMap<u32, Vec<DirectEntry>> = BTreeMap::new();
    let mut gds_routes = Vec::new();
    let mut host = Vec::new();
    let mut flush = BTreeSet::new();
    for &(source, source_offset, target, target_offset, copy_bytes) in routes {
        let Some(target) = target else { continue; };
        let s = &pins[source]; let t = &pins[target];
        if source_offset.checked_add(copy_bytes).is_none_or(|end| end > s.key.bytes())
            || target_offset.checked_add(copy_bytes).is_none_or(|end| end > t.key.bytes())
        {
            return Err(DataFlowError::Invalid("copy byte bound exceeds allocation size".into()));
        }
        if copy_bytes == 0 { continue; }
        match (device(s), device(t)) {
            (Some(sdev), Some(tdev)) if sdev.ordinal()==tdev.ordinal() =>
                {
                    by_device.entry(tdev.ordinal()).or_default();
                    direct_by_device.entry(tdev.ordinal()).or_default().push(DirectEntry {
                        src_backing: s.backing_id(),
                        dst_backing: t.backing_id(),
                        copy: Copy::Device {
                            source: s.device_address(sdev, source_offset), target: t.device_address(tdev, target_offset), bytes: copy_bytes,
                        },
                    });
                }
            (Some(sdev), Some(tdev)) => {
                by_device.entry(tdev.ordinal()).or_default();
                let copy = if tdev.ensure_peer_access(sdev) {
                    Copy::Device {
                        source: s.device_address(sdev, source_offset),
                        target: t.device_address(tdev, target_offset),
                        bytes: copy_bytes,
                    }
                } else {
                    Copy::Peer {
                        source: s.device_address(sdev, source_offset), source_context: sdev.context_handle() as usize,
                        target: t.device_address(tdev, target_offset), bytes: copy_bytes,
                    }
                };
                direct_by_device.entry(tdev.ordinal()).or_default().push(DirectEntry {
                    src_backing: s.backing_id(),
                    dst_backing: t.backing_id(),
                    copy,
                });
            }
            (None, None) => host.push((source, source_offset, target, target_offset, copy_bytes)),
            (Some(sdev), None) => {
                if t.access != Access::Write {
                    return Err(DataFlowError::Invalid("read-only storage pin".into()));
                }
                if let Some((host_addr, reg_pin)) = direct_host_pin_and_address(t, sdev.ordinal(), target_offset, copy_bytes, Access::Write)? {
                    let work = by_device.entry(sdev.ordinal()).or_default();
                    direct_by_device.entry(sdev.ordinal()).or_default().push(DirectEntry {
                        src_backing: s.backing_id(),
                        dst_backing: t.backing_id(),
                        copy: Copy::DirectDownload {
                            source: s.device_address(sdev, source_offset),
                            host: host_addr,
                            bytes: copy_bytes,
                        },
                    });
                    if let Some(pin) = reg_pin {
                        work.direct_pins.push(pin);
                    }
                } else if allow_gds
                    && gds::is_available(sdev.kind())
                    && t.byte_storage()?.blocking_io()
                    && (s.device_address(sdev, source_offset) as usize & (DIRECT_IO_ALIGN - 1)) == 0
                    && pin_direct_fd(t, target_offset, copy_bytes).is_some()
                {
                    let (fd, file_offset) = pin_direct_fd(t, target_offset, copy_bytes).unwrap();
                    gds_routes.push(GdsRoute {
                        copy_bytes,
                        kind: sdev.kind(),
                        device_ordinal: sdev.ordinal(),
                        is_device_to_file: true,
                        fd,
                        file_offset,
                        dev_addr: s.device_address(sdev, source_offset),
                        fallbacks: vec![(source, source_offset, Some(target), target_offset, copy_bytes)],
                    });
                } else {
                    let work = by_device.entry(sdev.ordinal()).or_default();
                    work.staged.push((source, source_offset, target, target_offset, copy_bytes));
                    work.bytes = work.bytes.saturating_add(copy_bytes).min(device_staging_bytes());
                }
            }
            (None, Some(tdev)) => {
                if let Some((host_addr, reg_pin)) = direct_host_pin_and_address(s, tdev.ordinal(), source_offset, copy_bytes, Access::Read)? {
                    let work = by_device.entry(tdev.ordinal()).or_default();
                    direct_by_device.entry(tdev.ordinal()).or_default().push(DirectEntry {
                        src_backing: s.backing_id(),
                        dst_backing: t.backing_id(),
                        copy: Copy::DirectUpload {
                            target: t.device_address(tdev, target_offset),
                            host: host_addr,
                            bytes: copy_bytes,
                        },
                    });
                    if let Some(pin) = reg_pin {
                        work.direct_pins.push(pin);
                    }
                } else if allow_gds
                    && gds::is_available(tdev.kind())
                    && s.byte_storage()?.blocking_io()
                    && (t.device_address(tdev, target_offset) as usize & (DIRECT_IO_ALIGN - 1)) == 0
                    && pin_direct_fd(s, source_offset, copy_bytes).is_some()
                {
                    let (fd, file_offset) = pin_direct_fd(s, source_offset, copy_bytes).unwrap();
                    gds_routes.push(GdsRoute {
                        copy_bytes,
                        kind: tdev.kind(),
                        device_ordinal: tdev.ordinal(),
                        is_device_to_file: false,
                        fd,
                        file_offset,
                        dev_addr: t.device_address(tdev, target_offset),
                        fallbacks: vec![(source, source_offset, Some(target), target_offset, copy_bytes)],
                    });
                } else {
                    let work = by_device.entry(tdev.ordinal()).or_default();
                    work.staged.push((source, source_offset, target, target_offset, copy_bytes));
                    work.bytes = work.bytes.saturating_add(copy_bytes).min(device_staging_bytes());
                }
            }
        }
        if device(t).is_none() { flush.insert(flush_id(t)); }
    }
    let gds_routes = coalesce_gds_routes(gds_routes);
    // Reserve every device lane before the first write. A later capacity miss
    // cannot leave an earlier target modified while reporting preflight failure.
    let mut waves = Vec::with_capacity(by_device.len());
    for (ordinal, mut work) in by_device {
        if let Some(entries) = direct_by_device.remove(&ordinal) {
            work.direct = coalesce_direct_entries(entries);
        }
        let executor = pins.iter().filter_map(device).find(|dev|dev.ordinal()==ordinal).unwrap();
        let bytes = work.bytes;
        waves.push((work, executor.wave(bytes)?));
    }
    Ok(CopyPlan {waves,gds:gds_routes,host,flush})
}

struct StagedWavePlan {
    operations: Vec<Copy>,
    nonblocking_uploads: Vec<(usize, usize, usize, usize)>,
    blocking_uploads: Vec<(usize, usize, usize, usize)>,
    downloads: Vec<(usize, usize, usize, usize)>,
}

enum ReadWaveResult {
    Single(usize, AlignedBuf),
    Packed(AlignedBuf, Vec<(usize, usize, usize)>),
}

type ReadWaveHandles = Vec<omni_native_runtime::promise::Promise<Result<ReadWaveResult>>>;
type WriteWaveHandles = Vec<omni_native_runtime::promise::Promise<Result<()>>>;

struct OwnedPinnedWave(crate::memory::backends::device::Wave);
unsafe impl Send for OwnedPinnedWave {}
unsafe impl Sync for OwnedPinnedWave {}

struct DirectPinnedWaveOp {
    wave: Arc<OwnedPinnedWave>,
    handles: WriteWaveHandles,
}

fn wave_supports_direct_pinned_io(
    wave: &crate::memory::backends::device::Wave,
    runs: &[CoalescedDirectRun],
) -> bool {
    if direct_pinned_rejected(wave.device_kind()) || runs.is_empty() {
        return false;
    }
    let cap = wave.staging_bytes();
    let base = wave.staging_ptr_mut() as usize;
    if cap == 0 || base == 0 || (base & (DIRECT_IO_ALIGN - 1)) != 0 {
        return false;
    }
    let mut prev_end = 0usize;
    for run in runs {
        if run.len == 0
            || (run.stg_off & (DIRECT_IO_ALIGN - 1)) != 0
            || (run.len & (DIRECT_IO_ALIGN - 1)) != 0
            || run.stg_off < prev_end
        {
            return false;
        }
        let Some(end) = run.stg_off.checked_add(run.len) else {
            return false;
        };
        if end > cap {
            return false;
        }
        prev_end = end;
    }
    true
}

fn is_direct_mem_reject(err: &std::io::Error) -> bool {
    matches!(err.raw_os_error(), Some(libc::EINVAL | libc::EFAULT))
}

fn spawn_direct_pinned_reads(
    wave: crate::memory::backends::device::Wave,
    runs: Vec<CoalescedDirectRun>,
) -> Result<DirectPinnedWaveOp> {
    let kind = wave.device_kind();
    let arc = Arc::new(OwnedPinnedWave(wave));
    let base_addr = arc.0.staging_ptr_mut() as usize;
    let total_bytes: usize = runs.iter().map(|r| r.len).sum();
    if io_uring::is_available() && total_bytes > 0 && (runs.len() >= 2 || total_bytes >= 2 * SUB_IO_STRIPE_BYTES) {
        let wave_ref = Arc::clone(&arc);
        let promise = io_uring::submit_ssd_blocking(move || {
            let mut ops = Vec::new();
            for run in &runs {
                if run.len >= 2 * SUB_IO_STRIPE_BYTES {
                    let mut sub = 0usize;
                    while sub < run.len {
                        let sub_len = (run.len - sub).min(SUB_IO_STRIPE_BYTES);
                        ops.push(io_uring::BatchIoOp::Read {
                            fd: run.fd,
                            offset: run.file_off + sub as u64,
                            ptr: (base_addr + run.stg_off + sub) as *mut u8,
                            len: sub_len,
                        });
                        sub += sub_len;
                    }
                } else {
                    ops.push(io_uring::BatchIoOp::Read {
                        fd: run.fd,
                        offset: run.file_off,
                        ptr: (base_addr + run.stg_off) as *mut u8,
                        len: run.len,
                    });
                }
            }
            let fallback = match io_uring::try_execute_batch(&ops) {
                io_uring::BatchIoOutcome::Executed => None,
                io_uring::BatchIoOutcome::Fallback { mem_rejected } => Some(mem_rejected),
                io_uring::BatchIoOutcome::FailedSafe(err) => {
                    drop(wave_ref);
                    return Err(DataFlowError::from(err));
                }
                io_uring::BatchIoOutcome::Quarantined(err) => {
                    std::mem::forget(wave_ref);
                    std::mem::forget(runs);
                    return Err(DataFlowError::Quarantined(err.to_string()));
                }
            };
            if let Some(mem_rejected) = fallback {
                if mem_rejected {
                    mark_direct_pinned_rejected(kind);
                }
                for run in &runs {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + run.stg_off) as *mut u8, run.len)
                    };
                    let bounce_needed = if mem_rejected {
                        true
                    } else {
                        match pread_exact_fd(run.fd, dst, run.file_off) {
                            Ok(()) => false,
                            Err(err) if is_direct_mem_reject(&err) => {
                                mark_direct_pinned_rejected(kind);
                                true
                            }
                            Err(err) => {
                                drop(wave_ref);
                                return Err(DataFlowError::from(err));
                            }
                        }
                    };
                    if bounce_needed {
                        let mut part_off = 0usize;
                        for (retained, src_off, len) in &run.parts {
                            let mut bounce = AlignedBuf::uninit(*len)?;
                            retained.read_range(*src_off, bounce.as_mut_slice())?;
                            dst[part_off..part_off + *len].copy_from_slice(bounce.as_slice());
                            part_off += *len;
                        }
                    }
                }
            }
            drop(wave_ref);
            Ok(())
        })
        .map_err(DataFlowError::from)?;
        return Ok(DirectPinnedWaveOp { wave: arc, handles: vec![promise] });
    }
    let mut handles = Vec::new();
    for run in runs {
        if run.len >= 2 * SUB_IO_STRIPE_BYTES {
            let parts = Arc::new(run.parts);
            let mut sub = 0usize;
            while sub < run.len {
                let sub_len = (run.len - sub).min(SUB_IO_STRIPE_BYTES);
                let fd = run.fd;
                let file_off = run.file_off + sub as u64;
                let dst_addr = base_addr + run.stg_off + sub;
                let keep = Arc::clone(&parts);
                let wave_ref = Arc::clone(&arc);
                let promise = io_uring::submit_ssd_blocking(move || {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, sub_len) };
                    let res = match pread_exact_fd(fd, dst, file_off) {
                        Ok(()) => Ok(()),
                        Err(err) if is_direct_mem_reject(&err) => {
                            mark_direct_pinned_rejected(kind);
                            let mut bounce = AlignedBuf::uninit(sub_len)?;
                            pread_exact_fd(fd, bounce.as_mut_slice(), file_off)
                                .map_err(DataFlowError::from)?;
                            dst.copy_from_slice(bounce.as_slice());
                            Ok(())
                        }
                        Err(err) => Err(DataFlowError::from(err)),
                    };
                    drop(keep);
                    drop(wave_ref);
                    res
                })
                .map_err(DataFlowError::from)?;
                handles.push(promise);
                sub += sub_len;
            }
        } else {
            let fd = run.fd;
            let file_off = run.file_off;
            let dst_addr = base_addr + run.stg_off;
            let len = run.len;
            let parts = run.parts;
            let wave_ref = Arc::clone(&arc);
            let promise = io_uring::submit_ssd_blocking(move || {
                let dst = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, len) };
                let res = match pread_exact_fd(fd, dst, file_off) {
                    Ok(()) => Ok(()),
                    Err(err) if is_direct_mem_reject(&err) => {
                        mark_direct_pinned_rejected(kind);
                        let mut off = 0usize;
                        for (retained, src_off, plen) in &parts {
                            let mut bounce = AlignedBuf::uninit(*plen)?;
                            retained.read_range(*src_off, bounce.as_mut_slice())?;
                            dst[off..off + *plen].copy_from_slice(bounce.as_slice());
                            off += *plen;
                        }
                        Ok(())
                    }
                    Err(err) => Err(DataFlowError::from(err)),
                };
                drop(parts);
                drop(wave_ref);
                res
            })
            .map_err(DataFlowError::from)?;
            handles.push(promise);
        }
    }
    Ok(DirectPinnedWaveOp { wave: arc, handles })
}

fn spawn_direct_pinned_writes(
    wave: crate::memory::backends::device::Wave,
    runs: Vec<CoalescedDirectRun>,
) -> Result<DirectPinnedWaveOp> {
    let kind = wave.device_kind();
    let arc = Arc::new(OwnedPinnedWave(wave));
    let base_addr = arc.0.staging_ptr_mut() as usize;
    let total_bytes: usize = runs.iter().map(|r| r.len).sum();
    if io_uring::is_available() && total_bytes > 0 {
        let wave_ref = Arc::clone(&arc);
        let promise = io_uring::submit_ssd_blocking(move || {
            let mut ops = Vec::new();
            for run in &runs {
                if run.len >= 2 * SUB_IO_STRIPE_BYTES {
                    let mut sub = 0usize;
                    while sub < run.len {
                        let sub_len = (run.len - sub).min(SUB_IO_STRIPE_BYTES);
                        ops.push(io_uring::BatchIoOp::Write {
                            fd: run.fd,
                            offset: run.file_off + sub as u64,
                            ptr: (base_addr + run.stg_off + sub) as *const u8,
                            len: sub_len,
                        });
                        sub += sub_len;
                    }
                } else {
                    ops.push(io_uring::BatchIoOp::Write {
                        fd: run.fd,
                        offset: run.file_off,
                        ptr: (base_addr + run.stg_off) as *const u8,
                        len: run.len,
                    });
                }
            }
            let fallback = match io_uring::try_execute_batch(&ops) {
                io_uring::BatchIoOutcome::Executed => None,
                io_uring::BatchIoOutcome::Fallback { mem_rejected } => Some(mem_rejected),
                io_uring::BatchIoOutcome::FailedSafe(err) => {
                    drop(wave_ref);
                    return Err(DataFlowError::from(err));
                }
                io_uring::BatchIoOutcome::Quarantined(err) => {
                    std::mem::forget(wave_ref);
                    std::mem::forget(runs);
                    return Err(DataFlowError::Quarantined(err.to_string()));
                }
            };
            if let Some(mem_rejected) = fallback {
                if mem_rejected {
                    mark_direct_pinned_rejected(kind);
                }
                for run in &runs {
                    let src = unsafe {
                        std::slice::from_raw_parts((base_addr + run.stg_off) as *const u8, run.len)
                    };
                    let bounce_needed = if mem_rejected {
                        true
                    } else {
                        match pwrite_exact_fd(run.fd, src, run.file_off) {
                            Ok(()) => false,
                            Err(err) if is_direct_mem_reject(&err) => {
                                mark_direct_pinned_rejected(kind);
                                true
                            }
                            Err(err) => {
                                drop(wave_ref);
                                return Err(DataFlowError::from(err));
                            }
                        }
                    };
                    if bounce_needed {
                        let mut part_off = 0usize;
                        for (retained, dst_off, plen) in &run.parts {
                            let bounce = AlignedBuf::from_slice(&src[part_off..part_off + *plen])?;
                            retained.write_range(*dst_off, bounce.as_slice())?;
                            part_off += *plen;
                        }
                    }
                }
            }
            drop(wave_ref);
            Ok(())
        })
        .map_err(DataFlowError::from)?;
        return Ok(DirectPinnedWaveOp { wave: arc, handles: vec![promise] });
    }
    let mut handles = Vec::new();
    for run in runs {
        if run.len >= 2 * SUB_IO_STRIPE_BYTES {
            let parts = Arc::new(run.parts);
            let mut sub = 0usize;
            while sub < run.len {
                let sub_len = (run.len - sub).min(SUB_IO_STRIPE_BYTES);
                let fd = run.fd;
                let file_off = run.file_off + sub as u64;
                let src_addr = base_addr + run.stg_off + sub;
                let keep = Arc::clone(&parts);
                let wave_ref = Arc::clone(&arc);
                let promise = io_uring::submit_ssd_blocking(move || {
                    let src = unsafe { std::slice::from_raw_parts(src_addr as *const u8, sub_len) };
                    let res = match pwrite_exact_fd(fd, src, file_off) {
                        Ok(()) => Ok(()),
                        Err(err) if is_direct_mem_reject(&err) => {
                            mark_direct_pinned_rejected(kind);
                            let bounce = AlignedBuf::from_slice(src)?;
                            pwrite_exact_fd(fd, bounce.as_slice(), file_off)
                                .map_err(DataFlowError::from)
                        }
                        Err(err) => Err(DataFlowError::from(err)),
                    };
                    drop(keep);
                    drop(wave_ref);
                    res
                })
                .map_err(DataFlowError::from)?;
                handles.push(promise);
                sub += sub_len;
            }
        } else {
            let fd = run.fd;
            let file_off = run.file_off;
            let src_addr = base_addr + run.stg_off;
            let len = run.len;
            let parts = run.parts;
            let wave_ref = Arc::clone(&arc);
            let promise = io_uring::submit_ssd_blocking(move || {
                let src = unsafe { std::slice::from_raw_parts(src_addr as *const u8, len) };
                let res = match pwrite_exact_fd(fd, src, file_off) {
                    Ok(()) => Ok(()),
                    Err(err) if is_direct_mem_reject(&err) => {
                        mark_direct_pinned_rejected(kind);
                        let mut off = 0usize;
                        for (retained, dst_off, plen) in &parts {
                            let bounce = AlignedBuf::from_slice(&src[off..off + *plen])?;
                            retained.write_range(*dst_off, bounce.as_slice())?;
                            off += *plen;
                        }
                        Ok(())
                    }
                    Err(err) => Err(DataFlowError::from(err)),
                };
                drop(parts);
                drop(wave_ref);
                res
            })
            .map_err(DataFlowError::from)?;
            handles.push(promise);
        }
    }
    Ok(DirectPinnedWaveOp { wave: arc, handles })
}

async fn join_direct_pinned_op(op: DirectPinnedWaveOp) -> Result<crate::memory::backends::device::Wave> {
    let res = drain_wave_writes(op.handles).await;
    if matches!(res, Err(DataFlowError::Quarantined(_))) {
        std::mem::forget(op.wave);
        return Err(res.unwrap_err());
    }
    match Arc::try_unwrap(op.wave) {
        Ok(OwnedPinnedWave(wave)) => {
            res?;
            Ok(wave)
        }
        Err(arc) => {
            std::mem::forget(arc);
            Err(DataFlowError::Quarantined("pinned wave still retained after IO join".into()))
        }
    }
}

enum InFlightReadWave {
    Direct(DirectPinnedWaveOp),
    Buffered(ReadWaveHandles),
}

enum InFlightWriteWave {
    Direct(DirectPinnedWaveOp),
    Buffered(WriteWaveHandles),
}

struct CoalescedDirectRun {
    fd: std::os::fd::RawFd,
    file_off: u64,
    stg_off: usize,
    len: usize,
    /// Original constituent slices retained for StoragePin ownership and POSIX fallback.
    parts: Vec<(StoragePin, usize, usize)>,
}

fn coalesce_direct_runs(
    pins: &[StoragePin],
    items: &[(usize, usize, usize, usize)],
) -> Option<Vec<CoalescedDirectRun>> {
    if items.is_empty() {
        return Some(Vec::new());
    }
    let mut runs: Vec<CoalescedDirectRun> = Vec::with_capacity(items.len());
    for &(pin_idx, pin_off, stg_off, len) in items {
        let (fd, file_off) = pin_direct_fd(&pins[pin_idx], pin_off, len)?;
        let retained = pins[pin_idx].retain_for_joined_producer();
        let can_merge = runs.last().is_some_and(|prev| {
            prev.fd == fd
                && prev.file_off.checked_add(prev.len as u64) == Some(file_off)
                && prev.stg_off.checked_add(prev.len) == Some(stg_off)
                && prev.len.checked_add(len).is_some()
        });
        if can_merge {
            let prev = runs.last_mut().unwrap();
            prev.len += len;
            prev.parts.push((retained, pin_off, len));
        } else {
            runs.push(CoalescedDirectRun {
                fd,
                file_off,
                stg_off,
                len,
                parts: vec![(retained, pin_off, len)],
            });
        }
    }
    Some(runs)
}

fn pread_exact_fd(fd: std::os::fd::RawFd, buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = unsafe {
            libc::pread(
                fd,
                buf[done..].as_mut_ptr().cast(),
                buf.len() - done,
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
                "short direct pread",
            ));
        }
        done += n as usize;
        offset += n as u64;
    }
    Ok(())
}

fn pwrite_exact_fd(fd: std::os::fd::RawFd, buf: &[u8], mut offset: u64) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = unsafe {
            libc::pwrite(
                fd,
                buf[done..].as_ptr().cast(),
                buf.len() - done,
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
                "zero-length direct pwrite",
            ));
        }
        done += n as usize;
        offset += n as u64;
    }
    Ok(())
}

fn spawn_wave_reads(
    pins: &[StoragePin],
    uploads: &[(usize, usize, usize, usize)],
) -> Result<ReadWaveHandles> {
    if let Some(runs) = coalesce_direct_runs(pins, uploads) {
        let total_bytes: usize = runs.iter().map(|r| r.len).sum();
        if io_uring::is_available() && total_bytes > 0 && (runs.len() >= 2 || total_bytes >= 2 * SUB_IO_STRIPE_BYTES) {
            let promise = io_uring::submit_ssd_blocking(move || {
                let mut buf = AlignedBuf::uninit(total_bytes)?;
                let base_ptr = buf.as_mut_slice().as_mut_ptr();
                let mut ops = Vec::new();
                let mut spans = Vec::with_capacity(runs.len());
                let mut buf_off = 0usize;
                for run in &runs {
                    spans.push((buf_off, run.stg_off, run.len));
                    if run.len >= 2 * SUB_IO_STRIPE_BYTES {
                        let mut sub = 0usize;
                        while sub < run.len {
                            let sub_len = (run.len - sub).min(SUB_IO_STRIPE_BYTES);
                            ops.push(io_uring::BatchIoOp::Read {
                                fd: run.fd,
                                offset: run.file_off + sub as u64,
                                ptr: unsafe { base_ptr.add(buf_off + sub) },
                                len: sub_len,
                            });
                            sub += sub_len;
                        }
                    } else {
                        ops.push(io_uring::BatchIoOp::Read {
                            fd: run.fd,
                            offset: run.file_off,
                            ptr: unsafe { base_ptr.add(buf_off) },
                            len: run.len,
                        });
                    }
                    buf_off += run.len;
                }
                let ran = match io_uring::try_execute_batch(&ops) {
                    io_uring::BatchIoOutcome::Executed => true,
                    io_uring::BatchIoOutcome::Fallback { .. } => false,
                    io_uring::BatchIoOutcome::FailedSafe(err) => return Err(DataFlowError::from(err)),
                    io_uring::BatchIoOutcome::Quarantined(err) => {
                        std::mem::forget(buf);
                        std::mem::forget(runs);
                        return Err(DataFlowError::Quarantined(err.to_string()));
                    }
                };
                if !ran {
                    let slice = buf.as_mut_slice();
                    for (run, &(b_off, _, _)) in runs.iter().zip(spans.iter()) {
                        let mut part_off = b_off;
                        for (retained, src_off, len) in &run.parts {
                            retained.read_range(*src_off, &mut slice[part_off..part_off + *len])?;
                            part_off += *len;
                        }
                    }
                }
                Ok(ReadWaveResult::Packed(buf, spans))
            })
            .map_err(DataFlowError::from)?;
            return Ok(vec![promise]);
        }
        if !runs.is_empty() {
            // Parallel striped direct `pread` over coalesced Slot-Major runs.
            let mut handles = Vec::new();
            for run in runs {
                if run.len >= 2 * SUB_IO_STRIPE_BYTES {
                    let parts = Arc::new(run.parts);
                    let mut sub = 0usize;
                    while sub < run.len {
                        let sub_len = (run.len - sub).min(SUB_IO_STRIPE_BYTES);
                        let fd = run.fd;
                        let file_off = run.file_off + sub as u64;
                        let stg_off = run.stg_off + sub;
                        let keep = Arc::clone(&parts);
                        let promise = io_uring::submit_ssd_blocking(move || {
                            let mut buf = AlignedBuf::uninit(sub_len)?;
                            pread_exact_fd(fd, buf.as_mut_slice(), file_off)
                                .map_err(DataFlowError::from)?;
                            drop(keep);
                            Ok(ReadWaveResult::Single(stg_off, buf))
                        })
                        .map_err(DataFlowError::from)?;
                        handles.push(promise);
                        sub += sub_len;
                    }
                } else {
                    let fd = run.fd;
                    let file_off = run.file_off;
                    let stg_off = run.stg_off;
                    let len = run.len;
                    let parts = run.parts;
                    let promise = io_uring::submit_ssd_blocking(move || {
                        let mut buf = AlignedBuf::uninit(len)?;
                        if pread_exact_fd(fd, buf.as_mut_slice(), file_off).is_err() {
                            let slice = buf.as_mut_slice();
                            let mut off = 0usize;
                            for (retained, src_off, plen) in &parts {
                                retained.read_range(*src_off, &mut slice[off..off + *plen])?;
                                off += *plen;
                            }
                        }
                        Ok(ReadWaveResult::Single(stg_off, buf))
                    })
                    .map_err(DataFlowError::from)?;
                    handles.push(promise);
                }
            }
            return Ok(handles);
        }
    }
    let mut handles = Vec::with_capacity(uploads.len());
    for &(src_idx, src_off, stg_off, len) in uploads {
        let retained = pins[src_idx].retain_for_joined_producer();
        let promise = io_uring::submit_ssd_blocking(move || {
            let mut buf = AlignedBuf::uninit(len)?;
            retained.read_range(src_off, buf.as_mut_slice())?;
            Ok(ReadWaveResult::Single(stg_off, buf))
        })
        .map_err(DataFlowError::from)?;
        handles.push(promise);
    }
    Ok(handles)
}

fn spawn_wave_writes(
    pins: &[StoragePin],
    downloads: &[(usize, usize, usize, usize)],
    staging: &[u8],
) -> Result<WriteWaveHandles> {
    let mut blocking = Vec::new();
    for &(target, dst_off, start, bytes) in downloads {
        let pin = &pins[target];
        let slice = &staging[start..start + bytes];
        if pin.byte_storage()?.blocking_io() {
            pin.check(dst_off, bytes)?;
            if pin.access != Access::Write {
                return Err(DataFlowError::Invalid("read-only storage pin".into()));
            }
            blocking.push((target, dst_off, start, bytes));
        } else {
            pin.write_range(dst_off, slice)?;
        }
    }
    if blocking.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(runs) = coalesce_direct_runs(pins, &blocking) {
        let total_bytes: usize = runs.iter().map(|r| r.len).sum();
        if io_uring::is_available() && total_bytes > 0 {
            let mut buf = AlignedBuf::uninit(total_bytes)?;
            let dst_slice = buf.as_mut_slice();
            let mut run_offsets = Vec::with_capacity(runs.len());
            let mut buf_off = 0usize;
            for run in &runs {
                dst_slice[buf_off..buf_off + run.len].copy_from_slice(&staging[run.stg_off..run.stg_off + run.len]);
                run_offsets.push(buf_off);
                buf_off += run.len;
            }
            let promise = io_uring::submit_ssd_blocking(move || {
                let base_ptr = buf.as_slice().as_ptr();
                let mut ops = Vec::new();
                for (run, &b_off) in runs.iter().zip(run_offsets.iter()) {
                    if run.len >= 2 * SUB_IO_STRIPE_BYTES {
                        let mut sub = 0usize;
                        while sub < run.len {
                            let sub_len = (run.len - sub).min(SUB_IO_STRIPE_BYTES);
                            ops.push(io_uring::BatchIoOp::Write {
                                fd: run.fd,
                                offset: run.file_off + sub as u64,
                                ptr: unsafe { base_ptr.add(b_off + sub) },
                                len: sub_len,
                            });
                            sub += sub_len;
                        }
                    } else {
                        ops.push(io_uring::BatchIoOp::Write {
                            fd: run.fd,
                            offset: run.file_off,
                            ptr: unsafe { base_ptr.add(b_off) },
                            len: run.len,
                        });
                    }
                }
                let ran = match io_uring::try_execute_batch(&ops) {
                    io_uring::BatchIoOutcome::Executed => true,
                    io_uring::BatchIoOutcome::Fallback { .. } => false,
                    io_uring::BatchIoOutcome::FailedSafe(err) => return Err(DataFlowError::from(err)),
                    io_uring::BatchIoOutcome::Quarantined(err) => {
                        std::mem::forget(buf);
                        std::mem::forget(runs);
                        return Err(DataFlowError::Quarantined(err.to_string()));
                    }
                };
                if !ran {
                    let slice = buf.as_slice();
                    for (run, &b_off) in runs.iter().zip(run_offsets.iter()) {
                        let mut part_off = b_off;
                        for (retained, dst_off, plen) in &run.parts {
                            retained.write_range(*dst_off, &slice[part_off..part_off + *plen])?;
                            part_off += *plen;
                        }
                    }
                }
                Ok(())
            })
            .map_err(DataFlowError::from)?;
            return Ok(vec![promise]);
        }
        if !runs.is_empty() {
            let mut handles = Vec::new();
            for run in runs {
                if run.len >= 2 * SUB_IO_STRIPE_BYTES {
                    let parts = Arc::new(run.parts);
                    let mut sub = 0usize;
                    while sub < run.len {
                        let sub_len = (run.len - sub).min(SUB_IO_STRIPE_BYTES);
                        let owned = AlignedBuf::from_slice(&staging[run.stg_off + sub..run.stg_off + sub + sub_len])?;
                        let fd = run.fd;
                        let file_off = run.file_off + sub as u64;
                        let keep = Arc::clone(&parts);
                        let promise = io_uring::submit_ssd_blocking(move || {
                            pwrite_exact_fd(fd, owned.as_slice(), file_off)
                                .map_err(DataFlowError::from)?;
                            drop(keep);
                            Ok(())
                        })
                        .map_err(DataFlowError::from)?;
                        handles.push(promise);
                        sub += sub_len;
                    }
                } else {
                    let owned = AlignedBuf::from_slice(&staging[run.stg_off..run.stg_off + run.len])?;
                    let fd = run.fd;
                    let file_off = run.file_off;
                    let parts = run.parts;
                    let promise = io_uring::submit_ssd_blocking(move || {
                        if pwrite_exact_fd(fd, owned.as_slice(), file_off).is_err() {
                            let slice = owned.as_slice();
                            let mut off = 0usize;
                            for (retained, dst_off, plen) in &parts {
                                retained.write_range(*dst_off, &slice[off..off + *plen])?;
                                off += *plen;
                            }
                        }
                        Ok(())
                    })
                    .map_err(DataFlowError::from)?;
                    handles.push(promise);
                }
            }
            return Ok(handles);
        }
    }
    let mut handles = Vec::with_capacity(blocking.len());
    for (target, dst_off, start, bytes) in blocking {
        let owned = AlignedBuf::from_slice(&staging[start..start + bytes])?;
        let retained = pins[target].retain_for_joined_producer();
        let promise = io_uring::submit_ssd_blocking(move || {
            retained.write_range(dst_off, owned.as_slice())
        })
        .map_err(DataFlowError::from)?;
        handles.push(promise);
    }
    Ok(handles)
}

async fn drain_wave_reads(mut handles: ReadWaveHandles, staging: Option<&mut [u8]>) -> Result<()> {
    if handles.is_empty() {
        return Ok(());
    }
    let mut staging = staging;
    let mut first_error: Option<DataFlowError> = None;
    std::future::poll_fn(|cx| {
        let mut index = 0;
        while index < handles.len() {
            match std::pin::Pin::new(&mut handles[index]).poll(cx) {
                std::task::Poll::Pending => index += 1,
                std::task::Poll::Ready(outcome) => {
                    handles.swap_remove(index);
                    let result = outcome
                        .ok_or_else(|| DataFlowError::Quarantined("native file read completion lost".into()))
                        .and_then(|inner| inner);
                    match result {
                        Ok(ReadWaveResult::Single(stg_off, buf)) => {
                            if let Some(dst) = staging.as_deref_mut() {
                                let slice = buf.as_slice();
                                dst[stg_off..stg_off + slice.len()].copy_from_slice(slice);
                            }
                        }
                        Ok(ReadWaveResult::Packed(buf, spans)) => {
                            if let Some(dst) = staging.as_deref_mut() {
                                let src = buf.as_slice();
                                for (b_off, stg_off, len) in spans {
                                    dst[stg_off..stg_off + len].copy_from_slice(&src[b_off..b_off + len]);
                                }
                            }
                        }
                        Err(error) => {
                            let replace = first_error.is_none() || matches!(error, DataFlowError::Quarantined(_));
                            if replace { first_error = Some(error); }
                        }
                    }
                }
            }
        }
        if handles.is_empty() {
            std::task::Poll::Ready(match first_error.take() {
                Some(error) => Err(error),
                None => Ok(()),
            })
        } else {
            std::task::Poll::Pending
        }
    })
    .await
}

async fn drain_wave_writes(mut handles: WriteWaveHandles) -> Result<()> {
    if handles.is_empty() {
        return Ok(());
    }
    let mut first_error: Option<DataFlowError> = None;
    std::future::poll_fn(|cx| {
        let mut index = 0;
        while index < handles.len() {
            match std::pin::Pin::new(&mut handles[index]).poll(cx) {
                std::task::Poll::Pending => index += 1,
                std::task::Poll::Ready(outcome) => {
                    handles.swap_remove(index);
                    let result = outcome
                        .ok_or_else(|| DataFlowError::Quarantined("native file write completion lost".into()))
                        .and_then(|inner| inner);
                    if let Err(error) = result {
                        let replace = first_error.is_none() || matches!(error, DataFlowError::Quarantined(_));
                        if replace { first_error = Some(error); }
                    }
                }
            }
        }
        if handles.is_empty() {
            std::task::Poll::Ready(match first_error.take() {
                Some(error) => Err(error),
                None => Ok(()),
            })
        } else {
            std::task::Poll::Pending
        }
    })
    .await
}

async fn drain_in_flight_queues(
    reads: &mut std::collections::VecDeque<(usize, InFlightReadWave)>,
    writes: &mut std::collections::VecDeque<InFlightWriteWave>,
) {
    while let Some((_, read_wave)) = reads.pop_front() {
        match read_wave {
            InFlightReadWave::Direct(op) => {
                let _ = join_direct_pinned_op(op).await;
            }
            InFlightReadWave::Buffered(handles) => {
                let _ = drain_wave_reads(handles, None).await;
            }
        }
    }
    while let Some(write_wave) = writes.pop_front() {
        match write_wave {
            InFlightWriteWave::Direct(op) => {
                let _ = join_direct_pinned_op(op).await;
            }
            InFlightWriteWave::Buffered(handles) => {
                let _ = drain_wave_writes(handles).await;
            }
        }
    }
}

async fn pop_oldest_write(
    writes: &mut std::collections::VecDeque<InFlightWriteWave>,
    free_waves: &mut std::collections::VecDeque<crate::memory::backends::device::Wave>,
) -> Result<()> {
    let Some(oldest) = writes.pop_front() else {
        return Ok(());
    };
    match oldest {
        InFlightWriteWave::Direct(op) => {
            let wave = join_direct_pinned_op(op).await?;
            free_waves.push_back(wave);
            Ok(())
        }
        InFlightWriteWave::Buffered(handles) => drain_wave_writes(handles).await,
    }
}

async fn run_device_wave(pins:&[StoragePin],mut work:Work,wave:crate::memory::backends::device::Wave)->Result<()> {
    // Same-device and peer DMA operations share the target device's fence.
    // Retain direct registered-host NativePins across the full execute_async
    // fence; quarantine them on uncertain completion so RDMA cannot reuse them.
    // Staged File <-> Device transfers borrow up to 3 extra sibling pinned waves
    // (best-effort, keeping MIN_IDLE_WAVES_RESERVE free for concurrent callers)
    // and execute O_DIRECT reads/writes directly against pinned staging memory,
    // eliminating the single-threaded AlignedBuf <-> staging memcpy and keeping
    // NVMe queue depth saturated across wave boundaries.
    let diag_started = crate::util::ttft_diagnostics_enabled().then(std::time::Instant::now);
    let direct_count = work.direct.len();
    let staged_count = work.staged.len();
    let direct_bytes: usize = work.direct.iter().map(|c| match *c {
        Copy::Upload { bytes, .. } | Copy::Download { bytes, .. }
        | Copy::DirectUpload { bytes, .. } | Copy::DirectDownload { bytes, .. }
        | Copy::Device { bytes, .. } | Copy::Peer { bytes, .. } => bytes,
    }).sum();
    let staged_bytes: usize = work.staged.iter().map(|(_, _, _, _, b)| *b).sum();
    let direct_pins = std::mem::take(&mut work.direct_pins);
    // Order staged File <-> Device routes in ascending (direction, fd, file_off)
    // Slot-Major order so contiguous PackedFileVolume components land adjacently
    // in `wave.staging()` and coalesce into large sequential O_DIRECT runs.
    if work.staged.len() >= 2 {
        work.staged.sort_unstable_by_key(|&(source, source_offset, target, target_offset, copy_bytes)| {
            let s = &pins[source];
            let t = &pins[target];
            if device(s).is_some() {
                let (fd, off) = pin_direct_fd(t, target_offset, copy_bytes)
                    .unwrap_or((-1, t.slot as u64));
                (1u8, fd, off, target)
            } else {
                let (fd, off) = pin_direct_fd(s, source_offset, copy_bytes)
                    .unwrap_or((-1, s.slot as u64));
                (0u8, fd, off, source)
            }
        });
    }
    let mut plans: Vec<StagedWavePlan> = Vec::new();
    let mut cursor = 0; let mut offset = 0;
    while !work.direct.is_empty() || cursor < work.staged.len() {
        let mut operations = std::mem::take(&mut work.direct);
        let mut nonblocking_uploads = Vec::new();
        let mut blocking_uploads = Vec::new();
        let mut downloads = Vec::new(); let mut used = 0;
        while cursor < work.staged.len() && used < work.bytes {
            let (source, source_offset, target, target_offset, total_bytes) = work.staged[cursor]; let s = &pins[source]; let t = &pins[target];
            let bytes = (total_bytes - offset).min(work.bytes - used);
            if let Some(dev) = device(s) {
                operations.push(Copy::Download { source: s.device_address(dev, source_offset + offset), staging: used, bytes });
                downloads.push((target, target_offset + offset, used, bytes));
            } else {
                if s.byte_storage()?.blocking_io() {
                    s.check(source_offset + offset, bytes)?;
                    blocking_uploads.push((source, source_offset + offset, used, bytes));
                } else {
                    nonblocking_uploads.push((source, source_offset + offset, used, bytes));
                }
                operations.push(Copy::Upload { target: t.device_address(device(t).unwrap(), target_offset + offset), staging: used, bytes });
            }
            offset += bytes; used += bytes;
            if offset == total_bytes { cursor += 1; offset = 0; }
        }
        plans.push(StagedWavePlan {
            operations,
            nonblocking_uploads,
            blocking_uploads,
            downloads,
        });
    }

    let has_blocking_io = plans
        .iter()
        .any(|p| !p.blocking_uploads.is_empty() || !p.downloads.is_empty());
    let mut free_waves = std::collections::VecDeque::with_capacity(MAX_PIPELINED_DEVICE_WAVES);
    free_waves.push_back(wave);
    if plans.len() >= 2 && has_blocking_io && work.bytes > 0 {
        let extra_wanted = (plans.len() - 1).min(MAX_PIPELINED_DEVICE_WAVES - 1);
        for _ in 0..extra_wanted {
            if let Some(extra) = free_waves[0].try_checkout_sibling(work.bytes, MIN_IDLE_WAVES_RESERVE) {
                free_waves.push_back(extra);
            } else {
                break;
            }
        }
    }
    let total_waves = free_waves.len();
    let max_read_prefetch = if total_waves > 1 { total_waves - 1 } else { 1 };
    let max_write_behind = if total_waves > 1 { total_waves - 1 } else { 1 };

    let mut in_flight_reads: std::collections::VecDeque<(usize, InFlightReadWave)> =
        std::collections::VecDeque::with_capacity(max_read_prefetch);
    let mut in_flight_writes: std::collections::VecDeque<InFlightWriteWave> =
        std::collections::VecDeque::with_capacity(max_write_behind);
    let mut next_prefetch = 0usize;

    let schedule_reads = |idx: usize,
                          next_prefetch: &mut usize,
                          free_waves: &mut std::collections::VecDeque<crate::memory::backends::device::Wave>,
                          in_flight_reads: &mut std::collections::VecDeque<(usize, InFlightReadWave)>|
     -> Result<()> {
        if *next_prefetch < idx {
            *next_prefetch = idx;
        }
        while *next_prefetch < plans.len() && in_flight_reads.len() < max_read_prefetch {
            let plan = &plans[*next_prefetch];
            if plan.blocking_uploads.is_empty() {
                break;
            }
            if let Some(runs) = coalesce_direct_runs(pins, &plan.blocking_uploads) {
                if let Some(front) = free_waves.front() {
                    if wave_supports_direct_pinned_io(front, &runs) {
                        let w = free_waves.pop_front().unwrap();
                        let op = spawn_direct_pinned_reads(w, runs)?;
                        in_flight_reads.push_back((*next_prefetch, InFlightReadWave::Direct(op)));
                        *next_prefetch += 1;
                        continue;
                    }
                }
            }
            if total_waves > 1 && free_waves.is_empty() && *next_prefetch > idx {
                break;
            }
            let handles = spawn_wave_reads(pins, &plan.blocking_uploads)?;
            in_flight_reads.push_back((*next_prefetch, InFlightReadWave::Buffered(handles)));
            *next_prefetch += 1;
        }
        Ok(())
    };

    if let Err(err) = schedule_reads(0, &mut next_prefetch, &mut free_waves, &mut in_flight_reads) {
        drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
        return Err(err);
    }

    for idx in 0..plans.len() {
        if let Err(err) = schedule_reads(idx, &mut next_prefetch, &mut free_waves, &mut in_flight_reads) {
            drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
            return Err(err);
        }
        let mut cur_wave = if in_flight_reads.front().is_some_and(|(pidx, _)| *pidx == idx) {
            let (_, prepared) = in_flight_reads.pop_front().unwrap();
            match prepared {
                InFlightReadWave::Direct(op) => match join_direct_pinned_op(op).await {
                    Ok(w) => w,
                    Err(err) => {
                        drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                        return Err(err);
                    }
                },
                InFlightReadWave::Buffered(handles) => {
                    while free_waves.is_empty() {
                        if let Err(err) = pop_oldest_write(&mut in_flight_writes, &mut free_waves).await {
                            let _ = drain_wave_reads(handles, None).await;
                            drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                            return Err(err);
                        }
                    }
                    let mut w = free_waves.pop_front().unwrap();
                    if let Err(err) = drain_wave_reads(handles, Some(w.staging())).await {
                        drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                        return Err(err);
                    }
                    w
                }
            }
        } else {
            while free_waves.is_empty() {
                if let Err(err) = pop_oldest_write(&mut in_flight_writes, &mut free_waves).await {
                    drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                    return Err(err);
                }
            }
            free_waves.pop_front().unwrap()
        };

        for &(src_idx, src_off, stg_off, len) in &plans[idx].nonblocking_uploads {
            if let Err(err) = pins[src_idx].read_range(src_off, &mut cur_wave.staging()[stg_off..stg_off + len]) {
                drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                return Err(err);
            }
        }

        // Refill NVMe read pipeline BEFORE issuing Device DMA so up to 3 waves
        // saturate NVMe in parallel while `cur_wave` executes H2D/D2H DMA.
        if let Err(err) = schedule_reads(idx + 1, &mut next_prefetch, &mut free_waves, &mut in_flight_reads) {
            drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
            return Err(err);
        }

        let dma_res = cur_wave.execute_async(&plans[idx].operations).await;
        if let Err(error) = dma_res {
            if matches!(error, DataFlowError::Quarantined(_)) {
                for pin in &direct_pins {
                    pin.quarantine();
                }
            }
            drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
            return Err(error);
        }

        // Driver-confirmed completion precedes reading staging or writing SSD.
        if plans[idx].downloads.is_empty() {
            free_waves.push_back(cur_wave);
        } else {
            let mut all_blocking = true;
            for &(target, dst_off, _, bytes) in &plans[idx].downloads {
                let pin = &pins[target];
                let is_blocking = match pin.byte_storage() {
                    Ok(s) => s.blocking_io(),
                    Err(err) => {
                        drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                        return Err(err);
                    }
                };
                if !is_blocking {
                    all_blocking = false;
                    break;
                }
                if let Err(err) = pin.check(dst_off, bytes) {
                    drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                    return Err(err);
                }
                if pin.access != Access::Write {
                    drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                    return Err(DataFlowError::Invalid("read-only storage pin".into()));
                }
            }
            let direct_runs = if all_blocking {
                coalesce_direct_runs(pins, &plans[idx].downloads)
                    .filter(|runs| wave_supports_direct_pinned_io(&cur_wave, runs))
            } else {
                None
            };
            if let Some(runs) = direct_runs {
                match spawn_direct_pinned_writes(cur_wave, runs) {
                    Ok(op) => in_flight_writes.push_back(InFlightWriteWave::Direct(op)),
                    Err(err) => {
                        drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                        return Err(err);
                    }
                }
            } else {
                match spawn_wave_writes(pins, &plans[idx].downloads, cur_wave.staging()) {
                    Ok(handles) => {
                        free_waves.push_back(cur_wave);
                        if !handles.is_empty() {
                            in_flight_writes.push_back(InFlightWriteWave::Buffered(handles));
                        }
                    }
                    Err(err) => {
                        drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                        return Err(err);
                    }
                }
            }
            while in_flight_writes.len() >= max_write_behind {
                if let Err(err) = pop_oldest_write(&mut in_flight_writes, &mut free_waves).await {
                    drain_in_flight_queues(&mut in_flight_reads, &mut in_flight_writes).await;
                    return Err(err);
                }
            }
        }
    }
    let mut final_write_err: Option<DataFlowError> = None;
    while !in_flight_writes.is_empty() {
        if let Err(err) = pop_oldest_write(&mut in_flight_writes, &mut free_waves).await {
            let replace = final_write_err.is_none() || matches!(err, DataFlowError::Quarantined(_));
            if replace {
                final_write_err = Some(err);
            }
        }
    }
    if let Some(err) = final_write_err {
        return Err(err);
    }
    if let Some(started) = diag_started {
        if direct_bytes + staged_bytes >= 16 * 1024 * 1024 {
            eprintln!(
                "[ttft.v2.device_io.wave] direct={} ({}B) staged={} ({}B) elapsed_ms={:.3}",
                direct_count, direct_bytes, staged_count, staged_bytes,
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
    Ok(())
}

async fn run_gds_routes(
    pins: &[StoragePin],
    routes: Vec<GdsRoute>,
) -> Result<Vec<CopyRoute>> {
    if routes.len() >= 2 {
        let mut by_device: BTreeMap<(u8, u32), Vec<GdsRoute>> = BTreeMap::new();
        for route in routes {
            let kind_tag = match route.kind {
                DeviceKind::Cuda => 0u8,
                DeviceKind::Npu => 1u8,
            };
            by_device.entry((kind_tag, route.device_ordinal)).or_default().push(route);
        }
        let mut batch_promises = Vec::with_capacity(by_device.len());
        let mut remaining_single = Vec::new();
        for ((_, ordinal), group) in by_device {
            if group.len() < 2 {
                remaining_single.extend(group);
                continue;
            }
            let kind = group[0].kind;
            let mut retained = Vec::new();
            let mut ops = Vec::with_capacity(group.len());
            let mut fallbacks_per_op = Vec::with_capacity(group.len());
            for route in group {
                for &(src_idx, _, dst_opt, _, _) in &route.fallbacks {
                    retained.push(pins[src_idx].retain_for_joined_producer());
                    if let Some(dst_idx) = dst_opt {
                        retained.push(pins[dst_idx].retain_for_joined_producer());
                    }
                }
                ops.push(gds::GdsBatchOp {
                    fd: route.fd,
                    file_offset: route.file_offset,
                    dev_ptr: route.dev_addr,
                    bytes: route.copy_bytes,
                    is_write: route.is_device_to_file,
                });
                fallbacks_per_op.push((route.kind, route.device_ordinal, route.is_device_to_file, route.fd, route.file_offset, route.dev_addr, route.copy_bytes, route.fallbacks));
            }
            let promise = io_uring::submit_ssd_blocking(move || {
                let outcomes = gds::try_execute_batch(kind, ordinal, &ops);
                let mut fallback_routes = Vec::new();
                let mut unbatched = Vec::new();
                match outcomes {
                    Some(results) => {
                        for (ok, (_, _, _, _, _, _, _, fb)) in results.into_iter().zip(fallbacks_per_op) {
                            if !ok {
                                fallback_routes.extend(fb);
                            }
                        }
                    }
                    None => {
                        for (k, ord, is_w, fd, foff, daddr, bytes, fb) in fallbacks_per_op {
                            unbatched.push(GdsRoute {
                                copy_bytes: bytes,
                                kind: k,
                                device_ordinal: ord,
                                is_device_to_file: is_w,
                                fd,
                                file_offset: foff,
                                dev_addr: daddr,
                                fallbacks: fb,
                            });
                        }
                    }
                }
                drop(retained);
                (fallback_routes, unbatched)
            })
            .map_err(DataFlowError::from)?;
            batch_promises.push(promise);
        }
        let mut fallbacks = Vec::new();
        for promise in batch_promises {
            let (fb, unbatched) = promise
                .await
                .ok_or_else(|| DataFlowError::Quarantined("native GDS batch completion lost".into()))?;
            fallbacks.extend(fb);
            remaining_single.extend(unbatched);
        }
        if remaining_single.is_empty() {
            return Ok(fallbacks);
        }
        let extra = run_gds_routes_individual(pins, remaining_single).await?;
        fallbacks.extend(extra);
        return Ok(fallbacks);
    }
    run_gds_routes_individual(pins, routes).await
}

async fn run_gds_routes_individual(
    pins: &[StoragePin],
    routes: Vec<GdsRoute>,
) -> Result<Vec<CopyRoute>> {
    let concurrency = max_concurrent_blocking_copies();
    let mut pending = routes.into_iter();
    let mut in_flight: Vec<(
        Vec<CopyRoute>,
        omni_native_runtime::promise::Promise<bool>,
    )> = Vec::with_capacity(concurrency);
    let mut fallbacks = Vec::new();
    let mut first_error: Option<DataFlowError> = None;
    let spawn_one = |route: GdsRoute| -> Result<(
        Vec<CopyRoute>,
        omni_native_runtime::promise::Promise<bool>,
    )> {
        let mut retained = Vec::with_capacity(route.fallbacks.len() * 2);
        for &(src_idx, _, dst_opt, _, _) in &route.fallbacks {
            retained.push(pins[src_idx].retain_for_joined_producer());
            if let Some(dst_idx) = dst_opt {
                retained.push(pins[dst_idx].retain_for_joined_producer());
            }
        }
        let route_fallbacks = route.fallbacks;
        let promise = io_uring::submit_ssd_blocking(move || {
            let ok = if route.is_device_to_file {
                gds::try_write_from_device(route.kind, route.device_ordinal, route.fd, route.file_offset, route.dev_addr, route.copy_bytes)
            } else {
                gds::try_read_to_device(route.kind, route.device_ordinal, route.fd, route.file_offset, route.dev_addr, route.copy_bytes)
            };
            drop(retained);
            ok
        })
        .map_err(DataFlowError::from)?;
        Ok((route_fallbacks, promise))
    };
    while in_flight.len() < concurrency {
        let Some(route) = pending.next() else { break; };
        match spawn_one(route) {
            Ok(entry) => in_flight.push(entry),
            Err(error) => {
                first_error = Some(error);
                break;
            }
        }
    }
    std::future::poll_fn(|cx| {
        let mut index = 0;
        while index < in_flight.len() {
            match std::pin::Pin::new(&mut in_flight[index].1).poll(cx) {
                std::task::Poll::Pending => index += 1,
                std::task::Poll::Ready(outcome) => {
                    let (fallback, _) = in_flight.swap_remove(index);
                    match outcome {
                        Some(true) => {}
                        Some(false) => fallbacks.extend(fallback),
                        None => {
                            first_error = Some(DataFlowError::Quarantined("native GDS completion lost".into()));
                        }
                    }
                }
            }
        }
        while first_error.is_none() && in_flight.len() < concurrency {
            let Some(route) = pending.next() else { break; };
            match spawn_one(route) {
                Ok((fallback, mut promise)) => match std::pin::Pin::new(&mut promise).poll(cx) {
                    std::task::Poll::Pending => in_flight.push((fallback, promise)),
                    std::task::Poll::Ready(Some(true)) => {}
                    std::task::Poll::Ready(Some(false)) => fallbacks.extend(fallback),
                    std::task::Poll::Ready(None) => {
                        first_error = Some(DataFlowError::Quarantined("native GDS completion lost".into()));
                    }
                },
                Err(error) => {
                    first_error = Some(error);
                    break;
                }
            }
        }
        if in_flight.is_empty() {
            std::task::Poll::Ready(match first_error.take() {
                Some(error) => Err(error),
                None => Ok(()),
            })
        } else {
            std::task::Poll::Pending
        }
    })
    .await?;
    Ok(fallbacks)
}

// Native Future execution shares route admission and original pool pins.
pub(super) async fn copy_async(pins:&[StoragePin],routes:&[CopyRoute])->Result<()> {
    copy_async_inner(pins, routes, true, true).await
}

async fn copy_async_inner(pins:&[StoragePin],routes:&[CopyRoute],allow_gds:bool,flush_targets:bool)->Result<()> {
    let CopyPlan {waves,gds,host,mut flush}=plan(pins,routes,allow_gds)?;
    let mut staging = Vec::new();
    let mut blocking = Vec::new();
    for (source, source_offset, target, target_offset, copy_bytes) in host {
        let s = &pins[source]; let t = &pins[target];
        let s_blocking = s.byte_storage()?.blocking_io();
        let t_blocking = t.byte_storage()?.blocking_io();
        if s_blocking || t_blocking {
            blocking.push((source, source_offset, target, target_offset, copy_bytes));
            continue;
        }
        let direct=if source_offset==0 && target_offset==0 && s.byte_offset.is_none() && t.byte_offset.is_none() && copy_bytes==s.group.physical.bytes && s.key.bytes()==s.group.physical.bytes && t.key.bytes()==t.group.physical.bytes {
            s.byte_storage()?.copy_to(s.slot,t.byte_storage()?,t.slot)
        } else {None};
        if let Some(result) = direct { result?; }
        else {
            let chunk = copy_bytes.min(STAGING_BYTES);
            if staging.len() < chunk { staging.resize(chunk, 0); }
            for offset in (0..copy_bytes).step_by(staging.len()) {
                let len = staging.len().min(copy_bytes - offset);
                s.read_range(source_offset + offset, &mut staging[..len])?;
                t.write_range(target_offset + offset, &staging[..len])?;
            }
        }
    }
    // Execute GDS routes, Device DMA waves, and Host <-> SSD blocking routes
    // concurrently so NVMe and PCIe/DMA engines overlap across mixed batches.
    let mut concurrent_lanes: Vec<std::pin::Pin<Box<dyn Future<Output = Result<()>> + Send + '_>>> =
        Vec::with_capacity(waves.len() + 2);
    let gds_fallbacks: Arc<parking_lot::Mutex<Vec<CopyRoute>>> = Arc::new(parking_lot::Mutex::new(Vec::new()));
    if !gds.is_empty() {
        let gds_fb_ref = Arc::clone(&gds_fallbacks);
        concurrent_lanes.push(Box::pin(async move {
            let fallbacks = run_gds_routes(pins, gds).await?;
            if !fallbacks.is_empty() {
                gds_fb_ref.lock().extend(fallbacks);
            }
            Ok(())
        }));
    }
    for (work, wave) in waves {
        concurrent_lanes.push(Box::pin(run_device_wave(pins, work, wave)));
    }
    if !blocking.is_empty() {
        concurrent_lanes.push(Box::pin(run_blocking_host_copies(pins, blocking)));
    }
    if concurrent_lanes.len() == 1 {
        concurrent_lanes.into_iter().next().unwrap().await?;
    } else if !concurrent_lanes.is_empty() {
        let mut first_error: Option<DataFlowError> = None;
        std::future::poll_fn(|cx| {
            let mut index = 0;
            while index < concurrent_lanes.len() {
                match concurrent_lanes[index].as_mut().poll(cx) {
                    std::task::Poll::Pending => index += 1,
                    std::task::Poll::Ready(result) => {
                        drop(concurrent_lanes.swap_remove(index));
                        if let Err(error) = result {
                            let replace = first_error.is_none() || matches!(error, DataFlowError::Quarantined(_));
                            if replace { first_error = Some(error); }
                        }
                    }
                }
            }
            if concurrent_lanes.is_empty() {
                std::task::Poll::Ready(match first_error.take() {
                    Some(error) => Err(error),
                    None => Ok(()),
                })
            } else {
                std::task::Poll::Pending
            }
        }).await?;
    }
    let fallbacks = std::mem::take(&mut *gds_fallbacks.lock());
    if !fallbacks.is_empty() {
        Box::pin(copy_async_inner(pins, &fallbacks, false, false)).await?;
    }
    if flush_targets {
        for pin in pins {
            if pin.access == Access::Write && flush.remove(&flush_id(pin)) { pin.flush_async().await?; }
        }
    }
    Ok(())
}
fn copy_blocking_pair(source: &StoragePin, source_offset: usize, target: &StoragePin, target_offset: usize, total: usize) -> Result<()> {
    if total == 0 { return Ok(()); }
    source.check(source_offset, total)?;
    target.check(target_offset, total)?;
    if target.access != Access::Write {
        return Err(DataFlowError::Invalid("read-only storage pin".into()));
    }
    // Direct zero-copy Host <-> File transfer whenever either endpoint is a
    // mapped Host arena: avoids allocating, zero-filling, and copying through
    // a 4 MiB scratch Vec per slot.
    if let Some(src_base) = source.group.physical.storage.host_address() {
        let src_addr = src_base
            .checked_add(source.byte_offset())
            .and_then(|addr| addr.checked_add(source_offset))
            .filter(|addr| addr.checked_add(total).is_some())
            .ok_or_else(|| DataFlowError::Invalid("Host source address overflow".into()))?;
        let reg_pin = if let Ok(buf) = source.registered_remote() {
            let slice = if source_offset == 0 && total == source.key.bytes() { buf } else { buf.slice(source_offset, total)? };
            Some(slice.pin(Access::Read)?)
        } else {
            None
        };
        let src_slice = unsafe { std::slice::from_raw_parts(src_addr as *const u8, total) };
        let result = target.write_range(target_offset, src_slice);
        drop(reg_pin);
        return result;
    }
    if let Some(dst_base) = target.group.physical.storage.host_address() {
        let dst_addr = dst_base
            .checked_add(target.byte_offset())
            .and_then(|addr| addr.checked_add(target_offset))
            .filter(|addr| addr.checked_add(total).is_some())
            .ok_or_else(|| DataFlowError::Invalid("Host target address overflow".into()))?;
        let reg_pin = if let Ok(buf) = target.registered_remote() {
            let slice = if target_offset == 0 && total == target.key.bytes() {
                buf
            } else {
                buf.slice(target_offset, total)?
            };
            Some(slice.pin(Access::Write)?)
        } else {
            None
        };
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_addr as *mut u8, total) };
        let result = source.read_range(source_offset, dst_slice);
        drop(reg_pin);
        return result;
    }
    let chunk_size = total.min(STAGING_BYTES);
    let mut scratch = vec![0u8; chunk_size];
    for offset in (0..total).step_by(chunk_size) {
        let len = chunk_size.min(total - offset);
        source.read_range(source_offset + offset, &mut scratch[..len])?;
        target.write_range(target_offset + offset, &scratch[..len])?;
    }
    Ok(())
}

enum BlockingTask {
    Pair {
        source: StoragePin,
        source_offset: usize,
        target: StoragePin,
        target_offset: usize,
        copy_bytes: usize,
    },
    PackedWrite {
        host_pins: Vec<StoragePin>,
        file_pins: Vec<StoragePin>,
        file_slot: usize,
        start_comp_offset: usize,
    },
    PackedRead {
        file_pins: Vec<StoragePin>,
        host_pins: Vec<StoragePin>,
        file_slot: usize,
        start_comp_offset: usize,
    },
}

fn run_blocking_task(task: BlockingTask) -> Result<()> {
    match task {
        BlockingTask::Pair { source, source_offset, target, target_offset, copy_bytes } => {
            copy_blocking_pair(&source, source_offset, &target, target_offset, copy_bytes)
        }
        BlockingTask::PackedWrite { host_pins, file_pins, file_slot, start_comp_offset } => {
            let mut reg_pins = Vec::with_capacity(host_pins.len());
            let mut slices: Vec<&[u8]> = Vec::with_capacity(host_pins.len());
            for (host_pin, file_pin) in host_pins.iter().zip(file_pins.iter()) {
                let total = host_pin.key.bytes();
                host_pin.check(0, total)?;
                file_pin.check(0, total)?;
                if file_pin.access != Access::Write {
                    return Err(DataFlowError::Invalid("read-only storage pin".into()));
                }
                let base = host_pin
                    .group
                    .physical
                    .storage
                    .host_address()
                    .ok_or_else(|| DataFlowError::Invalid("packed write source lacks host mapping".into()))?;
                let addr = base
                    .checked_add(host_pin.byte_offset())
                    .filter(|a| a.checked_add(total).is_some())
                    .ok_or_else(|| DataFlowError::Invalid("Host source address overflow".into()))?;
                if let Ok(buf) = host_pin.registered_remote() {
                    reg_pins.push(buf.pin(Access::Read)?);
                }
                slices.push(unsafe { std::slice::from_raw_parts(addr as *const u8, total) });
            }
            let (vol, _) = file_pins[0]
                .byte_storage()?
                .packed_file_slice()
                .ok_or_else(|| DataFlowError::Invalid("packed file backing absent".into()))?;
            let res = vol.write_vectored_slot(file_slot, start_comp_offset, &slices);
            drop(reg_pins);
            res
        }
        BlockingTask::PackedRead { file_pins, host_pins, file_slot, start_comp_offset } => {
            let mut reg_pins = Vec::with_capacity(host_pins.len());
            let mut slices: Vec<&mut [u8]> = Vec::with_capacity(host_pins.len());
            for (file_pin, host_pin) in file_pins.iter().zip(host_pins.iter()) {
                let total = file_pin.key.bytes();
                file_pin.check(0, total)?;
                host_pin.check(0, total)?;
                if host_pin.access != Access::Write {
                    return Err(DataFlowError::Invalid("read-only storage pin".into()));
                }
                let base = host_pin
                    .group
                    .physical
                    .storage
                    .host_address()
                    .ok_or_else(|| DataFlowError::Invalid("packed read target lacks host mapping".into()))?;
                let addr = base
                    .checked_add(host_pin.byte_offset())
                    .filter(|a| a.checked_add(total).is_some())
                    .ok_or_else(|| DataFlowError::Invalid("Host target address overflow".into()))?;
                if let Ok(buf) = host_pin.registered_remote() {
                    reg_pins.push(buf.pin(Access::Write)?);
                }
                slices.push(unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, total) });
            }
            let (vol, _) = file_pins[0]
                .byte_storage()?
                .packed_file_slice()
                .ok_or_else(|| DataFlowError::Invalid("packed file backing absent".into()))?;
            let res = vol.read_vectored_slot(file_slot, start_comp_offset, &mut slices);
            drop(reg_pins);
            res
        }
    }
}

fn build_blocking_tasks(
    pins: &[StoragePin],
    blocking: Vec<(usize, usize, usize, usize, usize)>,
) -> Vec<BlockingTask> {
    // Coalesce Host <-> PackedFileView transfers belonging to the same
    // `(volume_id, file_slot, is_write)` into contiguous vectored `O_DIRECT`
    // `pwritev`/`preadv` tasks so N aligned component pools execute as 1 IO.
    let mut packed_groups: BTreeMap<(usize, usize, bool), Vec<(usize, usize, usize, usize)>> = BTreeMap::new();
    let mut tasks: Vec<BlockingTask> = Vec::new();
    for (source_idx, source_offset, target_idx, target_offset, copy_bytes) in blocking {
        let s = &pins[source_idx];
        let t = &pins[target_idx];
        let full_slot = source_offset == 0
            && target_offset == 0
            && s.byte_offset.is_none()
            && t.byte_offset.is_none()
            && copy_bytes > 0
            && copy_bytes == s.key.bytes()
            && copy_bytes == t.key.bytes();
        if full_slot {
            if s.group.physical.storage.host_address().is_some() {
                if let Ok(Some((vol, comp_off))) = t.byte_storage().map(|b| b.packed_file_slice()) {
                    packed_groups
                        .entry((vol.volume_id(), t.slot, true))
                        .or_default()
                        .push((comp_off, copy_bytes, source_idx, target_idx));
                    continue;
                }
            }
            if t.group.physical.storage.host_address().is_some() {
                if let Ok(Some((vol, comp_off))) = s.byte_storage().map(|b| b.packed_file_slice()) {
                    packed_groups
                        .entry((vol.volume_id(), s.slot, false))
                        .or_default()
                        .push((comp_off, copy_bytes, source_idx, target_idx));
                    continue;
                }
            }
        }
        tasks.push(BlockingTask::Pair {
            source: s.retain_for_joined_producer(),
            source_offset,
            target: t.retain_for_joined_producer(),
            target_offset,
            copy_bytes,
        });
    }
    for ((_, file_slot, is_write), mut entries) in packed_groups {
        entries.sort_unstable_by_key(|&(comp_off, _, _, _)| comp_off);
        let mut start = 0usize;
        while start < entries.len() {
            let mut end = start + 1;
            let mut cursor_end = entries[start].0.saturating_add(entries[start].1);
            while end < entries.len() && entries[end].0 == cursor_end {
                cursor_end = cursor_end.saturating_add(entries[end].1);
                end += 1;
            }
            if end - start >= 2 {
                let start_comp_offset = entries[start].0;
                if is_write {
                    let mut host_pins = Vec::with_capacity(end - start);
                    let mut file_pins = Vec::with_capacity(end - start);
                    for &(_, _, src_idx, dst_idx) in &entries[start..end] {
                        host_pins.push(pins[src_idx].retain_for_joined_producer());
                        file_pins.push(pins[dst_idx].retain_for_joined_producer());
                    }
                    tasks.push(BlockingTask::PackedWrite {
                        host_pins,
                        file_pins,
                        file_slot,
                        start_comp_offset,
                    });
                } else {
                    let mut file_pins = Vec::with_capacity(end - start);
                    let mut host_pins = Vec::with_capacity(end - start);
                    for &(_, _, src_idx, dst_idx) in &entries[start..end] {
                        file_pins.push(pins[src_idx].retain_for_joined_producer());
                        host_pins.push(pins[dst_idx].retain_for_joined_producer());
                    }
                    tasks.push(BlockingTask::PackedRead {
                        file_pins,
                        host_pins,
                        file_slot,
                        start_comp_offset,
                    });
                }
            } else {
                let (_, copy_bytes, src_idx, dst_idx) = entries[start];
                tasks.push(BlockingTask::Pair {
                    source: pins[src_idx].retain_for_joined_producer(),
                    source_offset: 0,
                    target: pins[dst_idx].retain_for_joined_producer(),
                    target_offset: 0,
                    copy_bytes,
                });
            }
            start = end;
        }
    }
    tasks
}

fn coalesce_sorted_uring_ops(mut ops: Vec<io_uring::BatchIoOp>) -> Vec<io_uring::BatchIoOp> {
    if ops.len() < 2 {
        return ops;
    }
    const MAX_COALESCED_IO_BYTES: usize = 4 * 1024 * 1024;
    ops.sort_unstable_by_key(|op| match op {
        io_uring::BatchIoOp::Read { fd, offset, .. } => (0u8, *fd, *offset),
        io_uring::BatchIoOp::ReadV { fd, offset, .. } => (0u8, *fd, *offset),
        io_uring::BatchIoOp::Write { fd, offset, .. } => (1u8, *fd, *offset),
        io_uring::BatchIoOp::WriteV { fd, offset, .. } => (1u8, *fd, *offset),
    });
    let mut out: Vec<io_uring::BatchIoOp> = Vec::with_capacity(ops.len());
    for op in ops {
        let merged = match (out.last_mut(), op) {
            (
                Some(io_uring::BatchIoOp::Read { fd: pfd, offset: poff, ptr: pptr, len: plen }),
                io_uring::BatchIoOp::Read { fd, offset, ptr, len },
            ) if *pfd == fd
                && *poff + *plen as u64 == offset
                && (*pptr as usize).checked_add(*plen) == Some(ptr as usize)
                && *plen + len <= MAX_COALESCED_IO_BYTES =>
            {
                *plen += len;
                None
            }
            (
                Some(io_uring::BatchIoOp::Write { fd: pfd, offset: poff, ptr: pptr, len: plen }),
                io_uring::BatchIoOp::Write { fd, offset, ptr, len },
            ) if *pfd == fd
                && *poff + *plen as u64 == offset
                && (*pptr as usize).checked_add(*plen) == Some(ptr as usize)
                && *plen + len <= MAX_COALESCED_IO_BYTES =>
            {
                *plen += len;
                None
            }
            (
                Some(io_uring::BatchIoOp::ReadV { fd: pfd, offset: poff, iovs: piovs, expected_bytes: pbytes }),
                io_uring::BatchIoOp::ReadV { fd, offset, mut iovs, expected_bytes },
            ) if *pfd == fd
                && *poff + *pbytes as u64 == offset
                && piovs.len() + iovs.len() <= MAX_IOV_COUNT
                && *pbytes + expected_bytes <= MAX_COALESCED_IO_BYTES =>
            {
                piovs.append(&mut iovs);
                *pbytes += expected_bytes;
                None
            }
            (
                Some(io_uring::BatchIoOp::WriteV { fd: pfd, offset: poff, iovs: piovs, expected_bytes: pbytes }),
                io_uring::BatchIoOp::WriteV { fd, offset, mut iovs, expected_bytes },
            ) if *pfd == fd
                && *poff + *pbytes as u64 == offset
                && piovs.len() + iovs.len() <= MAX_IOV_COUNT
                && *pbytes + expected_bytes <= MAX_COALESCED_IO_BYTES =>
            {
                piovs.append(&mut iovs);
                *pbytes += expected_bytes;
                None
            }
            (_, next) => Some(next),
        };
        if let Some(op) = merged {
            out.push(op);
        }
    }
    out
}

fn run_blocking_batch(tasks: Vec<BlockingTask>) -> Result<()> {
    if tasks.is_empty() {
        return Ok(());
    }
    if !io_uring::is_available() {
        for task in tasks {
            run_blocking_task(task)?;
        }
        return Ok(());
    }
    const LARGE_PAIR_SPLIT: usize = 1024 * 1024;
    let split_large_pairs = tasks.len() < 8;
    let mut uring_ops: Vec<io_uring::BatchIoOp> = Vec::with_capacity(tasks.len());
    let mut uring_tasks: Vec<BlockingTask> = Vec::with_capacity(tasks.len());
    let mut reg_pins: Vec<crate::transfer_engine::NativePin> = Vec::new();
    let mut fallback_tasks: Vec<BlockingTask> = Vec::new();

    for task in tasks {
        match task {
            BlockingTask::Pair { source, source_offset, target, target_offset, copy_bytes } => {
                if copy_bytes == 0 {
                    continue;
                }
                source.check(source_offset, copy_bytes)?;
                target.check(target_offset, copy_bytes)?;
                if target.access != Access::Write {
                    return Err(DataFlowError::Invalid("read-only storage pin".into()));
                }
                let mut batched = false;
                if let Some(src_base) = source.group.physical.storage.host_address() {
                    let src_addr = src_base
                        .checked_add(source.byte_offset())
                        .and_then(|addr| addr.checked_add(source_offset))
                        .filter(|addr| addr.checked_add(copy_bytes).is_some())
                        .ok_or_else(|| DataFlowError::Invalid("Host source address overflow".into()))?;
                    if (src_addr & (DIRECT_IO_ALIGN - 1)) == 0 {
                        if let Some((fd, file_off)) = pin_direct_fd(&target, target_offset, copy_bytes) {
                            if let Ok(buf) = source.registered_remote() {
                                let slice = if source_offset == 0 && copy_bytes == source.key.bytes() {
                                    buf
                                } else {
                                    buf.slice(source_offset, copy_bytes)?
                                };
                                reg_pins.push(slice.pin(Access::Read)?);
                            }
                            if split_large_pairs && copy_bytes >= 2 * LARGE_PAIR_SPLIT {
                                let mut sub = 0usize;
                                while sub < copy_bytes {
                                    let sub_len = (copy_bytes - sub).min(LARGE_PAIR_SPLIT);
                                    uring_ops.push(io_uring::BatchIoOp::Write {
                                        fd,
                                        offset: file_off + sub as u64,
                                        ptr: (src_addr + sub) as *const u8,
                                        len: sub_len,
                                    });
                                    sub += sub_len;
                                }
                            } else {
                                uring_ops.push(io_uring::BatchIoOp::Write {
                                    fd,
                                    offset: file_off,
                                    ptr: src_addr as *const u8,
                                    len: copy_bytes,
                                });
                            }
                            batched = true;
                        }
                    }
                } else if let Some(dst_base) = target.group.physical.storage.host_address() {
                    let dst_addr = dst_base
                        .checked_add(target.byte_offset())
                        .and_then(|addr| addr.checked_add(target_offset))
                        .filter(|addr| addr.checked_add(copy_bytes).is_some())
                        .ok_or_else(|| DataFlowError::Invalid("Host target address overflow".into()))?;
                    if (dst_addr & (DIRECT_IO_ALIGN - 1)) == 0 {
                        if let Some((fd, file_off)) = pin_direct_fd(&source, source_offset, copy_bytes) {
                            if let Ok(buf) = target.registered_remote() {
                                let slice = if target_offset == 0 && copy_bytes == target.key.bytes() {
                                    buf
                                } else {
                                    buf.slice(target_offset, copy_bytes)?
                                };
                                reg_pins.push(slice.pin(Access::Write)?);
                            }
                            if split_large_pairs && copy_bytes >= 2 * LARGE_PAIR_SPLIT {
                                let mut sub = 0usize;
                                while sub < copy_bytes {
                                    let sub_len = (copy_bytes - sub).min(LARGE_PAIR_SPLIT);
                                    uring_ops.push(io_uring::BatchIoOp::Read {
                                        fd,
                                        offset: file_off + sub as u64,
                                        ptr: (dst_addr + sub) as *mut u8,
                                        len: sub_len,
                                    });
                                    sub += sub_len;
                                }
                            } else {
                                uring_ops.push(io_uring::BatchIoOp::Read {
                                    fd,
                                    offset: file_off,
                                    ptr: dst_addr as *mut u8,
                                    len: copy_bytes,
                                });
                            }
                            batched = true;
                        }
                    }
                }
                let reconstructed = BlockingTask::Pair { source, source_offset, target, target_offset, copy_bytes };
                if batched {
                    uring_tasks.push(reconstructed);
                } else {
                    fallback_tasks.push(reconstructed);
                }
            }
            BlockingTask::PackedWrite { host_pins, file_pins, file_slot, start_comp_offset } => {
                let mut total_bytes = 0usize;
                let mut aligned = !host_pins.is_empty() && host_pins.len() <= MAX_IOV_COUNT;
                let mut iovs = Vec::with_capacity(host_pins.len());
                for (host_pin, file_pin) in host_pins.iter().zip(file_pins.iter()) {
                    let len = host_pin.key.bytes();
                    host_pin.check(0, len)?;
                    file_pin.check(0, len)?;
                    if file_pin.access != Access::Write {
                        return Err(DataFlowError::Invalid("read-only storage pin".into()));
                    }
                    let base = host_pin
                        .group
                        .physical
                        .storage
                        .host_address()
                        .ok_or_else(|| DataFlowError::Invalid("packed write source lacks host mapping".into()))?;
                    let addr = base
                        .checked_add(host_pin.byte_offset())
                        .filter(|a| a.checked_add(len).is_some())
                        .ok_or_else(|| DataFlowError::Invalid("Host source address overflow".into()))?;
                    if (addr & (DIRECT_IO_ALIGN - 1)) != 0 || (len & (DIRECT_IO_ALIGN - 1)) != 0 {
                        aligned = false;
                    }
                    total_bytes = total_bytes.saturating_add(len);
                    iovs.push(libc::iovec { iov_base: addr as *mut libc::c_void, iov_len: len });
                }
                let direct_target = if aligned {
                    file_pins[0]
                        .byte_storage()?
                        .packed_file_slice()
                        .and_then(|(vol, _)| vol.direct_fd_at(file_slot, start_comp_offset, total_bytes))
                } else {
                    None
                };
                if let Some((fd, file_off)) = direct_target {
                    for host_pin in &host_pins {
                        if let Ok(buf) = host_pin.registered_remote() {
                            reg_pins.push(buf.pin(Access::Read)?);
                        }
                    }
                    uring_ops.push(io_uring::BatchIoOp::WriteV {
                        fd,
                        offset: file_off,
                        iovs,
                        expected_bytes: total_bytes,
                    });
                    uring_tasks.push(BlockingTask::PackedWrite {
                        host_pins,
                        file_pins,
                        file_slot,
                        start_comp_offset,
                    });
                } else {
                    fallback_tasks.push(BlockingTask::PackedWrite {
                        host_pins,
                        file_pins,
                        file_slot,
                        start_comp_offset,
                    });
                }
            }
            BlockingTask::PackedRead { file_pins, host_pins, file_slot, start_comp_offset } => {
                let mut total_bytes = 0usize;
                let mut aligned = !host_pins.is_empty() && host_pins.len() <= MAX_IOV_COUNT;
                let mut iovs = Vec::with_capacity(host_pins.len());
                for (file_pin, host_pin) in file_pins.iter().zip(host_pins.iter()) {
                    let len = file_pin.key.bytes();
                    file_pin.check(0, len)?;
                    host_pin.check(0, len)?;
                    if host_pin.access != Access::Write {
                        return Err(DataFlowError::Invalid("read-only storage pin".into()));
                    }
                    let base = host_pin
                        .group
                        .physical
                        .storage
                        .host_address()
                        .ok_or_else(|| DataFlowError::Invalid("packed read target lacks host mapping".into()))?;
                    let addr = base
                        .checked_add(host_pin.byte_offset())
                        .filter(|a| a.checked_add(len).is_some())
                        .ok_or_else(|| DataFlowError::Invalid("Host target address overflow".into()))?;
                    if (addr & (DIRECT_IO_ALIGN - 1)) != 0 || (len & (DIRECT_IO_ALIGN - 1)) != 0 {
                        aligned = false;
                    }
                    total_bytes = total_bytes.saturating_add(len);
                    iovs.push(libc::iovec { iov_base: addr as *mut libc::c_void, iov_len: len });
                }
                let direct_source = if aligned {
                    file_pins[0]
                        .byte_storage()?
                        .packed_file_slice()
                        .and_then(|(vol, _)| vol.direct_fd_at(file_slot, start_comp_offset, total_bytes))
                } else {
                    None
                };
                if let Some((fd, file_off)) = direct_source {
                    for host_pin in &host_pins {
                        if let Ok(buf) = host_pin.registered_remote() {
                            reg_pins.push(buf.pin(Access::Write)?);
                        }
                    }
                    uring_ops.push(io_uring::BatchIoOp::ReadV {
                        fd,
                        offset: file_off,
                        iovs,
                        expected_bytes: total_bytes,
                    });
                    uring_tasks.push(BlockingTask::PackedRead {
                        file_pins,
                        host_pins,
                        file_slot,
                        start_comp_offset,
                    });
                } else {
                    fallback_tasks.push(BlockingTask::PackedRead {
                        file_pins,
                        host_pins,
                        file_slot,
                        start_comp_offset,
                    });
                }
            }
        }
    }

    let uring_ops = coalesce_sorted_uring_ops(uring_ops);
    let ran = if uring_ops.is_empty() {
        true
    } else {
        match io_uring::try_execute_batch(&uring_ops) {
            io_uring::BatchIoOutcome::Executed => true,
            io_uring::BatchIoOutcome::Fallback { .. } => false,
            io_uring::BatchIoOutcome::FailedSafe(err) => return Err(DataFlowError::from(err)),
            io_uring::BatchIoOutcome::Quarantined(err) => {
                std::mem::forget(reg_pins);
                std::mem::forget(uring_tasks);
                return Err(DataFlowError::Quarantined(err.to_string()));
            }
        }
    };
    drop(reg_pins);
    if !ran {
        for task in uring_tasks {
            run_blocking_task(task)?;
        }
    } else {
        drop(uring_tasks);
    }
    for task in fallback_tasks {
        run_blocking_task(task)?;
    }
    Ok(())
}

async fn run_blocking_host_copies(pins: &[StoragePin], blocking: Vec<(usize, usize, usize, usize, usize)>) -> Result<()> {
    let concurrency = max_concurrent_blocking_copies();
    let all_tasks = build_blocking_tasks(pins, blocking);
    let (max_in_flight, batches): (usize, Vec<Vec<BlockingTask>>) = if io_uring::is_available() && !all_tasks.is_empty() {
        let worker_cap = (concurrency / 2).clamp(2, 16);
        let batch_size = all_tasks.len().div_ceil(worker_cap).clamp(1, 128);
        let mut groups = Vec::with_capacity(all_tasks.len().div_ceil(batch_size));
        let mut iter = all_tasks.into_iter();
        loop {
            let chunk: Vec<BlockingTask> = iter.by_ref().take(batch_size).collect();
            if chunk.is_empty() {
                break;
            }
            groups.push(chunk);
        }
        (worker_cap, groups)
    } else {
        (concurrency, all_tasks.into_iter().map(|t| vec![t]).collect())
    };
    let mut pending = batches.into_iter();
    let mut in_flight: Vec<omni_native_runtime::promise::Promise<Result<()>>> =
        Vec::with_capacity(max_in_flight);
    let mut first_error: Option<DataFlowError> = None;
    while in_flight.len() < max_in_flight {
        let Some(batch) = pending.next() else { break; };
        match io_uring::submit_ssd_blocking(move || run_blocking_batch(batch)).map_err(DataFlowError::from) {
            Ok(promise) => in_flight.push(promise),
            Err(error) => {
                let replace = first_error.is_none() || matches!(error, DataFlowError::Quarantined(_));
                if replace { first_error = Some(error); }
                break;
            }
        }
    }
    std::future::poll_fn(|cx| {
        let mut index = 0;
        while index < in_flight.len() {
            match std::pin::Pin::new(&mut in_flight[index]).poll(cx) {
                std::task::Poll::Pending => index += 1,
                std::task::Poll::Ready(outcome) => {
                    in_flight.swap_remove(index);
                    let result = outcome.ok_or_else(|| DataFlowError::Quarantined("native file copy completion lost".into()))
                        .and_then(|inner| inner);
                    if let Err(error) = result {
                        let replace = first_error.is_none() || matches!(error, DataFlowError::Quarantined(_));
                        if replace { first_error = Some(error); }
                    }
                }
            }
        }
        while first_error.is_none() && in_flight.len() < max_in_flight {
            let Some(batch) = pending.next() else { break; };
            match io_uring::submit_ssd_blocking(move || run_blocking_batch(batch)).map_err(DataFlowError::from) {
                Ok(mut promise) => {
                    match std::pin::Pin::new(&mut promise).poll(cx) {
                        std::task::Poll::Pending => in_flight.push(promise),
                        std::task::Poll::Ready(outcome) => {
                            let result = outcome.ok_or_else(|| DataFlowError::Quarantined("native file copy completion lost".into()))
                                .and_then(|inner| inner);
                            if let Err(error) = result {
                                let replace = first_error.is_none() || matches!(error, DataFlowError::Quarantined(_));
                                if replace { first_error = Some(error); }
                            }
                        }
                    }
                }
                Err(error) => {
                    let replace = first_error.is_none() || matches!(error, DataFlowError::Quarantined(_));
                    if replace { first_error = Some(error); }
                    break;
                }
            }
        }
        if in_flight.is_empty() {
            std::task::Poll::Ready(match first_error.take() {
                Some(error) => Err(error),
                None => Ok(()),
            })
        } else {
            std::task::Poll::Pending
        }
    }).await
}

/// Zero-copy direct transfer from arbitrary pinned storage allocations
/// (Device GPU/NPU, Host, or File) into a caller-owned host buffer.
/// When `host_device_registered` is true, Device allocations execute batched
/// `DirectDownload` DMA directly into `host_base + slice_offset` with zero
/// staging copy on BOTH CUDA GPU and Ascend NPU.
pub(super) async fn read_pins_to_host_buf_async(
    pins: &[StoragePin],
    spans: &[(usize, usize)],
    host_base: usize,
    host_len: usize,
    host_device_registered: bool,
) -> Result<()> {
    if pins.len() != spans.len() {
        return Err(DataFlowError::Invalid("direct host read span mismatch".into()));
    }
    if pins.is_empty() {
        return Ok(());
    }
    let mut device_direct: BTreeMap<u32, (&Device, Vec<Copy>)> = BTreeMap::new();
    let mut device_staged: BTreeMap<u32, (&Device, Vec<(usize, usize, usize)>)> = BTreeMap::new();
    let mut file_tasks: Vec<(usize, usize, usize)> = Vec::new();
    for (idx, (pin, &(host_off, len))) in pins.iter().zip(spans).enumerate() {
        if len == 0 {
            continue;
        }
        pin.check(0, len)?;
        if host_off.checked_add(len).is_none_or(|end| end > host_len) {
            return Err(DataFlowError::Invalid("direct host read target overflow".into()));
        }
        if let Some(dev) = device(pin) {
            if host_device_registered {
                device_direct
                    .entry(dev.ordinal())
                    .or_insert_with(|| (dev, Vec::new()))
                    .1
                    .push(Copy::DirectDownload {
                        source: pin.device_address(dev, 0),
                        host: host_base + host_off,
                        bytes: len,
                    });
            } else {
                device_staged
                    .entry(dev.ordinal())
                    .or_insert_with(|| (dev, Vec::new()))
                    .1
                    .push((idx, host_off, len));
            }
        } else if pin.byte_storage()?.blocking_io() {
            file_tasks.push((idx, host_off, len));
        } else {
            let dst = unsafe { std::slice::from_raw_parts_mut((host_base + host_off) as *mut u8, len) };
            pin.read_range(0, dst)?;
        }
    }
    for (_, (dev, copies)) in device_direct {
        dev.execute_direct_host_copies_async(&copies).await?;
    }
    for (_, (dev, items)) in device_staged {
        let cap = device_staging_bytes();
        let mut wave = dev.wave(cap)?;
        let mut cursor = 0usize;
        let mut inner_off = 0usize;
        while cursor < items.len() {
            let mut ops = Vec::new();
            let mut dsts = Vec::new();
            let mut used = 0usize;
            while cursor < items.len() && used < cap {
                let (pin_idx, host_off, total_len) = items[cursor];
                let take = (total_len - inner_off).min(cap - used);
                ops.push(Copy::Download {
                    source: pins[pin_idx].device_address(dev, inner_off),
                    staging: used,
                    bytes: take,
                });
                dsts.push((host_off + inner_off, used, take));
                inner_off += take;
                used += take;
                if inner_off == total_len {
                    cursor += 1;
                    inner_off = 0;
                }
            }
            wave.execute_async(&ops).await?;
            let staging = wave.staging();
            for (dst_off, stg_off, take) in dsts {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        staging.as_ptr().add(stg_off),
                        (host_base + dst_off) as *mut u8,
                        take,
                    );
                }
            }
        }
    }
    if !file_tasks.is_empty() {
        let mut retained_ops = Vec::with_capacity(file_tasks.len());
        for (idx, host_off, len) in file_tasks {
            retained_ops.push((pins[idx].retain_for_joined_producer(), host_off, len));
        }
        let promise = io_uring::submit_ssd_blocking(move || {
            for (pin, host_off, len) in retained_ops {
                let dst = unsafe { std::slice::from_raw_parts_mut((host_base + host_off) as *mut u8, len) };
                pin.read_range(0, dst)?;
            }
            Ok::<_, DataFlowError>(())
        })
        .map_err(DataFlowError::from)?;
        promise
            .await
            .ok_or_else(|| DataFlowError::Quarantined("direct host file read completion lost".into()))??;
    }
    Ok(())
}

/// Zero-copy direct transfer from a caller-owned host buffer into pinned target
/// allocations (Device GPU/NPU, Host, or File). When `host_device_registered`
/// is true, Device allocations execute batched `DirectUpload` DMA directly
/// from `host_base + slice_offset` with zero staging copy on CUDA & Ascend NPU.
pub(super) async fn write_host_buf_to_pins_async(
    pins: &[StoragePin],
    spans: &[(usize, usize)],
    host_base: usize,
    host_len: usize,
    host_device_registered: bool,
) -> Result<()> {
    if pins.len() != spans.len() {
        return Err(DataFlowError::Invalid("direct host write span mismatch".into()));
    }
    if pins.is_empty() {
        return Ok(());
    }
    let mut device_direct: BTreeMap<u32, (&Device, Vec<Copy>)> = BTreeMap::new();
    let mut device_staged: BTreeMap<u32, (&Device, Vec<(usize, usize, usize)>)> = BTreeMap::new();
    let mut file_tasks: Vec<(usize, usize, usize)> = Vec::new();
    let mut flush_ids = BTreeSet::new();
    for (idx, (pin, &(host_off, len))) in pins.iter().zip(spans).enumerate() {
        if len == 0 {
            continue;
        }
        pin.check(0, len)?;
        if pin.access != Access::Write {
            return Err(DataFlowError::Invalid("read-only storage pin".into()));
        }
        if host_off.checked_add(len).is_none_or(|end| end > host_len) {
            return Err(DataFlowError::Invalid("direct host write source overflow".into()));
        }
        if let Some(dev) = device(pin) {
            if host_device_registered {
                device_direct
                    .entry(dev.ordinal())
                    .or_insert_with(|| (dev, Vec::new()))
                    .1
                    .push(Copy::DirectUpload {
                        target: pin.device_address(dev, 0),
                        host: host_base + host_off,
                        bytes: len,
                    });
            } else {
                device_staged
                    .entry(dev.ordinal())
                    .or_insert_with(|| (dev, Vec::new()))
                    .1
                    .push((idx, host_off, len));
            }
        } else if pin.byte_storage()?.blocking_io() {
            file_tasks.push((idx, host_off, len));
            flush_ids.insert(flush_id(pin));
        } else {
            let src = unsafe { std::slice::from_raw_parts((host_base + host_off) as *const u8, len) };
            pin.write_range(0, src)?;
        }
    }
    for (_, (dev, copies)) in device_direct {
        dev.execute_direct_host_copies_async(&copies).await?;
    }
    for (_, (dev, items)) in device_staged {
        let cap = device_staging_bytes();
        let mut wave = dev.wave(cap)?;
        let mut cursor = 0usize;
        let mut inner_off = 0usize;
        while cursor < items.len() {
            let mut ops = Vec::new();
            let mut used = 0usize;
            {
                let staging = wave.staging();
                while cursor < items.len() && used < cap {
                    let (pin_idx, host_off, total_len) = items[cursor];
                    let take = (total_len - inner_off).min(cap - used);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (host_base + host_off + inner_off) as *const u8,
                            staging.as_mut_ptr().add(used),
                            take,
                        );
                    }
                    ops.push(Copy::Upload {
                        target: pins[pin_idx].device_address(dev, inner_off),
                        staging: used,
                        bytes: take,
                    });
                    inner_off += take;
                    used += take;
                    if inner_off == total_len {
                        cursor += 1;
                        inner_off = 0;
                    }
                }
            }
            wave.execute_async(&ops).await?;
        }
    }
    if !file_tasks.is_empty() {
        let mut retained_ops = Vec::with_capacity(file_tasks.len());
        for (idx, host_off, len) in file_tasks {
            retained_ops.push((pins[idx].retain_for_joined_producer(), host_off, len));
        }
        let promise = io_uring::submit_ssd_blocking(move || {
            for (pin, host_off, len) in retained_ops {
                let src = unsafe { std::slice::from_raw_parts((host_base + host_off) as *const u8, len) };
                pin.write_range(0, src)?;
            }
            Ok::<_, DataFlowError>(())
        })
        .map_err(DataFlowError::from)?;
        promise
            .await
            .ok_or_else(|| DataFlowError::Quarantined("direct host file write completion lost".into()))??;
        for pin in pins {
            if pin.access == Access::Write && flush_ids.remove(&flush_id(pin)) {
                pin.flush_async().await?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod device_io_tests {
    use super::*;
    use crate::memory::backends::device::{faults::{self, Counts}, tests::fake};

    #[test]
    fn gds_routes_coalesce_contiguous_runs_and_preserve_all_fallbacks() {
        let r1 = GdsRoute {
            copy_bytes: 32 * 1024,
            kind: DeviceKind::Cuda,
            device_ordinal: 0,
            is_device_to_file: false,
            fd: 7,
            file_offset: 64 * 1024,
            dev_addr: 0x20_0000,
            fallbacks: vec![(0, 0, Some(1), 0, 32 * 1024)],
        };
        let r2 = GdsRoute {
            copy_bytes: 32 * 1024,
            kind: DeviceKind::Cuda,
            device_ordinal: 0,
            is_device_to_file: false,
            fd: 7,
            file_offset: 96 * 1024,
            dev_addr: 0x20_8000,
            fallbacks: vec![(2, 0, Some(3), 0, 32 * 1024)],
        };
        let r3_gap = GdsRoute {
            copy_bytes: 32 * 1024,
            kind: DeviceKind::Cuda,
            device_ordinal: 0,
            is_device_to_file: false,
            fd: 7,
            file_offset: 160 * 1024,
            dev_addr: 0x21_8000,
            fallbacks: vec![(4, 0, Some(5), 0, 32 * 1024)],
        };
        let coalesced = coalesce_gds_routes(vec![r2, r3_gap, r1]);
        assert_eq!(coalesced.len(), 2);
        assert_eq!(coalesced[0].file_offset, 64 * 1024);
        assert_eq!(coalesced[0].dev_addr, 0x20_0000);
        assert_eq!(coalesced[0].copy_bytes, 64 * 1024);
        assert_eq!(coalesced[0].fallbacks.len(), 2);
        assert_eq!(coalesced[1].file_offset, 160 * 1024);
        assert_eq!(coalesced[1].copy_bytes, 32 * 1024);
        assert_eq!(coalesced[1].fallbacks.len(), 1);
    }

    #[test]
    fn multi_wave_file_device_roundtrip_preserves_exact_bytes() {
        faults::reset(Counts::default());
        let dir = tempfile::tempdir().unwrap();
        let pools = MemoryPools::default();
        let slot_bytes = 2 * 1024 * 1024;
        let count = 6usize; // 12 MiB => 3 full 4 MiB waves
        let floc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "ssd".into(),
            storage: StorageMedium::File { volume: "nvme".into() },
        };
        let dloc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "gpu".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        let file_path = dir.path().join("ssd_wave_test.bin");
        pools.register_file(floc.clone(), &file_path, count, slot_bytes, crate::memory::FileDurability::Buffered).unwrap();
        pools.register(dloc.clone(), count, slot_bytes, || Ok(Box::new(fake(0, count, slot_bytes)))).unwrap();
        let f_allocs = pools.allocate_batch(&floc, slot_bytes, count).unwrap();
        let d_allocs = pools.allocate_batch(&dloc, slot_bytes, count).unwrap();
        let payloads: Vec<Vec<u8>> = (0..count)
            .map(|i| (0..slot_bytes).map(|j| ((i * 37 + j * 13 + 7) & 0xff) as u8).collect())
            .collect();
        for (alloc, payload) in f_allocs.iter().zip(&payloads) {
            assert!(matches!(pools.write(alloc, payload), Completion::Complete));
        }
        let up_pairs: Vec<_> = f_allocs.iter().cloned().zip(d_allocs.iter().cloned()).collect();
        assert!(matches!(pools.copy_batch(&up_pairs), Completion::Complete));
        for (alloc, expected) in d_allocs.iter().zip(&payloads) {
            assert_eq!(pools.read(alloc).unwrap(), *expected);
        }
        let zeros = vec![0u8; slot_bytes];
        for alloc in &f_allocs {
            assert!(matches!(pools.write(alloc, &zeros), Completion::Complete));
        }
        let down_pairs: Vec<_> = d_allocs.iter().cloned().zip(f_allocs.iter().cloned()).collect();
        assert!(matches!(pools.copy_batch(&down_pairs), Completion::Complete));
        for (alloc, expected) in f_allocs.iter().zip(&payloads) {
            assert_eq!(pools.read(alloc).unwrap(), *expected);
        }
        pools.free_batch(&d_allocs).unwrap();
        pools.free_batch(&f_allocs).unwrap();
    }
}

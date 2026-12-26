//! Real byte-program execution; whole-batch pins precede bounded native waves.
use super::*;
use crate::{core::layout::BoundPlan, memory::backends::device::{Copy, StridedDescriptor}};
pub struct LayoutPage {
    pub sources: BTreeMap<String, Allocation>,
    pub targets: BTreeMap<String, Allocation>,
}

#[derive(Clone)]
pub struct LayoutSpan {
    pub allocation: Allocation,
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Clone)]
pub struct PackedLayoutPage {
    pub sources: BTreeMap<String, LayoutSpan>,
    pub targets: BTreeMap<String, LayoutSpan>,
}

fn direct_host_base(pin: &StoragePin) -> Result<Option<usize>> {
    let Some(base) = pin.group.physical.storage.host_address() else {
        return Ok(None);
    };
    let len = pin.key.bytes();
    pin.check(0, len)?;
    if let Ok(buf) = pin.registered_remote() {
        buf.check_access(pin.access)?;
    }
    Ok(Some(base + pin.byte_offset()))
}

fn direct_pinned_host_bases_per_gpu(
    pins: &[StoragePin],
    ordinals: &BTreeSet<u32>,
) -> Result<Option<(BTreeMap<u32, Vec<Option<usize>>>, Vec<crate::transfer_engine::NativePin>)>> {
    let mut by_ord: BTreeMap<u32, Vec<Option<usize>>> = ordinals
        .iter()
        .map(|&ord| (ord, Vec::with_capacity(pins.len())))
        .collect();
    let mut reg_pins = Vec::new();
    for pin in pins {
        if pin.group.physical.storage.device_io().is_some() {
            for bases in by_ord.values_mut() {
                bases.push(None);
            }
            continue;
        }
        let len = pin.key.bytes();
        pin.check(0, len)?;
        for (&ord, bases) in &mut by_ord {
            let Some(base) = pin.group.physical.storage.cuda_pinned_host_address(ord) else {
                return Ok(None);
            };
            let addr = base
                .checked_add(pin.byte_offset())
                .ok_or_else(|| DataFlowError::Invalid("layout host DMA address overflow".into()))?;
            bases.push(Some(addr));
        }
        if let Ok(buf) = pin.registered_remote() {
            reg_pins.push(buf.pin(pin.access)?);
        }
    }
    Ok(Some((by_ord, reg_pins)))
}

fn direct_mapped_host_dev_ptrs_per_gpu(
    pins: &[StoragePin],
    ordinals: &BTreeSet<u32>,
) -> Result<Option<(BTreeMap<u32, Vec<Option<u64>>>, Vec<crate::transfer_engine::NativePin>)>> {
    let mut by_ord: BTreeMap<u32, Vec<Option<u64>>> = ordinals
        .iter()
        .map(|&ord| (ord, Vec::with_capacity(pins.len())))
        .collect();
    let mut reg_pins = Vec::new();
    for pin in pins {
        if pin.group.physical.storage.device_io().is_some() {
            for ptrs in by_ord.values_mut() {
                ptrs.push(None);
            }
            continue;
        }
        let len = pin.key.bytes();
        pin.check(0, len)?;
        for (&ord, ptrs) in &mut by_ord {
            let Some(dev_base) = pin.group.physical.storage.cuda_mapped_host_device_ptr(ord) else {
                return Ok(None);
            };
            let dev_addr = dev_base
                .checked_add(pin.byte_offset() as u64)
                .ok_or_else(|| DataFlowError::Invalid("layout host DEVICEMAP address overflow".into()))?;
            ptrs.push(Some(dev_addr));
        }
        if let Ok(buf) = pin.registered_remote() {
            reg_pins.push(buf.pin(pin.access)?);
        }
    }
    Ok(Some((by_ord, reg_pins)))
}

fn execute_strided_multi_gpu(
    by_gpu: &BTreeMap<u32, (&crate::memory::backends::device::Device, Vec<StridedDescriptor>)>,
) -> Result<bool> {
    if by_gpu.len() <= 1 {
        for (_, (gpu, descs)) in by_gpu {
            if !gpu.execute_strided_device(descs)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    let results: Vec<Result<bool>> = std::thread::scope(|scope| {
        let handles: Vec<_> = by_gpu
            .values()
            .map(|(gpu, descs)| {
                let gpu = *gpu;
                let descs = descs.as_slice();
                scope.spawn(move || gpu.execute_strided_device(descs))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(DataFlowError::Quarantined("strided multi-GPU worker panicked".into())))
            })
            .collect()
    });
    let mut all_ok = true;
    let mut first_error: Option<DataFlowError> = None;
    for res in results {
        match res {
            Ok(true) => {}
            Ok(false) => all_ok = false,
            Err(err) => {
                let replace = first_error.is_none() || matches!(err, DataFlowError::Quarantined(_));
                if replace {
                    first_error = Some(err);
                }
            }
        }
    }
    if let Some(err) = first_error {
        return Err(err);
    }
    Ok(all_ok)
}

fn try_strided_staged_host_transform(
    pins: &[StoragePin],
    host_bases: &[Option<usize>],
    bindings: &[(BTreeMap<String, (usize, usize)>, BTreeMap<String, (usize, usize)>)],
    strided_runs: &[crate::core::layout::StridedCopy2D],
) -> Result<bool> {
    let device = |index: usize| pins[index].group.physical.storage.device_io();
    let mut any_d2h = false;
    let mut any_h2d = false;
    for (sources, targets) in bindings {
        for run in strided_runs {
            if run.num_rows == 0 || run.row_bytes == 0 {
                continue;
            }
            let (src_idx, _) = sources[&run.source_id];
            let (dst_idx, _) = targets[&run.target_id];
            match (device(src_idx).is_some(), device(dst_idx).is_some()) {
                (true, false) => any_d2h = true,
                (false, true) => any_h2d = true,
                _ => return Ok(false),
            }
        }
    }
    if any_d2h == any_h2d {
        return Ok(false);
    }
    if any_d2h {
        struct D2hRun {
            src_rel: usize,
            dst_addr: usize,
            src_stride: usize,
            dst_stride: usize,
            row_bytes: usize,
            num_rows: usize,
        }
        struct D2hGroup {
            backing: usize,
            dev_addr: u64,
            span: usize,
            runs: Vec<D2hRun>,
        }
        let mut grouped: HashMap<usize, (usize, usize, usize, Vec<(usize, usize, usize, usize, usize, usize)>), ahash::RandomState> =
            HashMap::with_hasher(ahash::RandomState::new());
        for (sources, targets) in bindings {
            for run in strided_runs {
                if run.num_rows == 0 || run.row_bytes == 0 {
                    continue;
                }
                let (src_idx, src_base_off) = sources[&run.source_id];
                let (dst_idx, dst_base_off) = targets[&run.target_id];
                let Some(src_start) = src_base_off.checked_add(run.src_offset) else { return Ok(false); };
                let Some(last_row_off) = (run.num_rows - 1).checked_mul(run.src_stride) else { return Ok(false); };
                let Some(src_end) = src_start.checked_add(last_row_off).and_then(|off| off.checked_add(run.row_bytes)) else {
                    return Ok(false);
                };
                if src_end > pins[src_idx].key.bytes() {
                    return Ok(false);
                }
                let Some(dst_addr) = host_bases[dst_idx]
                    .and_then(|base| base.checked_add(dst_base_off))
                    .and_then(|base| base.checked_add(run.dst_offset))
                else {
                    return Ok(false);
                };
                let Some(useful) = run.num_rows.checked_mul(run.row_bytes) else { return Ok(false); };
                let entry = grouped
                    .entry(src_idx)
                    .or_insert_with(|| (src_start, src_end, 0usize, Vec::new()));
                entry.0 = entry.0.min(src_start);
                entry.1 = entry.1.max(src_end);
                entry.2 = entry.2.saturating_add(useful);
                entry.3.push((src_start, dst_addr, run.src_stride, run.dst_stride, run.row_bytes, run.num_rows));
            }
        }
        let mut by_gpu: BTreeMap<u32, (&crate::memory::backends::device::Device, Vec<D2hGroup>)> = BTreeMap::new();
        for (src_idx, (min_off, max_end, useful_bytes, raw_runs)) in grouped {
            let slot_bytes = pins[src_idx].key.bytes();
            let (min_off, span) = if slot_bytes > 0
                && slot_bytes <= STAGING_BYTES
                && slot_bytes <= useful_bytes.saturating_mul(8)
            {
                (0usize, slot_bytes)
            } else {
                (min_off, max_end.saturating_sub(min_off))
            };
            if span == 0 || span > STAGING_BYTES || span > useful_bytes.saturating_mul(8) {
                return Ok(false);
            }
            let dev = device(src_idx).unwrap();
            let dev_addr = pins[src_idx].device_address(dev, min_off);
            let backing = pins[src_idx].backing_id();
            let runs = raw_runs
                .into_iter()
                .map(|(src_start, dst_addr, src_stride, dst_stride, row_bytes, num_rows)| D2hRun {
                    src_rel: src_start - min_off,
                    dst_addr,
                    src_stride,
                    dst_stride,
                    row_bytes,
                    num_rows,
                })
                .collect();
            by_gpu
                .entry(dev.ordinal())
                .or_insert_with(|| (dev, Vec::new()))
                .1
                .push(D2hGroup { backing, dev_addr, span, runs });
        }
        let mut lanes: Vec<(crate::memory::backends::device::Wave, Vec<D2hGroup>)> = Vec::with_capacity(by_gpu.len());
        for (_, (gpu, mut groups)) in by_gpu {
            groups.sort_unstable_by_key(|group| (group.backing, group.dev_addr));
            lanes.push((gpu.wave(STAGING_BYTES)?, groups));
        }
        let run_lane = |mut wave: crate::memory::backends::device::Wave, groups: Vec<D2hGroup>| -> Result<()> {
            let mut ops: Vec<Copy> = Vec::new();
            let mut last_backing: usize = 0;
            let mut pending: Vec<(usize, Vec<D2hRun>)> = Vec::new();
            let mut used = 0usize;
            let flush = |wave: &mut crate::memory::backends::device::Wave,
                         ops: &mut Vec<Copy>,
                         pending: &mut Vec<(usize, Vec<D2hRun>)>,
                         used: &mut usize| -> Result<()> {
                if !ops.is_empty() {
                    wave.execute(ops)?;
                    ops.clear();
                }
                let stg_base = wave.staging().as_ptr();
                for (stg_off, runs) in pending.drain(..) {
                    for run in runs {
                        let src_ptr = unsafe { stg_base.add(stg_off + run.src_rel) };
                        let dst_ptr = run.dst_addr as *mut u8;
                        for row in 0..run.num_rows {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    src_ptr.add(row * run.src_stride),
                                    dst_ptr.add(row * run.dst_stride),
                                    run.row_bytes,
                                );
                            }
                        }
                    }
                }
                *used = 0;
                Ok(())
            };
            for group in groups {
                if used + group.span > STAGING_BYTES {
                    flush(&mut wave, &mut ops, &mut pending, &mut used)?;
                }
                let stg_off = used;
                let merged = if let Some(Copy::Download { source, staging, bytes }) = ops.last_mut() {
                    if last_backing == group.backing
                        && source.checked_add(*bytes as u64) == Some(group.dev_addr)
                        && staging.checked_add(*bytes) == Some(stg_off)
                    {
                        *bytes += group.span;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !merged {
                    ops.push(Copy::Download {
                        source: group.dev_addr,
                        staging: stg_off,
                        bytes: group.span,
                    });
                    last_backing = group.backing;
                }
                pending.push((stg_off, group.runs));
                used += group.span;
            }
            flush(&mut wave, &mut ops, &mut pending, &mut used)?;
            Ok(())
        };
        if lanes.len() <= 1 {
            for (wave, groups) in lanes {
                run_lane(wave, groups)?;
            }
            return Ok(true);
        }
        let results: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = lanes
                .into_iter()
                .map(|(wave, groups)| scope.spawn(move || run_lane(wave, groups)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err(DataFlowError::Quarantined("strided staged D2H worker panicked".into()))))
                .collect()
        });
        let mut first_error: Option<DataFlowError> = None;
        for res in results {
            if let Err(err) = res {
                if first_error.is_none() || matches!(err, DataFlowError::Quarantined(_)) {
                    first_error = Some(err);
                }
            }
        }
        if let Some(err) = first_error {
            return Err(err);
        }
        return Ok(true);
    }
    struct H2dRun {
        src_addr: usize,
        dst_rel: usize,
        src_stride: usize,
        dst_stride: usize,
        row_bytes: usize,
        num_rows: usize,
    }
    struct H2dGroup {
        backing: usize,
        dev_addr: u64,
        span: usize,
        runs: Vec<H2dRun>,
    }
    let mut grouped: HashMap<(usize, usize), (usize, usize, Vec<(usize, usize, usize, usize, usize, usize)>), ahash::RandomState> =
        HashMap::with_hasher(ahash::RandomState::new());
    for (sources, targets) in bindings {
        for run in strided_runs {
            if run.num_rows == 0 || run.row_bytes == 0 {
                continue;
            }
            let (src_idx, src_base_off) = sources[&run.source_id];
            let (dst_idx, dst_base_off) = targets[&run.target_id];
            let Some(dst_start) = dst_base_off.checked_add(run.dst_offset) else { return Ok(false); };
            let Some(last_row_off) = (run.num_rows - 1).checked_mul(run.dst_stride) else { return Ok(false); };
            let Some(dst_end) = dst_start.checked_add(last_row_off).and_then(|off| off.checked_add(run.row_bytes)) else {
                return Ok(false);
            };
            if dst_end > pins[dst_idx].key.bytes() {
                return Ok(false);
            }
            let Some(src_addr) = host_bases[src_idx]
                .and_then(|base| base.checked_add(src_base_off))
                .and_then(|base| base.checked_add(run.src_offset))
            else {
                return Ok(false);
            };
            let entry = grouped
                .entry((dst_idx, dst_base_off))
                .or_insert_with(|| (dst_start, dst_end, Vec::new()));
            entry.0 = entry.0.min(dst_start);
            entry.1 = entry.1.max(dst_end);
            entry.2.push((src_addr, dst_start, run.src_stride, run.dst_stride, run.row_bytes, run.num_rows));
        }
    }
    let mut by_gpu: BTreeMap<u32, (&crate::memory::backends::device::Device, Vec<H2dGroup>)> = BTreeMap::new();
    for ((dst_idx, _), (min_off, max_end, raw_runs)) in grouped {
        let span = max_end.saturating_sub(min_off);
        if span == 0 || span > STAGING_BYTES {
            return Ok(false);
        }
        let mut intervals: Vec<(usize, usize)> = Vec::new();
        for &(_, dst_start, _, dst_stride, row_bytes, num_rows) in &raw_runs {
            if num_rows == 1 || dst_stride == row_bytes {
                intervals.push((dst_start, dst_start + num_rows * row_bytes));
            } else {
                intervals.reserve(num_rows);
                for row in 0..num_rows {
                    let start = dst_start + row * dst_stride;
                    intervals.push((start, start + row_bytes));
                }
            }
        }
        intervals.sort_unstable();
        let mut cursor = min_off;
        for (start, end) in intervals {
            if start != cursor {
                return Ok(false);
            }
            cursor = end;
        }
        if cursor != max_end {
            return Ok(false);
        }
        let dev = device(dst_idx).unwrap();
        let dev_addr = pins[dst_idx].device_address(dev, min_off);
        let backing = pins[dst_idx].backing_id();
        let runs = raw_runs
            .into_iter()
            .map(|(src_addr, dst_start, src_stride, dst_stride, row_bytes, num_rows)| H2dRun {
                src_addr,
                dst_rel: dst_start - min_off,
                src_stride,
                dst_stride,
                row_bytes,
                num_rows,
            })
            .collect();
        by_gpu
            .entry(dev.ordinal())
            .or_insert_with(|| (dev, Vec::new()))
            .1
            .push(H2dGroup { backing, dev_addr, span, runs });
    }
    let mut lanes: Vec<(crate::memory::backends::device::Wave, Vec<H2dGroup>)> = Vec::with_capacity(by_gpu.len());
    for (_, (gpu, mut groups)) in by_gpu {
        groups.sort_unstable_by_key(|group| (group.backing, group.dev_addr));
        lanes.push((gpu.wave(STAGING_BYTES)?, groups));
    }
    let run_lane = |mut wave: crate::memory::backends::device::Wave, groups: Vec<H2dGroup>| -> Result<()> {
        let mut ops: Vec<Copy> = Vec::new();
        let mut last_backing: usize = 0;
        let mut used = 0usize;
        for group in groups {
            if used + group.span > STAGING_BYTES {
                if !ops.is_empty() {
                    wave.execute(&ops)?;
                    ops.clear();
                }
                used = 0;
            }
            let stg_off = used;
            let stg_base = wave.staging().as_mut_ptr();
            for run in group.runs {
                let src_ptr = run.src_addr as *const u8;
                let dst_ptr = unsafe { stg_base.add(stg_off + run.dst_rel) };
                for row in 0..run.num_rows {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_ptr.add(row * run.src_stride),
                            dst_ptr.add(row * run.dst_stride),
                            run.row_bytes,
                        );
                    }
                }
            }
            let merged = if let Some(Copy::Upload { target, staging, bytes }) = ops.last_mut() {
                if last_backing == group.backing
                    && target.checked_add(*bytes as u64) == Some(group.dev_addr)
                    && staging.checked_add(*bytes) == Some(stg_off)
                {
                    *bytes += group.span;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !merged {
                ops.push(Copy::Upload {
                    target: group.dev_addr,
                    staging: stg_off,
                    bytes: group.span,
                });
                last_backing = group.backing;
            }
            used += group.span;
        }
        if !ops.is_empty() {
            wave.execute(&ops)?;
        }
        Ok(())
    };
    if lanes.len() <= 1 {
        for (wave, groups) in lanes {
            run_lane(wave, groups)?;
        }
        return Ok(true);
    }
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let handles: Vec<_> = lanes
            .into_iter()
            .map(|(wave, groups)| scope.spawn(move || run_lane(wave, groups)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err(DataFlowError::Quarantined("strided staged H2D worker panicked".into()))))
            .collect()
    });
    let mut first_error: Option<DataFlowError> = None;
    for res in results {
        if let Err(err) = res {
            if first_error.is_none() || matches!(err, DataFlowError::Quarantined(_)) {
                first_error = Some(err);
            }
        }
    }
    if let Some(err) = first_error {
        return Err(err);
    }
    Ok(true)
}

fn execute_direct_dma_multi_gpu(
    by_gpu: BTreeMap<u32, (&crate::memory::backends::device::Device, Vec<Copy>)>,
) -> Result<usize> {
    let mut waves: Vec<(crate::memory::backends::device::Wave, Vec<Copy>)> =
        Vec::with_capacity(by_gpu.len());
    let mut total_ops = 0usize;
    for (_, (gpu, ops)) in by_gpu {
        if !ops.is_empty() {
            total_ops += ops.len();
            waves.push((gpu.wave(0)?, ops));
        }
    }
    if waves.len() <= 1 {
        for (mut wave, ops) in waves {
            wave.execute(&ops)?;
        }
        return Ok(total_ops);
    }
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let handles: Vec<_> = waves
            .into_iter()
            .map(|(mut wave, ops)| scope.spawn(move || wave.execute(&ops)))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(DataFlowError::Quarantined("direct DMA multi-GPU worker panicked".into())))
            })
            .collect()
    });
    let mut first_error: Option<DataFlowError> = None;
    for res in results {
        if let Err(err) = res {
            let replace = first_error.is_none() || matches!(err, DataFlowError::Quarantined(_));
            if replace {
                first_error = Some(err);
            }
        }
    }
    if let Some(err) = first_error {
        return Err(err);
    }
    Ok(total_ops)
}

impl MemoryPools {
    pub fn transform_batch(&self, plan: &BoundPlan, pages: &[LayoutPage]) -> Completion {
        let packed: Vec<PackedLayoutPage> = pages
            .iter()
            .map(|page| PackedLayoutPage {
                sources: page
                    .sources
                    .iter()
                    .map(|(id, alloc)| (id.clone(), LayoutSpan { allocation: alloc.clone(), offset: 0, bytes: alloc.bytes }))
                    .collect(),
                targets: page
                    .targets
                    .iter()
                    .map(|(id, alloc)| (id.clone(), LayoutSpan { allocation: alloc.clone(), offset: 0, bytes: alloc.bytes }))
                    .collect(),
            })
            .collect();
        self.transform_packed_batch(plan, &packed)
    }

    /// Execute a compiled `PackedTransformPlan` (multi-field packed container
    /// merge/split/reshard/same-topology fast path) directly across physical
    /// `Allocation` handles (across packed state slots on Host,
    /// File, or Device). Acquires all pins atomically via `IoGuard` before any
    /// byte copy and enforces exact container bounds.
    pub fn transform_packed_state_batch(
        &self,
        plan: &crate::core::memory::PackedTransformPlan,
        pages: &[(BTreeMap<u32, Allocation>, BTreeMap<u32, Allocation>)],
    ) -> Completion {
        let prepared = (|| -> Result<_> {
            if pages.is_empty() || pages.len() > 256 {
                return Err(DataFlowError::Invalid("packed state physical batch bound".into()));
            }
            let mut requests: Vec<(Allocation, Access)> = Vec::new();
            let mut request_index: HashMap<(Location, u32, u64, bool), usize> = HashMap::new();
            let mut bindings: Vec<(BTreeMap<u32, usize>, BTreeMap<u32, usize>)> = Vec::with_capacity(pages.len());
            for (sources, targets) in pages {
                let mut src_map = BTreeMap::new();
                let mut dst_map = BTreeMap::new();
                for run in &plan.runs {
                    let src_alloc = sources
                        .get(&run.src_rank)
                        .ok_or_else(|| DataFlowError::Invalid("packed state missing source rank".into()))?;
                    let dst_alloc = targets
                        .get(&run.dst_rank)
                        .ok_or_else(|| DataFlowError::Invalid("packed state missing target rank".into()))?;
                    if run.src_offset.checked_add(run.bytes).is_none_or(|end| end > src_alloc.bytes)
                        || run.dst_offset.checked_add(run.bytes).is_none_or(|end| end > dst_alloc.bytes)
                    {
                        return Err(DataFlowError::Invalid("packed state run out of allocation bounds".into()));
                    }
                    let skey = (src_alloc.location.clone(), src_alloc.slot, src_alloc.generation, false);
                    let sidx = *request_index.entry(skey).or_insert_with(|| {
                        let idx = requests.len();
                        requests.push((src_alloc.clone(), Access::Read));
                        idx
                    });
                    src_map.insert(run.src_rank, sidx);
                    let dkey = (dst_alloc.location.clone(), dst_alloc.slot, dst_alloc.generation, true);
                    let didx = *request_index.entry(dkey).or_insert_with(|| {
                        let idx = requests.len();
                        requests.push((dst_alloc.clone(), Access::Write));
                        idx
                    });
                    dst_map.insert(run.dst_rank, didx);
                }
                bindings.push((src_map, dst_map));
            }
            let pins = self.pin_many(&requests)?;
            for pin in &pins {
                pin.check(0, 0)?;
                if pin.group.physical.storage.device_io().is_none() {
                    pin.byte_storage()?;
                }
            }
            Ok((pins, bindings))
        })();
        let (pins, bindings) = match prepared {
            Ok(value) => value,
            Err(error) => return failed(error),
        };
        let io = IoGuard::new(pins);
        let result = (|| -> Result<()> {
            let pins = io.pins();
            let host_bases: Vec<Option<usize>> = pins.iter().map(direct_host_base).collect::<Result<Vec<_>>>()?;
            let all_mapped_host = host_bases.iter().all(Option::is_some);
            if all_mapped_host {
                for (src_map, dst_map) in &bindings {
                    for run in &plan.runs {
                        let src_ptr = (host_bases[src_map[&run.src_rank]].unwrap() + run.src_offset) as *const u8;
                        let dst_ptr = (host_bases[dst_map[&run.dst_rank]].unwrap() + run.dst_offset) as *mut u8;
                        unsafe {
                            std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, run.bytes);
                        }
                    }
                }
                return Ok(());
            }
            let device = |index: usize| pins[index].group.physical.storage.device_io();
            let gpu_ordinals: BTreeSet<u32> = pins
                .iter()
                .filter_map(|pin| pin.group.physical.storage.device_io().map(|d| d.ordinal()))
                .collect();
            if !gpu_ordinals.is_empty() {
                if pins.iter().enumerate().all(|(idx, pin)| pin.group.physical.storage.device_io().is_some() || host_bases[idx].is_some()) {
                    if let Some((pinned_bases_by_gpu, reg_pins)) = direct_pinned_host_bases_per_gpu(pins, &gpu_ordinals)? {
                        let mut by_gpu: BTreeMap<u32, (&crate::memory::backends::device::Device, Vec<Copy>)> = BTreeMap::new();
                        for (src_map, dst_map) in &bindings {
                            for run in &plan.runs {
                                let src_idx = src_map[&run.src_rank];
                                let dst_idx = dst_map[&run.dst_rank];
                                match (device(src_idx), device(dst_idx)) {
                                    (Some(src), None) => {
                                        let ord = src.ordinal();
                                        by_gpu.entry(ord).or_insert_with(|| (src, Vec::new())).1.push(Copy::DirectDownload {
                                            source: pins[src_idx].device_address(src, run.src_offset),
                                            host: pinned_bases_by_gpu[&ord][dst_idx].unwrap() + run.dst_offset,
                                            bytes: run.bytes,
                                        });
                                    }
                                    (None, Some(dst)) => {
                                        let ord = dst.ordinal();
                                        by_gpu.entry(ord).or_insert_with(|| (dst, Vec::new())).1.push(Copy::DirectUpload {
                                            target: pins[dst_idx].device_address(dst, run.dst_offset),
                                            host: pinned_bases_by_gpu[&ord][src_idx].unwrap() + run.src_offset,
                                            bytes: run.bytes,
                                        });
                                    }
                                    (Some(src), Some(dst)) if src.ordinal() == dst.ordinal() => {
                                        by_gpu.entry(dst.ordinal()).or_insert_with(|| (dst, Vec::new())).1.push(Copy::Device {
                                            source: pins[src_idx].device_address(src, run.src_offset),
                                            target: pins[dst_idx].device_address(dst, run.dst_offset),
                                            bytes: run.bytes,
                                        });
                                    }
                                    (Some(src), Some(dst)) => {
                                        by_gpu.entry(dst.ordinal()).or_insert_with(|| (dst, Vec::new())).1.push(Copy::Peer {
                                            source: pins[src_idx].device_address(src, run.src_offset),
                                            source_context: src.context_handle() as usize,
                                            target: pins[dst_idx].device_address(dst, run.dst_offset),
                                            bytes: run.bytes,
                                        });
                                    }
                                    (None, None) => unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            (host_bases[src_idx].unwrap() + run.src_offset) as *const u8,
                                            (host_bases[dst_idx].unwrap() + run.dst_offset) as *mut u8,
                                            run.bytes,
                                        );
                                    },
                                }
                            }
                        }
                        if let Err(error) = execute_direct_dma_multi_gpu(by_gpu) {
                            if matches!(error, DataFlowError::Quarantined(_)) {
                                for pin in &reg_pins { pin.quarantine(); }
                            }
                            return Err(error);
                        }
                        return Ok(());
                    }
                }
            }
            let mut staging = Vec::new();
            let mut waves: BTreeMap<u32, (crate::memory::backends::device::Wave, Vec<Copy>, Vec<(usize, usize, usize, usize)>, usize)> = BTreeMap::new();
            for (src_map, dst_map) in &bindings {
                for run in &plan.runs {
                    let src_idx = src_map[&run.src_rank];
                    let dst_idx = dst_map[&run.dst_rank];
                    let mut offset = 0;
                    while offset < run.bytes {
                        if let Some(gpu) = device(dst_idx).or_else(|| device(src_idx)) {
                            let entry = match waves.entry(gpu.ordinal()) {
                                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                                std::collections::btree_map::Entry::Vacant(v) => v.insert((gpu.wave(STAGING_BYTES)?, Vec::new(), Vec::new(), 0)),
                            };
                            if entry.1.len() >= 256 || entry.3 == STAGING_BYTES {
                                entry.0.execute(&entry.1)?;
                                entry.1.clear();
                                for (target, at, start, len) in entry.2.drain(..) {
                                    pins[target].write_range(at, &entry.0.staging()[start..start + len])?;
                                }
                                entry.3 = 0;
                            }
                            let len = if device(src_idx).is_some() && device(dst_idx).is_some() {
                                run.bytes - offset
                            } else {
                                (run.bytes - offset).min(STAGING_BYTES - entry.3)
                            };
                            let start = entry.3;
                            match (device(src_idx), device(dst_idx)) {
                                (Some(src), None) => {
                                    let address = pins[src_idx].device_address(src, run.src_offset + offset);
                                    entry.1.push(Copy::Download { source: address, staging: start, bytes: len });
                                    entry.2.push((dst_idx, run.dst_offset + offset, start, len));
                                    entry.3 += len;
                                }
                                (None, Some(dst)) => {
                                    pins[src_idx].read_range(run.src_offset + offset, &mut entry.0.staging()[start..start + len])?;
                                    entry.1.push(Copy::Upload { target: pins[dst_idx].device_address(dst, run.dst_offset + offset), staging: start, bytes: len });
                                    entry.3 += len;
                                }
                                (Some(src), Some(dst)) if src.ordinal() == dst.ordinal() => {
                                    entry.1.push(Copy::Device {
                                        source: pins[src_idx].device_address(src, run.src_offset + offset),
                                        target: pins[dst_idx].device_address(dst, run.dst_offset + offset),
                                        bytes: len,
                                    });
                                }
                                (Some(src), Some(dst)) => {
                                    entry.1.push(Copy::Peer {
                                        source: pins[src_idx].device_address(src, run.src_offset + offset),
                                        source_context: src.context_handle() as usize,
                                        target: pins[dst_idx].device_address(dst, run.dst_offset + offset),
                                        bytes: len,
                                    });
                                }
                                (None, None) => unreachable!(),
                            }
                            offset += len;
                        } else {
                            let len = (run.bytes - offset).min(STAGING_BYTES);
                            if staging.len() < len {
                                staging.resize(len, 0);
                            }
                            pins[src_idx].read_range(run.src_offset + offset, &mut staging[..len])?;
                            pins[dst_idx].write_range(run.dst_offset + offset, &staging[..len])?;
                            offset += len;
                        }
                    }
                }
            }
            for (_, (mut wave, operations, downloads, _)) in waves {
                if !operations.is_empty() {
                    wave.execute(&operations)?;
                }
                for (target, at, start, len) in downloads {
                    pins[target].write_range(at, &wave.staging()[start..start + len])?;
                }
            }
            let mut flushed = BTreeSet::new();
            for pin in pins {
                if pin.access == Access::Write
                    && pin.group.physical.storage.device_io().is_none()
                    && flushed.insert(Arc::as_ptr(&pin.group.physical) as usize)
                {
                    pin.flush()?;
                }
            }
            Ok(())
        })();
        io.finish(completion(result))
    }

    pub fn transform_packed_batch(&self, plan: &BoundPlan, pages: &[PackedLayoutPage]) -> Completion {
        let prepared = (|| -> Result<_> {
            plan.validate_batch_size(pages.len()).map_err(|error| DataFlowError::Invalid(error.to_string()))?;
            if pages.is_empty() || pages.len() > crate::global_param::limits::REMOTE_SOURCE_MAX_PAGES {
                return Err(DataFlowError::Invalid("layout physical batch bound".into()));
            }
            let source_extents = plan.source_extents();
            let target_extents = plan.target_extents();
            let mut requests: Vec<(Allocation, Access)> = Vec::with_capacity(pages.len().saturating_mul(source_extents.len()) + 1);
            let mut request_index: ahash::AHashMap<(Location, u32, u64, bool), usize> = ahash::AHashMap::with_capacity(pages.len().saturating_mul(source_extents.len()) + 1);
            let mut bindings: Vec<(BTreeMap<String, (usize, usize)>, BTreeMap<String, (usize, usize)>)> = Vec::with_capacity(pages.len());
            let mut total = 0usize;
            for page in pages {
                let mut bind = (BTreeMap::new(), BTreeMap::new());
                for (extent, spans, indices, access) in [
                    (&source_extents, &page.sources, &mut bind.0, Access::Read),
                    (&target_extents, &page.targets, &mut bind.1, Access::Write),
                ] {
                    if extent.len() != spans.len() {
                        return Err(DataFlowError::Invalid("layout binding coverage".into()));
                    }
                    for (id, bytes) in extent {
                        let span = spans
                            .get(id)
                            .filter(|span| span.bytes == *bytes && span.offset.checked_add(span.bytes).is_some_and(|end| end <= span.allocation.bytes))
                            .ok_or_else(|| DataFlowError::Invalid("layout binding extent".into()))?;
                        let key = (span.allocation.location.clone(), span.allocation.slot, span.allocation.generation, access == Access::Write);
                        let pin_idx = match request_index.get(&key) {
                            Some(&idx) => idx,
                            None => {
                                let idx = requests.len();
                                requests.push((span.allocation.clone(), access));
                                request_index.insert(key, idx);
                                idx
                            }
                        };
                        indices.insert(id.clone(), (pin_idx, span.offset));
                        total = total
                            .checked_add(*bytes)
                            .filter(|count| *count <= 4 * 1024 * 1024 * 1024)
                            .ok_or_else(|| DataFlowError::Exhausted("layout physical byte budget".into()))?;
                    }
                }
                bindings.push(bind);
            }
            let pins = self.pin_many(&requests)?;
            for pin in &pins {
                pin.check(0, 0)?;
                if pin.group.physical.storage.device_io().is_none() {
                    pin.byte_storage()?;
                }
            }
            Ok((pins, bindings))
        })();
        let (pins, bindings) = match prepared {
            Ok(value) => value,
            Err(error) => return failed(error),
        };
        let io = IoGuard::new(pins);
        let result = (|| -> Result<()> {
            let pins = io.pins();
            let device = |index: usize| pins[index].group.physical.storage.device_io();
            let strided_runs = plan.strided_copies();
            let host_bases: Vec<Option<usize>> = pins.iter().map(direct_host_base).collect::<Result<Vec<_>>>()?;

            // Fast Path A: All participants are on Device(s) and GPU strided kernel is available.
            let all_device = pins.iter().all(|pin| pin.group.physical.storage.device_io().is_some());
            if all_device {
                let mut by_target_gpu: BTreeMap<u32, (&crate::memory::backends::device::Device, Vec<StridedDescriptor>)> = BTreeMap::new();
                let mut peer_ok = true;
                for (sources, targets) in &bindings {
                    for run in strided_runs {
                        let (src_idx, src_base_off) = sources[&run.source_id];
                        let (dst_idx, dst_base_off) = targets[&run.target_id];
                        let src_dev = device(src_idx).unwrap();
                        let dst_dev = device(dst_idx).unwrap();
                        if !dst_dev.strided_kernel_available() || !dst_dev.ensure_peer_access(src_dev) {
                            peer_ok = false;
                            break;
                        }
                        let src_addr = pins[src_idx].device_address(src_dev, src_base_off + run.src_offset);
                        let dst_addr = pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset);
                        by_target_gpu
                            .entry(dst_dev.ordinal())
                            .or_insert_with(|| (dst_dev, Vec::new()))
                            .1
                            .push(StridedDescriptor {
                                src: src_addr,
                                dst: dst_addr,
                                src_stride: run.src_stride,
                                dst_stride: run.dst_stride,
                                row_bytes: run.row_bytes,
                                num_rows: run.num_rows,
                            });
                    }
                    if !peer_ok {
                        break;
                    }
                }
                if peer_ok {
                    if execute_strided_multi_gpu(&by_target_gpu)? {
                        return Ok(());
                    }
                }
            }

            // Fast Path B: Pure mapped Host->Host with coalesced 2D runs.
            let all_mapped_host = host_bases.iter().all(Option::is_some);
            if all_mapped_host {
                for (sources, targets) in &bindings {
                    for run in strided_runs {
                        let (src_idx, src_base_off) = sources[&run.source_id];
                        let (dst_idx, dst_base_off) = targets[&run.target_id];
                        let src_ptr = (host_bases[src_idx].unwrap() + src_base_off + run.src_offset) as *const u8;
                        let dst_ptr = (host_bases[dst_idx].unwrap() + dst_base_off + run.dst_offset) as *mut u8;
                        for row in 0..run.num_rows {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    src_ptr.add(row * run.src_stride),
                                    dst_ptr.add(row * run.dst_stride),
                                    run.row_bytes,
                                );
                            }
                        }
                    }
                }
                return Ok(());
            }

            // Fast Path C: Device <-> Mapped Host using GPU strided pack/unpack via mapped pinned wave.
            let any_device = pins.iter().any(|pin| pin.group.physical.storage.device_io().is_some());
            let all_device_or_mapped_host = pins.iter().enumerate().all(|(idx, pin)| pin.group.physical.storage.device_io().is_some() || host_bases[idx].is_some());
            if any_device && all_device_or_mapped_host {
                let first_dev = pins.iter().find_map(|pin| pin.group.physical.storage.device_io()).unwrap();
                let gpu_ordinals: BTreeSet<u32> = pins
                    .iter()
                    .filter_map(|pin| pin.group.physical.storage.device_io().map(|d| d.ordinal()))
                    .collect();
                // Fast Path C1: Contiguous Device <-> CUDA-pinned Host via direct hardware
                // Copy Engine DMA (zero 4 MiB bounce buffer, zero SM contention, 1 fence/GPU).
                let all_contiguous = strided_runs.iter().all(|run| {
                    run.num_rows == 1 || (run.src_stride == run.row_bytes && run.dst_stride == run.row_bytes)
                });
                if all_contiguous {
                    if let Some((pinned_bases_by_gpu, reg_pins)) = direct_pinned_host_bases_per_gpu(pins, &gpu_ordinals)? {
                        let diag_started = crate::util::ttft_diagnostics_enabled().then(std::time::Instant::now);
                        let mut by_gpu: BTreeMap<u32, (&crate::memory::backends::device::Device, Vec<Copy>)> = BTreeMap::new();
                        let mut total_bytes = 0usize;
                        for (sources, targets) in &bindings {
                            for run in strided_runs {
                                let (src_idx, src_base_off) = sources[&run.source_id];
                                let (dst_idx, dst_base_off) = targets[&run.target_id];
                                let bytes = run.row_bytes * run.num_rows;
                                total_bytes = total_bytes.saturating_add(bytes);
                                match (device(src_idx), device(dst_idx)) {
                                    (Some(src_dev), None) => {
                                        let ord = src_dev.ordinal();
                                        by_gpu.entry(ord).or_insert_with(|| (src_dev, Vec::new())).1.push(Copy::DirectDownload {
                                            source: pins[src_idx].device_address(src_dev, src_base_off + run.src_offset),
                                            host: pinned_bases_by_gpu[&ord][dst_idx].unwrap() + dst_base_off + run.dst_offset,
                                            bytes,
                                        });
                                    }
                                    (None, Some(dst_dev)) => {
                                        let ord = dst_dev.ordinal();
                                        by_gpu.entry(ord).or_insert_with(|| (dst_dev, Vec::new())).1.push(Copy::DirectUpload {
                                            target: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset),
                                            host: pinned_bases_by_gpu[&ord][src_idx].unwrap() + src_base_off + run.src_offset,
                                            bytes,
                                        });
                                    }
                                    (Some(src_dev), Some(dst_dev)) if src_dev.ordinal() == dst_dev.ordinal() || dst_dev.ensure_peer_access(src_dev) => {
                                        by_gpu.entry(dst_dev.ordinal()).or_insert_with(|| (dst_dev, Vec::new())).1.push(Copy::Device {
                                            source: pins[src_idx].device_address(src_dev, src_base_off + run.src_offset),
                                            target: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset),
                                            bytes,
                                        });
                                    }
                                    (Some(src_dev), Some(dst_dev)) => {
                                        by_gpu.entry(dst_dev.ordinal()).or_insert_with(|| (dst_dev, Vec::new())).1.push(Copy::Peer {
                                            source: pins[src_idx].device_address(src_dev, src_base_off + run.src_offset),
                                            source_context: src_dev.context_handle() as usize,
                                            target: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset),
                                            bytes,
                                        });
                                    }
                                    (None, None) => unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            (host_bases[src_idx].unwrap() + src_base_off + run.src_offset) as *const u8,
                                            (host_bases[dst_idx].unwrap() + dst_base_off + run.dst_offset) as *mut u8,
                                            bytes,
                                        );
                                    },
                                }
                            }
                        }
                        let total_ops = match execute_direct_dma_multi_gpu(by_gpu) {
                            Ok(ops) => ops,
                            Err(error) => {
                                if matches!(error, DataFlowError::Quarantined(_)) {
                                    for pin in &reg_pins { pin.quarantine(); }
                                }
                                return Err(error);
                            }
                        };
                        if let Some(started) = diag_started {
                            if total_bytes >= 16 * 1024 * 1024 {
                                eprintln!(
                                    "[ttft.v2.layout.direct_dma] ops={} bytes={} elapsed_ms={:.3}",
                                    total_ops, total_bytes, started.elapsed().as_secs_f64() * 1000.0
                                );
                            }
                        }
                        return Ok(());
                    }
                }
                // Fast Path C2: Strided Device <-> DEVICEMAP Host directly via GPU strided
                // kernel (zero 4 MiB bounce buffer, zero CPU memcpy).
                let all_strided_kernel = pins
                    .iter()
                    .filter_map(|pin| pin.group.physical.storage.device_io())
                    .all(|dev| dev.strided_kernel_available());
                if !all_contiguous && all_strided_kernel {
                    if let Some((host_dev_ptrs_by_gpu, reg_pins)) = direct_mapped_host_dev_ptrs_per_gpu(pins, &gpu_ordinals)? {
                        let mut by_gpu: BTreeMap<u32, (&crate::memory::backends::device::Device, Vec<StridedDescriptor>)> = BTreeMap::new();
                        let mut peer_fallback: Vec<(&crate::memory::backends::device::Device, Vec<Copy>)> = Vec::new();
                        for (sources, targets) in &bindings {
                            for run in strided_runs {
                                let (src_idx, src_base_off) = sources[&run.source_id];
                                let (dst_idx, dst_base_off) = targets[&run.target_id];
                                match (device(src_idx), device(dst_idx)) {
                                    (Some(src_dev), None) => {
                                        let ord = src_dev.ordinal();
                                        by_gpu.entry(ord).or_insert_with(|| (src_dev, Vec::new())).1.push(StridedDescriptor {
                                            src: pins[src_idx].device_address(src_dev, src_base_off + run.src_offset),
                                            dst: host_dev_ptrs_by_gpu[&ord][dst_idx].unwrap() + (dst_base_off + run.dst_offset) as u64,
                                            src_stride: run.src_stride,
                                            dst_stride: run.dst_stride,
                                            row_bytes: run.row_bytes,
                                            num_rows: run.num_rows,
                                        });
                                    }
                                    (None, Some(dst_dev)) => {
                                        let ord = dst_dev.ordinal();
                                        by_gpu.entry(ord).or_insert_with(|| (dst_dev, Vec::new())).1.push(StridedDescriptor {
                                            src: host_dev_ptrs_by_gpu[&ord][src_idx].unwrap() + (src_base_off + run.src_offset) as u64,
                                            dst: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset),
                                            src_stride: run.src_stride,
                                            dst_stride: run.dst_stride,
                                            row_bytes: run.row_bytes,
                                            num_rows: run.num_rows,
                                        });
                                    }
                                    (Some(src_dev), Some(dst_dev)) if dst_dev.ensure_peer_access(src_dev) => {
                                        by_gpu.entry(dst_dev.ordinal()).or_insert_with(|| (dst_dev, Vec::new())).1.push(StridedDescriptor {
                                            src: pins[src_idx].device_address(src_dev, src_base_off + run.src_offset),
                                            dst: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset),
                                            src_stride: run.src_stride,
                                            dst_stride: run.dst_stride,
                                            row_bytes: run.row_bytes,
                                            num_rows: run.num_rows,
                                        });
                                    }
                                    (Some(src_dev), Some(dst_dev)) => {
                                        let mut ops = Vec::with_capacity(run.num_rows);
                                        for row in 0..run.num_rows {
                                            ops.push(Copy::Peer {
                                                source: pins[src_idx].device_address(src_dev, src_base_off + run.src_offset + row * run.src_stride),
                                                source_context: src_dev.context_handle() as usize,
                                                target: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset + row * run.dst_stride),
                                                bytes: run.row_bytes,
                                            });
                                        }
                                        peer_fallback.push((dst_dev, ops));
                                    }
                                    (None, None) => {
                                        let src_ptr = (host_bases[src_idx].unwrap() + src_base_off + run.src_offset) as *const u8;
                                        let dst_ptr = (host_bases[dst_idx].unwrap() + dst_base_off + run.dst_offset) as *mut u8;
                                        for row in 0..run.num_rows {
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(
                                                    src_ptr.add(row * run.src_stride),
                                                    dst_ptr.add(row * run.dst_stride),
                                                    run.row_bytes,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let all_ok = match execute_strided_multi_gpu(&by_gpu) {
                            Ok(ok) => ok,
                            Err(error) => {
                                if matches!(error, DataFlowError::Quarantined(_)) {
                                    for pin in &reg_pins { pin.quarantine(); }
                                }
                                return Err(error);
                            }
                        };
                        if all_ok {
                            for (dst_dev, ops) in &peer_fallback {
                                if let Err(error) = dst_dev.execute_peer_copies(ops) {
                                    if matches!(error, DataFlowError::Quarantined(_)) {
                                        for pin in &reg_pins { pin.quarantine(); }
                                    }
                                    return Err(error);
                                }
                            }
                            return Ok(());
                        }
                    }
                }
                if first_dev.strided_kernel_available() {
                    const DESC_REGION: usize = 64 * 1024;
                    let desc_size = std::mem::size_of::<StridedDescriptor>();
                    let max_descs = DESC_REGION / desc_size;
                    let payload_cap = STAGING_BYTES - DESC_REGION;
                    let mut waves: BTreeMap<u32, (&crate::memory::backends::device::Device, crate::memory::backends::device::Wave, u64, Vec<StridedDescriptor>, Vec<(usize, usize, usize, usize)>, usize)> = BTreeMap::new();
                    let flush_entry = |gpu: &crate::memory::backends::device::Device,
                                       wave: &mut crate::memory::backends::device::Wave,
                                       dev_base: u64,
                                       descs: &mut Vec<StridedDescriptor>,
                                       downloads: &mut Vec<(usize, usize, usize, usize)>,
                                       used: &mut usize| -> Result<()> {
                        if !descs.is_empty() {
                            gpu.launch_strided_in_wave(wave, dev_base, descs)?;
                            descs.clear();
                        }
                        if !downloads.is_empty() {
                            let staging_ptr = wave.staging().as_ptr();
                            for (dst_addr, start, len, _) in downloads.drain(..) {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(staging_ptr.add(start), dst_addr as *mut u8, len);
                                }
                            }
                        }
                        *used = 0;
                        Ok(())
                    };
                    for (sources, targets) in &bindings {
                        for run in strided_runs {
                            let (src_idx, src_base_off) = sources[&run.source_id];
                            let (dst_idx, dst_base_off) = targets[&run.target_id];
                            match (device(src_idx), device(dst_idx)) {
                                (Some(src_dev), None) => {
                                    let entry = match waves.entry(src_dev.ordinal()) {
                                        std::collections::btree_map::Entry::Occupied(occ) => occ.into_mut(),
                                        std::collections::btree_map::Entry::Vacant(vac) => {
                                            let (wave, dev_ptr) = src_dev.checkout_strided_wave()?;
                                            vac.insert((src_dev, wave, dev_ptr, Vec::new(), Vec::new(), 0))
                                        }
                                    };
                                    let mut row_done = 0usize;
                                    while row_done < run.num_rows {
                                        let max_rows_fit = (payload_cap - entry.5) / run.row_bytes;
                                        if entry.3.len() >= max_descs || max_rows_fit == 0 {
                                            if entry.3.is_empty() && max_rows_fit == 0 {
                                                let mut off = 0;
                                                while off < run.row_bytes {
                                                    let chunk_len = (run.row_bytes - off).min(payload_cap);
                                                    let st = DESC_REGION;
                                                    entry.3.push(StridedDescriptor {
                                                        src: pins[src_idx].device_address(src_dev, src_base_off + run.src_offset + row_done * run.src_stride + off),
                                                        dst: entry.2 + st as u64,
                                                        src_stride: 0,
                                                        dst_stride: 0,
                                                        row_bytes: chunk_len,
                                                        num_rows: 1,
                                                    });
                                                    let host_dst = host_bases[dst_idx].unwrap() + dst_base_off + run.dst_offset + row_done * run.dst_stride + off;
                                                    entry.4.push((host_dst, st, chunk_len, 0));
                                                    entry.5 = chunk_len;
                                                    flush_entry(entry.0, &mut entry.1, entry.2, &mut entry.3, &mut entry.4, &mut entry.5)?;
                                                    off += chunk_len;
                                                }
                                                row_done += 1;
                                                continue;
                                            }
                                            flush_entry(entry.0, &mut entry.1, entry.2, &mut entry.3, &mut entry.4, &mut entry.5)?;
                                            continue;
                                        }
                                        let take = (run.num_rows - row_done).min(max_rows_fit);
                                        let st_off = DESC_REGION + entry.5;
                                        let src_addr = pins[src_idx].device_address(src_dev, src_base_off + run.src_offset + row_done * run.src_stride);
                                        entry.3.push(StridedDescriptor {
                                            src: src_addr,
                                            dst: entry.2 + st_off as u64,
                                            src_stride: run.src_stride,
                                            dst_stride: run.row_bytes,
                                            row_bytes: run.row_bytes,
                                            num_rows: take,
                                        });
                                        let host_base = host_bases[dst_idx].unwrap() + dst_base_off + run.dst_offset;
                                        if run.dst_stride == run.row_bytes || take == 1 {
                                            entry.4.push((host_base + row_done * run.dst_stride, st_off, take * run.row_bytes, 0));
                                        } else {
                                            for row_offset in 0..take {
                                                entry.4.push((host_base + (row_done + row_offset) * run.dst_stride, st_off + row_offset * run.row_bytes, run.row_bytes, 0));
                                            }
                                        }
                                        entry.5 += take * run.row_bytes;
                                        row_done += take;
                                    }
                                }
                                (None, Some(dst_dev)) => {
                                    let entry = match waves.entry(dst_dev.ordinal()) {
                                        std::collections::btree_map::Entry::Occupied(occ) => occ.into_mut(),
                                        std::collections::btree_map::Entry::Vacant(vac) => {
                                            let (wave, dev_ptr) = dst_dev.checkout_strided_wave()?;
                                            vac.insert((dst_dev, wave, dev_ptr, Vec::new(), Vec::new(), 0))
                                        }
                                    };
                                    let host_base = host_bases[src_idx].unwrap() + src_base_off + run.src_offset;
                                    let mut row_done = 0usize;
                                    while row_done < run.num_rows {
                                        let max_rows_fit = (payload_cap - entry.5) / run.row_bytes;
                                        if entry.3.len() >= max_descs || max_rows_fit == 0 {
                                            if entry.3.is_empty() && max_rows_fit == 0 {
                                                let mut off = 0;
                                                while off < run.row_bytes {
                                                    let chunk_len = (run.row_bytes - off).min(payload_cap);
                                                    let st = DESC_REGION;
                                                    unsafe {
                                                        std::ptr::copy_nonoverlapping(
                                                            (host_base + row_done * run.src_stride + off) as *const u8,
                                                            entry.1.staging().as_mut_ptr().add(st),
                                                            chunk_len,
                                                        );
                                                    }
                                                    entry.3.push(StridedDescriptor {
                                                        src: entry.2 + st as u64,
                                                        dst: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset + row_done * run.dst_stride + off),
                                                        src_stride: 0,
                                                        dst_stride: 0,
                                                        row_bytes: chunk_len,
                                                        num_rows: 1,
                                                    });
                                                    entry.5 = chunk_len;
                                                    flush_entry(entry.0, &mut entry.1, entry.2, &mut entry.3, &mut entry.4, &mut entry.5)?;
                                                    off += chunk_len;
                                                }
                                                row_done += 1;
                                                continue;
                                            }
                                            flush_entry(entry.0, &mut entry.1, entry.2, &mut entry.3, &mut entry.4, &mut entry.5)?;
                                            continue;
                                        }
                                        let take = (run.num_rows - row_done).min(max_rows_fit);
                                        let st_off = DESC_REGION + entry.5;
                                        let st_ptr = unsafe { entry.1.staging().as_mut_ptr().add(st_off) };
                                        if run.src_stride == run.row_bytes || take == 1 {
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(
                                                    (host_base + row_done * run.src_stride) as *const u8,
                                                    st_ptr,
                                                    take * run.row_bytes,
                                                );
                                            }
                                        } else {
                                            for row_offset in 0..take {
                                                unsafe {
                                                    std::ptr::copy_nonoverlapping(
                                                        (host_base + (row_done + row_offset) * run.src_stride) as *const u8,
                                                        st_ptr.add(row_offset * run.row_bytes),
                                                        run.row_bytes,
                                                    );
                                                }
                                            }
                                        }
                                        entry.3.push(StridedDescriptor {
                                            src: entry.2 + st_off as u64,
                                            dst: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset + row_done * run.dst_stride),
                                            src_stride: run.row_bytes,
                                            dst_stride: run.dst_stride,
                                            row_bytes: run.row_bytes,
                                            num_rows: take,
                                        });
                                        entry.5 += take * run.row_bytes;
                                        row_done += take;
                                    }
                                }
                                (Some(src_dev), Some(dst_dev)) => {
                                    if dst_dev.ensure_peer_access(src_dev) {
                                        let entry = match waves.entry(dst_dev.ordinal()) {
                                            std::collections::btree_map::Entry::Occupied(occ) => occ.into_mut(),
                                            std::collections::btree_map::Entry::Vacant(vac) => {
                                                let (wave, dev_ptr) = dst_dev.checkout_strided_wave()?;
                                                vac.insert((dst_dev, wave, dev_ptr, Vec::new(), Vec::new(), 0))
                                            }
                                        };
                                        if entry.3.len() >= max_descs {
                                            flush_entry(entry.0, &mut entry.1, entry.2, &mut entry.3, &mut entry.4, &mut entry.5)?;
                                        }
                                        entry.3.push(StridedDescriptor {
                                            src: pins[src_idx].device_address(src_dev, src_base_off + run.src_offset),
                                            dst: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset),
                                            src_stride: run.src_stride,
                                            dst_stride: run.dst_stride,
                                            row_bytes: run.row_bytes,
                                            num_rows: run.num_rows,
                                        });
                                    } else {
                                        let mut peer_ops = Vec::with_capacity(run.num_rows);
                                        for row in 0..run.num_rows {
                                            peer_ops.push(Copy::Peer {
                                                source: pins[src_idx].device_address(src_dev, src_base_off + run.src_offset + row * run.src_stride),
                                                source_context: src_dev.context_handle() as usize,
                                                target: pins[dst_idx].device_address(dst_dev, dst_base_off + run.dst_offset + row * run.dst_stride),
                                                bytes: run.row_bytes,
                                            });
                                        }
                                        dst_dev.execute_peer_copies(&peer_ops)?;
                                    }
                                }
                                (None, None) => {
                                    let src_ptr = (host_bases[src_idx].unwrap() + src_base_off + run.src_offset) as *const u8;
                                    let dst_ptr = (host_bases[dst_idx].unwrap() + dst_base_off + run.dst_offset) as *mut u8;
                                    for row in 0..run.num_rows {
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                src_ptr.add(row * run.src_stride),
                                                dst_ptr.add(row * run.dst_stride),
                                                run.row_bytes,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (_, (gpu, mut wave, dev_base, mut descs, mut downloads, mut used)) in waves {
                        flush_entry(gpu, &mut wave, dev_base, &mut descs, &mut downloads, &mut used)?;
                    }
                    return Ok(());
                }
                if !all_contiguous && try_strided_staged_host_transform(pins, &host_bases, &bindings, strided_runs)? {
                    return Ok(());
                }
            }

            let executor = pins.iter().find_map(|pin| pin.group.physical.storage.device_io());
            if let Some(executor) = executor {
                let multi_device = pins.iter().filter_map(|pin| pin.group.physical.storage.device_io()).any(|dev| dev.ordinal() != executor.ordinal());
                if multi_device {
                    let mut waves:BTreeMap<u32,(crate::memory::backends::device::Wave,Vec<Copy>,Vec<(usize,usize,usize,usize)>,usize)>=BTreeMap::new();
                    for (sources,targets) in &bindings {
                        plan.visit_byte_copies(|source,target,source_offset,target_offset,bytes|->Result<()> {
                            let (src_idx, src_base) = sources[source];
                            let (dst_idx, dst_base) = targets[target];
                            let source_offset = src_base + source_offset;
                            let target_offset = dst_base + target_offset;
                            let mut offset=0;
                            while offset<bytes {
                                if let Some(gpu)=device(dst_idx).or_else(||device(src_idx)) {
                                    let entry=match waves.entry(gpu.ordinal()) {
                                        std::collections::btree_map::Entry::Occupied(entry)=>entry.into_mut(),
                                        std::collections::btree_map::Entry::Vacant(entry)=>entry.insert((gpu.wave(STAGING_BYTES)?,Vec::new(),Vec::new(),0)),
                                    };
                                    if entry.1.len()>=256 || entry.3==STAGING_BYTES {
                                        entry.0.execute(&entry.1)?;entry.1.clear();
                                        for (target,at,start,len) in entry.2.drain(..) {pins[target].write_range(at,&entry.0.staging()[start..start+len])?;}
                                        entry.3=0;
                                    }
                                    let len=if device(src_idx).is_some() && device(dst_idx).is_some() {bytes-offset} else {(bytes-offset).min(STAGING_BYTES-entry.3)};
                                    let start=entry.3;
                                    match (device(src_idx),device(dst_idx)) {
                                        (Some(src),None)=>{
                                            let address=pins[src_idx].device_address(src,source_offset+offset);
                                            if let Some(Copy::Download {source,staging,bytes})=entry.1.last_mut() {
                                                if *source+*bytes as u64==address && *staging+*bytes==start {*bytes+=len;}
                                                else {entry.1.push(Copy::Download {source:address,staging:start,bytes:len});}
                                            } else {entry.1.push(Copy::Download {source:address,staging:start,bytes:len});}
                                            entry.2.push((dst_idx,target_offset+offset,start,len));entry.3+=len;
                                        },
                                        (None,Some(dst))=>{
                                            pins[src_idx].read_range(source_offset+offset,&mut entry.0.staging()[start..start+len])?;
                                            entry.1.push(Copy::Upload {target:pins[dst_idx].device_address(dst,target_offset+offset),staging:start,bytes:len});entry.3+=len;
                                        },
                                        (Some(src),Some(dst)) if src.ordinal()==dst.ordinal()=>entry.1.push(Copy::Device {
                                            source:pins[src_idx].device_address(src,source_offset+offset),target:pins[dst_idx].device_address(dst,target_offset+offset),bytes:len}),
                                        (Some(src),Some(dst))=>entry.1.push(Copy::Peer {
                                            source:pins[src_idx].device_address(src,source_offset+offset),source_context:src.context_handle() as usize,
                                            target:pins[dst_idx].device_address(dst,target_offset+offset),bytes:len}),
                                        (None,None)=>unreachable!(),
                                    }
                                    offset+=len;
                                } else {
                                    let len=(bytes-offset).min(STAGING_BYTES);
                                    let mut staging=vec![0;len];pins[src_idx].read_range(source_offset+offset,&mut staging)?;
                                    pins[dst_idx].write_range(target_offset+offset,&staging)?;offset+=len;
                                }
                            }Ok(())
                        })?;
                    }
                    for (_,(mut wave,operations,downloads,_)) in waves {
                        if !operations.is_empty() {wave.execute(&operations)?;}
                        for (target,at,start,len) in downloads {pins[target].write_range(at,&wave.staging()[start..start+len])?;}
                    }
                } else {
                let mut wave=executor.wave(STAGING_BYTES)?;let mut operations=Vec::new();let mut downloads=Vec::new();let mut used=0;
                let flush=|wave:&mut crate::memory::backends::device::Wave,operations:&mut Vec<Copy>,downloads:&mut Vec<(usize,usize,usize,usize)>,used:&mut usize|->Result<()> {
                    if !operations.is_empty() {wave.execute(operations)?;operations.clear();}
                    for (target,offset,start,bytes) in downloads.drain(..) {pins[target].write_range(offset,&wave.staging()[start..start+bytes])?;}
                    *used=0;Ok(())
                };
                for (sources,targets) in &bindings {
                    plan.visit_byte_copies(|source,target,source_offset,target_offset,bytes|->Result<()> {
                        let (src_idx, src_base) = sources[source];
                        let (dst_idx, dst_base) = targets[target];
                        let source_offset = src_base + source_offset;
                        let target_offset = dst_base + target_offset;
                        let mut offset=0;
                        while offset<bytes {
                            if operations.len()>=256 || used==STAGING_BYTES {flush(&mut wave,&mut operations,&mut downloads,&mut used)?;}
                            let len=(bytes-offset).min(STAGING_BYTES-used);
                            match (device(src_idx),device(dst_idx)) {
                                (Some(source),Some(target))=>operations.push(Copy::Device {source:pins[src_idx].device_address(source,source_offset+offset),target:pins[dst_idx].device_address(target,target_offset+offset),bytes:len}),
                                (None,Some(target))=>{pins[src_idx].read_range(source_offset+offset,&mut wave.staging()[used..used+len])?;
                                    operations.push(Copy::Upload {target:pins[dst_idx].device_address(target,target_offset+offset),staging:used,bytes:len});used+=len;},
                                (Some(source),None)=>{let address=pins[src_idx].device_address(source,source_offset+offset);
                                    if let Some(Copy::Download {source,staging,bytes})=operations.last_mut() {
                                        if *source+*bytes as u64==address && *staging+*bytes==used {*bytes+=len;}
                                        else {operations.push(Copy::Download {source:address,staging:used,bytes:len});}
                                    } else {operations.push(Copy::Download {source:address,staging:used,bytes:len});}
                                    downloads.push((dst_idx,target_offset+offset,used,len));used+=len;},
                                (None,None)=>{pins[src_idx].read_range(source_offset+offset,&mut wave.staging()[used..used+len])?;
                                    pins[dst_idx].write_range(target_offset+offset,&wave.staging()[used..used+len])?;},
                            }
                            offset+=len;
                        }Ok(())
                    })?;
                }
                flush(&mut wave,&mut operations,&mut downloads,&mut used)?;
                }
            } else {
                let mut staging=vec![0;STAGING_BYTES];
                for (sources,targets) in &bindings {plan.visit_byte_copies(|source,target,so,to,bytes|->Result<()> {
                    let (src_idx, src_base) = sources[source];
                    let (dst_idx, dst_base) = targets[target];
                    for offset in (0..bytes).step_by(STAGING_BYTES) {let chunk_len=(bytes-offset).min(STAGING_BYTES);
                        pins[src_idx].read_range(src_base+so+offset,&mut staging[..chunk_len])?;pins[dst_idx].write_range(dst_base+to+offset,&staging[..chunk_len])?;
                    }Ok(())
                })?;}
            }
            let mut flushed=BTreeSet::new();
            for pin in pins {if pin.access==Access::Write && pin.group.physical.storage.device_io().is_none() && flushed.insert(Arc::as_ptr(&pin.group.physical) as usize) {pin.flush()?;}}
            Ok(())
        })();io.finish(completion(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::layout::{LayoutLimits,LayoutSpec,ReshardPlan,ShardSpec};

    #[test]
    fn physical_layout_obeys_plan_budget_before_any_write_and_releases_pins() {
        let spec:LayoutSpec=serde_json::from_value(serde_json::json!({"version":2,
            "sub_axes":[["kv"]],"slice_axes":[["head"]],
            "tensor":{"page_size":1,"mid_shape":[],"post_shape":[8],"dtype":"u8",
                "dummy_prefix_rows":0,"sliding_window":null},"codec":{"kind":"l1_block"}})).unwrap();
        for file in [false,true] {
            let dir=tempfile::tempdir().unwrap();let pools=MemoryPools::default();
            let location=Location {endpoint:"local".into(),epoch:1,pool:"layout".into(),
                storage:if file {StorageMedium::File {volume:"cold".into()}} else {StorageMedium::Host {numa:None,pinned:false}}};
            if file {pools.register_file(location.clone(),&dir.path().join("pages"),4,8,FileDurability::SyncData).unwrap();}
            else {pools.register_host(location.clone(),4,8).unwrap();}
            let allocations=pools.allocate_batch(&location,8,4).unwrap();
            for (index,allocation) in allocations.iter().enumerate() {
                assert!(matches!(pools.write(allocation,&[index as u8+1;8]),Completion::Complete));
            }
            let pages=(0..2).map(|i|LayoutPage {sources:BTreeMap::from([("s".into(),allocations[i].clone())]),
                targets:BTreeMap::from([("t".into(),allocations[i+2].clone())])}).collect::<Vec<_>>();
            let defaults=LayoutLimits {max_atoms:16,max_shards:4,max_page_bytes:64,max_copy_steps:8,
                max_batch_pages:4,max_batch_bytes:64};
            for limits in [LayoutLimits {max_batch_pages:1,..defaults},LayoutLimits {max_copy_steps:1,..defaults},
                LayoutLimits {max_batch_bytes:8,..defaults}] {
                let shard=|id:&str|ShardSpec {id:id.into(),layout:spec.clone(),peer:None,replica_group:None};
                let plan=Arc::new(ReshardPlan::build(vec![shard("s")],vec![shard("t")],limits).unwrap())
                    .bind_sources(&BTreeSet::from(["s".into()])).unwrap();
                assert!(!matches!(pools.transform_batch(&plan,&pages),Completion::Complete));
                assert_eq!(pools.read(&allocations[2]).unwrap(),vec![3;8]);
                assert_eq!(pools.read(&allocations[3]).unwrap(),vec![4;8]);
                assert!(matches!(pools.transform_batch(&plan,&pages[..1]),Completion::Complete));
                assert_eq!(pools.read(&allocations[2]).unwrap(),vec![1;8]);
                assert!(matches!(pools.write(&allocations[2],&[3;8]),Completion::Complete));
            }
            pools.free_batch(&allocations).unwrap();pools.retire(&location).unwrap();
        }
    }

    struct DirectPinnedHostBacking {
        inner: crate::memory::backends::host::Host,
    }
    impl crate::memory::backend::Backing for DirectPinnedHostBacking {
        fn retire(&mut self) -> Result<()> { self.inner.retire() }
        fn byte_io(&self) -> Option<&dyn crate::memory::backend::ByteStorage> { self.inner.byte_io() }
        fn host_file(&self) -> Option<&std::fs::File> { self.inner.host_file() }
        fn host_address(&self) -> Option<usize> { self.inner.host_address() }
        fn cuda_pinned_host_address(&self, _ordinal: u32) -> Option<usize> { self.inner.host_address() }
        fn total_bytes(&self) -> Option<usize> { self.inner.total_bytes() }
    }

    #[test]
    fn contiguous_layout_transform_uses_direct_pinned_dma_in_one_fence() {
        use crate::memory::backends::device::{faults::{self, Counts}, tests::fake};
        faults::reset(Counts::default());
        let page_bytes = STAGING_BYTES + 2 * 1024 * 1024; // 6 MiB > 4 MiB STAGING_BYTES
        let spec: LayoutSpec = serde_json::from_value(serde_json::json!({
            "version": 2,
            "sub_axes": [["kv"]],
            "slice_axes": [["head"]],
            "tensor": {"page_size": 1, "mid_shape": [], "post_shape": [page_bytes], "dtype": "u8",
                "dummy_prefix_rows": 0, "sliding_window": null},
            "codec": {"kind": "l1_block"}
        })).unwrap();
        let limits = LayoutLimits {
            max_atoms: 16, max_shards: 4, max_page_bytes: (page_bytes * 2) as u64,
            max_copy_steps: 16, max_batch_pages: 4, max_batch_bytes: (page_bytes * 4) as u64,
        };
        let shard = |id: &str| ShardSpec { id: id.into(), layout: spec.clone(), peer: None, replica_group: None };
        let plan = Arc::new(ReshardPlan::build(vec![shard("s")], vec![shard("t")], limits).unwrap())
            .bind_sources(&BTreeSet::from(["s".into()])).unwrap();

        let pools = MemoryPools::default();
        let hloc = Location { endpoint: "local".into(), epoch: 1, pool: "pinned-host".into(),
            storage: StorageMedium::Host { numa: None, pinned: false } };
        let dloc = Location { endpoint: "local".into(), epoch: 1, pool: "gpu0".into(),
            storage: StorageMedium::Device { device: 0 } };
        pools.register(hloc.clone(), 2, page_bytes, || {
            Ok(Box::new(DirectPinnedHostBacking { inner: crate::memory::backends::host::Host::try_new(2, page_bytes)? }))
        }).unwrap();
        pools.register(dloc.clone(), 2, page_bytes, || Ok(Box::new(fake(0, 2, page_bytes)))).unwrap();

        let h = pools.allocate_batch(&hloc, page_bytes, 2).unwrap();
        let d = pools.allocate_batch(&dloc, page_bytes, 2).unwrap();
        let payload0 = vec![0x3Cu8; page_bytes];
        let payload1 = vec![0xC3u8; page_bytes];
        assert!(matches!(pools.write(&d[0], &payload0), Completion::Complete));
        assert!(matches!(pools.write(&d[1], &payload1), Completion::Complete));

        let down_pages = vec![
            LayoutPage { sources: BTreeMap::from([("s".into(), d[0].clone())]), targets: BTreeMap::from([("t".into(), h[0].clone())]) },
            LayoutPage { sources: BTreeMap::from([("s".into(), d[1].clone())]), targets: BTreeMap::from([("t".into(), h[1].clone())]) },
        ];
        let before = faults::counts();
        assert!(matches!(pools.transform_batch(&plan, &down_pages), Completion::Complete));
        let after_down = faults::counts();
        assert_eq!(after_down.submits - before.submits, 2);
        assert_eq!(after_down.fences - before.fences, 1, "12 MiB contiguous GPU->Host reshard must finish in 1 fence");
        assert_eq!(pools.read(&h[0]).unwrap(), payload0);
        assert_eq!(pools.read(&h[1]).unwrap(), payload1);

        // Verify reverse direction (Host -> GPU) also finishes in 1 fence
        assert!(matches!(pools.write(&d[0], &vec![0u8; page_bytes]), Completion::Complete));
        assert!(matches!(pools.write(&d[1], &vec![0u8; page_bytes]), Completion::Complete));
        let up_pages = vec![
            LayoutPage { sources: BTreeMap::from([("s".into(), h[0].clone())]), targets: BTreeMap::from([("t".into(), d[0].clone())]) },
            LayoutPage { sources: BTreeMap::from([("s".into(), h[1].clone())]), targets: BTreeMap::from([("t".into(), d[1].clone())]) },
        ];
        let before_up = faults::counts();
        assert!(matches!(pools.transform_batch(&plan, &up_pages), Completion::Complete));
        let after_up = faults::counts();
        assert_eq!(after_up.submits - before_up.submits, 2);
        assert_eq!(after_up.fences - before_up.fences, 1, "12 MiB contiguous Host->GPU reshard must finish in 1 fence");
        assert_eq!(pools.read(&d[0]).unwrap(), payload0);
        assert_eq!(pools.read(&d[1]).unwrap(), payload1);

        pools.free_batch(&d).unwrap();
        pools.free_batch(&h).unwrap();
    }

    #[test]
    fn strided_packed_transform_coalesces_bulk_staging_dma_without_strided_kernel() {
        use crate::memory::backends::device::{faults::{self, Counts}, tests::fake};
        faults::reset(Counts::default());
        let pools = MemoryPools::default();
        let make_spec = |heads: &[&str]| -> LayoutSpec {
            serde_json::from_value(serde_json::json!({
                "version": 2,
                "sub_axes": [["kv"]],
                "slice_axes": [heads],
                "tensor": {
                    "page_size": 16,
                    "mid_shape": [],
                    "post_shape": [4],
                    "dtype": "u8",
                    "dummy_prefix_rows": 0,
                    "sliding_window": null
                },
                "codec": {"kind": "l1_block"}
            })).unwrap()
        };
        let full = make_spec(&["h0", "h1", "h2", "h3"]);
        let half0 = make_spec(&["h0", "h1"]);
        let half1 = make_spec(&["h2", "h3"]);
        let limits = LayoutLimits {
            max_atoms: 64,
            max_shards: 8,
            max_page_bytes: 4096,
            max_copy_steps: 256,
            max_batch_pages: 16,
            max_batch_bytes: 16384,
        };
        let shard = |id: &str, layout: LayoutSpec| ShardSpec { id: id.into(), layout, peer: None, replica_group: None };
        let split_plan = Arc::new(
            ReshardPlan::build_projection(vec![shard("s", full.clone())], vec![shard("t", half0.clone())], limits).unwrap(),
        )
        .bind_sources(&BTreeSet::from(["s".into()]))
        .unwrap();
        let merge_plan = Arc::new(
            ReshardPlan::build(
                vec![shard("s0", half0.clone()), shard("s1", half1.clone())],
                vec![shard("t", full.clone())],
                limits,
            )
            .unwrap(),
        )
        .bind_sources(&BTreeSet::from(["s0".into(), "s1".into()]))
        .unwrap();

        let hloc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "strided-host".into(),
            storage: StorageMedium::Host { numa: None, pinned: false },
        };
        let dloc = Location {
            endpoint: "local".into(),
            epoch: 1,
            pool: "strided-gpu0".into(),
            storage: StorageMedium::Device { device: 0 },
        };
        pools.register_host(hloc.clone(), 1, 4096).unwrap();
        pools.register(dloc.clone(), 4, 256, || Ok(Box::new(fake(0, 4, 256)))).unwrap();
        let slab = pools.allocate_batch(&hloc, 4096, 1).unwrap().remove(0);
        let dev = pools.allocate_batch(&dloc, 256, 4).unwrap();

        let mut expected_half0 = Vec::new();
        let mut expected_full = Vec::new();
        for page_idx in 0..4usize {
            let mut buf = vec![0u8; 256];
            for row in 0..16usize {
                for col in 0..16usize {
                    buf[row * 16 + col] = ((page_idx * 37 + row * 11 + col) & 0xff) as u8;
                }
                expected_half0.extend_from_slice(&buf[row * 16..row * 16 + 8]);
            }
            expected_full.push(buf.clone());
            assert!(matches!(pools.write(&dev[page_idx], &buf), Completion::Complete));
        }
        let split_pages: Vec<PackedLayoutPage> = (0..4usize)
            .map(|idx| PackedLayoutPage {
                sources: BTreeMap::from([("s".into(), LayoutSpan { allocation: dev[idx].clone(), offset: 0, bytes: 256 })]),
                targets: BTreeMap::from([("t".into(), LayoutSpan { allocation: slab.clone(), offset: idx * 128, bytes: 128 })]),
            })
            .collect();
        let before = faults::counts();
        assert!(matches!(pools.transform_packed_batch(&split_plan, &split_pages), Completion::Complete));
        let after_split = faults::counts();
        assert_eq!(after_split.submits - before.submits, 1);
        assert_eq!(after_split.fences - before.fences, 1);
        let host_bytes = pools.read(&slab).unwrap();
        assert_eq!(&host_bytes[..512], expected_half0.as_slice());

        let mut slab_merge = vec![0u8; 4096];
        for page_idx in 0..4usize {
            for row in 0..16usize {
                slab_merge[page_idx * 128 + row * 8..page_idx * 128 + (row + 1) * 8]
                    .copy_from_slice(&expected_full[page_idx][row * 16..row * 16 + 8]);
                slab_merge[512 + page_idx * 128 + row * 8..512 + page_idx * 128 + (row + 1) * 8]
                    .copy_from_slice(&expected_full[page_idx][row * 16 + 8..row * 16 + 16]);
            }
            assert!(matches!(pools.write(&dev[page_idx], &vec![0u8; 256]), Completion::Complete));
        }
        assert!(matches!(pools.write(&slab, &slab_merge), Completion::Complete));
        let merge_pages: Vec<PackedLayoutPage> = (0..4usize)
            .map(|idx| PackedLayoutPage {
                sources: BTreeMap::from([
                    ("s0".into(), LayoutSpan { allocation: slab.clone(), offset: idx * 128, bytes: 128 }),
                    ("s1".into(), LayoutSpan { allocation: slab.clone(), offset: 512 + idx * 128, bytes: 128 }),
                ]),
                targets: BTreeMap::from([("t".into(), LayoutSpan { allocation: dev[idx].clone(), offset: 0, bytes: 256 })]),
            })
            .collect();
        let before_merge = faults::counts();
        assert!(matches!(pools.transform_packed_batch(&merge_plan, &merge_pages), Completion::Complete));
        let after_merge = faults::counts();
        assert_eq!(after_merge.submits - before_merge.submits, 1);
        assert_eq!(after_merge.fences - before_merge.fences, 1);
        for page_idx in 0..4usize {
            assert_eq!(pools.read(&dev[page_idx]).unwrap(), expected_full[page_idx]);
        }
        pools.free_batch(&dev).unwrap();
        pools.free_batch(&[slab]).unwrap();
    }
}

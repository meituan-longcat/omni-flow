//! Selected numerical input copies under the original projection receipt.
//! No Python preparation callbacks, request maps or independent release owner.
use super::*;
use pyo3::types::{PyDict, PySlice, PyTuple};
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

const PINNED_H2D_RING_SIZE: usize = crate::hyperparams::PINNED_H2D_RING_SIZE;
const PINNED_H2D_MIN_ALLOC_BYTES: usize = crate::hyperparams::PINNED_H2D_MIN_ALLOC_BYTES;
const PINNED_H2D_DEFAULT_MIN_BYTES: usize = crate::hyperparams::PINNED_H2D_DEFAULT_MIN_BYTES;
const PINNED_H2D_DEFAULT_MAX_BYTES: usize = crate::hyperparams::PINNED_H2D_DEFAULT_MAX_BYTES;

struct PinnedH2dSlot {
    buf: Option<Py<PyAny>>,
    evt: Option<Py<PyAny>>,
    capacity: usize,
}

struct DevicePinnedH2dRing {
    slots: Vec<PinnedH2dSlot>,
    cursor: usize,
}

fn pinned_h2d_rings() -> &'static Mutex<BTreeMap<u32, DevicePinnedH2dRing>> {
    static RINGS: OnceLock<Mutex<BTreeMap<u32, DevicePinnedH2dRing>>> = OnceLock::new();
    RINGS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub(crate) fn clear_pinned_h2d_rings(_py: Python<'_>) -> usize {
    let drained = {
        let mut rings = pinned_h2d_rings()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut *rings)
    };
    let cleared_devices = drained.len();
    drop(drained);
    cleared_devices
}

fn rollback_pinned_h2d_cursor(dev_idx: u32, slot_idx: usize) {
    let mut rings = pinned_h2d_rings()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(ring) = rings.get_mut(&dev_idx) {
        if ring.cursor == (slot_idx + 1) % PINNED_H2D_RING_SIZE {
            ring.cursor = slot_idx;
        }
    }
}

fn pinned_h2d_staging_enabled() -> bool {
    std::env::var("OMNI_FLOW_PINNED_H2D_STAGING")
        .ok()
        .map(|raw| {
            let trimmed = raw.trim().to_ascii_lowercase();
            !matches!(trimmed.as_str(), "0" | "false" | "no" | "off")
        })
        .unwrap_or(true)
}

fn pinned_h2d_min_bytes() -> usize {
    std::env::var("OMNI_FLOW_PINNED_H2D_MIN_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(PINNED_H2D_DEFAULT_MIN_BYTES)
}

fn pinned_h2d_max_bytes() -> usize {
    std::env::var("OMNI_FLOW_PINNED_H2D_MAX_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(PINNED_H2D_DEFAULT_MAX_BYTES)
        .max(1024 * 1024)
}

fn acquire_pinned_h2d_slot(
    py: Python<'_>,
    torch: &Bound<'_, PyAny>,
    dev_idx: u32,
    total_bytes: usize,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (existing_buf, existing_evt, existing_cap, slot_idx) = {
        let mut rings = pinned_h2d_rings()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ring = rings.entry(dev_idx).or_insert_with(|| DevicePinnedH2dRing {
            slots: (0..PINNED_H2D_RING_SIZE)
                .map(|_| PinnedH2dSlot { buf: None, evt: None, capacity: 0 })
                .collect(),
            cursor: 0,
        });
        let idx = ring.cursor;
        ring.cursor = (idx + 1) % PINNED_H2D_RING_SIZE;
        let slot = &ring.slots[idx];
        (
            slot.buf.as_ref().map(|v| v.clone_ref(py)),
            slot.evt.as_ref().map(|v| v.clone_ref(py)),
            slot.capacity,
            idx,
        )
    };
    struct CursorGuard {
        dev_idx: u32,
        slot_idx: usize,
        armed: bool,
    }
    impl Drop for CursorGuard {
        fn drop(&mut self) {
            if self.armed {
                rollback_pinned_h2d_cursor(self.dev_idx, self.slot_idx);
            }
        }
    }
    let mut cursor_guard = CursorGuard { dev_idx, slot_idx, armed: true };
    if let Some(evt) = &existing_evt {
        evt.bind(py).call_method0("synchronize")?;
    }
    if let (Some(buf), Some(evt)) = (existing_buf, existing_evt) {
        if existing_cap >= total_bytes {
            cursor_guard.armed = false;
            return Ok((buf, evt));
        }
    }
    let mib = 1024 * 1024;
    let rounded = total_bytes.div_ceil(mib).saturating_mul(mib);
    let alloc = rounded.max(PINNED_H2D_MIN_ALLOC_BYTES);
    let infer_ctx = torch.call_method1("inference_mode", (false,))?;
    infer_ctx.call_method0("__enter__")?;
    let empty_res = (|| -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", torch.getattr("uint8")?)?;
        kwargs.set_item("device", "cpu")?;
        kwargs.set_item("pin_memory", true)?;
        let buf = torch.call_method("empty", ((alloc,),), Some(&kwargs))?.unbind();
        let (_, accel) = torch_accel_mod(&torch, None)?;
        let evt = accel.call_method0("Event")?.unbind();
        Ok((buf, evt))
    })();
    let exit_res = infer_ctx.call_method1("__exit__", (py.None(), py.None(), py.None()));
    let (buf, evt) = match (empty_res, exit_res) {
        (Ok(pair), Ok(_)) => pair,
        (Err(primary), _) => return Err(primary),
        (Ok(_), Err(cleanup)) => return Err(cleanup),
    };
    {
        let mut rings = pinned_h2d_rings()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(ring) = rings.get_mut(&dev_idx) {
            if let Some(slot) = ring.slots.get_mut(slot_idx) {
                slot.buf = Some(buf.clone_ref(py));
                slot.evt = Some(evt.clone_ref(py));
                slot.capacity = alloc;
            }
        }
    }
    cursor_guard.armed = false;
    Ok((buf, evt))
}

fn flush_staged_unpinned_h2d(
    py: Python<'_>,
    torch: &Bound<'_, PyAny>,
    staged_by_dev: BTreeMap<u32, Vec<(Py<PyAny>, Py<PyAny>, usize)>>,
) -> PyResult<()> {
    for (dev_idx, items) in staged_by_dev {
        let mut prepared: Vec<(Py<PyAny>, Py<PyAny>, usize, usize)> = Vec::with_capacity(items.len());
        let mut total_bytes = 0usize;
        for (dst, src, _) in items {
            let dst_b = dst.bind(py);
            let src_b = src.bind(py);
            let dst_dtype = dst_b.getattr("dtype")?;
            let src_dtype = src_b.getattr("dtype")?;
            let src_cast = if src_dtype.is(&dst_dtype) {
                src_b.clone()
            } else {
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", &dst_dtype)?;
                src_b.call_method("to", (), Some(&kwargs))?
            };
            let src_c = src_cast.call_method0("contiguous")?;
            let nbytes = src_c
                .call_method0("numel")?
                .extract::<usize>()?
                .checked_mul(src_c.call_method0("element_size")?.extract::<usize>()?)
                .ok_or_else(authority_changed)?;
            let aligned_off = (total_bytes + 15) & !15;
            total_bytes = aligned_off.checked_add(nbytes).ok_or_else(authority_changed)?;
            prepared.push((dst, src_c.unbind(), aligned_off, nbytes));
        }
        if total_bytes == 0 {
            continue;
        }
        let (buf, evt) = acquire_pinned_h2d_slot(py, torch, dev_idx, total_bytes)?;
        let buf_b = buf.bind(py);
        let mut dsts = Vec::with_capacity(prepared.len());
        let mut psrcs = Vec::with_capacity(prepared.len());
        for (dst, src_c, off, nbytes) in prepared {
            let dst_b = dst.bind(py);
            let slice = buf_b.get_item(PySlice::new(
                py,
                isize::try_from(off).map_err(|_| authority_changed())?,
                isize::try_from(off + nbytes).map_err(|_| authority_changed())?,
                1,
            ))?;
            let view = slice
                .call_method1("view", (dst_b.getattr("dtype")?,))?
                .call_method1("view", (dst_b.getattr("shape")?,))?;
            view.call_method1("copy_", (src_c.bind(py),))?;
            dsts.push(dst);
            psrcs.push(view.unbind());
        }
        let no_grad = torch.call_method0("no_grad")?;
        no_grad.call_method0("__enter__")?;
        let copy_res = (|| -> PyResult<()> {
            let dst_tuple = PyTuple::new(py, dsts.iter().map(|v| v.bind(py)))?;
            let src_tuple = PyTuple::new(py, psrcs.iter().map(|v| v.bind(py)))?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("non_blocking", true)?;
            torch.call_method("_foreach_copy_", (dst_tuple, src_tuple), Some(&kwargs))?;
            Ok(())
        })();
        let exit_res = no_grad.call_method1("__exit__", (py.None(), py.None(), py.None()));
        match (copy_res, exit_res) {
            (Ok(()), Ok(_)) => {}
            (Err(primary), _) => return Err(primary),
            (Ok(()), Err(cleanup)) => return Err(cleanup),
        }
        let (_, accel) = torch_accel_mod(&torch, None)?;
        let stream = accel.call_method1("current_stream", (dev_idx,))?;
        evt.bind(py).call_method1("record", (stream,))?;
    }
    Ok(())
}

fn rows<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    start: usize,
    end: usize,
) -> PyResult<Bound<'py, PyAny>> {
    value.get_item(PySlice::new(
        py,
        isize::try_from(start).map_err(|_| authority_changed())?,
        isize::try_from(end).map_err(|_| authority_changed())?,
        1,
    ))
}

impl NativeForwardBatch {
    /// Copy only selected prompt/history intervals. Generated input rows use
    /// the same output-ready frontier and native feedback copy implementation.
    /// Returned offsets are numerical hook coordinates, never MM capabilities.
    pub(crate) fn fill_native_inputs(
        &mut self,
        py: Python<'_>,
        buffers: &Bound<'_, PyDict>,
        names: &[String],
        model_ids: &[Py<PyAny>],
    ) -> PyResult<Vec<(usize, usize, usize, usize)>> {
        let empty = HashSet::new();
        self.fill_native_inputs_with_overlap(py, buffers, names, model_ids, &empty)
    }

    pub(crate) fn fill_native_inputs_with_overlap(
        &mut self,
        py: Python<'_>,
        buffers: &Bound<'_, PyDict>,
        names: &[String],
        model_ids: &[Py<PyAny>],
        overlap_feedback_names: &HashSet<String>,
    ) -> PyResult<Vec<(usize, usize, usize, usize)>> {
        if model_ids.len() != self.rows.len() {
            return Err(authority_changed());
        }
        let total = self.rows.iter().try_fold(0usize, |sum, row| {
            sum.checked_add(row.count).ok_or_else(authority_changed)
        })?;
        let marker = buffers.get_item("_omni_future_resolved")?;
        if marker.is_some() {
            buffers.del_item("_omni_future_resolved")?;
        }
        let future_resolved = if !overlap_feedback_names.is_empty() {
            if let Some(marker) = marker {
                if !marker.is_none() {
                    let (start, end, fields): (usize, usize, Vec<String>) = marker.extract()?;
                    Some((
                        start,
                        end,
                        fields.into_iter().collect::<std::collections::HashSet<_>>(),
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        for name in names {
            let value = buffers
                .get_item(name)?
                .ok_or_else(|| PyValueError::new_err("input buffer misses declared field"))?;
            let shape = value.getattr("shape")?.extract::<Vec<usize>>()?;
            if shape.first().is_none_or(|rows| *rows < total) {
                return Err(PyValueError::new_err(
                    "input buffer is smaller than the scheduled batch",
                ));
            }
        }
        self.prepare_history_inputs(py, names)?;
        let torch = py.import("torch")?;
        let tensor_type = torch.getattr("Tensor")?;
        let use_pinned_staging = pinned_h2d_staging_enabled();
        let min_staging_bytes = if use_pinned_staging { pinned_h2d_min_bytes() } else { usize::MAX };
        let max_staging_bytes = if use_pinned_staging { pinned_h2d_max_bytes() } else { 0 };
        let mut offset = 0;
        let mut hook_ranges = Vec::with_capacity(self.rows.len());
        let mut feedback = Vec::new();
        let mut pending_indices = Vec::new();
        for (index, row) in self.rows.iter().enumerate() {
            let begin = row.begin;
            let end = checked_end(begin, row.count)?;
            let prefill_end = end.min(row.state.plan.prefill_len).max(begin);
            if !row.failed && prefill_end > begin {
                pending_indices.push(index);
            }
        }
        let mut diagnostics = std::collections::BTreeMap::new();
        let mut stream_contexts = std::collections::BTreeSet::new();
        let mut unpinned_by_dev: BTreeMap<u32, Vec<(Py<PyAny>, Py<PyAny>, usize)>> = BTreeMap::new();
        let mut unpinned_bytes_by_dev: BTreeMap<u32, usize> = BTreeMap::new();
        let mut has_unstaged_cuda_source = false;
        let mut any_input_error = false;
        // Reserve notification and mount the original receipts BEFORE any
        // numerical copy can reach the stream. A partial failure/panic remains
        // visible to the same original terminal owner.
        let mut admitted = if pending_indices.is_empty() {
            None
        } else {
            Some(self.preinstall_projection_batch(pending_indices)?)
        };
        let receipts: std::collections::BTreeMap<usize, Arc<CopyReceipt>> = admitted
            .as_ref()
            .map(|admitted| {
                admitted
                    .rows
                    .iter()
                    .map(|(index, _, receipt)| (*index, receipt.clone()))
                    .collect()
            })
            .unwrap_or_default();
        for index in 0..self.rows.len() {
            let row = &mut self.rows[index];
            let begin = row.begin;
            let end = checked_end(begin, row.count)?;
            let prefill_end = end.min(row.state.plan.prefill_len).max(begin);
            let input_count = prefill_end - begin;
            hook_ranges.push((begin, input_count, row.count - input_count, offset));
            if row.failed {
                // Keep this exact numerical row/offset, but do not consult its
                // resources or call a model input hook after settled failure.
                offset += row.count;
                continue;
            }
            let receipt = receipts.get(&index);
            let copies = (|| -> PyResult<()> {
                let mut row_staged: Vec<(u32, Py<PyAny>, Py<PyAny>, usize)> = Vec::new();
                for name in names {
                    let destination = buffers.get_item(name)?.ok_or_else(authority_changed)?;
                    if input_count > 0 {
                        let receipt = receipt.expect("admitted receipt for prefill input row");
                        let projection = row
                            ._borrowed
                            .as_mut()
                            .ok_or_else(authority_changed)?
                            .projection();
                        let segments = projection.numeric_input_segments(
                            py,
                            name,
                            begin..prefill_end,
                            Some(model_ids[index].bind(py)),
                        )?;
                        // Preserve overlay ordering: old history first, current
                        // segments second. Sources may overlap, targets never
                        // extend outside the selected numerical row.
                        for (left, right, source) in segments {
                            if left < begin || right > prefill_end || left > right {
                                return Err(authority_changed());
                            }
                            let target = rows(
                                py,
                                &destination,
                                offset + left - begin,
                                offset + right - begin,
                            )?;
                            if let Some(source) = source {
                                let source = source.bind(py);
                                // Normalization/reshape can themselves enqueue
                                // numerical work. Retain the original source
                                // and target before crossing that boundary.
                                receipt.retain_numerical_sources(vec![
                                    source.clone().unbind(),
                                    target.clone().unbind(),
                                ]);
                                admitted.as_mut().unwrap().numerical_submission_started();
                                let source = if source.is_instance(&tensor_type)? {
                                    source.clone()
                                } else {
                                    py.import("torch")?.call_method1("as_tensor", (source,))?
                                };
                                receipt.retain_numerical_sources(vec![source.clone().unbind()]);
                                if source.call_method0("numel")?.extract::<usize>()?
                                    != target.call_method0("numel")?.extract::<usize>()?
                                {
                                    return Err(PyValueError::new_err(
                                        "input numerical source shape differs from destination",
                                    ));
                                }
                                let source =
                                    source.call_method1("reshape", (target.getattr("shape")?,))?;
                                receipt.retain_numerical_sources(vec![source.clone().unbind()]);
                                let dst_dev = target.getattr("device")?;
                                let src_dev = source.getattr("device")?;
                                let dst_type = dst_dev.getattr("type")?.extract::<String>()?;
                                let src_type = src_dev.getattr("type")?.extract::<String>()?;
                                let mut deferred_to_ring = false;
                                if use_pinned_staging
                                    && omni_native_runtime::accelerator::AcceleratorKind::is_known(&dst_type)
                                    && src_type == "cpu"
                                    && !source.call_method0("is_pinned")?.extract::<bool>()?
                                {
                                    let nbytes = target
                                        .call_method0("numel")?
                                        .extract::<usize>()?
                                        .checked_mul(target.call_method0("element_size")?.extract::<usize>()?)
                                        .unwrap_or(0);
                                    if nbytes > 0 {
                                        let dev_idx = match dst_dev.getattr("index")?.extract::<Option<u32>>()? {
                                            Some(idx) => idx,
                                            None => torch_accel_mod(&torch, Some(&dst_type))?.1.call_method0("current_device")?.extract::<u32>()?,
                                        };
                                        let staged_so_far = unpinned_bytes_by_dev.get(&dev_idx).copied().unwrap_or(0)
                                            + row_staged.iter().filter(|(d, _, _, _)| *d == dev_idx).map(|(_, _, _, b)| *b).sum::<usize>();
                                        if staged_so_far.saturating_add(nbytes) <= max_staging_bytes {
                                            row_staged.push((dev_idx, target.clone().unbind(), source.clone().unbind(), nbytes));
                                            deferred_to_ring = true;
                                        }
                                    }
                                }
                                if !deferred_to_ring {
                                    let kwargs = PyDict::new(py);
                                    kwargs.set_item("non_blocking", true)?;
                                    target.call_method("copy_", (&source,), Some(&kwargs))?;
                                    if omni_native_runtime::accelerator::AcceleratorKind::is_known(&dst_type) && src_type == "cpu" && source.call_method0("is_pinned")?.extract::<bool>()? {
                                        has_unstaged_cuda_source = true;
                                    } else if omni_native_runtime::accelerator::AcceleratorKind::is_known(&dst_type) && src_type == dst_type {
                                        let dst_ord = dst_dev.getattr("index")?.extract::<Option<u32>>()?;
                                        let src_ord = src_dev.getattr("index")?.extract::<Option<u32>>()?;
                                        if dst_ord != src_ord {
                                            has_unstaged_cuda_source = true;
                                        }
                                    }
                                }
                            } else {
                                receipt.retain_numerical_sources(vec![target.clone().unbind()]);
                                admitted.as_mut().unwrap().numerical_submission_started();
                                target.call_method0("zero_")?;
                            }
                        }
                    }
                }
                for (dev_idx, dst, src, nbytes) in row_staged {
                    *unpinned_bytes_by_dev.entry(dev_idx).or_insert(0) += nbytes;
                    unpinned_by_dev.entry(dev_idx).or_default().push((dst, src, nbytes));
                }
                let mut values = Vec::new();
                if end > prefill_end && !self.verify_proposal {
                    let row_start = offset + input_count;
                    let row_end = offset + row.count;
                    let single_step_future = future_resolved
                        .as_ref()
                        .is_some_and(|(f_start, f_end, _)| {
                            row_end == row_start + 1 && row_start >= *f_start && row_end <= *f_end
                        });
                    for name in names {
                        if single_step_future
                            && overlap_feedback_names.contains(name)
                            && future_resolved
                                .as_ref()
                                .is_some_and(|(_, _, fields)| fields.contains(name))
                        {
                            continue;
                        }
                        if row.state.plan.outputs.iter().any(|group| {
                            group.name == "primary"
                                && group.fields.iter().any(|(field, _)| field == name)
                        }) {
                            let destination =
                                buffers.get_item(name)?.ok_or_else(authority_changed)?;
                            values.push((
                                name.clone(),
                                prefill_end..end,
                                rows(py, &destination, row_start, row_end)?
                                    .unbind(),
                            ));
                        }
                    }
                }
                feedback.push(NumericalFeedbackRow {
                    request: index,
                    values,
                });
                Ok(())
            })();
            if input_count > 0 {
                if !row.context.host {
                    stream_contexts.insert((row.context.ordinal, row.context.stream));
                }
                let diagnostic = copies.as_ref().err().map(ToString::to_string);
                if diagnostic.is_some() {
                    any_input_error = true;
                }
                diagnostics.insert(index, (row.context, diagnostic));
            } else {
                copies?;
            }
            // A row error is isolated only AFTER its actual fence is joined.
            // Healthy rows keep their original packed offsets and may proceed.
            offset += row.count; // complete batch extent was checked before IO
        }
        let mut flush_error: Option<String> = None;
        if !unpinned_by_dev.is_empty() {
            let mut staged_to_flush: BTreeMap<u32, Vec<(Py<PyAny>, Py<PyAny>, usize)>> = BTreeMap::new();
            let mut direct_small: Vec<(Py<PyAny>, Py<PyAny>)> = Vec::new();
            for (dev_idx, items) in unpinned_by_dev {
                let dev_total = unpinned_bytes_by_dev.get(&dev_idx).copied().unwrap_or(0);
                if dev_total >= min_staging_bytes {
                    staged_to_flush.insert(dev_idx, items);
                } else {
                    for (dst, src, _) in items {
                        direct_small.push((dst, src));
                    }
                }
            }
            let flush_res = (|| -> PyResult<()> {
                if !direct_small.is_empty() {
                    let no_grad = torch.call_method0("no_grad")?;
                    no_grad.call_method0("__enter__")?;
                    let res = (|| -> PyResult<()> {
                        if !has_torch_npu(&torch) {
                            let dsts = PyTuple::new(py, direct_small.iter().map(|(d, _)| d.bind(py)))?;
                            let srcs = PyTuple::new(py, direct_small.iter().map(|(_, s)| s.bind(py)))?;
                            let kwargs = PyDict::new(py);
                            kwargs.set_item("non_blocking", true)?;
                            torch.call_method("_foreach_copy_", (dsts, srcs), Some(&kwargs))?;
                        } else {
                            let mut needs_sync = false;
                            let mut matched_srcs = Vec::with_capacity(direct_small.len());
                            for (dst, src) in &direct_small {
                                let dst_b = dst.bind(py);
                                let dst_dev_type = dst_b.getattr("device")?.getattr("type")?.extract::<String>()?;
                                if dst_dev_type != "cuda" {
                                    needs_sync = true;
                                }
                                let dst_dtype = dst_b.getattr("dtype")?;
                                let src_b = src.bind(py);
                                let src_dtype = src_b.getattr("dtype")?;
                                let same_dtype = src_dtype.is(&dst_dtype);
                                let matched = if same_dtype {
                                    src_b.clone()
                                } else {
                                    needs_sync = true;
                                    let cast_kwargs = PyDict::new(py);
                                    cast_kwargs.set_item("dtype", &dst_dtype)?;
                                    src_b.call_method("to", (), Some(&cast_kwargs))?
                                };
                                let is_contig = matched.call_method0("is_contiguous")?.extract::<bool>()?;
                                if !is_contig {
                                    needs_sync = true;
                                    matched_srcs.push(matched.call_method0("contiguous")?.unbind());
                                } else {
                                    matched_srcs.push(matched.unbind());
                                }
                            }
                            let dsts = PyTuple::new(py, direct_small.iter().map(|(d, _)| d.bind(py)))?;
                            let srcs = PyTuple::new(py, matched_srcs.iter().map(|s| s.bind(py)))?;
                            let kwargs = PyDict::new(py);
                            kwargs.set_item("non_blocking", !needs_sync)?;
                            torch.call_method("_foreach_copy_", (dsts, srcs), Some(&kwargs))?;
                        }
                        Ok(())
                    })();
                    let exit = no_grad.call_method1("__exit__", (py.None(), py.None(), py.None()));
                    match (res, exit) {
                        (Ok(()), Ok(_)) => {}
                        (Err(primary), _) => return Err(primary),
                        (Ok(()), Err(cleanup)) => return Err(cleanup),
                    }
                }
                if !staged_to_flush.is_empty() {
                    flush_staged_unpinned_h2d(py, &torch, staged_to_flush)?;
                }
                Ok(())
            })();
            if let Err(err) = flush_res {
                any_input_error = true;
                flush_error = Some(err.to_string());
            }
        }
        if let Some(admitted) = admitted {
            let mut bound_stream_owner: Option<Py<PyAny>> = None;
            let all_same_bound_stream = !any_input_error
                && !has_unstaged_cuda_source
                && stream_contexts.len() <= 1
                && (stream_contexts.is_empty() || {
                    let &(ordinal, stream_id) = stream_contexts.iter().next().unwrap();
                    match torch_accel_mod(&torch, None)
                        .and_then(|(kind, accel)| Ok((kind, accel.call_method1("current_stream", (ordinal,))?)))
                    {
                        Ok((kind, stream)) => {
                            let matched = extract_stream_handle(&stream, kind)
                                .is_ok_and(|current| current == stream_id);
                            if matched {
                                bound_stream_owner = Some(stream.unbind());
                            }
                            matched
                        }
                        Err(_) => false,
                    }
                });
            if all_same_bound_stream {
                self.release_unblocked_numerical_admission(py, admitted, bound_stream_owner.as_ref())?;
            } else {
                let mut stream_fences = std::collections::BTreeMap::new();
                for (ordinal, stream_id) in stream_contexts {
                    let fence = py.without_gil(|| {
                        omni_flow_data_flow_v2::memory::record_compute_wait(ordinal, stream_id)
                    });
                    let shared = match fence {
                        Ok(fut) => Ok(SharedStreamFence::spawn(fut)),
                        Err(error) => Err(error.to_string()),
                    };
                    stream_fences.insert((ordinal, stream_id), shared);
                }
                let failures =
                    self.join_preinstalled_projection_outcomes(py, admitted, |index, moved| {
                        let (ctx, diagnostic) = diagnostics.remove(&index).unwrap_or((
                            ComputeContext::host_stub(1),
                            None,
                        ));
                        let flush_err = flush_error.clone();
                        let fence_rx = if ctx.host {
                            None
                        } else {
                            stream_fences.get(&(ctx.ordinal, ctx.stream)).cloned()
                        };
                        Box::pin(async move {
                            let fence = match fence_rx {
                                Some(Ok(shared)) => shared.wait().await,
                                Some(Err(msg)) => Err(DataFlowError::Quarantined(msg)),
                                None => Ok(()),
                            };
                            let confirmed = fence.is_ok();
                            let mut failures = Vec::new();
                            if let Err(error) = fence {
                                failures.push(Failure::from(error));
                            }
                            if let Some(message) = diagnostic {
                                failures.push(Failure::from(DataFlowError::OperationFailed(message)));
                            }
                            if let Some(message) = flush_err {
                                failures.push(Failure::from(DataFlowError::OperationFailed(message)));
                            }
                            let result = Failure::combine(
                                "numerical input copy and physical fence failed",
                                failures,
                                false,
                            )
                            .map(|()| Value::Null);
                            (
                                CopyOutcome {
                                    result,
                                    physical: if confirmed {
                                        CopyPhysical::Confirmed
                                    } else {
                                        CopyPhysical::Unconfirmed
                                    },
                                },
                                moved,
                            )
                        })
                    })?;
                self.mark_settled_input_rows(failures)?;
            }
        }
        // Group peers may have copied valid rows before another row's settled
        // error was known. Zero all failed numerical windows under the SAME
        // receipt contract before executing any model hook/kernel. No cursor,
        // accepted output or resource completion is invented for those rows.
        self.zero_failed_input_rows(py, buffers, names)?;
        let mut offset = 0;
        for (index, row) in self.rows.iter().enumerate() {
            if row.failed {
                hook_ranges[index] = (row.begin, 0, 0, offset);
            }
            offset += row.count;
        }
        feedback.retain(|input| !self.rows[input.request].failed);
        let stream = self
            .rows
            .first()
            .and_then(|row| (!row.context.host).then_some(row.context.stream));
        self.restore_feedback_rows(py, stream, feedback)?;
        Ok(hook_ranges)
    }
    /// All ranks agree original row outcomes before kernel execution. Peer
    /// diagnostics are settled only because the original transport returns a
    /// completed row agreement; local typed primary remains on its Entry.
    pub(crate) fn apply_input_agreement(
        &mut self,
        py: Python<'_>,
        buffers: &Bound<'_, PyDict>,
        names: &[String],
        agreed: Vec<Vec<String>>,
    ) -> PyResult<()> {
        if agreed.len() != self.rows.len()
            || names.iter().any(String::is_empty)
            || names.iter().collect::<HashSet<_>>().len() != names.len()
        {
            return Err(PyValueError::new_err(
                "input outcome agreement differs from original numerical cohort",
            ));
        }
        let total = self.rows.iter().try_fold(0usize, |total, row| {
            total.checked_add(row.count).ok_or_else(authority_changed)
        })?;
        for name in names {
            let value = buffers.get_item(name)?.ok_or_else(authority_changed)?;
            if value
                .getattr("shape")?
                .extract::<Vec<usize>>()?
                .first()
                .is_none_or(|rows| *rows < total)
            {
                return Err(PyValueError::new_err(
                    "input outcome agreement buffer is smaller than original cohort",
                ));
            }
        }
        let failures = agreed
            .into_iter()
            .enumerate()
            .filter_map(|(index, errors)| {
                if errors.is_empty() || self.rows[index].failed {
                    None
                } else {
                    Some((
                        index,
                        Failure::Group(
                            "peer selected input preparation failed",
                            errors
                                .into_iter()
                                .map(|error| Failure::from(DataFlowError::OperationFailed(error)))
                                .collect(),
                        ),
                    ))
                }
            })
            .collect::<Vec<_>>();
        self.mark_settled_input_rows(failures)?;
        self.zero_failed_input_rows(py, buffers, names)
    }
    fn zero_failed_input_rows(
        &mut self,
        py: Python<'_>,
        buffers: &Bound<'_, PyDict>,
        names: &[String],
    ) -> PyResult<()> {
        if names.is_empty() {return Ok(());}
        let mut offset = 0;
        for index in 0..self.rows.len() {
            let count = self.rows[index].count;
            if self.rows[index].failed {
                self.materialize_numerical(py, index, |receipt| {
                    for name in names {
                        let destination = buffers.get_item(name)?.ok_or_else(authority_changed)?;
                        let target = rows(py, &destination, offset, offset + count)?;
                        receipt.retain_numerical_sources(vec![target.clone().unbind()]);
                        target.call_method0("zero_")?;
                    }
                    Ok(())
                })?;
            }
            offset += count;
        }
        Ok(())
    }
}
fn has_torch_npu(torch: &Bound<'_, PyAny>) -> bool {
    static HAS_NPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS_NPU.get_or_init(|| {
        torch
            .getattr("npu")
            .and_then(|m| m.call_method0("is_available"))
            .and_then(|v| v.extract::<bool>())
            .unwrap_or(false)
    })
}

fn torch_accel_mod<'py>(torch: &Bound<'py, PyAny>, hint: Option<&str>) -> PyResult<(&'static str, Bound<'py, PyAny>)> {
    if hint == Some("npu") {
        return Ok(("npu", torch.getattr("npu")?));
    }
    if hint == Some("cuda") {
        return Ok(("cuda", torch.getattr("cuda")?));
    }
    if has_torch_npu(torch) {
        return Ok(("npu", torch.getattr("npu")?));
    }
    Ok(("cuda", torch.getattr("cuda")?))
}

fn extract_stream_handle(stream: &Bound<'_, PyAny>, device_type: &str) -> PyResult<u64> {
    let primary = omni_native_runtime::accelerator::AcceleratorKind::parse(device_type)
        .map_or("cuda_stream", |kind| kind.stream_attr());
    stream
        .getattr(primary)
        .or_else(|_| stream.getattr("cuda_stream"))
        .or_else(|_| stream.getattr("npu_stream"))?
        .extract::<u64>()
}

#[cfg(test)]
mod pinned_h2d_ring_tests {
    use super::*;

    #[test]
    fn clear_pinned_h2d_rings_reclaims_cached_slots_and_rollback_preserves_cursor() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let _ = clear_pinned_h2d_rings(py);
            {
                let mut rings = pinned_h2d_rings()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                rings.insert(
                    7,
                    DevicePinnedH2dRing {
                        slots: (0..PINNED_H2D_RING_SIZE)
                            .map(|_| PinnedH2dSlot {
                                buf: Some(py.None()),
                                evt: Some(py.None()),
                                capacity: 1024,
                            })
                            .collect(),
                        cursor: 1,
                    },
                );
            }
            // Uncontended error on slot 0 rolls cursor back to 0.
            rollback_pinned_h2d_cursor(7, 0);
            {
                let mut rings = pinned_h2d_rings()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                assert_eq!(rings.get(&7).unwrap().cursor, 0);
                // Simulate concurrent advancement past slot 1 -> cursor=2.
                rings.get_mut(&7).unwrap().cursor = 2;
            }
            // Rollback for slot 0 must not clobber concurrent advancement.
            rollback_pinned_h2d_cursor(7, 0);
            {
                let rings = pinned_h2d_rings()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                assert_eq!(rings.get(&7).unwrap().cursor, 2);
            }
            assert_eq!(clear_pinned_h2d_rings(py), 1);
            assert_eq!(clear_pinned_h2d_rings(py), 0);
        });
    }
}


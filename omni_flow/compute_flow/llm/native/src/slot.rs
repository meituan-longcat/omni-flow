//! Streaming native output writer with request-owned shared grants. Canonical grants remain MM-owned;
//! compute owns payload copies, source lifetimes and completion observation.
use omni_flow_data_flow_v2::{
    core::layout::DType,
    memory::{ComputeCopy, ComputeCopyLane, ComputeStreamProof},
    sdk::{
        grant::{attach_backend_async, Backend},
        RpcClient, RpcLimits,
    },
    service::protocol::ProducerAttach,
    DataFlowError, Result,
};
use serde::{Deserialize, Serialize};
use std::{
    any::Any,
    collections::BTreeSet,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    task::Poll,
    time::Duration,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
fn invalid(s: &str) -> DataFlowError {
    DataFlowError::Invalid(s.into())
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub capability: ProducerAttach,
    pub field: String,
    pub dtype: DType,
    pub post_shape: Vec<usize>,
    pub page_size: usize,
    pub first_page: usize,
    pub pages: usize,
    pub logical_pages: Option<Vec<usize>>,
    pub start: usize,
    pub end: usize,
    pub device: String,
    /// Canonical history-write initialization boundary, in grant page order.
    /// Partial pages require this explicitly; never infer a COW prefix.
    #[serde(default)]
    pub preserve_prefix_rows: Option<Vec<usize>>,
    /// Explicit projection of this field onto an existing multi-view grant.
    /// None selects every view, preserving the single-field/page contract.
    #[serde(default)]
    pub view_indices: Option<Vec<usize>>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub output_name: String,
    pub history: Vec<Target>,
    pub temporary: Vec<Target>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub version: u32,
    pub outputs: Vec<Binding>,
}
struct Lane {
    target: Target,
    grant: usize,
    host: bool,
    slices: Vec<(u64, usize, usize)>,
    zero: Vec<(u64, usize)>,
}
struct Granted {
    capability: ProducerAttach,
    device: String,
    backend: Backend,
    claimed_views: BTreeSet<usize>,
    view_count: usize,
}
pub struct SlotWorker {
    socket: PathBuf,
    client: Arc<RpcClient>,
    ordinal: Option<u32>,
    capacity: usize,
    credits: Arc<Semaphore>,
}
impl SlotWorker {
    /// Startup registration only. Request IO uses admit's native Future.
    pub fn new(socket: PathBuf, ordinal: Option<u32>, capacity: usize) -> Result<Arc<Self>> {
        if capacity == 0 || capacity > u32::MAX as usize {
            return Err(invalid("slot worker byte capacity"));
        }
        let client = Arc::new(RpcClient::connect(&socket, RpcLimits::default())?);
        Ok(Arc::new(Self {
            socket,
            client,
            ordinal,
            capacity,
            credits: Arc::new(Semaphore::new(capacity)),
        }))
    }
    pub fn check_process(&self) -> Result<()> {
        // Reuse the original SDK client's process/owner guard before touching
        // inherited semaphores, request locks, CUDA handles or runtime state.
        self.client.owner().map(|_| ())
    }
    pub async fn admit(self: &Arc<Self>, plan: Plan) -> Result<SlotRequest> {
        self.check_process()?;
        if plan.version != 1 || plan.outputs.is_empty() {
            return Err(invalid("native slot version or empty output set"));
        }
        // Acquire the aggregate capacity atomically: holding one field's permit
        // while waiting for another can deadlock within a single request.
        let mut names = BTreeSet::new();
        let mut capabilities = std::collections::BTreeMap::new();
        let mut requests = Vec::new();
        let mut sizes = Vec::new();
        let mut total = 0usize;
        for binding in &plan.outputs {
            if binding.output_name.is_empty() || !names.insert(binding.output_name.clone()) {
                return Err(invalid("slot output names must be unique"));
            }
            let first = binding
                .history
                .first()
                .or(binding.temporary.first())
                .ok_or_else(|| invalid("slot output has no destinations"))?;
            let rows = first
                .end
                .checked_sub(first.start)
                .filter(|rows| *rows > 0)
                .ok_or_else(|| invalid("slot output range"))?;
            let bytes = first
                .post_shape
                .iter()
                .try_fold(first.dtype.bytes() as usize, |n, d| n.checked_mul(*d))
                .and_then(|width| width.checked_mul(rows))
                .filter(|bytes| *bytes > 0)
                .ok_or_else(|| invalid("slot output size"))?;
            let padding = if self.ordinal.is_some() {
                binding
                    .history
                    .iter()
                    .chain(&binding.temporary)
                    .try_fold(0usize, |largest, target| {
                        if target.device == "cpu"
                            || (target.page_size > 0
                                && target.start % target.page_size == 0
                                && target.end % target.page_size == 0)
                        {
                            return Some(largest);
                        }
                        target
                            .post_shape
                            .iter()
                            .try_fold(target.dtype.bytes() as usize, |n, d| n.checked_mul(*d))
                            .and_then(|width| width.checked_mul(target.page_size))
                            .map(|bytes| largest.max(bytes))
                    })
                    .ok_or_else(|| invalid("slot padding capacity overflow"))?
            } else {
                0
            };
            let credit = bytes
                .checked_add(padding)
                .ok_or_else(|| invalid("slot capacity overflow"))?;
            total = total
                .checked_add(credit)
                .filter(|total| *total <= self.capacity)
                .ok_or_else(|| invalid("slot outputs exceed worker capacity"))?;
            sizes.push(credit);
            for target in binding.history.iter().chain(&binding.temporary) {
                let is_history = binding
                    .history
                    .iter()
                    .any(|value| std::ptr::eq(value, target));
                match capabilities.insert(serde_json::to_string(&target.capability)?, is_history) {
                    None => requests.push((target.capability.owner, target.capability.request)),
                    Some(previous) if previous != is_history => {
                        return Err(invalid(
                            "history and temporary outputs require distinct grants",
                        ))
                    }
                    Some(_) => {}
                }
            }
        }
        let mut permit = self
            .credits
            .clone()
            .acquire_many_owned(total as u32)
            .await
            .map_err(|_| invalid("slot admission closed"))?;
        let cancellation = SlotCancellation {
            worker: self.clone(),
            requests: Arc::new(requests),
            cancelled: Arc::new(AtomicBool::new(false)),
            completion: Arc::new(Mutex::new(None)),
        };
        let mut admitted = SlotRequest {
            inner: Some(Vec::new()),
            grants: Vec::new(),
            cancellation: cancellation.clone(),
        };
        for (binding, bytes) in plan.outputs.into_iter().zip(sizes) {
            let credit = permit
                .split(bytes)
                .ok_or_else(|| invalid("slot aggregate credit mismatch"))?;
            match self
                .admit_binding(binding, credit, cancellation.clone(), &mut admitted.grants)
                .await
            {
                Ok(inner) => admitted.inner.as_mut().unwrap().push(inner),
                Err(error) => {
                    let _ = admitted.drain(true).await;
                    return Err(error);
                }
            }
        }
        if admitted
            .grants
            .iter()
            .any(|grant| grant.claimed_views.len() != grant.view_count)
        {
            let _ = admitted.drain(true).await;
            return Err(invalid(
                "slot plan does not initialize every view of its producer grant",
            ));
        }
        Ok(admitted)
    }
    async fn admit_binding(
        self: &Arc<Self>,
        binding: Binding,
        permit: OwnedSemaphorePermit,
        cancellation: SlotCancellation,
        grants: &mut Vec<Granted>,
    ) -> Result<Inner> {
        let targets = binding
            .history
            .into_iter()
            .chain(binding.temporary)
            .collect::<Vec<_>>();
        let first = targets
            .first()
            .ok_or_else(|| invalid("slot output has no destinations"))?;
        if binding.output_name.is_empty()
            || first.end <= first.start
            || first.post_shape.contains(&0)
        {
            return Err(invalid("slot output shape/range"));
        }
        let row_bytes = first
            .post_shape
            .iter()
            .try_fold(first.dtype.bytes() as usize, |n, d| n.checked_mul(*d))
            .filter(|n| *n > 0)
            .ok_or_else(|| invalid("slot row overflow"))?;
        let bytes = (first.end - first.start)
            .checked_mul(row_bytes)
            .filter(|n| *n <= self.capacity)
            .ok_or_else(|| invalid("slot request exceeds worker byte capacity"))?;
        let (start, end, dtype, shape) = (
            first.start,
            first.end,
            first.dtype,
            first.post_shape.clone(),
        );
        let mut identities = BTreeSet::new();
        let mut coverage = std::collections::BTreeMap::<String, Vec<(usize, usize)>>::new();
        for target in &targets {
            if target.field.is_empty()
                || target.page_size == 0
                || target.pages == 0
                || target.start != start
                || target.end != end
                || target.dtype != dtype
                || target.post_shape != shape
                || target.capability.request == 0
                || target.capability.operation == 0
            {
                return Err(invalid(
                    "slot targets must share exact logical shape/dtype/range",
                ));
            }
            if target
                .preserve_prefix_rows
                .as_ref()
                .is_some_and(|rows| rows.len() != target.pages)
                || ((start % target.page_size != 0 || end % target.page_size != 0)
                    && target.preserve_prefix_rows.is_none())
            {
                return Err(invalid(
                    "partial slots require explicit canonical page initialization boundaries",
                ));
            }
            if target
                .end
                .div_ceil(target.page_size)
                .checked_mul(target.page_size)
                .is_none()
            {
                return Err(invalid("slot rounded page boundary overflow"));
            }
            let id = serde_json::to_string(&(&target.capability, &target.view_indices))?;
            if !identities.insert(id) {
                return Err(invalid("duplicate output grant"));
            }
            let first_page = start / target.page_size;
            let last = end.div_ceil(target.page_size);
            if target
                .first_page
                .checked_add(target.pages)
                .is_none_or(|stop| stop > last - first_page)
                || target
                    .logical_pages
                    .as_ref()
                    .is_some_and(|pages| pages.iter().copied().ne(first_page..last))
            {
                return Err(invalid("native slot requires a dense logical page map"));
            }
            let parsed_dev = omni_native_runtime::accelerator::ComputeDevice::parse(
                &target.device,
                None,
            );
            let device_ok = parsed_dev.is_ok_and(|dev| {
                dev.is_cpu() || dev.accelerator_ordinal() == self.ordinal
            });
            if !device_ok {
                return Err(invalid("slot device is not registered with this worker"));
            }
            // Producer identity separates independent history/tmp destinations.
            let group = serde_json::to_string(&(
                target.capability.owner,
                target.capability.request,
                target.capability.operation,
                &target.field,
            ))?;
            let left = (first_page + target.first_page) * target.page_size;
            let right = (first_page + target.first_page + target.pages) * target.page_size;
            coverage
                .entry(group)
                .or_default()
                .push((left.max(start), right.min(end)));
        }
        for ranges in coverage.values_mut() {
            ranges.sort_unstable();
            let mut cursor = start;
            for &(left, right) in ranges.iter() {
                if left != cursor || right <= left {
                    return Err(invalid("slot destination coverage overlaps or has a hole"));
                }
                cursor = right;
            }
            if cursor != end {
                return Err(invalid("slot destination does not cover exact block"));
            }
        }
        let mut inner = Inner {
            worker: self.clone(),
            cancellation,
            lanes: Vec::new(),
            copy: None,
            sources: Vec::new(),
            downloads: Vec::new(),
            cursor: start,
            accepted_end: None,
            _permit: Some(permit),
            name: binding.output_name,
            start,
            end,
            dtype,
            shape,
            bytes,
            submitted: false,
            failure: None,
        };
        // Attach once; failed admission cancels canonical request before D.
        let admitted = async {
            for target in targets {
                let identity = serde_json::to_string(&target.capability)?;
                let grant = if let Some(index) = grants.iter().position(|grant| {
                    serde_json::to_string(&grant.capability).ok().as_ref() == Some(&identity)
                }) {
                    if grants[index].device != target.device {
                        return Err(invalid("shared slot grant device mismatch"));
                    }
                    index
                } else {
                    let backend = unsafe {
                        attach_backend_async(
                            &self.socket,
                            &target.capability,
                            self.ordinal.unwrap_or(0),
                            target.device == "cpu",
                            false,
                        )
                        .await
                    }?;
                    grants.push(Granted {
                        capability: serde_json::from_str(&identity)?,
                        device: target.device.clone(),
                        backend,
                        claimed_views: BTreeSet::new(),
                        view_count: 0,
                    });
                    grants.len() - 1
                };
                inner.lanes.push(Lane {
                    host: target.device == "cpu",
                    target,
                    grant,
                    slices: Vec::new(),
                    zero: Vec::new(),
                });
            }
            for lane in &mut inner.lanes {
                let grant = &mut grants[lane.grant];
                let all_views: Vec<(u64, usize)> = unsafe {
                    match &mut grant.backend {
                        Backend::Host(grant) => grant
                            .views()?
                            .iter()
                            .map(|v| (v.address as u64, v.bytes))
                            .collect(),
                        Backend::DeviceWrite(grant) => grant
                            .views()?
                            .iter()
                            .map(|v| (v.address, v.bytes))
                            .collect(),
                        Backend::DeviceRead(_) => return Err(invalid("slot target is readonly")),
                    }
                };
                grant.view_count = all_views.len();
                let selected = lane
                    .target
                    .view_indices
                    .clone()
                    .unwrap_or_else(|| (0..all_views.len()).collect());
                let mut views = Vec::with_capacity(selected.len());
                for index in selected {
                    let view = *all_views
                        .get(index)
                        .ok_or_else(|| invalid("slot grant view index out of bounds"))?;
                    if !grant.claimed_views.insert(index) {
                        return Err(invalid("slot fields overlap the same grant view"));
                    }
                    views.push(view);
                }
                if views.len() != lane.target.pages {
                    return Err(invalid("slot grant page count"));
                }
                for (offset, (address, size)) in views.into_iter().enumerate() {
                    if size
                        != row_bytes
                            .checked_mul(lane.target.page_size)
                            .ok_or_else(|| invalid("slot page size overflow"))?
                    {
                        return Err(invalid("slot grant byte geometry"));
                    }
                    let page = start / lane.target.page_size + lane.target.first_page + offset;
                    let left = (page * lane.target.page_size).max(start);
                    let right = ((page + 1) * lane.target.page_size).min(end);
                    let preserve = lane
                        .target
                        .preserve_prefix_rows
                        .as_ref()
                        .map_or(0, |rows| rows[offset]);
                    let page_start = page * lane.target.page_size;
                    if preserve > left - page_start {
                        return Err(invalid("slot preserved prefix overlaps writable rows"));
                    }
                    if preserve < left - page_start {
                        lane.zero.push((
                            address + (preserve * row_bytes) as u64,
                            (left - page_start - preserve) * row_bytes,
                        ));
                    }
                    if right < page_start + lane.target.page_size {
                        lane.zero.push((
                            address + ((right - page_start) * row_bytes) as u64,
                            (page_start + lane.target.page_size - right) * row_bytes,
                        ));
                    }
                    let offset = (left - page * lane.target.page_size) * row_bytes;
                    let count = (right - left) * row_bytes;
                    let address = address
                        .checked_add(offset as u64)
                        .filter(|address| address.checked_add(count as u64).is_some())
                        .ok_or_else(|| invalid("slot address overflow"))?;
                    lane.slices
                        .push((address, (left - start) * row_bytes, count));
                }
            }
            if let Some(ordinal) = self.ordinal {
                // CUDA context/pinned allocation is synchronous computation.
                // Keep it off the native IO polling thread using the shared
                // bounded work owner; the byte permit remains held throughout.
                let staging_bytes = inner._permit.as_ref().unwrap().num_permits();
                inner.copy = Some(
                    omni_native_runtime::task::submit_business_cpu(move || {
                        ComputeCopyLane::new(ordinal, staging_bytes)
                    })
                    .map_err(|_| DataFlowError::Stopping)?
                    .await
                    .ok_or(DataFlowError::Stopping)??,
                );
            }
            Ok(())
        }
        .await;
        if let Err(error) = admitted {
            inner.failure = Some(error.to_string());
            return Err(error);
        }
        Ok(inner)
    }
}
/// Source is an owned immutable contiguous block. Python adapters retain the
/// tensor itself; native callers retain their storage owner in this same crate.
pub struct SlotSource {
    pub address: u64,
    pub bytes: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub ordinal: Option<u32>,
    pub stream: Option<u64>,
    pub backing: Arc<dyn Any + Send + Sync>,
}
struct Inner {
    worker: Arc<SlotWorker>,
    cancellation: SlotCancellation,
    lanes: Vec<Lane>,
    copy: Option<ComputeCopyLane>,
    sources: Vec<SlotSource>,
    downloads: Vec<(usize, usize)>,
    cursor: usize,
    accepted_end: Option<usize>,
    _permit: Option<OwnedSemaphorePermit>,
    name: String,
    start: usize,
    end: usize,
    dtype: DType,
    shape: Vec<usize>,
    bytes: usize,
    submitted: bool,
    failure: Option<String>,
}
pub struct SlotRequest {
    inner: Option<Vec<Inner>>,
    grants: Vec<Granted>,
    cancellation: SlotCancellation,
}
/// A physically readable prefix of an existing output grant. This is not a
/// publication receipt or permission to release/reuse the grant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadyRows {
    pub output_name: String,
    pub start: usize,
    pub end: usize,
}
impl SlotRequest {
    pub fn cancellation(&self) -> SlotCancellation {
        self.cancellation.clone()
    }
    /// Seal the exact submitted prefix after the producer's logical terminal.
    /// This does not change grant capacity or prove IO/publication completion.
    /// Validate every field before committing, so a bad sibling is retryable.
    pub fn seal_rows(&mut self, rows: &[ReadyRows]) -> Result<()> {
        self.cancellation.check_process()?;
        if self.cancellation.cancelled.load(Ordering::Acquire) {
            return Err(DataFlowError::Cancelled);
        }
        let fields = self
            .inner
            .as_mut()
            .ok_or_else(|| invalid("slot request drained"))?;
        if rows.len() != fields.len() {
            return Err(invalid("slot terminal must specify every output"));
        }
        let mut names = BTreeSet::new();
        for row in rows {
            if !names.insert(&row.output_name) {
                return Err(invalid("duplicate slot terminal output"));
            }
            let field = fields
                .iter()
                .find(|field| field.name == row.output_name)
                .ok_or_else(|| invalid("unknown slot terminal output"))?;
            if field.failure.is_some()
                || row.start != field.start
                || row.end != field.cursor
                || field.accepted_end.is_some_and(|end| end != row.end)
            {
                return Err(invalid("slot terminal differs from submitted prefix"));
            }
        }
        for field in fields {
            field.accepted_end = Some(field.cursor);
        }
        Ok(())
    }
    /// # Safety
    /// Source backing must cover the address, be contiguous and stay valid. Call
    /// on the original compute thread before any source reuse. Backing must not
    /// alias any destination grant in this request. No MM IO occurs.
    pub unsafe fn submit(&mut self, name: &str, start: usize, source: SlotSource) -> Result<()> {
        if let Err(error) = self.cancellation.check_process() {
            std::mem::forget(source);
            return Err(error);
        }
        // A source must not alias any destination in this request, including
        // sibling fields of a packed grant that will be written later.
        let source_end = source.address.checked_add(source.bytes as u64);
        let aliases = source_end.is_some_and(|end| {
            self.inner.as_ref().is_some_and(|fields| {
                fields.iter().flat_map(|field| &field.lanes).any(|lane| {
                    (source.ordinal.is_none() == lane.host)
                        && lane
                            .slices
                            .iter()
                            .map(|&(address, _, bytes)| (address, bytes))
                            .chain(lane.zero.iter().copied())
                            .any(|(address, bytes)| {
                                source.address < address.saturating_add(bytes as u64)
                                    && address < end
                            })
                })
            })
        });
        let Some(state) = self
            .inner
            .as_mut()
            .and_then(|fields| fields.iter_mut().find(|field| field.name == name))
        else {
            if source.ordinal.is_some() {
                std::mem::forget(source);
            }
            return Err(invalid("unknown or drained slot output"));
        };
        if aliases {
            return state.reject_source(source, "slot source aliases a request destination");
        }
        if let Err(error) = state.worker.check_process() {
            std::mem::forget(source);
            return Err(error);
        }
        let rows = source.shape.first().copied().unwrap_or(0);
        let row_bytes = state.bytes / (state.end - state.start);
        let offset = state.cursor.saturating_sub(state.start) * row_bytes;
        let mut shape = vec![rows];
        shape.extend(&state.shape);
        if state.cancellation.cancelled.load(Ordering::Acquire)
            || state.failure.is_some()
            || state.accepted_end.is_some()
            || name != state.name
            || start != state.cursor
            || rows == 0
            || start.checked_add(rows).is_none_or(|end| end > state.end)
            || rows.checked_mul(row_bytes) != Some(source.bytes)
            || source.dtype != state.dtype
            || source.shape != shape
            || source.address == 0
            || source.address.checked_add(source.bytes as u64).is_none()
            || source
                .ordinal
                .is_some_and(|d| Some(d) != state.worker.ordinal)
            || source.ordinal.is_some() != source.stream.is_some()
        {
            return state.reject_source(
                source,
                "slot source must match the next contiguous output rows/device/stream",
            );
        }
        for lane in &state.lanes {
            if (source.ordinal.is_none() && lane.host) || (source.ordinal.is_some() && !lane.host) {
                for (target, bytes) in lane
                    .slices
                    .iter()
                    .map(|&(target, _, bytes)| (target, bytes))
                    .chain(lane.zero.iter().copied())
                {
                    if source.address < target + bytes as u64
                        && target < source.address + source.bytes as u64
                    {
                        return state.reject_source(source, "slot source aliases its destination");
                    }
                }
            }
        }
        let device = source.ordinal.is_some();
        let mut copies = Vec::new();
        let has_host = state.lanes.iter().any(|lane| lane.host);
        let has_device = state.lanes.iter().any(|lane| !lane.host);
        if !state.submitted {
            for lane in &state.lanes {
                if !lane.host {
                    // The padding region was zeroed at admission and never
                    // overlaps any source staging row, including later appends.
                    for &(target, bytes) in &lane.zero {
                        copies.push(ComputeCopy::Upload {
                            target,
                            offset: state.bytes,
                            bytes,
                        });
                    }
                }
            }
        }
        if device && has_host {
            copies.push(ComputeCopy::Download {
                source: source.address,
                offset,
                bytes: source.bytes,
            });
        }
        if !device && has_device {
            state
                .copy
                .as_mut()
                .ok_or_else(|| invalid("CUDA copy lane missing"))?
                .write_staging(
                    offset,
                    std::slice::from_raw_parts(source.address as *const u8, source.bytes),
                )?;
        }
        for lane in &state.lanes {
            if !!lane.host {
                continue;
            }
            for &(target, lane_offset, lane_bytes) in &lane.slices {
                let left = lane_offset.max(offset);
                let right = (lane_offset + lane_bytes).min(offset + source.bytes);
                if left >= right {
                    continue;
                }
                let target = target + (left - lane_offset) as u64;
                let bytes = right - left;
                copies.push(if device {
                    ComputeCopy::Device {
                        source: source.address + (left - offset) as u64,
                        target,
                        bytes,
                    }
                } else {
                    ComputeCopy::Upload {
                        target,
                        offset: left,
                        bytes,
                    }
                });
            }
        }
        // Every validation precedes the first store. Once armed, drain owns all
        // failures, including partial CUDA submissions and source lifetime.
        if !state.submitted {
            for lane in &state.lanes {
                if lane.host {
                    for &(target, bytes) in &lane.zero {
                        std::ptr::write_bytes(target as *mut u8, 0, bytes);
                    }
                }
            }
        }
        state.submitted = true;
        state.cursor += rows;
        if device && has_host {
            state.downloads.push((offset, source.bytes));
        }
        state.sources.push(source);
        let source = state.sources.last().unwrap();
        if !device && has_host {
            for lane in &state.lanes {
                if lane.host {
                    for &(target, lane_offset, lane_bytes) in &lane.slices {
                        let left = lane_offset.max(offset);
                        let right = (lane_offset + lane_bytes).min(offset + source.bytes);
                        if left < right {
                            std::ptr::copy_nonoverlapping(
                                (source.address as *const u8).add(left - offset),
                                (target as *mut u8).add(left - lane_offset),
                                right - left,
                            );
                        }
                    }
                }
            }
        }
        if !copies.is_empty() {
            let stream = source.stream.unwrap_or(0);
            if let Err(error) = state
                .copy
                .as_mut()
                .ok_or_else(|| invalid("CUDA copy lane missing"))?
                .enqueue(stream, &copies)
            {
                state.failure = Some(error.to_string());
                return Err(error);
            }
        }
        Ok(())
    }
    /// Wait for all currently submitted rows while retaining the canonical
    /// grants and admission credit for further appends. This native boundary is
    /// used before emitting output; token receipt alone cannot prove DMA done.
    /// Reports cumulative ranges so repeated observation never loses a prefix.
    /// The caller must retain this owner if its observing future is cancelled.
    pub async fn checkpoint(&mut self) -> Result<Vec<ReadyRows>> {
        self.cancellation.check_process()?;
        let fields = self
            .inner
            .as_mut()
            .ok_or_else(|| invalid("slot request drained"))?;
        let mut error = None;
        for field in fields.iter_mut() {
            if let Err(failure) = field.join_copies().await {
                error.get_or_insert(failure);
            }
        }
        if self.cancellation.cancelled.load(Ordering::Acquire) {
            error.get_or_insert(DataFlowError::Cancelled);
        }
        if let Some(error) = error {
            return Err(error);
        }
        Ok(fields
            .iter()
            .map(|field| ReadyRows {
                output_name: field.name.clone(),
                start: field.start,
                end: field.cursor,
            })
            .collect())
    }
    /// Drains copy/grant IO only. The returned nonterminal writes must be joined
    /// with publication receipts by the request owner before terminal ACK.
    pub async fn drain(mut self, cancel: bool) -> Result<serde_json::Value> {
        self.cancellation.check_process()?;
        let fields = self
            .inner
            .take()
            .ok_or_else(|| invalid("slot request already drained"))?;
        let mut owner = Draining {
            fields,
            grants: std::mem::take(&mut self.grants),
        };
        let outcome = drain_fields(
            &mut owner.fields,
            &mut owner.grants,
            &self.cancellation,
            cancel,
        )
        .await;
        if outcome.is_ok() {
            owner.fields.clear();
            owner.grants.clear();
        }
        outcome
    }
}
// Dropping an observer, an unpolled task, or an errored drain never frees an
// imported mapping while native completion is unknown.
struct Draining {
    fields: Vec<Inner>,
    grants: Vec<Granted>,
}
impl Drop for Draining {
    fn drop(&mut self) {
        std::mem::forget(std::mem::take(&mut self.fields));
        std::mem::forget(std::mem::take(&mut self.grants));
    }
}
impl Drop for SlotRequest {
    fn drop(&mut self) {
        if let Some(fields) = self.inner.take() {
            let mut owner = Draining {
                fields,
                grants: std::mem::take(&mut self.grants),
            };
            if self.cancellation.check_process().is_err() {
                return;
            }
            let cancellation = self.cancellation.clone();
            omni_native_runtime::task::Task::spawn_background(async move {
                if drain_fields(&mut owner.fields, &mut owner.grants, &cancellation, true)
                    .await
                    .is_ok()
                {
                    owner.fields.clear();
                    owner.grants.clear();
                }
            });
        }
    }
}
/// Join every field before closing any shared grant. No field owns D/retire;
/// the request emits exactly one receipt per original canonical capability.
async fn drain_fields(
    fields: &mut [Inner],
    grants: &mut [Granted],
    cancellation: &SlotCancellation,
    cancel: bool,
) -> Result<serde_json::Value> {
    let cancel = cancel || fields.iter().any(|field| !field.complete_prefix());
    let mut first_error = None;
    if cancel {
        cancellation.cancelled.store(true, Ordering::Release);
        first_error = cancellation.accept().await.err();
    }
    let mut proofs = Vec::new();
    for field in fields.iter_mut() {
        match field.finish(cancel).await {
            Ok(proof) => proofs.push(proof),
            Err(error) => {
                first_error.get_or_insert(error);
                proofs.push(None);
            }
        }
    }
    if let Some(error) = first_error {
        return Err(error);
    }
    let failure = fields.iter().find_map(|field| field.failure.clone());
    let mut writes = Vec::new();
    for grant in grants {
        let result = async {
            match &mut grant.backend {
                Backend::Host(host) => unsafe { host.close_async().await },
                Backend::DeviceWrite(device) => {
                    // Every copy stream was joined above. This event only conveys
                    // that already-established completion to the original grant.
                    let proof =
                        proofs.iter().flatten().last().ok_or_else(|| {
                            invalid("device output lacks physical completion proof")
                        })?;
                    unsafe {
                        device.record_completion(proof.stream() as usize as *mut std::ffi::c_void)
                    }?;
                    loop {
                        match device.poll() {
                            Poll::Ready(result) => break result,
                            Poll::Pending => {
                                omni_native_runtime::io::sleep(Duration::from_micros(100)).await?
                            }
                        }
                    }
                }
                Backend::DeviceRead(_) => Err(invalid("readonly output slot")),
            }
        }
        .await;
        if let Err(error) = result {
            // Continue independent close attempts; the caller quarantines all
            // backing if even one accepted consumer has an unknown outcome.
            first_error.get_or_insert(error);
        } else {
            writes.push(serde_json::json!({"capability":grant.capability,
                "fence_id":grant.capability.operation,
                "state":if failure.is_some(){"failed"}else{"complete"},"error":failure}));
        }
    }
    if let Some(error) = first_error {
        return Err(DataFlowError::Quarantined(format!(
            "slot grant close unconfirmed: {error}"
        )));
    }
    let accepted_rows: Vec<_> = fields
        .iter()
        .map(|field| ReadyRows {
            output_name: field.name.clone(),
            start: field.start,
            end: field.cursor,
        })
        .collect();
    for field in fields {
        field.sources.clear();
    }
    Ok(
        serde_json::json!({"version":2,"sequence":0,"terminal":false,
        "writes":writes,"accepted_rows":accepted_rows}),
    )
}

impl Inner {
    fn complete_prefix(&self) -> bool {
        self.failure.is_none()
            && match self.accepted_end {
                Some(end) => end == self.cursor,
                None => self.submitted && self.cursor == self.end,
            }
    }
    unsafe fn reject_source(&mut self, source: SlotSource, message: &str) -> Result<()> {
        let error = invalid(message);
        if source.ordinal.is_none() {
            return Err(error);
        }
        if source.ordinal == self.worker.ordinal && source.stream.is_some() && self.copy.is_some() {
            // Bad shape/dtype/address does not invalidate the producer stream.
            // Record a source-only fence now, without touching source or target
            // bytes. The failed request owns this source until ordinary drain.
            let stream = source.stream.unwrap();
            self.submitted = true;
            self.failure = Some(error.to_string());
            self.sources.push(source);
            if let Err(fence_error) = self.copy.as_mut().unwrap().enqueue(stream, &[]) {
                self.failure = Some(format!("{error}; source fence: {fence_error}"));
            }
        } else {
            // No valid device/stream proof is available; keep the conservative
            // quarantine rather than inventing physical completion.
            std::mem::forget(source);
        }
        Err(error)
    }
    fn cancel(&self) -> impl std::future::Future<Output = Result<()>> + Send + 'static {
        let cancel = self.cancellation.clone();
        async move { cancel.accept().await }
    }
    /// Only physical copy observation; does not retire, publish, or cancel a
    /// partially filled output. All grants remain owned by SlotRequest.
    async fn join_copies(&mut self) -> Result<()> {
        if let Some(copy) = self.copy.as_mut() {
            match copy.checkpoint().await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    self.failure.get_or_insert(error.to_string());
                }
                Err(error) => return Err(error),
            }
        }
        if self.cancellation.cancelled.load(Ordering::Acquire) {
            self.failure.get_or_insert("slot request cancelled".into());
        }
        if let Some(error) = &self.failure {
            return Err(DataFlowError::Transfer(error.clone()));
        }
        if !self.downloads.is_empty() {
            let stage = self.copy.as_mut().unwrap().staging()?;
            for lane in &self.lanes {
                if !lane.host {
                    continue;
                }
                for &(offset, bytes) in &self.downloads {
                    for &(target, lane_offset, lane_bytes) in &lane.slices {
                        let left = lane_offset.max(offset);
                        let right = (lane_offset + lane_bytes).min(offset + bytes);
                        if left < right {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    stage.as_ptr().add(left),
                                    (target as *mut u8).add(left - lane_offset),
                                    right - left,
                                );
                            }
                        }
                    }
                }
            }
            self.downloads.clear();
        }
        Ok(())
    }
    async fn finish(&mut self, cancel: bool) -> Result<Option<ComputeStreamProof>> {
        let mut cancellation_error = None;
        if cancel || !self.complete_prefix() {
            self.failure
                .get_or_insert("slot request cancelled or incomplete".into());
            // A failed cancel RPC cannot stand in for physical drain. Continue
            // observing every accepted copy even when canonical cancellation fails.
            cancellation_error = self.cancel().await.err();
        }
        if let Err(error) = self.join_copies().await {
            if self
                .copy
                .as_ref()
                .is_some_and(|copy| !copy.physical_joined())
            {
                let _ = self.cancel().await;
                return Err(error);
            }
            self.failure.get_or_insert(error.to_string());
        }
        let mut proof = None;
        if self
            .copy
            .as_ref()
            .is_some_and(|copy| copy.has_captured_fence())
        {
            let (done, result) = self.copy.as_mut().unwrap().drain().await?;
            proof = Some(done);
            if let Err(error) = result {
                self.failure.get_or_insert(error.to_string());
            }
        }
        if self.failure.is_some() {
            if let Err(error) = self.cancel().await {
                cancellation_error.get_or_insert(error);
            }
        }
        if let Some(error) = cancellation_error {
            return Err(DataFlowError::Quarantined(format!(
                "slot cancellation unconfirmed: {error}"
            )));
        }
        if self.lanes.iter().any(|lane| !lane.host) && proof.is_none() {
            proof = Some(
                omni_flow_data_flow_v2::memory::record_compute_stream(
                    self.worker.ordinal.unwrap(),
                    0,
                )?
                .await?,
            );
        }
        Ok(proof)
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        if self
            .copy
            .as_ref()
            .is_some_and(|copy| !copy.physical_joined())
        {
            // Also covers background-runtime admission rejection or an unwinding
            // observer: no destructor may free backing under accepted DMA.
            std::mem::forget(std::mem::take(&mut self.sources));
            std::mem::forget(std::mem::take(&mut self.lanes));
            std::mem::forget(self._permit.take());
            std::mem::forget(self.copy.take());
        }
    }
}

#[derive(Clone)]
pub struct SlotCancellation {
    worker: Arc<SlotWorker>,
    requests: Arc<Vec<(omni_flow_data_flow_v2::lifecycle::OwnerToken, u64)>>,
    cancelled: Arc<AtomicBool>,
    // Original cancellation RPC receipt, shared by explicit cancel and drain.
    completion: Arc<Mutex<Option<crate::slot_owner::Completion<()>>>>,
}
impl SlotCancellation {
    pub fn check_process(&self) -> Result<()> {
        self.worker.check_process()
    }
    pub fn submit(&self) -> Result<()> {
        self.start().map(|_| ())
    }
    fn start(&self) -> Result<crate::slot_owner::Completion<()>> {
        self.check_process()?;
        self.cancelled.store(true, Ordering::Release);
        let mut completion = self.completion.lock().unwrap();
        if let Some(receipt) = completion.as_ref() {
            return Ok(receipt.clone());
        }
        let worker = self.worker.clone();
        let requests = self.requests.clone();
        let pending = omni_native_runtime::io::submit(async move {
            let mut seen = BTreeSet::new();
            let mut errors = Vec::new();
            for &(owner, request) in requests.iter() {
                let identity = match serde_json::to_string(&(owner, request)) {
                    Ok(identity) => identity,
                    Err(error) => {
                        errors.push(error.to_string());
                        continue;
                    }
                };
                if seen.insert(identity) {
                    if let Err(error) = worker
                        .client
                        .call_async(serde_json::json!({"method":"transfer","request":{
                        "operation":"cancel_request","owner":owner,"request":request}}))
                        .await
                    {
                        // One failed destination must not skip sibling cancels.
                        errors.push(error.to_string());
                    }
                }
            }
            if errors.is_empty() {
                Ok(())
            } else {
                Err(Arc::new(DataFlowError::Quarantined(errors.join("; "))))
            }
        })
        .map_err(|error| DataFlowError::Invalid(error.to_string()))?;
        let receipt = omni_native_runtime::io::receipt::Receipt::new(pending);
        *completion = Some(receipt.clone());
        Ok(receipt)
    }
    pub(crate) async fn join_submitted(&self) -> Result<()> {
        self.check_process()?;
        let receipt = self.completion.lock().unwrap().clone();
        if let Some(receipt) = receipt {
            receipt
                .observe(true)
                .await
                .map_err(|error| DataFlowError::Quarantined(error.to_string()))?
                .ok_or_else(|| {
                    DataFlowError::Quarantined("slot cancellation completion absent".into())
                })?
                .map_err(|error| DataFlowError::Quarantined(error.to_string()))?;
        }
        Ok(())
    }
    async fn accept(&self) -> Result<()> {
        self.start()?
            .observe(true)
            .await
            .map_err(|error| DataFlowError::Quarantined(error.to_string()))?
            .ok_or_else(|| {
                DataFlowError::Quarantined("slot cancellation completion absent".into())
            })?
            .map_err(|error| DataFlowError::Quarantined(error.to_string()))
    }
}

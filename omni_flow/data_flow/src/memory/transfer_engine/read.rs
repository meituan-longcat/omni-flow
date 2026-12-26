//! Native submit/poll lifecycle. No polling loop or request deadline lives here.
use super::{abi, retain_engine, text, validate_spans, buffer::NativePin, NativeBuffer, NativeEngine, ReadSpan};
use crate::memory::Completion;
use crate::core::completion::{CompletionSet, FenceState, Observation, Requirement, SetState, Stage, Ticket};
use crate::core::memory::Access;
use std::{sync::{atomic::Ordering, OnceLock}, task::Poll};

const DEFAULT_RDMA_MAX_COALESCED_BYTES: u64 = 16 * 1024 * 1024;

/// Policy controlling contiguous RDMA READ work-request (WR) coalescing before
/// native submission. Coalescing only merges spans proven to share the exact
/// same local memory registration (`local_region`) and remote memory
/// registration (`remote_region: Some(id)`) with contiguous virtual addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RdmaCoalescePolicy {
    pub enabled: bool,
    /// Maximum byte length of one coalesced WR (`0` = unlimited). Capping large
    /// contiguous runs preserves multi-NIC striping across dual/quad RoCE ports.
    pub max_wr_bytes: u64,
}

impl RdmaCoalescePolicy {
    pub fn from_env() -> Self {
        static POLICY: OnceLock<RdmaCoalescePolicy> = OnceLock::new();
        *POLICY.get_or_init(|| {
            let enabled = !matches!(
                std::env::var("OMNI_FLOW_RDMA_COALESCE").ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF")
            );
            let max_wr_bytes = std::env::var("OMNI_FLOW_RDMA_MAX_COALESCED_BYTES")
                .ok()
                .and_then(|raw| raw.trim().parse::<u64>().ok())
                .unwrap_or(DEFAULT_RDMA_MAX_COALESCED_BYTES);
            RdmaCoalescePolicy { enabled, max_wr_bytes }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedReadSpan {
    pub local_region: u64,
    pub remote_region: Option<u64>,
    pub local_address: u64,
    pub remote_address: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CoalescedReadWr {
    pub local_address: u64,
    pub remote_address: u64,
    pub bytes: u64,
}

/// Sorts validated disjoint spans by `(local_region, remote_region, local_address,
/// remote_address)` and merges adjacent spans that share both the local MR and
/// an explicitly verified remote MR (`Some(id)`), with exact byte contiguity on
/// both ends and within `policy.max_wr_bytes`.
///
/// Sorting before merging ensures BOTH page-major callers (`PeerSession`) and
/// column-major interleaved callers (`RemoteMaterializer` prefix loads) achieve
/// maximal WR coalescing under identical MR/bounds safety guarantees.
pub(crate) fn coalesce_read_spans(
    spans: &[ResolvedReadSpan],
    policy: RdmaCoalescePolicy,
) -> Vec<CoalescedReadWr> {
    if !policy.enabled || spans.len() <= 1 {
        return spans
            .iter()
            .map(|span| CoalescedReadWr {
                local_address: span.local_address,
                remote_address: span.remote_address,
                bytes: span.bytes,
            })
            .collect();
    }
    let mut sorted = spans.to_vec();
    sorted.sort_by_key(|span| {
        (span.local_region, span.remote_region, span.local_address, span.remote_address)
    });
    let mut coalesced: Vec<CoalescedReadWr> = Vec::with_capacity(sorted.len());
    let mut prev_meta: Option<(u64, Option<u64>)> = None;
    for span in sorted {
        let merged = if let (Some(prev), Some((prev_local_mr, prev_remote_mr))) =
            (coalesced.last_mut(), prev_meta)
        {
            let same_local_mr = prev_local_mr == span.local_region;
            let same_remote_mr = prev_remote_mr.is_some() && prev_remote_mr == span.remote_region;
            let contiguous_local = prev.local_address.checked_add(prev.bytes) == Some(span.local_address);
            let contiguous_remote = prev.remote_address.checked_add(prev.bytes) == Some(span.remote_address);
            let next_bytes = prev.bytes.checked_add(span.bytes);
            let within_cap = next_bytes.is_some_and(|total| policy.max_wr_bytes == 0 || total <= policy.max_wr_bytes);
            if same_local_mr && same_remote_mr && contiguous_local && contiguous_remote && within_cap {
                prev.bytes = next_bytes.unwrap();
                true
            } else {
                false
            }
        } else {
            false
        };
        if !merged {
            coalesced.push(CoalescedReadWr {
                local_address: span.local_address,
                remote_address: span.remote_address,
                bytes: span.bytes,
            });
            prev_meta = Some((span.local_region, span.remote_region));
        }
    }
    coalesced
}

/// Movable native operation. Owns target access leases and descriptors
/// until every native span and batch release are confirmed. The remote export
/// lease remains the unsafe submitter's responsibility.
#[must_use = "poll to completion; dropping pending IO quarantines rather than cancels it"]
pub struct NativeRead {
    engine: NativeEngine,
    targets: Vec<NativePin>,
    batch: u64,
    requests: Option<Vec<abi::Request>>,
    fences: CompletionSet,
    tickets: Vec<Ticket>,
    release: Ticket,
    outcome: Option<Completion>,
    raw_spans: usize,
    coalesced_wrs: usize,
    total_bytes: u64,
    submitted_at: Option<std::time::Instant>,
}

// Requests contain pointers only into owned, exclusively pinned allocations.
// Moving the handle cannot move those boxes. All native calls use Inner.calls;
// polling needs &mut self. No Sync assertion is made for native descriptors.
unsafe impl Send for NativeRead {}

/// One destination range in a multi-buffer, single-peer native batch.
#[derive(Clone, Copy, Debug)]
pub struct TargetReadSpan {
    pub target: usize,
    pub local_offset: usize,
    pub remote_address: u64,
    pub bytes: usize,
    pub remote_region: Option<u64>,
}

impl NativeEngine {
    /// Validate the entire batch, acquire exclusive target access and submit
    /// once. Polling is explicit and has no per-operation deadline. Native ABI
    /// calls themselves are not interruptible; this is not a hard realtime API.
    ///
    /// # Safety
    /// All remote ranges must have a live registered immutable export on the
    /// exact peer epoch, retained until Complete/FailedSafe. On Unknown OR when
    /// abandoning the returned handle, quarantine/retain those remote leases.
    /// A raw address or metadata record alone is not a distributed lifetime lease.
    pub unsafe fn submit_read(&self, target: &NativeBuffer, peer: &str, spans: &[ReadSpan])
        -> std::result::Result<NativeRead, Completion> {
        if spans.is_empty() || spans.len() > 4096 {
            return Err(Completion::FailedSafe("invalid native batch size".into()));
        }
        let spans: Vec<_> = spans.iter().map(|span| TargetReadSpan {
            target: 0, local_offset: span.local_offset, remote_address: span.remote_address, bytes: span.bytes,
            remote_region: None,
        }).collect();
        self.submit_targets(std::slice::from_ref(target), peer, &spans)
    }

    /// One native submission for multiple registered target buffers. Full
    /// validation and all access leases precede any native allocation/submission.
    ///
    /// # Safety
    /// Same peer identity and remote lease obligations as submit_read.
    pub unsafe fn submit_targets(&self, targets: &[NativeBuffer], peer: &str, spans: &[TargetReadSpan])
        -> std::result::Result<NativeRead, Completion> {
        let failed = |message: String| Completion::FailedSafe(message);
        if targets.is_empty() || targets.len() > 4096 || spans.is_empty() || spans.len() > 4096 {
            return Err(failed("invalid native batch size".into()));
        }
        let peer_key = peer;
        let peer_cstr = text(peer).map_err(|e| failed(e.to_string()))?;
        let mut grouped = vec![Vec::new(); targets.len()];
        for span in spans {
            let group = grouped.get_mut(span.target).ok_or_else(|| failed("invalid native target index".into()))?;
            group.push(ReadSpan { local_offset: span.local_offset, remote_address: span.remote_address, bytes: span.bytes });
        }
        let mut pins = Vec::with_capacity(targets.len());
        for (target, group) in targets.iter().zip(&grouped) {
            if !target.belongs_to(&self.inner) { return Err(failed("target belongs to another engine".into())); }
            // Duplicate aliases fail as Busy, rolling back all earlier leases.
            let pin = target.pin(Access::Write).map_err(|e| failed(e.to_string()))?;
            validate_spans(pin.len(), group).map_err(|e| failed(e.to_string()))?;
            pins.push(pin);
        }
        let resolved: Vec<ResolvedReadSpan> = spans
            .iter()
            .map(|span| ResolvedReadSpan {
                local_region: pins[span.target].region_id(),
                remote_region: span.remote_region,
                local_address: pins[span.target].address() + span.local_offset as u64,
                remote_address: span.remote_address,
                bytes: span.bytes as u64,
            })
            .collect();
        let coalesced = coalesce_read_spans(&resolved, RdmaCoalescePolicy::from_env());
        let raw_spans = spans.len();
        let coalesced_wrs = coalesced.len();
        let total_bytes: u64 = coalesced.iter().map(|wr| wr.bytes).sum();
        let mut requests: Vec<abi::Request> = coalesced
            .into_iter()
            .map(|wr| abi::Request {
                // Device addresses are not Rust/Host allocations: validated integer
                // offsets must not use Host pointer arithmetic or dereferencing.
                opcode: 0,
                source: wr.local_address as usize as *mut std::ffi::c_void,
                target_id: 0,
                target_offset: wr.remote_address,
                length: wr.bytes,
            })
            .collect();
        let mut requirements: Vec<_> = (0..requests.len()).map(|part| Requirement {
            rank: None, component: 0, stage: Stage::Transfer, part: part as u32,
        }).collect();
        requirements.push(Requirement { rank: None, component: 0, stage: Stage::Release, part: 0 });
        let fences = CompletionSet::new(&requirements).map_err(|e| failed(e.to_string()))?;
        let mut tickets: Vec<_> = fences.tickets().collect();
        let release = tickets.pop().unwrap();
        let cached_segment = self.inner.segments.lock().get(peer_key).copied();
        let segment = match cached_segment {
            Some(segment) => segment,
            None => {
                let _calls = self.inner.calls.lock();
                if !self.healthy() { return Err(failed("native engine is quarantined".into())); }
                let rechecked = self.inner.segments.lock().get(peer_key).copied();
                match rechecked {
                    Some(segment) => segment,
                    None => {
                        let opened = (self.inner.api.open)(self.inner.handle, peer_cstr.as_ptr());
                        if opened < 0 { return Err(failed(format!("openSegmentNoCache failed ({opened})"))); }
                        self.inner.segments.lock().insert(peer_key.to_owned(), opened);
                        opened
                    }
                }
            }
        };
        let batch = {
            let _calls = self.inner.calls.lock();
            if !self.healthy() { return Err(failed("native engine is quarantined".into())); }
            for request in &mut requests { request.target_id = segment; }
            let batch = (self.inner.api.allocate)(self.inner.handle, requests.len());
            if batch == u64::MAX { return Err(failed("native batch allocation failed".into())); }
            batch
        };
        let mut operation = NativeRead {
            engine: self.clone(), targets: pins, batch, requests: Some(requests),
            fences, tickets, release, outcome: None,
            raw_spans,
            coalesced_wrs,
            total_bytes,
            submitted_at: crate::util::ttft_diagnostics_enabled().then(std::time::Instant::now),
        };
        if let Err(error) = operation.fences.start_batch(&operation.tickets) {
            return Err(operation.quarantine(error.to_string()));
        }
        let submitted = {
            let _calls = self.inner.calls.lock();
            let requests = operation.requests.as_mut().unwrap();
            if self.healthy() {
                (self.inner.api.submit)(self.inner.handle, batch, requests.as_mut_ptr(), requests.len())
            } else { -1 }
        };
        if submitted != 0 {
            return Err(operation.quarantine(format!("native batch submission unconfirmed ({submitted})")));
        }
        Ok(operation)
    }
}

impl NativeRead {
    /// One bounded scan of incomplete spans. Terminal polls are cached; they
    /// never resubmit, query completed spans or free the native batch twice.
    pub fn poll(&mut self) -> Poll<Completion> {
        if let Some(outcome) = &self.outcome { return Poll::Ready(outcome.clone()); }
        if !self.engine.healthy() {
            return Poll::Ready(self.quarantine("native engine became quarantined".into()));
        }
        let mut failure: Option<String> = None;
        {
            let inner = &self.engine.inner;
            let _calls = inner.calls.lock();
            for index in 0..self.tickets.len() {
                if self.fences.fence_state(self.tickets[index]) == Ok(FenceState::Complete) { continue; }
                let mut status = abi::Status::default();
                let result = unsafe { (inner.api.status)(inner.handle, self.batch, index, &mut status) };
                if result != 0 {
                    failure = Some(format!("native completion query failed ({result})"));
                    break;
                }
                let expected = self.requests.as_ref().unwrap()[index].length;
                match status.status {
                    4 if status.transferred_bytes == expected => {
                        if let Err(error) = self.fences.observe(self.tickets[index], Observation::Complete) {
                            failure = Some(error.to_string());
                            break;
                        }
                    }
                    0 | 1 => (),
                    _ => {
                        failure = Some(format!(
                            "native completion is not proven: status={} bytes={}", status.status, status.transferred_bytes));
                        break;
                    }
                }
            }
        }
        if let Some(message) = failure {
            return Poll::Ready(self.quarantine(message));
        }
        if self.tickets.iter().any(|t| self.fences.fence_state(*t) != Ok(FenceState::Complete)) { return Poll::Pending; }
        if let Err(error) = self.fences.start_batch(&[self.release]) {
            return Poll::Ready(self.quarantine(error.to_string()));
        }
        let freed = {
            let inner = &self.engine.inner;
            let _calls = inner.calls.lock();
            unsafe { (inner.api.free)(inner.handle, self.batch) }
        };
        // Mooncake v0.3.14 returns kBatchCleanupDeferred (5) when every task
        // has already reported COMPLETED/transferred_bytes == expected, but
        // the CQ thread's CompletionCallbackPin on BatchDesc is still
        // unwinding. MultiTransport's deferred cleanup thread already owns the
        // batch deletion and the transfer buffers themselves are complete.
        if freed != 0 && freed != 5 {
            return Poll::Ready(self.quarantine(format!("native batch release failed ({freed})")));
        }
        if let Err(error) = self.fences.observe(self.release, Observation::Complete) {
            return Poll::Ready(self.quarantine(error.to_string()));
        }
        if self.fences.state() != SetState::Complete {
            return Poll::Ready(self.quarantine("incomplete native completion coverage".into()));
        }
        let visible_started = self.submitted_at.map(|_| std::time::Instant::now());
        let mut seen_visibility: Vec<u64> = Vec::with_capacity(8);
        for target in &self.targets {
            let Some(key) = target.visibility_key() else {
                continue;
            };
            if seen_visibility.contains(&key) {
                continue;
            }
            seen_visibility.push(key);
            if let Err(error)=target.remote_write_visible() {
                return Poll::Ready(self.quarantine(format!("Device remote write visibility: {error}")));
            }
        }
        if let Some(started) = self.submitted_at {
            let total_ms = started.elapsed().as_secs_f64() * 1000.0;
            let vis_ms = visible_started
                .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                .unwrap_or(0.0);
            eprintln!(
                "[ttft.v2.rdma.batch] spans={} coalesced_wrs={} bytes={} total_ms={:.3} visible_ms={:.3} flushes={}",
                self.raw_spans,
                self.coalesced_wrs,
                self.total_bytes,
                total_ms,
                vis_ms,
                seen_visibility.len(),
            );
        }
        self.outcome = Some(Completion::Complete);
        self.requests.take();
        self.targets.clear();
        Poll::Ready(Completion::Complete)
    }

    /// Not an abort. Used when the owner can no longer establish completion.
    /// There is deliberately no timer-based transition to safe reclamation.
    pub fn quarantine(&mut self, reason: String) -> Completion {
        if let Some(outcome) = &self.outcome { return outcome.clone(); }
        eprintln!("[ERROR] [data_flow] native transfer quarantined (poisoning engine): {reason}");
        for target in &self.targets { target.quarantine(); }
        self.engine.inner.poisoned.store(true, Ordering::Release);
        retain_engine(&self.engine.inner);
        for ticket in self.tickets.iter().copied().chain(std::iter::once(self.release)) {
            if self.fences.fence_state(ticket) == Ok(FenceState::InFlight) {
                let _ = self.fences.observe(ticket, Observation::Unknown);
            }
        }
        self.fences.cancel_unsubmitted();
        // Conservatively retain descriptors too: an uncertain native batch has
        // no proven release boundary. Buffer Drop separately retains its bytes.
        if let Some(requests) = self.requests.take() { std::mem::forget(requests); }
        let outcome = Completion::Unknown(reason);
        self.outcome = Some(outcome.clone());
        self.targets.clear();
        outcome
    }
}
impl Drop for NativeRead {
    fn drop(&mut self) {
        if self.outcome.is_none() { self.quarantine("native operation abandoned without a completion fence".into()); }
    }
}

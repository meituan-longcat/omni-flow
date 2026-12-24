//! Native submit/poll lifecycle. No polling loop or request deadline lives here.
use super::{abi, retain_engine, text, validate_spans, buffer::NativePin, NativeBuffer, NativeEngine, ReadSpan};
use crate::memory::Completion;
use crate::core::completion::{CompletionSet, FenceState, Observation, Requirement, SetState, Stage, Ticket};
use crate::core::memory::Access;
use std::{sync::atomic::Ordering, task::Poll};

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
        if targets.is_empty() || targets.len() > 1024 || spans.is_empty() || spans.len() > 4096 {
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
        let mut requests: Vec<_> = spans.iter().map(|span| abi::Request {
            // Device addresses are not Rust/Host allocations: validated integer
            // offsets must not use Host pointer arithmetic or dereferencing.
            opcode: 0, source: (pins[span.target].address() as usize + span.local_offset) as *mut std::ffi::c_void, target_id: 0,
            target_offset: span.remote_address, length: span.bytes as u64,
        }).collect();
        let mut requirements: Vec<_> = (0..spans.len()).map(|part| Requirement {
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
            let batch = (self.inner.api.allocate)(self.inner.handle, spans.len());
            if batch == u64::MAX { return Err(failed("native batch allocation failed".into())); }
            batch
        };
        let mut operation = NativeRead {
            engine: self.clone(), targets: pins, batch, requests: Some(requests),
            fences, tickets, release, outcome: None,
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
        for target in &self.targets {
            if let Err(error)=target.remote_write_visible() {
                return Poll::Ready(self.quarantine(format!("Device remote write visibility: {error}")));
            }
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

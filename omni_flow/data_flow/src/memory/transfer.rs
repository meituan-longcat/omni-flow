//! Physical batch ownership. Logical publication is deliberately a later step.
//! This owned, in-process source capability is NOT a distributed wire lease.
use super::{Allocation, Completion, MemoryPools, io::IoGuard, pool::StoragePin};
use crate::{core::memory::Access, transfer_engine::{NativeBuffer, NativeEngine, NativeRead, ReadExport, TargetReadSpan},
    types::{DataFlowError, Result}};
use std::task::Poll;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ReadOutcome { Complete, Cancelled, FailedSafe(String), Unknown(String) }

struct Prepared {
    engine: NativeEngine,
    peer: String,
    pins: Vec<StoragePin>,
    exports: Vec<ReadExport>,
    targets: Vec<NativeBuffer>,
    spans: Vec<TargetReadSpan>,
}
struct Active { native: Option<NativeRead>, io: Option<IoGuard>, exports: Vec<ReadExport> }
impl Active {
    fn finish(mut self, completion: Completion) {
        if matches!(completion, Completion::Unknown(_)) {
            for export in self.exports.drain(..) { export.quarantine(); }
        }
        self.io.take().unwrap().finish(completion);
    }
}
impl Drop for Active {
    fn drop(&mut self) {
        if self.io.is_some() {
            // Panic, disconnect or owner abandonment is not an abort fence.
            if let Some(native) = &mut self.native { native.quarantine("physical batch abandoned".into()); }
            for export in self.exports.drain(..) { export.quarantine(); }
        }
        // IoGuard retains backing AND slot pins if finish was not called.
    }
}

/// One operation owns both sides across submit/poll and worker handoff. Cancel
/// before submission releases immediately; after submission it drains native
/// fences and suppresses success/publication. No poll deadline or busy loop.
#[must_use = "submit then poll to completion, or cancel before submit"]
pub struct RegisteredRead {
    prepared: Option<Prepared>,
    active: Option<Active>,
    outcome: Option<ReadOutcome>,
    cancelled: bool,
}
impl MemoryPools {
    pub(crate) fn prepare_registered_read(&self, source: &Self, engine: &NativeEngine,
        copies: &[(Allocation, Allocation)]) -> Result<RegisteredRead> {
        if copies.is_empty() || copies.len() > 256 || copies.iter().any(|(s, t)| s.bytes != t.bytes) {
            return Err(DataFlowError::Invalid("invalid registered read batch".into()));
        }
        // Setup has no outstanding IO; any late preflight error drops all pins.
        let mut pins = source.pin_many(&copies.iter().map(|(s, _)| (s.clone(), Access::Read)).collect::<Vec<_>>())?;
        let target_pins = self.pin_many(&copies.iter().map(|(_, t)| (t.clone(), Access::Write)).collect::<Vec<_>>())?;
        let exports = pins.iter().map(|pin| pin.registered_host()?.export_read()).collect::<Result<Vec<_>>>()?;
        let peer = exports[0].endpoint().to_owned();
        if exports.iter().any(|export| export.endpoint() != peer) {
            return Err(DataFlowError::Invalid("a native batch must address one source engine".into()));
        }
        let targets = target_pins.iter().map(StoragePin::registered_host).collect::<Result<Vec<_>>>()?;
        let spans = exports.iter().enumerate().map(|(target, export)| TargetReadSpan {
            target, local_offset: 0, remote_address: export.address(), bytes: export.len(),
            remote_region: Some(export.region_id()),
        }).collect();
        pins.extend(target_pins);
        Ok(RegisteredRead { prepared: Some(Prepared { engine: engine.clone(), peer, pins, exports, targets, spans }),
            active: None, outcome: None, cancelled: false })
    }
}
impl RegisteredRead {
    pub fn submit(&mut self) {
        let Some(prepared) = self.prepared.take() else { return; };
        self.active = Some(Active { native: None, io: Some(IoGuard::new(prepared.pins)), exports: prepared.exports });
        // Source exports and actual slot/backing pins are already operation-owned.
        // No raw descriptor supplied by an external caller enters this safe API.
        match unsafe { prepared.engine.submit_targets(&prepared.targets, &prepared.peer, &prepared.spans) } {
            Ok(native) => self.active.as_mut().unwrap().native = Some(native),
            Err(outcome) => { self.finish(outcome); }
        }
    }
    pub fn cancel(&mut self) {
        if self.outcome.is_some() { return; }
        self.cancelled = true;
        if self.prepared.take().is_some() { self.outcome = Some(ReadOutcome::Cancelled); }
    }
    pub fn poll(&mut self) -> Poll<ReadOutcome> {
        if let Some(outcome) = &self.outcome { return Poll::Ready(outcome.clone()); }
        let Some(active) = &mut self.active else { return Poll::Pending; };
        match active.native.as_mut().unwrap().poll() {
            Poll::Pending => Poll::Pending,
            Poll::Ready(completion) => Poll::Ready(self.finish(completion)),
        }
    }
    fn finish(&mut self, completion: Completion) -> ReadOutcome {
        let outcome = match &completion {
            Completion::Complete if self.cancelled => ReadOutcome::Cancelled,
            Completion::Complete => ReadOutcome::Complete,
            Completion::FailedSafe(reason) => ReadOutcome::FailedSafe(reason.clone()),
            Completion::Unavailable(_) => ReadOutcome::FailedSafe("native read execution capacity".into()),
            Completion::Unknown(reason) => ReadOutcome::Unknown(reason.clone()),
        };
        self.active.take().unwrap().finish(completion);
        self.outcome = Some(outcome.clone());
        outcome
    }
}

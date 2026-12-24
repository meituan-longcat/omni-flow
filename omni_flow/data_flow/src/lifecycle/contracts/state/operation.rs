use crate::core::contract::ContractError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Progress {
    WaitingCapacity,
    Reserved,
    InFlight,
    Fenced,
    MetadataPending,
    Committed,
    Cancelled,
    Failed,
    Quarantined,
}

impl Progress {
    pub fn terminal(self) -> bool {
        matches!(self, Self::Committed | Self::Cancelled | Self::Failed)
    }
}

/// Trusted executor events, not client-provided completion claims. There is
/// deliberately no generic `set_ready` or `free` event. Completion/failure of
/// metadata requires an authoritative receipt; IO completion requires fences.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    Reserve,
    Launch,
    Fence,
    BeginCommit,
    CommitConfirmed,
    /// All physical work drained and any metadata outcome known not committed.
    AbortConfirmed,
    /// Reservation failed with no remaining pins, allocations or launched IO.
    /// A trusted capacity wake may retry; polling must not execute the retry.
    CapacityUnavailable,
    CompletionUnknown,
    /// Live-process reconciliation only; no state survives an MM restart.
    ReconciledCommitted,
    ReconciledAborted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub progress: Progress,
    pub cancel_requested: bool,
    pub acknowledged: bool,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Operation {
    pub digest: [u8; 32],
    execution: ExecutionState,
}

impl Operation {
    pub fn new(digest: [u8; 32]) -> Self {
        Self { digest, execution: ExecutionState::new() }
    }
    pub fn snapshot(&self, cancelled: bool) -> Snapshot { self.execution.snapshot(cancelled) }
    pub fn apply(&mut self, event: Event, cancelled: bool) -> Result<Snapshot, ContractError> {
        self.execution.apply(event, cancelled)
    }
    pub fn acknowledge(&mut self, cancelled: bool) -> Result<(), ContractError> {
        self.execution.acknowledge(cancelled)
    }
}

/// The single execution reducer shared by request ownership and physical jobs.
/// Only trusted executors supply events. Cancellation is supplied by the owning
/// scope under its lock; it never substitutes for an IO or metadata fence.
/// No serialization/restore API, timers, locks, allocation or IO belong here.
#[derive(Clone, PartialEq, Eq)]
pub struct ExecutionState {
    progress: Progress,
    acknowledged: bool,
    unknown_from: Option<Progress>,
}

impl Default for ExecutionState {
    fn default() -> Self { Self::new() }
}

impl ExecutionState {
    pub fn new() -> Self {
        Self { progress: Progress::WaitingCapacity, acknowledged: false, unknown_from: None }
    }

    pub fn snapshot(&self, cancelled: bool) -> Snapshot {
        Snapshot {
            // No effects or reservations exist in WaitingCapacity. Owner
            // cancellation is O(1); poll derives this state without mutation.
            progress: if cancelled && self.progress == Progress::WaitingCapacity {
                Progress::Cancelled
            } else { self.progress },
            cancel_requested: cancelled,
            acknowledged: self.acknowledged,
        }
    }

    pub fn apply(&mut self, event: Event, cancelled: bool) -> Result<Snapshot, ContractError> {
        use Event::*;
        use Progress::*;
        let current = self.snapshot(cancelled).progress;
        let next = match (current, event) {
            (WaitingCapacity, Reserve) if !cancelled => Reserved,
            (Reserved, Launch) if !cancelled => InFlight,
            (InFlight, Fence) => Fenced,
            (Fenced, BeginCommit) if !cancelled => MetadataPending,
            // A cancellation cannot undo an already linearized commit.
            (MetadataPending, CommitConfirmed) => Committed,
            // The cancelled queued snapshot is a projection: no reservation or
            // IO exists. Confirm its discard against the underlying state,
            // without allowing a second abort of an already terminal operation.
            (Cancelled, AbortConfirmed) if self.progress == WaitingCapacity => Cancelled,
            (WaitingCapacity | Reserved | InFlight | Fenced | MetadataPending, AbortConfirmed) => {
                if cancelled { Cancelled } else { Failed }
            }
            (Reserved | InFlight, CapacityUnavailable) => if cancelled { Cancelled } else { WaitingCapacity },
            (Reserved | InFlight | Fenced | MetadataPending, CompletionUnknown) => Quarantined,
            (Quarantined, ReconciledCommitted) if self.unknown_from == Some(MetadataPending) => Committed,
            (Quarantined, ReconciledAborted) => if cancelled { Cancelled } else { Failed },
            _ => return Err(ContractError("invalid lifecycle transition")),
        };
        self.unknown_from = if next == Quarantined { Some(current) } else { None };
        self.progress = next;
        Ok(self.snapshot(cancelled))
    }

    pub fn acknowledge(&mut self, cancelled: bool) -> Result<(), ContractError> {
        if !self.snapshot(cancelled).progress.terminal() {
            return Err(ContractError("cannot acknowledge an unresolved operation"));
        }
        self.acknowledged = true;
        Ok(())
    }
}

#[cfg(test)]
mod queued_cancel_confirmation_tests {
    use super::*;
    #[test]
    fn cancellation_projection_can_confirm_only_original_queued_abort() {
        let mut queued=ExecutionState::new();
        assert_eq!(queued.snapshot(true).progress,Progress::Cancelled);
        assert_eq!(queued.apply(Event::AbortConfirmed,true).unwrap().progress,Progress::Cancelled);
        assert!(queued.apply(Event::AbortConfirmed,true).is_err());
        let mut failure=ExecutionState::new();
        assert_eq!(failure.apply(Event::AbortConfirmed,false).unwrap().progress,Progress::Failed);
        assert!(failure.apply(Event::AbortConfirmed,true).is_err());
        let mut unknown=ExecutionState::new();
        unknown.apply(Event::Reserve,false).unwrap();unknown.apply(Event::Launch,false).unwrap();
        unknown.apply(Event::CompletionUnknown,false).unwrap();
        assert!(unknown.apply(Event::AbortConfirmed,true).is_err());
        assert_eq!(unknown.snapshot(true).progress,Progress::Quarantined);
    }
}

use super::{operation::Operation, Event, Snapshot};
use crate::core::contract::ContractError;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub requests: usize,
    pub operations_per_request: usize,
    pub batch: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationSpec {
    pub sequence: u64,
    /// Computed from canonical payload by the adapter, not an unchecked client hash.
    pub digest: [u8; 32],
}

#[derive(Clone, Default, PartialEq, Eq)]
struct Request {
    cancelled: bool,
    released: bool,
    operations: BTreeMap<u64, Operation>,
}

/// One authenticated incarnation; request IDs are positive monotonic sequences
/// within it, not session IDs. A later request may use the same session without
/// inheriting an earlier request's cancellation. Replays must route to this same
/// state. The service registry must reject retired incarnation recreation.
///
/// This bounded reducer owns only logical progress. It does not own allocations,
/// survive process exit, or prove that outstanding physical leases drained.
pub struct ClientState {
    incarnation: [u8; 16],
    limits: Limits,
    closed: bool,
    retired_through: u64,
    requests: BTreeMap<u64, Request>,
}

/// Trusted owner/executor commands, never an unvalidated client wire protocol.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transition { pub operation: u64, pub events: Vec<Event> }

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Submit { request: u64, batch: Vec<OperationSpec> },
    Cancel { request: u64 },
    Close,
    Apply { request: u64, operation: u64, event: Event },
    ApplyBatch { request: u64, transitions: Vec<Transition> },
    Acknowledge { request: u64, operations: Vec<u64> },
    ReleaseConfirmed { request: u64 },
    Retire { through: u64 },
}

enum Update { Request(u64, Request), Close, Retire(u64), None }

/// Exclusive borrow prevents another command from changing the state between
/// batch preflight and commit. Dropping it leaves the reducer untouched.
pub struct PreparedCommand<'a> {
    state: &'a mut ClientState,
    update: Update,
    reply: Vec<Snapshot>,
}
impl PreparedCommand<'_> {
    pub fn changed(&self) -> bool { !matches!(self.update, Update::None) }
    pub fn commit(self) -> Vec<Snapshot> {
        match self.update {
            Update::Request(id, request) => { self.state.requests.insert(id, request); }
            Update::Close => self.state.closed = true,
            Update::Retire(through) => {
                self.state.requests.retain(|id, _| *id > through);
                self.state.retired_through = through;
            }
            Update::None => (),
        }
        self.reply
    }
}

impl ClientState {
    pub fn new(incarnation: [u8; 16], limits: Limits) -> Result<Self, ContractError> {
        if limits.requests == 0 || limits.operations_per_request == 0 || limits.batch == 0
            || limits.batch > limits.operations_per_request {
            return Err(ContractError("invalid lifecycle limits"));
        }
        Ok(Self { incarnation, limits, closed: false, retired_through: 0, requests: BTreeMap::new() })
    }

    pub fn incarnation(&self) -> [u8; 16] { self.incarnation }
    pub fn closed(&self) -> bool { self.closed }

    /// Stage only the affected request (bounded by operations_per_request),
    /// not a clone of every owner/request. Reuses the same transition validation
    /// as direct callers; no filesystem or network work belongs here.
    pub fn prepare(&mut self, command: &Command) -> Result<PreparedCommand<'_>, ContractError> {
        let request = match command {
            Command::Submit { request, .. } | Command::Cancel { request }
            | Command::Apply { request, .. } | Command::ApplyBatch { request, .. } | Command::Acknowledge { request, .. }
            | Command::ReleaseConfirmed { request } => Some(*request),
            _ => None,
        };
        let (update, reply) = if let Some(id) = request {
            let existing = self.requests.get(&id);
            let mut shadow = ClientState { incarnation: self.incarnation,
                limits: Limits { requests: self.limits.requests - self.requests.len() + usize::from(existing.is_some()), ..self.limits },
                closed: self.closed, retired_through: self.retired_through,
                requests: existing.map(|value| (id, value.clone())).into_iter().collect() };
            let reply = match command {
                Command::Submit { batch, .. } => shadow.submit_batch(id, batch)?,
                Command::Cancel { .. } => { shadow.cancel(id)?; Vec::new() }
                Command::Apply { operation, event, .. } => vec![shadow.apply(id, *operation, *event)?],
                Command::ApplyBatch { transitions, .. } => {
                    if transitions.is_empty() || transitions.len() > shadow.limits.batch {
                        return Err(ContractError("invalid transition batch size"));
                    }
                    let mut seen = BTreeSet::new();
                    for step in transitions {
                        if !seen.insert(step.operation) || step.events.is_empty() || step.events.len() > 4 {
                            return Err(ContractError("invalid or duplicate transition sequence"));
                        }
                    }
                    // Shadow is discarded on any error: no earlier operation or
                    // event in this batch can become visible on partial failure.
                    let mut replies = Vec::with_capacity(transitions.len());
                    for step in transitions {
                        let mut snapshot = None;
                        for event in &step.events { snapshot = Some(shadow.apply(id, step.operation, *event)?); }
                        replies.push(snapshot.unwrap());
                    }
                    replies
                }
                Command::Acknowledge { operations, .. } => { shadow.acknowledge(id, operations)?; Vec::new() }
                Command::ReleaseConfirmed { .. } => { shadow.release_confirmed(id)?; Vec::new() }
                _ => unreachable!(),
            };
            let next = shadow.requests.remove(&id).expect("validated request command");
            (if existing == Some(&next) { Update::None } else { Update::Request(id, next) }, reply)
        } else {
            let update = match command {
                Command::Close => if self.closed { Update::None } else { Update::Close },
                Command::Retire { through } => {
                    if *through < self.retired_through { return Err(ContractError("retirement cannot regress")); }
                    if self.requests.range(..=*through).any(|(_, r)| !r.released) {
                        return Err(ContractError("retirement includes unreleased requests"));
                    }
                    if *through == self.retired_through { Update::None } else { Update::Retire(*through) }
                }
                _ => unreachable!(),
            };
            (update, Vec::new())
        };
        Ok(PreparedCommand { state: self, update, reply })
    }

    fn validate_request(&self, request: u64) -> Result<(), ContractError> {
        if request <= self.retired_through {
            return Err(ContractError("request sequence retired"));
        }
        Ok(())
    }

    fn allow_new_request(&self) -> Result<(), ContractError> {
        if self.closed { return Err(ContractError("client incarnation closed")); }
        if self.requests.len() >= self.limits.requests {
            return Err(ContractError("request state full; acknowledge and retire results"));
        }
        Ok(())
    }

    /// All preflight checks precede mutation. Identical retries return the same
    /// operation; changed payloads, duplicate IDs and capacity failure admit none.
    /// No addresses, page pins or worker permits are retained while pending.
    pub fn submit_batch(&mut self, request: u64, batch: &[OperationSpec]) -> Result<Vec<Snapshot>, ContractError> {
        self.validate_request(request)?;
        if batch.is_empty() || batch.len() > self.limits.batch {
            return Err(ContractError("invalid operation batch size"));
        }
        let existing = self.requests.get(&request);
        if existing.is_none() { self.allow_new_request()?; }
        let mut ids = BTreeSet::new();
        let mut added = 0;
        for spec in batch {
            if !ids.insert(spec.sequence) { return Err(ContractError("duplicate operation in batch")); }
            if let Some(op) = existing.and_then(|r| r.operations.get(&spec.sequence)) {
                if op.digest != spec.digest { return Err(ContractError("operation payload changed")); }
            } else {
                if self.closed || existing.is_some_and(|r| r.cancelled || r.released) {
                    return Err(ContractError("request no longer accepts operations"));
                }
                added += 1;
            }
        }
        let count = existing.map_or(0, |r| r.operations.len());
        if added > self.limits.operations_per_request - count {
            return Err(ContractError("operation state full"));
        }
        let r = self.requests.entry(request).or_default();
        for spec in batch {
            r.operations.entry(spec.sequence).or_insert_with(|| Operation::new(spec.digest));
        }
        Ok(batch.iter().map(|s| r.operations[&s.sequence].snapshot(self.closed || r.cancelled)).collect())
    }

    /// Polling never executes work or changes ownership. A poll socket closing
    /// has no lifecycle event; only authenticated owner loss calls close().
    pub fn poll(&self, request: u64, operations: &[u64]) -> Result<Vec<Snapshot>, ContractError> {
        self.validate_request(request)?;
        if operations.is_empty() || operations.len() > self.limits.batch {
            return Err(ContractError("invalid poll batch size"));
        }
        let r = self.requests.get(&request).ok_or(ContractError("unknown request"))?;
        operations.iter().map(|id| r.operations.get(id)
            .map(|op| op.snapshot(self.closed || r.cancelled))
            .ok_or(ContractError("unknown operation"))).collect()
    }

    /// One request lookup and flag update, including future operations, without
    /// scanning its operations. The executor must
    /// drain launched work in bounded waves; this does not free physical bytes.
    pub fn cancel(&mut self, request: u64) -> Result<(), ContractError> {
        self.validate_request(request)?;
        if !self.requests.contains_key(&request) { self.allow_new_request()?; }
        // Close permanently cancels all retained requests. Repeating request
        // cancellation afterwards adds no authority or state.
        if self.closed { return Ok(()); }
        self.requests.entry(request).or_default().cancelled = true;
        Ok(())
    }

    /// Incarnation control loss, NOT poll disconnection. Repeated close is safe;
    /// existing operations remain queryable and trusted completions can drain.
    pub fn close(&mut self) { self.closed = true; }

    pub fn apply(&mut self, request: u64, operation: u64, event: Event) -> Result<Snapshot, ContractError> {
        let r = self.requests.get_mut(&request).ok_or(ContractError("unknown request"))?;
        r.operations.get_mut(&operation).ok_or(ContractError("unknown operation"))?
            .apply(event, self.closed || r.cancelled)
    }

    pub fn acknowledge(&mut self, request: u64, operations: &[u64]) -> Result<(), ContractError> {
        // Preflight the entire batch; partial ACK on a malformed request is forbidden.
        let snapshots = self.poll(request, operations)?;
        if snapshots.iter().any(|s| !s.progress.terminal()) {
            return Err(ContractError("cannot acknowledge unresolved operations"));
        }
        let r = self.requests.get_mut(&request).unwrap();
        for id in operations { r.operations.get_mut(id).unwrap().acknowledge(self.closed || r.cancelled)?; }
        Ok(())
    }

    /// Trusted release coordinator only, after checking all physical leases and
    /// handoffs. ACK by itself never means bytes may be recycled. A release with
    /// no operations also closes a cancel-before-submit tombstone.
    pub fn release_confirmed(&mut self, request: u64) -> Result<(), ContractError> {
        let r = self.requests.get_mut(&request).ok_or(ContractError("unknown request"))?;
        if r.operations.values().any(|op| !op.snapshot(self.closed || r.cancelled).acknowledged) {
            return Err(ContractError("request has unacknowledged operations"));
        }
        r.released = true;
        Ok(())
    }

    /// Explicit client retirement promise, not a TTL. The watermark rejects all
    /// late submits (including unseen IDs) after removing acknowledged records.
    pub fn retire_through(&mut self, sequence: u64) -> Result<(), ContractError> {
        if sequence < self.retired_through { return Err(ContractError("retirement cannot regress")); }
        if self.requests.range(..=sequence).any(|(_, r)| !r.released) {
            return Err(ContractError("retirement includes unreleased requests"));
        }
        self.requests.retain(|id, _| *id > sequence);
        self.retired_through = sequence;
        Ok(())
    }
}

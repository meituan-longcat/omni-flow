//! Bounded completion coverage for trusted executors. No timer, cancellation
//! request or serialized client claim can stand in for a physical fence.
use crate::core::contract::ContractError;
use std::{collections::BTreeSet, sync::atomic::{AtomicU64, Ordering}};

static NEXT_SET: AtomicU64 = AtomicU64::new(1);
const MAX_FENCES: usize = 8192;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Stage { Producer, Copy, Permute, Transfer, Durability, Release }

/// Describes coverage, not an external event handle. The owning executor must
/// retain the exact allocation/generation/descriptors and validate real events.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Requirement {
    pub rank: Option<u32>,
    pub component: u32,
    pub stage: Stage,
    pub part: u32,
}

/// In-process set-scoped token, minted only after whole-plan validation.
/// Not deserializable and never accepted as client-provided hardware proof.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Ticket { set: u64, index: u32 }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FenceState { Planned, InFlight, Complete, FailedSafe, Unknown, NotSubmitted }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Observation { Complete, FailedSafe, Unknown }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetState { Pending, Complete, FailedSafe, Quarantined }

pub struct CompletionSet {
    id: u64,
    requirements: Vec<Requirement>,
    states: Vec<FenceState>,
    pending: usize,
    failed: usize,
    unknown: usize,
    admission_closed: bool,
}
impl CompletionSet {
    pub fn new(requirements: &[Requirement]) -> Result<Self, ContractError> {
        if requirements.is_empty() || requirements.len() > MAX_FENCES {
            return Err(ContractError("invalid completion coverage size"));
        }
        let mut distinct = BTreeSet::new();
        if requirements.iter().any(|r| !distinct.insert(*r)) {
            return Err(ContractError("duplicate completion requirement"));
        }
        let id = NEXT_SET.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| ContractError("completion identity exhausted"))?;
        Ok(Self { id, requirements: requirements.to_vec(), states: vec![FenceState::Planned; requirements.len()],
            pending: requirements.len(), failed: 0, unknown: 0, admission_closed: false })
    }
    pub fn tickets(&self) -> impl Iterator<Item = Ticket> + '_ {
        (0..self.states.len()).map(|index| Ticket { set: self.id, index: index as u32 })
    }
    fn index(&self, ticket: Ticket) -> Result<usize, ContractError> {
        if ticket.set != self.id || ticket.index as usize >= self.states.len() {
            return Err(ContractError("foreign or stale completion ticket"));
        }
        Ok(ticket.index as usize)
    }
    pub fn requirement(&self, ticket: Ticket) -> Result<Requirement, ContractError> {
        Ok(self.requirements[self.index(ticket)?])
    }
    pub fn fence_state(&self, ticket: Ticket) -> Result<FenceState, ContractError> {
        Ok(self.states[self.index(ticket)?])
    }
    pub fn state(&self) -> SetState {
        if self.unknown != 0 { SetState::Quarantined }
        else if self.pending != 0 { SetState::Pending }
        else if self.failed != 0 { SetState::FailedSafe }
        else { SetState::Complete }
    }
    /// Preflight every member before recording any physical submission.
    pub fn start_batch(&mut self, tickets: &[Ticket]) -> Result<(), ContractError> {
        if self.admission_closed || self.failed != 0 || self.unknown != 0 {
            return Err(ContractError("completion admission is closed"));
        }
        if tickets.is_empty() || tickets.len() > self.states.len() {
            return Err(ContractError("invalid completion submission size"));
        }
        let mut seen = BTreeSet::new();
        for ticket in tickets {
            let index = self.index(*ticket)?;
            if !seen.insert(index) || self.states[index] != FenceState::Planned {
                return Err(ContractError("duplicate or already submitted fence"));
            }
        }
        for ticket in tickets { self.states[ticket.index as usize] = FenceState::InFlight; }
        Ok(())
    }
    /// Trusted backend observations only. Conflicting replays and old attempts
    /// reject the whole observation batch; Unknown cannot become safe via retry.
    pub fn observe_batch(&mut self, observations: &[(Ticket, Observation)]) -> Result<(), ContractError> {
        if observations.is_empty() || observations.len() > self.states.len() {
            return Err(ContractError("invalid completion observation size"));
        }
        let mut seen = BTreeSet::new();
        for (ticket, observation) in observations {
            let index = self.index(*ticket)?;
            let next = observed(*observation);
            if !seen.insert(index) || !matches!(self.states[index], FenceState::InFlight) && self.states[index] != next {
                return Err(ContractError("unsubmitted fence or conflicting completion replay"));
            }
        }
        for (ticket, observation) in observations {
            self.apply_observation(ticket.index as usize, *observation);
        }
        Ok(())
    }
    /// Allocation-free path for one native callback after its byte/event check.
    pub fn observe(&mut self, ticket: Ticket, observation: Observation) -> Result<(), ContractError> {
        let index = self.index(ticket)?;
        let state = self.states[index];
        if state == observed(observation) { return Ok(()); }
        if state != FenceState::InFlight { return Err(ContractError("unsubmitted fence or conflicting completion replay")); }
        self.apply_observation(index, observation);
        Ok(())
    }
    fn apply_observation(&mut self, index: usize, observation: Observation) {
        if self.states[index] != FenceState::InFlight { return; }
        self.states[index] = observed(observation); self.pending -= 1;
        match observation { Observation::Complete => (), Observation::FailedSafe => self.failed += 1,
            Observation::Unknown => self.unknown += 1 }
    }
    /// Only not-yet-submitted work can be cancelled without a fence. In-flight
    /// work stays pending/quarantined and must still be drained by its executor.
    pub fn cancel_unsubmitted(&mut self) {
        self.admission_closed = true;
        for state in &mut self.states {
            if *state == FenceState::Planned {
                *state = FenceState::NotSubmitted; self.pending -= 1; self.failed += 1;
            }
        }
    }
}
fn observed(observation: Observation) -> FenceState {
    match observation { Observation::Complete => FenceState::Complete,
        Observation::FailedSafe => FenceState::FailedSafe, Observation::Unknown => FenceState::Unknown }
}

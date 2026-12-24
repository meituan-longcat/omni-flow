//! Generation-scoped ingress lifecycle. This reducer stores handler identities;
//! callback ownership lives in the execution layer. No user callback runs while
//! mutating these maps, and retirement never weakens a terminal fence.
use super::MessageFamily;
use crate::protocol::{Event, RequestKey, ResultKind, TerminalStatus};
use crate::{nonempty, Error, Result};
use ahash::{AHashMap, AHashSet};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetirementLease {
    pub request: RequestKey,
    pub generation: u64,
    pub lease_id: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetirementResult {
    pub accepted: bool,
    pub generation: Option<u64>,
    pub handlers_removed: usize,
}
#[derive(Clone, Debug)]
pub struct TerminalTombstone {
    pub marked_at: Instant,
    pub graph_id: Option<String>,
    pub terminal_status: Option<TerminalStatus>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngressDisposition {
    Open,
    AcknowledgeTail,
    CancelledDataTail,
    Closing,
    Retiring,
    Terminal,
}
#[derive(Default)]
struct RequestState {
    graph_id: Option<String>,
    generation: u64,
    handlers: AHashMap<String, u64>,
    closing: bool,
    retirement: AHashMap<u64, RetirementLease>,
    hint: Option<TerminalStatus>,
    terminal: Option<TerminalTombstone>,
    bootstrap: Option<u64>,
    bootstrap_handlers: AHashSet<String>,
    bootstrapped: bool,
    retired_at: Option<Instant>,
    // Physical cleanup proof, distinct from a logical terminal/cancel marker.
    cleanup_confirmed: Option<String>,
    cleanup_retirement: Option<RetirementLease>,
    // Idle participant retirement is not the graph owner's final cleanup.
    // Keep its small physical receipt until that owner observes completion.
    cleanup_acknowledged: bool,
}
pub struct IngressLifecycle {
    requests: AHashMap<RequestKey, RequestState>,
    expiry: VecDeque<(Instant, RequestKey)>,
    ttl: Duration,
    next_generation: u64,
    next_lease: u64,
}
impl IngressLifecycle {
    pub fn retained_count(&self) -> usize { self.requests.len() }
    pub fn terminal_ttl_s(&self) -> f64 {
        self.ttl.as_secs_f64()
    }
    pub fn new(ttl: Duration) -> Result<Self> {
        if ttl.is_zero() {
            return Err(Error::Runtime("terminal retention must be positive".into()));
        }
        Ok(Self {
            requests: AHashMap::new(),
            expiry: VecDeque::new(),
            ttl,
            next_generation: 0,
            next_lease: 0,
        })
    }
    fn fresh_generation(&mut self) -> u64 {
        self.next_generation += 1;
        self.next_generation
    }
    fn state(&mut self, request: &RequestKey) -> &mut RequestState {
        if !self.requests.contains_key(request) {
            let generation = self.fresh_generation();
            self.requests.insert(
                request.clone(),
                RequestState {
                    generation,
                    ..Default::default()
                },
            );
        }
        self.requests.get_mut(request).unwrap()
    }
    fn check_mutation(state: &RequestState, generation: Option<u64>) -> Result<()> {
        if state.terminal.is_some() || generation.is_some_and(|g| g != state.generation) {
            return Err(Error::Runtime(
                "request became terminal or registration generation is stale".into(),
            ));
        }
        Ok(())
    }
    pub fn bind_graph(
        &mut self,
        request: &RequestKey,
        graph: &str,
        generation: Option<u64>,
    ) -> Result<u64> {
        nonempty(graph, "graph_id")?;
        let state = self.state(request);
        Self::check_mutation(state, generation)?;
        if state.graph_id.as_deref().is_some_and(|g| g != graph) {
            return Err(Error::Protocol(
                "request is already bound to another graph".into(),
            ));
        }
        state.graph_id = Some(graph.into());
        state.cleanup_confirmed = None;
        state.cleanup_retirement = None;
        state.cleanup_acknowledged = false;
        state.retired_at = None;
        Ok(state.generation)
    }
    pub fn graph_id(&self, request: &RequestKey) -> Option<&str> {
        self.requests
            .get(request)
            .and_then(|s| s.graph_id.as_deref())
    }
    pub fn registration_generation(&self, request: &RequestKey, graph: &str) -> Option<u64> {
        self.requests
            .get(request)
            .filter(|state| state.graph_id.as_deref() == Some(graph))
            .map(|state| state.generation)
    }
    pub fn tombstones(&self) -> Vec<(RequestKey, TerminalTombstone)> {
        self.requests
            .iter()
            .filter_map(|(request, state)| {
                state
                    .terminal
                    .as_ref()
                    .map(|terminal| (request.clone(), terminal.clone()))
            })
            .collect()
    }
    pub fn nodes(&self, request: &RequestKey) -> Vec<String> {
        self.requests
            .get(request)
            .map_or_else(Vec::new, |state| state.handlers.keys().cloned().collect())
    }
    pub fn bindings(&self) -> Vec<(RequestKey, String, u64)> {
        self.requests
            .iter()
            .filter_map(|(request, state)| {
                state
                    .graph_id
                    .as_ref()
                    .map(|graph| (request.clone(), graph.clone(), state.generation))
            })
            .collect()
    }
    pub fn closing_requests(&self) -> Vec<RequestKey> {
        self.requests
            .iter()
            .filter_map(|(request, state)| state.closing.then(|| request.clone()))
            .collect()
    }
    pub fn retirement_leases(&self) -> Vec<RetirementLease> {
        self.requests
            .values()
            .flat_map(|state| state.retirement.values().cloned())
            .collect()
    }
    pub(crate) fn request_retirement_leases(&self, request: &RequestKey) -> Vec<RetirementLease> {
        self.requests.get(request).map(|state| state.retirement.values().cloned().collect()).unwrap_or_default()
    }
    pub(crate) fn retirement_pending_or_terminal(&self, request: &RequestKey) -> bool {
        self.requests.get(request).is_some_and(|state|
            !state.retirement.is_empty() || state.terminal.is_some())
    }
    pub fn retained_graph_id(&self, request: &RequestKey) -> Option<&str> {
        self.requests.get(request).and_then(|s| {
            s.graph_id
                .as_deref()
                .or_else(|| s.terminal.as_ref().and_then(|t| t.graph_id.as_deref()))
        })
    }
    pub fn register(
        &mut self,
        request: &RequestKey,
        node: String,
        handler: u64,
        generation: Option<u64>,
    ) -> Result<Option<u64>> {
        let state = self.state(request);
        Self::check_mutation(state, generation)?;
        if generation.is_some_and(|g| Some(g) == state.bootstrap) {
            state.bootstrap_handlers.insert(node.clone());
        }
        Ok(state.handlers.insert(node, handler))
    }
    pub fn unregister(&mut self, request: &RequestKey, node: &str) -> Option<u64> {
        self.requests
            .get_mut(request)
            .and_then(|s| s.handlers.remove(node))
    }
    pub fn handler(&self, request: &RequestKey, node: &str) -> Option<u64> {
        self.requests
            .get(request)
            .and_then(|s| s.handlers.get(node))
            .copied()
    }
    /// Single-lookup inspection for the hot read-path dispatch check.
    /// Returns `(retained_graph_id, disposition, handler_id)`.
    #[inline]
    pub(crate) fn inspect_dispatch(
        &self,
        event: &Event,
        node: &str,
    ) -> (Option<&str>, IngressDisposition, Option<u64>) {
        let Some(state) = self.requests.get(event.request()) else {
            return (None, IngressDisposition::Open, None);
        };
        let graph_id = state
            .graph_id
            .as_deref()
            .or_else(|| state.terminal.as_ref().and_then(|t| t.graph_id.as_deref()));
        let disposition = Self::disposition_for_state(state, event);
        let handler = state.handlers.get(node).copied();
        (graph_id, disposition, handler)
    }
    pub fn begin_bootstrap(&mut self, request: &RequestKey, graph: &str) -> Result<(u64, bool)> {
        let state = self.state(request);
        Self::check_mutation(state, None)?;
        if state.graph_id.as_deref().is_some_and(|g| g != graph) {
            return Err(Error::Protocol("bootstrap graph identity changed".into()));
        }
        if state.bootstrapped {
            return Err(Error::Runtime(
                "no handler: bootstrap already completed without requested handler".into(),
            ));
        }
        if let Some(generation) = state.bootstrap {
            return Ok((generation, false));
        }
        state.cleanup_confirmed = None;
        state.cleanup_retirement = None;
        state.cleanup_acknowledged = false;
        state.bootstrap = Some(state.generation);
        state.graph_id = Some(graph.into());
        Ok((state.generation, true))
    }
    pub fn finish_bootstrap(
        &mut self,
        request: &RequestKey,
        node: &str,
        generation: u64,
    ) -> Result<()> {
        let state = self
            .requests
            .get_mut(request)
            .ok_or_else(|| Error::Runtime("bootstrap request disappeared".into()))?;
        Self::check_mutation(state, Some(generation))?;
        if !state.handlers.contains_key(node) {
            return Err(Error::Runtime("bootstrap did not register handler".into()));
        }
        state.bootstrapped = true;
        state.bootstrap = None;
        state.bootstrap_handlers.clear();
        Ok(())
    }
    pub fn abort_bootstrap(&mut self, request: &RequestKey, generation: u64) -> Vec<u64> {
        let next = self.fresh_generation();
        let Some(state) = self.requests.get_mut(request) else {
            return vec![];
        };
        if state.bootstrap != Some(generation) {
            return vec![];
        }
        let removed = state
            .bootstrap_handlers
            .drain()
            .filter_map(|node| state.handlers.remove(&node))
            .collect();
        state.bootstrap = None;
        state.bootstrapped = false;
        state.graph_id = None;
        if state.terminal.is_none() {
            state.generation = next;
        }
        removed
    }
    pub fn begin_closing(&mut self, request: &RequestKey) -> Result<()> {
        let state = self
            .requests
            .get_mut(request)
            .ok_or_else(|| Error::Runtime("unknown request cannot close".into()))?;
        if state.terminal.is_none() {
            if state.graph_id.is_none() {
                return Err(Error::Runtime("unknown request cannot close".into()));
            }
            state.closing = true;
        }
        Ok(())
    }
    pub fn mark_terminal_status(
        &mut self,
        request: &RequestKey,
        status: TerminalStatus,
    ) -> Result<()> {
        self.record_terminal_status(request, status, false)
    }
    pub fn mark_participant_status(&mut self, request: &RequestKey, status: TerminalStatus) -> Result<()> {
        self.record_terminal_status(request, status, true)
    }
    fn record_terminal_status(&mut self, request: &RequestKey, status: TerminalStatus, candidate: bool) -> Result<()> {
        let state = self
            .requests
            .get_mut(request)
            .ok_or_else(|| Error::Runtime("unknown request cannot fix terminal status".into()))?;
        if let Some(terminal) = &mut state.terminal {
            // A delayed participant notification cannot rewrite an accepted
            // owner outcome; explicit terminal publication remains strict.
            if candidate { return Ok(()); }

            if terminal.terminal_status.is_some_and(|old| old != status) {
                return Err(Error::Protocol(
                    "terminal status conflicts with accepted terminal".into(),
                ));
            }
            terminal.terminal_status = Some(status);
            return Ok(());
        }
        if state.graph_id.is_none() && !state.closing && state.retirement.is_empty() {
            return Err(Error::Runtime(
                "unknown request cannot fix terminal status".into(),
            ));
        }
        if candidate {
            // Lifecycle state and transport publication have separate lock
            // scopes. Reordered local notifications must merge monotonically.
            state.hint = Some(state.hint.map_or(status, |old| old.merge_candidate(status)));
            return Ok(());
        }
        if state.hint.is_some_and(|old| {
            old != status && !(old == TerminalStatus::Failed && status == TerminalStatus::Cancelled)
        }) {
            return Err(Error::Protocol(
                "terminal status conflicts with locally fixed outcome".into(),
            ));
        }
        state.hint = Some(status);
        Ok(())
    }
    pub fn begin_retiring(&mut self, request: &RequestKey) -> Result<RetirementLease> {
        self.next_lease += 1;
        let lease_id = self.next_lease;
        let state = self
            .requests
            .get_mut(request)
            .ok_or_else(|| Error::Runtime("unknown request cannot retire".into()))?;
        if state.terminal.is_none() && state.graph_id.is_none() {
            return Err(Error::Runtime("unknown request cannot retire".into()));
        }
        let lease = RetirementLease {
            request: request.clone(),
            generation: state.generation,
            lease_id,
        };
        if state.terminal.is_none() {
            state.retirement.insert(lease_id, lease.clone());
        }
        Ok(lease)
    }
    fn owns(state: &RequestState, request: &RequestKey, lease: &RetirementLease) -> bool {
        &lease.request == request
            && state.generation == lease.generation
            && state.retirement.get(&lease.lease_id) == Some(lease)
    }
    pub(crate) fn owns_retirement(&self, request: &RequestKey, lease: &RetirementLease) -> bool {
        self.requests
            .get(request)
            .is_some_and(|state| Self::owns(state, request, lease))
    }
    pub fn cancel_retiring(&mut self, request: &RequestKey, lease: &RetirementLease) -> bool {
        let Some(state) = self.requests.get_mut(request) else {
            return false;
        };
        if state.terminal.is_some() || !Self::owns(state, request, lease) {
            return false;
        }
        state.retirement.remove(&lease.lease_id);
        true
    }
    pub fn disposition(&self, event: &Event) -> IngressDisposition {
        let Some(state) = self.requests.get(event.request()) else {
            return IngressDisposition::Open;
        };
        Self::disposition_for_state(state, event)
    }
    #[inline]
    fn disposition_for_state(state: &RequestState, event: &Event) -> IngressDisposition {
        let family = MessageFamily::for_event(event);
        let status = state
            .terminal
            .as_ref()
            .and_then(|t| t.terminal_status)
            .or(state.hint);
        if family == MessageFamily::Data && status == Some(TerminalStatus::Cancelled) {
            return IngressDisposition::CancelledDataTail;
        }
        if matches!(status,Some(TerminalStatus::Cancelled | TerminalStatus::Failed))
            && matches!(event,Event::ResultEnvelope(v) if matches!(v.kind,ResultKind::Wait | ResultKind::BusinessFinish)) {
            return IngressDisposition::AcknowledgeTail;
        }
        let control = matches!(event, Event::WorkBatch(_))
            || matches!(event,Event::ResultEnvelope(v) if matches!(v.kind,ResultKind::Error|ResultKind::SystemFinish));
        if state.terminal.is_some() {
            // A participant can finish physical retirement before the origin's
            // concurrently sent fence arrives. A tombstone acknowledges only
            // an already satisfied control outcome; it must not re-bootstrap
            // business work or turn a successful request into cancellation.
            let settled_fence = matches!(event, Event::WorkBatch(v)
                if v.opened.is_empty() && v.closed.is_empty()
                    && v.terminal_status.is_some()
                    && (v.terminal_status == status
                        || status == Some(TerminalStatus::Cancelled)
                            && v.terminal_status == Some(TerminalStatus::Failed)));
            if settled_fence || matches!(family, MessageFamily::Settlement | MessageFamily::Lease)
                || matches!(event,Event::WorkBatch(v) if status==Some(TerminalStatus::Cancelled)&&!v.closed.is_empty()&&v.opened.is_empty())
            {
                return IngressDisposition::AcknowledgeTail;
            }
            return IngressDisposition::Terminal;
        }
        if state.closing && !control {
            return if matches!(family, MessageFamily::Settlement | MessageFamily::Lease) {
                IngressDisposition::AcknowledgeTail
            } else {
                IngressDisposition::Closing
            };
        }
        if !state.retirement.is_empty() && !control {
            return IngressDisposition::Retiring;
        }
        IngressDisposition::Open
    }
    pub fn mark_terminal(
        &mut self,
        request: &RequestKey,
        status: Option<TerminalStatus>,
        now: Instant,
    ) -> Result<Vec<u64>> {
        let next = self.fresh_generation();
        let state = self.state(request);
        if state.hint.is_some() && status.is_some() && state.hint != status {
            return Err(Error::Protocol(
                "terminal status conflicts with local hint".into(),
            ));
        }
        let status = status.or(state.hint);
        if let Some(existing) = &mut state.terminal {
            if status.is_some()
                && existing.terminal_status.is_some()
                && status != existing.terminal_status
            {
                return Err(Error::Protocol(
                    "terminal status conflicts with accepted terminal".into(),
                ));
            }
            if existing.terminal_status.is_none() {
                existing.terminal_status = status;
            }
            state.hint = None;
            return Ok(vec![]);
        }
        state.terminal = Some(TerminalTombstone {
            marked_at: now,
            graph_id: state.graph_id.clone(),
            terminal_status: status,
        });
        state.hint = None;
        state.closing = false;
        state.retirement.clear();
        state.retired_at = None;
        state.generation = next;
        let removed = state
            .bootstrap_handlers
            .drain()
            .filter_map(|node| state.handlers.remove(&node))
            .collect();
        if state.bootstrap.take().is_some() {
            state.graph_id = None;
        }
        state.bootstrapped = false;
        self.expiry.push_back((now, request.clone()));
        Ok(removed)
    }
    pub fn cleanup_request(&mut self, request: &RequestKey, now: Instant) -> Result<Vec<u64>> {
        let mut removed = self.mark_terminal(request, None, now)?;
        let state = self.requests.get_mut(request).unwrap();
        removed.extend(state.handlers.drain().map(|(_, id)| id));
        state.graph_id = None;
        state.bootstrap = None;
        Ok(removed)
    }
    pub fn retire_request(
        &mut self,
        request: &RequestKey,
        lease: Option<&RetirementLease>,
        now: Instant,
    ) -> Result<(RetirementResult, Vec<u64>)> {
        let Some(state) = self.requests.get(request) else {
            return Ok((
                RetirementResult {
                    accepted: true,
                    generation: None,
                    handlers_removed: 0,
                },
                vec![],
            ));
        };
        let generation = state.generation;
        if state.terminal.is_some() {
            return Ok((
                RetirementResult {
                    accepted: true,
                    generation: Some(generation),
                    handlers_removed: 0,
                },
                vec![],
            ));
        }
        if lease.map_or(!state.retirement.is_empty(), |lease| {
            !Self::owns(state, request, lease)
        }) {
            return Ok((
                RetirementResult {
                    accepted: false,
                    generation: Some(generation),
                    handlers_removed: 0,
                },
                vec![],
            ));
        }
        if state.hint.is_some() {
            let removed = self.cleanup_request(request, now)?;
            return Ok((
                RetirementResult {
                    accepted: true,
                    generation: Some(generation),
                    handlers_removed: removed.len(),
                },
                removed,
            ));
        }
        let next = self.fresh_generation();
        let state = self.requests.get_mut(request).unwrap();
        let removed: Vec<_> = state.handlers.drain().map(|(_, id)| id).collect();
        state.graph_id = None;
        state.closing = false;
        state.retirement.clear();
        state.bootstrap = None;
        state.bootstrap_handlers.clear();
        state.bootstrapped = false;
        state.generation = next;
        state.retired_at = Some(now);
        self.expiry.push_back((now, request.clone()));
        Ok((
            RetirementResult {
                accepted: true,
                generation: Some(generation),
                handlers_removed: removed.len(),
            },
            removed,
        ))
    }
    pub fn rollback_registration(
        &mut self,
        request: &RequestKey,
        graph: &str,
        generation: u64,
        lease: Option<&RetirementLease>,
    ) -> bool {
        let Some(state) = self.requests.get_mut(request) else {
            return false;
        };
        if state.terminal.is_some()
            || state.hint.is_some()
            || state.generation != generation
            || state.graph_id.as_deref() != Some(graph)
            || !state.handlers.is_empty()
            || state.closing
        {
            return false;
        }
        if let Some(lease) = lease {
            if state.retirement.len() != 1 || !Self::owns(state, request, lease) {
                return false;
            }
            state.retirement.remove(&lease.lease_id);
        } else if !state.retirement.is_empty() {
            return false;
        }
        state.graph_id = None;
        state.bootstrapped = false;
        // An active bootstrap still owns its generation. Otherwise Python
        // drops the failed registration's generation, fencing an older creator
        // out of the next registration even when request and graph are equal.
        if state.bootstrap.is_none() {
            let next = self.fresh_generation();
            self.requests.get_mut(request).unwrap().generation = next;
        }
        true
    }
    pub fn complete_shared_retirement(&mut self, request: &RequestKey, lease: &RetirementLease) {
        if self
            .requests
            .get(request)
            .is_some_and(|s| s.terminal.is_some() || s.hint.is_some() || s.graph_id.is_none())
        {
            return;
        }
        if !self.cancel_retiring(request, lease) {
            return;
        }
        let next = self.fresh_generation();
        if let Some(state) = self.requests.get_mut(request) {
            if !state.closing && state.retirement.is_empty() {
                state.generation = next;
                state.bootstrapped = false;
            }
        }
    }
    /// Expire acknowledged terminal records after their retention deadline.
    /// Active requests and unobserved physical cleanup receipts never age out.
    pub fn has_expired(&self, now: Instant) -> bool {
        self.expiry
            .front()
            .is_some_and(|(time, _)| now.saturating_duration_since(*time) >= self.ttl)
    }
    pub fn expire(&mut self, now: Instant) {
        while self
            .expiry
            .front()
            .is_some_and(|(time, _)| now.saturating_duration_since(*time) >= self.ttl)
        {
            let (time, request) = self.expiry.pop_front().unwrap();
            let should_remove = self.requests.get(&request).is_some_and(|s| {
                (s.cleanup_confirmed.is_none() || s.cleanup_acknowledged)
                    && (s.terminal.as_ref().is_some_and(|t| t.marked_at == time)
                        || s.retired_at == Some(time))
            });
            if should_remove {
                let state = self.requests.get_mut(&request).unwrap();
                state.terminal = None;
                state.hint = None;
                state.retired_at = None;
                state.cleanup_confirmed = None;
                state.cleanup_retirement = None;
                state.cleanup_acknowledged = false;
                if state.handlers.is_empty() && state.bootstrap.is_none() {
                    self.requests.remove(&request);
                }
            }
        }
    }
    pub fn confirm_cleanup(&mut self, request: &RequestKey, graph: &str, lease: Option<&RetirementLease>) {
        if let Some(state) = self.requests.get_mut(request) {
            state.cleanup_confirmed = Some(graph.into());
            state.cleanup_retirement = lease.cloned();
            state.cleanup_acknowledged = false;
        }
    }
    /// Start retry retention only after the owner joined physical cleanup.
    /// An unobserved receipt remains owned, even if the ordinary terminal TTL
    /// elapsed while other participants were still computing. A new binding
    /// invalidates it; transport shutdown drops any orphaned receipts.
    pub(crate) fn acknowledge_cleanup(&mut self, request: &RequestKey, graph: &str, now: Instant) -> bool {
        let Some(state) = self.requests.get_mut(request) else { return false; };
        if state.cleanup_confirmed.as_deref() != Some(graph) { return false; }
        state.cleanup_acknowledged = true;
        state.retired_at = Some(now);
        if let Some(terminal) = state.terminal.as_mut() { terminal.marked_at = now; }
        self.expiry.push_back((now, request.clone()));
        true
    }
    pub(crate) fn cleanup_retirement_confirmed(&self, request: &RequestKey, leases: &[RetirementLease]) -> bool {
        self.requests.get(request).and_then(|state| state.cleanup_retirement.as_ref())
            .is_some_and(|confirmed| leases.contains(confirmed))
    }
    pub fn cleanup_confirmed(&self, request: &RequestKey, graph: &str) -> bool {
        self.requests.get(request).is_some_and(|state| state.cleanup_confirmed.as_deref() == Some(graph))
    }
    pub fn is_terminal(&self, request: &RequestKey) -> bool {
        self.requests
            .get(request)
            .is_some_and(|s| s.terminal.is_some())
    }
    pub fn terminal_hints(&self) -> Vec<(RequestKey, TerminalStatus)> {
        self.requests
            .iter()
            .filter_map(|(request, state)| state.hint.map(|status| (request.clone(), status)))
            .collect()
    }
    pub fn retries_aborted(&self, request: &RequestKey) -> bool {
        self.requests.get(request).is_some_and(|s| {
            matches!(
                s.terminal
                    .as_ref()
                    .and_then(|t| t.terminal_status)
                    .or(s.hint),
                Some(TerminalStatus::Failed | TerminalStatus::Cancelled)
            )
        })
    }
}

#[cfg(test)]
mod registration_rollback_tests {
    use super::*;
    #[test]
    fn cancelled_business_result_tail_does_not_accept_conflicting_terminals() {
        for status in [TerminalStatus::Cancelled,TerminalStatus::Failed] {
            let request=RequestKey::new("session","late-result").unwrap();
            let mut registry=IngressLifecycle::new(Duration::from_secs(300)).unwrap();
            registry.bind_graph(&request,"graph",None).unwrap();
            registry.mark_terminal_status(&request,status).unwrap();
            for terminal in [false,true] {
                if terminal {registry.mark_terminal(&request,Some(status),Instant::now()).unwrap();}
                for kind in [ResultKind::Wait,ResultKind::BusinessFinish] {
                    let event=Event::ResultEnvelope(crate::protocol::make_result(request.clone(),0,kind,serde_json::Map::new(),None).unwrap());
                    assert_eq!(registry.disposition(&event),IngressDisposition::AcknowledgeTail);
                }
                let event=Event::ResultEnvelope(crate::protocol::make_system_finish(request.clone(),1,TerminalStatus::Succeeded,None).unwrap());
                assert_ne!(registry.disposition(&event),IngressDisposition::AcknowledgeTail);
            }
        }
    }
    #[test]
    fn rolled_back_creator_cannot_rollback_same_graph_retry() {
        let request = RequestKey::new("session", "retry").unwrap();
        let mut registry = IngressLifecycle::new(Duration::from_secs(300)).unwrap();
        let first = registry.bind_graph(&request, "graph", None).unwrap();
        assert!(registry.rollback_registration(&request, "graph", first, None));
        let second = registry.bind_graph(&request, "graph", None).unwrap();
        assert_ne!(first, second);
        assert!(!registry.rollback_registration(&request, "graph", first, None));
        assert_eq!(
            registry.registration_generation(&request, "graph"),
            Some(second)
        );
        assert!(registry.rollback_registration(&request, "graph", second, None));
    }
    #[test]
    fn active_bootstrap_keeps_its_generation_during_registration_rollback() {
        let request = RequestKey::new("session", "bootstrap").unwrap();
        let mut registry = IngressLifecycle::new(Duration::from_secs(300)).unwrap();
        let (generation, owner) = registry.begin_bootstrap(&request, "graph").unwrap();
        assert!(owner);
        assert!(registry.rollback_registration(&request, "graph", generation, None));
        assert_eq!(
            registry
                .bind_graph(&request, "graph", Some(generation))
                .unwrap(),
            generation
        );
        registry
            .register(&request, "node".into(), 1, Some(generation))
            .unwrap();
        registry
            .finish_bootstrap(&request, "node", generation)
            .unwrap();
    }
    #[test]
    fn physical_cleanup_proof_is_scoped_to_incarnation_and_owner_acknowledgement() {
        let mut lifecycle = IngressLifecycle::new(Duration::from_secs(10)).unwrap();
        let request = RequestKey::new("cleanup", "proof").unwrap();
        let now = Instant::now();
        lifecycle.bind_graph(&request, "graph", None).unwrap();
        let lease = lifecycle.begin_retiring(&request).unwrap();
        lifecycle.retire_request(&request, Some(&lease), now).unwrap();
        lifecycle.confirm_cleanup(&request, "graph", Some(&lease));
        assert!(lifecycle.cleanup_confirmed(&request, "graph"));
        assert!(!lifecycle.cleanup_confirmed(&request, "other"));
        lifecycle.begin_bootstrap(&request, "graph").unwrap();
        assert!(!lifecycle.cleanup_confirmed(&request, "graph"));
        let lease = lifecycle.begin_retiring(&request).unwrap();
        lifecycle.retire_request(&request, Some(&lease), now).unwrap();
        lifecycle.confirm_cleanup(&request, "graph", Some(&lease));
        lifecycle.bind_graph(&request, "graph", None).unwrap();
        assert!(!lifecycle.cleanup_confirmed(&request, "graph"));
        let lease = lifecycle.begin_retiring(&request).unwrap();
        lifecycle.retire_request(&request, Some(&lease), now).unwrap();
        lifecycle.confirm_cleanup(&request, "graph", Some(&lease));
        lifecycle.expire(now + Duration::from_secs(11));
        assert!(lifecycle.cleanup_confirmed(&request, "graph"));
        assert!(!lifecycle.acknowledge_cleanup(&request, "other", now + Duration::from_secs(12)));
        lifecycle.expire(now + Duration::from_secs(100));
        assert!(lifecycle.cleanup_confirmed(&request, "graph"));
        assert!(lifecycle.acknowledge_cleanup(&request, "graph", now + Duration::from_secs(100)));
        lifecycle.cleanup_request(&request, now + Duration::from_secs(100)).unwrap();
        lifecycle.expire(now + Duration::from_secs(109));
        assert!(lifecycle.cleanup_confirmed(&request, "graph"));
        lifecycle.expire(now + Duration::from_secs(111));
        assert!(!lifecycle.cleanup_confirmed(&request, "graph"));
        assert_eq!(lifecycle.retained_count(), 0);
    }

    #[test]
    fn logical_terminal_cannot_expire_an_unobserved_physical_receipt() {
        for status in [TerminalStatus::Failed, TerminalStatus::Cancelled] {
            let mut lifecycle = IngressLifecycle::new(Duration::from_secs(10)).unwrap();
            let request = RequestKey::new("cleanup", "cancelled-proof").unwrap();
            let now = Instant::now();
            lifecycle.bind_graph(&request, "graph", None).unwrap();
            let lease = lifecycle.begin_retiring(&request).unwrap();
            lifecycle.retire_request(&request, Some(&lease), now).unwrap();
            lifecycle.confirm_cleanup(&request, "graph", Some(&lease));
            lifecycle.mark_terminal(&request, Some(status), now + Duration::from_secs(1)).unwrap();
            lifecycle.expire(now + Duration::from_secs(100));
            assert!(lifecycle.cleanup_confirmed(&request, "graph"));
            assert!(lifecycle.is_terminal(&request));
            assert!(lifecycle.acknowledge_cleanup(&request, "graph", now + Duration::from_secs(100)));
            lifecycle.expire(now + Duration::from_secs(111));
            assert!(!lifecycle.cleanup_confirmed(&request, "graph"));
            assert_eq!(lifecycle.retained_count(), 0);
        }
    }

}

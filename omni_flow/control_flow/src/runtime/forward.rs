//! Incremental immediate-yield routing. The embedding language drives its
//! synchronous/async generator, while every identity and route envelope is native.
use super::models::Fields;
use crate::protocol::events::*;
use crate::protocol::ids::*;
use crate::protocol::Index;
use crate::{Error, Result};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForwardRoute {
    pub route_id: String,
    pub target_node: String,
    pub group_id: String,
    pub slot_id: String,
    pub order_lane_id: String,
    #[serde(default)]
    pub field_mapping: IndexMap<String, String>,
    #[serde(default)]
    pub broadcast_ordinal: Index,
    pub lease_id: Option<String>,
    pub order_event_id: Option<String>,
    #[serde(default)]
    pub user_meta: Fields,
    #[serde(default)]
    pub framework_meta: Fields,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForwardLeaseContext {
    pub scope_id: String,
    pub occurrence_key: String,
    pub slot_id: String,
    pub lease_id: String,
    pub child_ids: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForwardRunResult {
    pub yield_count: Index,
    pub last_delivery_by_lane: HashMap<String, String>,
    pub outcome: LeaseOutcome,
    pub error: Option<String>,
}

pub struct ForwardRunner {
    request: RequestKey,
    activation_id: String,
    source_node: String,
    base_path: TokenPath,
    routes: Vec<ForwardRoute>,
    predecessors: HashMap<String, String>,
    lease: Option<ForwardLeaseContext>,
    yielded: Index,
    finished: bool,
}
impl ForwardRunner {
    pub fn new(
        request: RequestKey,
        activation_id: String,
        source_node: String,
        base_path: TokenPath,
        routes: Vec<ForwardRoute>,
        initial_predecessors: HashMap<String, String>,
        lease: Option<ForwardLeaseContext>,
    ) -> Self {
        Self {
            request,
            activation_id,
            source_node,
            base_path,
            routes,
            predecessors: initial_predecessors,
            lease,
            yielded: Index::ZERO,
            finished: false,
        }
    }
    pub fn map_payload(payload: &Fields, mapping: &IndexMap<String, String>) -> Fields {
        if mapping.is_empty() {
            return payload.clone();
        }
        mapping
            .iter()
            .filter_map(|(source, target)| {
                payload
                    .get(source)
                    .map(|value| (target.clone(), value.clone()))
            })
            .collect()
    }
    /// Emits each facet before returning; same-yield siblings snapshot the
    /// previous order event and never become predecessors of one another.
    pub fn push_yield(
        &mut self,
        payload: &Fields,
        mut emit: impl FnMut(Event) -> Result<()>,
    ) -> Result<()> {
        if self.finished {
            return Err(Error::Runtime("forward runner is already finished".into()));
        }
        let ordinal = self.yielded.clone();
        self.yielded.increment();
        let event = event_id(&self.activation_id, &self.source_node, &ordinal);
        let mut path = self.base_path.clone();
        path.push(PathToken::new(
            &self.source_node,
            &self.activation_id,
            ordinal,
            &event,
        )?);
        let prior = self.predecessors.clone();
        let mut current: HashMap<String, Vec<String>> = HashMap::new();
        for route in &self.routes {
            let delivery = delivery_id(
                &event,
                &route.route_id,
                &route.target_node,
                &route.group_id,
                &route.slot_id,
                &route.broadcast_ordinal,
            );
            let mapped = Self::map_payload(payload, &route.field_mapping);
            let message = if !mapped.is_empty() {
                Event::DataEvent(DataEvent {
                    request: self.request.clone(),
                    event_id: event.clone(),
                    delivery_id: delivery.clone(),
                    activation_id: self.activation_id.clone(),
                    source_node: self.source_node.clone(),
                    target_node: route.target_node.clone(),
                    route_id: route.route_id.clone(),
                    group_id: route.group_id.clone(),
                    slot_id: route.slot_id.clone(),
                    path: path.clone(),
                    payload: (mapped).into(),
                    order_lane_id: route.order_lane_id.clone(),
                    predecessor_delivery_id: prior.get(&route.order_lane_id).cloned(),
                    order_event_id: Some(
                        route
                            .order_event_id
                            .clone()
                            .unwrap_or_else(|| event.clone()),
                    ),
                    broadcast_ordinal: route.broadcast_ordinal.clone(),
                    lease_id: route.lease_id.clone(),
                    user_meta: route.user_meta.clone().into(),
                    framework_meta: route.framework_meta.clone(),
                    inline_settlements: Vec::new(),
                    inline_lease_seals: Vec::new(),
                    inline_lease_memberships: Vec::new(),
                    inline_order_memberships: Vec::new(),
                    inline_work_batch: None,
                })
            } else {
                Event::DeliverySettlement(DeliverySettlement {
                    request: self.request.clone(),
                    event_id: event.clone(),
                    delivery_id: delivery.clone(),
                    activation_id: self.activation_id.clone(),
                    source_node: self.source_node.clone(),
                    target_node: route.target_node.clone(),
                    route_id: route.route_id.clone(),
                    group_id: route.group_id.clone(),
                    slot_id: route.slot_id.clone(),
                    path: path.clone(),
                    outcome: DeliveryOutcome::Skipped,
                    order_lane_id: route.order_lane_id.clone(),
                    predecessor_delivery_id: prior.get(&route.order_lane_id).cloned(),
                    order_event_id: Some(
                        route
                            .order_event_id
                            .clone()
                            .unwrap_or_else(|| event.clone()),
                    ),
                    broadcast_ordinal: route.broadcast_ordinal.clone(),
                    lease_id: route.lease_id.clone(),
                    reason: Some("yield did not contain any field visible to this route".into()),
                    detail: Fields::new(),
                })
            };
            emit(message)?;
            current
                .entry(route.order_lane_id.clone())
                .or_default()
                .push(delivery);
        }
        for (lane, ids) in current {
            self.predecessors
                .insert(lane, ids.into_iter().min().unwrap());
        }
        Ok(())
    }
    /// SDK callbacks may suspend. Hold predecessor publication until every
    /// same-yield facet has been acknowledged; failed sends still count as a
    /// yielded frame, matching the synchronous reducer's partial-send rule.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn prepare_yield(
        &mut self,
        payload: &Fields,
    ) -> Result<(Vec<Event>, HashMap<String, String>)> {
        let prior = self.predecessors.clone();
        let mut events = Vec::new();
        self.push_yield(payload, |event| {
            events.push(event);
            Ok(())
        })?;
        let next = std::mem::replace(&mut self.predecessors, prior);
        Ok((events, next))
    }
    #[cfg(any(feature = "python", test))]
    pub(crate) fn commit_predecessors(&mut self, next: HashMap<String, String>) {
        self.predecessors = next;
    }
    /// `error` is the embedding language's exception text. Cancellation after
    /// partial output closes the lease without synthesizing another yield.
    pub fn finish(
        &mut self,
        mut outcome: LeaseOutcome,
        error: Option<String>,
        mut emit: impl FnMut(Event) -> Result<()>,
    ) -> Result<ForwardRunResult> {
        if self.finished {
            return Err(Error::Runtime("forward runner is already finished".into()));
        }
        self.finished = true;
        if self.yielded == 0 {
            if outcome == LeaseOutcome::Success {
                outcome = LeaseOutcome::Empty;
            }
            let terminal_outcome = match outcome {
                LeaseOutcome::Failed => TerminalOutcome::Failed,
                LeaseOutcome::Cancelled => TerminalOutcome::Cancelled,
                _ => TerminalOutcome::Empty,
            };
            let event = terminal_event_id(&self.activation_id, &self.source_node);
            for route in &self.routes {
                let terminal = ActivationTerminalSettlement {
                    request: self.request.clone(),
                    event_id: event.clone(),
                    delivery_id: terminal_delivery_id(
                        &event,
                        &route.route_id,
                        &route.target_node,
                        &route.group_id,
                        &route.slot_id,
                        &route.broadcast_ordinal,
                    ),
                    activation_id: self.activation_id.clone(),
                    source_node: self.source_node.clone(),
                    target_node: route.target_node.clone(),
                    route_id: route.route_id.clone(),
                    group_id: route.group_id.clone(),
                    slot_id: route.slot_id.clone(),
                    path: self.base_path.clone(),
                    outcome: terminal_outcome,
                    order_lane_id: route.order_lane_id.clone(),
                    predecessor_delivery_id: self.predecessors.get(&route.order_lane_id).cloned(),
                    order_event_id: route.order_event_id.clone(),
                    broadcast_ordinal: route.broadcast_ordinal.clone(),
                    lease_id: route.lease_id.clone(),
                    reason: error.clone().filter(|v| !v.is_empty()).or_else(|| {
                        if matches!(
                            terminal_outcome,
                            TerminalOutcome::Failed | TerminalOutcome::Cancelled
                        ) {
                            Some(format!("{terminal_outcome:?}"))
                        } else {
                            None
                        }
                    }),
                    detail: Fields::new(),
                };
                terminal.validate()?;
                emit(Event::ActivationTerminalSettlement(terminal))?;
            }
        }
        if let Some(lease) = &self.lease {
            let seal = make_lease_seal(
                self.request.clone(),
                lease.scope_id.clone(),
                lease.occurrence_key.clone(),
                lease.slot_id.clone(),
                lease.lease_id.clone(),
                lease.child_ids.clone(),
                outcome,
                error.clone().filter(|_| outcome == LeaseOutcome::Failed),
            )?;
            emit(Event::LeaseSeal(seal))?;
        }
        Ok(ForwardRunResult {
            yield_count: self.yielded.clone(),
            last_delivery_by_lane: self.predecessors.clone(),
            outcome,
            error,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn route(group: &str, visible: &str) -> ForwardRoute {
        ForwardRoute {
            route_id: format!("route-{group}"),
            target_node: "sink".into(),
            group_id: group.into(),
            slot_id: "slot".into(),
            order_lane_id: "lane".into(),
            field_mapping: [(visible.into(), visible.into())].into_iter().collect(),
            broadcast_ordinal: 0u64.into(),
            lease_id: None,
            order_event_id: None,
            user_meta: Fields::new(),
            framework_meta: Fields::new(),
        }
    }
    fn runner(routes: Vec<ForwardRoute>, lease: Option<ForwardLeaseContext>) -> ForwardRunner {
        ForwardRunner::new(
            RequestKey::new("session", "call").unwrap(),
            "act".into(),
            "source".into(),
            vec![],
            routes,
            HashMap::new(),
            lease,
        )
    }
    #[test]
    fn yield_indices_and_broadcast_routes_continue_above_u64() {
        let mut route = route("big", "x");
        route.broadcast_ordinal = "340282366920938463463374607431768211457".parse().unwrap();
        let mut runner = runner(vec![route], None);
        runner.yielded = Index::from(u64::MAX);
        let mut events = vec![];
        for _ in 0..2 {
            runner
                .push_yield(json!({"x":1}).as_object().unwrap(), |event| {
                    event.validate()?;
                    events.push(event);
                    Ok(())
                })
                .unwrap();
        }
        let Event::DataEvent(first) = &events[0] else {
            panic!()
        };
        let Event::DataEvent(second) = &events[1] else {
            panic!()
        };
        assert_eq!(first.path[0].yield_ordinal(), u64::MAX);
        assert_eq!(
            second.path[0].yield_ordinal().to_string(),
            "18446744073709551616"
        );
        assert_eq!(
            second.broadcast_ordinal.to_string(),
            "340282366920938463463374607431768211457"
        );
        assert_eq!(
            second.predecessor_delivery_id.as_deref(),
            Some(first.delivery_id.as_str())
        );
        let result = runner
            .finish(LeaseOutcome::Success, None, |_| {
                panic!("nonzero yields do not emit EMPTY")
            })
            .unwrap();
        assert_eq!(result.yield_count.to_string(), "18446744073709551617");
    }
    #[test]
    fn sdk_partial_delivery_counts_frame_without_publishing_unacknowledged_predecessor() {
        let mut failed = runner(vec![route("a", "x"), route("b", "x")], None);
        let (events, _pending) = failed
            .prepare_yield(json!({"x":1}).as_object().unwrap())
            .unwrap();
        assert_eq!(events.len(), 2);
        let result = failed
            .finish(
                LeaseOutcome::Failed,
                Some("second receiver failed".into()),
                |_| panic!("partial yield is not zero-yield"),
            )
            .unwrap();
        assert_eq!(result.yield_count, 1);
        assert!(result.last_delivery_by_lane.is_empty());

        let mut succeeded = runner(vec![route("a", "x"), route("b", "x")], None);
        let (events, pending) = succeeded
            .prepare_yield(json!({"x":1}).as_object().unwrap())
            .unwrap();
        let expected = events
            .iter()
            .map(Event::message_id)
            .min()
            .unwrap()
            .to_owned();
        succeeded.commit_predecessors(pending);
        let (next, _) = succeeded
            .prepare_yield(json!({"x":2}).as_object().unwrap())
            .unwrap();
        for event in next {
            let Event::DataEvent(event) = event else {
                panic!()
            };
            assert_eq!(
                event.predecessor_delivery_id.as_deref(),
                Some(expected.as_str())
            );
        }
    }
    #[test]
    fn same_yield_facets_snapshot_and_next_yield_uses_canonical_predecessor() {
        let mut runner = runner(vec![route("a", "x"), route("b", "y")], None);
        let mut events = vec![];
        runner
            .push_yield(json!({"x":1}).as_object().unwrap(), |event| {
                event.validate()?;
                events.push(event);
                Ok(())
            })
            .unwrap();
        assert!(matches!(events[0], Event::DataEvent(_)));
        assert!(matches!(events[1], Event::DeliverySettlement(_)));
        let expected = events
            .iter()
            .map(|event| event.message_id())
            .min()
            .unwrap()
            .to_owned();
        runner
            .push_yield(json!({"x":2,"y":3}).as_object().unwrap(), |event| {
                event.validate()?;
                events.push(event);
                Ok(())
            })
            .unwrap();
        for event in &events[2..] {
            let Event::DataEvent(event) = event else {
                panic!()
            };
            assert_eq!(
                event.predecessor_delivery_id.as_deref(),
                Some(expected.as_str())
            );
            assert_eq!(event.path.last().unwrap().yield_ordinal(), 1);
        }
        let result = runner
            .finish(LeaseOutcome::Success, None, |_| {
                panic!("a nonempty forward emits no terminal facets")
            })
            .unwrap();
        assert_eq!(result.yield_count, 2);
    }
    #[test]
    fn zero_yield_empty_and_cancelled_use_terminal_domain_and_always_seal() {
        for (outcome, error) in [
            (LeaseOutcome::Success, None),
            (LeaseOutcome::Cancelled, Some("cancel".into())),
        ] {
            let lease = ForwardLeaseContext {
                scope_id: "scope".into(),
                occurrence_key: "occ".into(),
                slot_id: "slot".into(),
                lease_id: "lease".into(),
                child_ids: vec![],
            };
            let mut runner = runner(vec![route("a", "x")], Some(lease));
            let mut events = vec![];
            let result = runner
                .finish(outcome, error, |event| {
                    event.validate()?;
                    events.push(event);
                    Ok(())
                })
                .unwrap();
            assert_eq!(events.len(), 2);
            let Event::ActivationTerminalSettlement(terminal) = &events[0] else {
                panic!()
            };
            assert!(terminal.path.is_empty());
            assert_eq!(terminal.event_id, terminal_event_id("act", "source"));
            assert!(matches!(events[1], Event::LeaseSeal(_)));
            assert_eq!(
                result.outcome,
                if outcome == LeaseOutcome::Success {
                    LeaseOutcome::Empty
                } else {
                    outcome
                }
            );
        }
    }
    #[test]
    fn partial_failure_preserves_emitted_yield_and_closes_failed_lease() {
        let lease = ForwardLeaseContext {
            scope_id: "scope".into(),
            occurrence_key: "occ".into(),
            slot_id: "slot".into(),
            lease_id: "lease".into(),
            child_ids: vec![],
        };
        let mut runner = runner(vec![route("a", "x")], Some(lease));
        let mut events = vec![];
        runner
            .push_yield(json!({"x":1}).as_object().unwrap(), |event| {
                events.push(event);
                Ok(())
            })
            .unwrap();
        let result = runner
            .finish(
                LeaseOutcome::Failed,
                Some("business error".into()),
                |event| {
                    event.validate()?;
                    events.push(event);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(events.len(), 2);
        let Event::LeaseSeal(seal) = &events[1] else {
            panic!()
        };
        assert_eq!(seal.outcome, LeaseOutcome::Failed);
        assert_eq!(seal.reason.as_deref(), Some("business error"));
        assert_eq!(result.yield_count, 1);
    }
}

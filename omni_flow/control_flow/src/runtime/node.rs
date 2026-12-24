//! Single-owner deterministic reducer. No network, Python callback, or resource
//! release runs while this reducer mutates state; its caller executes actions.
use super::buckets::{
    ABCBucketRegistry, DeliveryView, DirectGroup, PrefixBucket, PrefixBucketRegistry,
};
use super::leases::LeaseRegistry;
use super::models::*;
use super::order::OrderBarrier;
use super::predecessor::PredecessorLedger;
use crate::graph::compiler::{CompiledGraph, GroupKind, GroupPlan, ABC_MERGE_GROUP};
use crate::protocol::events::*;
use crate::protocol::ids::RequestKey;
use crate::{Error, Result};
use ahash::{AHashMap, AHashSet};
use indexmap::IndexMap;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

type OrderKey = (String, String, String);
#[derive(Default)]
struct RequestState {
    deliveries: AHashSet<String>,
    activations: AHashSet<String>,
    order_deliveries: Option<AHashMap<OrderKey, Vec<String>>>,
    settled_orders: Option<AHashSet<OrderKey>>,
    prefix_events: Option<AHashMap<BucketKey, Vec<Event>>>,
    abc_events: Option<AHashMap<String, Vec<DataEvent>>>,
}

pub struct NodeRuntime {
    pub plan: Arc<CompiledGraph>,
    pub node_key: Option<String>,
    pub predecessors: PredecessorLedger<Event>,
    pub activation_gates: PredecessorLedger<ActivationRequest>,
    pub leases: LeaseRegistry,
    pub prefix_buckets: PrefixBucketRegistry,
    pub abc_buckets: ABCBucketRegistry,
    pub order_barrier: OrderBarrier,
    running: IndexMap<String, ActivationRequest>,
    requests: AHashMap<RequestKey, RequestState>,
    fenced: AHashMap<RequestKey, (ActivationOutcome, Option<String>)>,
    groups: Arc<AHashMap<String, AHashMap<String, Arc<GroupPlan>>>>,
    scope_keys: Arc<AHashMap<String, AHashMap<String, String>>>,
    closed: bool,
    diagnostics: Vec<String>,
    pub diagnostic_sink: Option<super::diagnostics::DiagnosticSink>,
    pub(crate) require_sink_for_diagnostics: bool,
}
impl NodeRuntime {
    pub fn drain_diagnostics(&mut self) -> Vec<String> {
        std::mem::take(&mut self.diagnostics)
    }
    #[inline]
    fn diagnostics_enabled(&self) -> bool {
        if self.require_sink_for_diagnostics && self.diagnostic_sink.is_none() {
            return false;
        }
        super::diagnostics::enabled()
    }
    fn diagnostic(&mut self, message: impl FnOnce() -> String) {
        if self.diagnostics_enabled() {
            self.diagnostics.push(message());
        }
    }

    pub fn snapshot(&self) -> serde_json::Value {
        let deliveries: usize = self.requests.values().map(|s| s.deliveries.len()).sum();
        serde_json::json!({"node_key":self.node_key,"runtime_requests":self.requests.len(),"prefix_requests":self.prefix_buckets.request_count(),"prefix_buckets":self.prefix_buckets.buckets.len(),"abc_requests":self.abc_buckets.request_count(),"abc_buckets":self.abc_buckets.bucket_count(),"order_requests":self.order_barrier.request_count(),"order_records":self.order_barrier.len(),"running_activations":self.running.len(),"deliveries":deliveries,"pending_predecessors":self.predecessors.len(),"pending_activation_gates":self.activation_gates.len(),"open_leases":self.leases.len(),"fenced_requests":self.fenced.len()})
    }
    pub fn diagnostic_state(&self) -> serde_json::Value {
        let delivery_requests: HashMap<&String, &RequestKey> = self
            .requests
            .iter()
            .flat_map(|(req, st)| st.deliveries.iter().map(move |d| (d, req)))
            .collect();
        serde_json::json!({
            "running": self.running, "delivery_requests": delivery_requests,
            "requests": self.requests.iter().map(|(request,state)| serde_json::json!({
                "request": request, "deliveries": state.deliveries, "activations": state.activations,
                "order_deliveries": state.order_deliveries.as_ref().map(|m| m.iter().collect::<Vec<_>>()).unwrap_or_default(),
                "settled_orders": state.settled_orders,
                "prefix_events": state.prefix_events.as_ref().map(|values|values.iter().collect::<Vec<_>>()),
                "abc_events": state.abc_events,
            })).collect::<Vec<_>>(),
            "fenced": self.fenced.iter().collect::<Vec<_>>(),
            "predecessors": self.predecessors.snapshot(), "activation_gates": self.activation_gates.snapshot(),
            "order_count": self.order_barrier.len(),
            "leases":self.leases.diagnostic_state(),
        })
    }
    pub fn new(plan: Arc<CompiledGraph>, node_key: Option<String>) -> Self {
        // Keep immutable plans shared across every delivery and bucket scan.
        let mut groups: AHashMap<String, AHashMap<String, Arc<GroupPlan>>> = AHashMap::new();
        let mut scope_keys: AHashMap<String, AHashMap<String, String>> = AHashMap::new();
        for ((node, group), value) in &plan.groups {
            if let Some(scope) = &value.join_scope {
                scope_keys
                    .entry(node.clone())
                    .or_default()
                    .insert(group.clone(), scope.sink_port.key());
            }
            groups
                .entry(node.clone())
                .or_default()
                .insert(group.clone(), Arc::new(value.clone()));
        }
        Self::with_groups(plan, node_key, Arc::new(groups), Arc::new(scope_keys))
    }
    /// Empty reducer state for another partition. Compiled groups and
    /// diagnostic callbacks are shared immutable configuration.
    pub(crate) fn fork_empty(&self) -> Self {
        let mut runtime = Self::with_groups(
            self.plan.clone(),
            self.node_key.clone(),
            self.groups.clone(),
            self.scope_keys.clone(),
        );
        runtime.closed = self.closed;
        runtime.diagnostic_sink = self.diagnostic_sink.clone();
        runtime.require_sink_for_diagnostics = self.require_sink_for_diagnostics;
        runtime
    }
    fn with_groups(plan: Arc<CompiledGraph>, node_key: Option<String>,
        groups: Arc<AHashMap<String, AHashMap<String, Arc<GroupPlan>>>>,
        scope_keys: Arc<AHashMap<String, AHashMap<String, String>>>) -> Self {
        Self {
            plan,
            node_key,
            predecessors: PredecessorLedger::default(),
            activation_gates: PredecessorLedger::default(),
            leases: LeaseRegistry::new(),
            prefix_buckets: PrefixBucketRegistry::default(),
            abc_buckets: ABCBucketRegistry::default(),
            order_barrier: OrderBarrier::new(),
            running: IndexMap::new(),
            requests: AHashMap::new(),
            fenced: AHashMap::new(),
            groups,
            scope_keys,
            closed: false,
            diagnostics: vec![],
            diagnostic_sink: None,
            require_sink_for_diagnostics: false,
        }
    }
    pub fn is_closed(&self) -> bool {
        self.closed
    }
    pub fn close(&mut self) {
        self.closed = true;
    }
    pub fn handle(&mut self, event: Event) -> Result<Vec<RuntimeAction>> {
        if self.diagnostics_enabled() {
            let fields = match &event {
                Event::DataEvent(v) => super::diagnostics::fields_tuple(v.payload.keys()),
                _ => "()".into(),
            };
            self.diagnostics.push(format!(
                "runtime node receive request={:?} message={} payload_fields={fields}",
                event.request(),
                event.message_id()
            ));
        }
        if self.closed {
            return Err(Error::Runtime("NodeRuntime is closed".into()));
        }
        if self.fenced.contains_key(event.request()) {
            return Ok(vec![]);
        }
        if matches!(event, Event::ResultEnvelope(_)) {
            return Err(Error::Runtime(
                "ResultEnvelope belongs to the graph result plane".into(),
            ));
        }
        if let Ok(view) = DeliveryView::event(&event) {
            if let Some(node) = &self.node_key {
                if view.target_node != node {
                    return Err(Error::Runtime(format!(
                        "runtime for {node:?} received target {:?}",
                        view.target_node
                    )));
                }
            }
        }
        match event {
            event @ (Event::DataEvent(_)
            | Event::DeliverySettlement(_)
            | Event::ActivationTerminalSettlement(_)) => self.reduce_delivery(event),
            Event::DataEventBatch(batch) => {
                let mut actions = Vec::new();
                for data in batch.events {
                    actions.extend(self.reduce_delivery(Event::DataEvent(data))?);
                }
                Ok(actions)
            }
            Event::LeaseSeal(seal) => {
                let request = seal.request.clone();
                let occurrence = seal.occurrence_key.clone();
                self.leases.seal(seal)?;
                self.after_lease_change_for(&request, Some(&occurrence))
            }
            Event::LeaseSealBatch(batch) => {
                // A batch is one transport envelope, but lease readiness is
                // observed only after all included seals have been applied.
                let request = batch.request;
                for seal in batch.seals {
                    self.leases.seal(seal)?;
                }
                self.after_lease_change(&request)
            }
            Event::ActivationSettlement(settlement) => {
                let key = (
                    settlement.node_key,
                    settlement.order_lane_id,
                    settlement.order_event_id,
                );
                let state = self.requests.entry(settlement.request).or_default();
                state
                    .settled_orders
                    .get_or_insert_with(AHashSet::new)
                    .insert(key.clone());
                let deliveries = state
                    .order_deliveries
                    .as_mut()
                    .and_then(|m| m.remove(&key))
                    .unwrap_or_default();
                let mut actions = vec![];
                for delivery in deliveries {
                    actions.extend(self.mark(&delivery, Milestone::ActivationSettled)?);
                }
                Ok(actions)
            }
            _ => Err(Error::Runtime("unsupported node reducer event".into())),
        }
    }
    pub(crate) fn handle_validated_lease_seal(&mut self, seal: LeaseSeal) -> Result<Vec<RuntimeAction>> {
        if self.closed {
            return Err(Error::Runtime("node runtime is closed".into()));
        }
        if self.fenced.contains_key(&seal.request) {
            return Ok(vec![]);
        }
        let request = seal.request.clone();
        let occurrence = seal.occurrence_key.clone();
        self.leases.seal_validated_discard(seal)?;
        self.after_lease_change_for(&request, Some(&occurrence))
    }
    pub(crate) fn handle_validated_lease_seals(
        &mut self,
        seals: Vec<LeaseSeal>,
    ) -> Result<Vec<RuntimeAction>> {
        if seals.is_empty() {
            return Ok(Vec::new());
        }
        if self.closed {
            return Err(Error::Runtime("node runtime is closed".into()));
        }
        if seals.len() == 1 {
            return self.handle_validated_lease_seal(seals.into_iter().next().unwrap());
        }
        let mut touched: smallvec::SmallVec<[(RequestKey, String); 2]> = smallvec::SmallVec::new();
        for seal in seals {
            if self.fenced.contains_key(&seal.request) {
                continue;
            }
            let request = seal.request.clone();
            let occurrence = seal.occurrence_key.clone();
            self.leases.seal_validated_discard(seal)?;
            if !touched
                .iter()
                .any(|(req, occ)| req == &request && occ == &occurrence)
            {
                touched.push((request, occurrence));
            }
        }
        let mut actions = Vec::new();
        for (request, occurrence) in touched {
            let more = self.after_lease_change_for(&request, Some(&occurrence))?;
            if actions.is_empty() {
                actions = more;
            } else {
                actions.extend(more);
            }
        }
        Ok(actions)
    }
    fn group_plan(&self, event: &DeliveryView<'_>) -> Result<Arc<GroupPlan>> {
        if let Some(node_groups) = self.groups.get(event.target_node) {
            if let Some(plan) = node_groups.get(event.group_id) {
                return Ok(plan.clone());
            }
            if self.plan.is_abc_merge_node(event.target_node) {
                if let Some(plan) = node_groups.get(ABC_MERGE_GROUP) {
                    return Ok(plan.clone());
                }
            }
        }
        Err(Error::Runtime(format!(
            "unknown target group {}#{}",
            event.target_node, event.group_id
        )))
    }
    fn reduce_delivery(&mut self, event: Event) -> Result<Vec<RuntimeAction>> {
        let view = DeliveryView::event(&event)?;
        let plan = self.group_plan(&view)?;
        let request = view.request.clone();
        let delivery = view.delivery_id.to_owned();
        let is_slb = self.plan.is_slb(view.target_node);
        // Unordered direct frames can be routed to different replicas. The
        // previous frame's observation belongs to that replica, not this one.
        let independent = plan.kind == GroupKind::Direct
            && self.plan.is_input_routed(view.target_node)
            && !is_slb;
        let predecessor = if independent { None } else {
            view.predecessor_delivery_id.map(str::to_owned)
        };
        let settled_already = {
            if !self.requests.contains_key(&request) {
                self.requests.insert(request.clone(), RequestState::default());
            }
            let state = self.requests.get_mut(&request).unwrap();
            let settled = if is_slb || state.settled_orders.is_some() {
                let key = (
                    view.target_node.into(),
                    view.order_lane_id.into(),
                    view.order_event_id.unwrap_or(view.delivery_id).into(),
                );
                let settled = state
                    .settled_orders
                    .as_ref()
                    .is_some_and(|values| values.contains(&key));
                let list = state
                    .order_deliveries
                    .get_or_insert_with(AHashMap::new)
                    .entry(key)
                    .or_default();
                if !list.contains(&delivery) {
                    list.push(delivery.clone());
                }
                settled
            } else {
                false
            };
            state.deliveries.insert(delivery.clone());
            settled
        };
        if settled_already {
            self.mark(&delivery, Milestone::ActivationSettled)?;
        }
        let required = match plan.kind {
            GroupKind::Abc => Milestone::Observed,
            GroupKind::PrefixJoin => Milestone::ContributionCommitted,
            GroupKind::Direct if is_slb => Milestone::ActivationSettled,
            _ => Milestone::Observed,
        };
        let Some(event) =
            self.predecessors
                .admit(&delivery, predecessor.as_deref(), required, event)?
        else {
            self.diagnostic(|| {
                format!("runtime order delivery delivery={delivery} decision=WAIT_START")
            });
            return Ok(vec![]);
        };
        self.process_admitted(event, &plan)
    }
    fn process_admitted(&mut self, event: Event, plan: &Arc<GroupPlan>) -> Result<Vec<RuntimeAction>> {
        match event {
            Event::DataEvent(data) => self.process_data(data, plan),
            event => self.process_settlement(event, plan),
        }
    }
    fn process_settlement(&mut self, event: Event, plan: &Arc<GroupPlan>) -> Result<Vec<RuntimeAction>> {
        let view = DeliveryView::event(&event)?;
        let request = view.request.clone();
        let delivery = view.delivery_id.to_owned();
        let lease = view.lease_id.map(str::to_owned);
        if plan.kind == GroupKind::PrefixJoin {
            let key = self.prefix_buckets.observe_settlement_shared(plan, &event)?;
            self.requests
                .entry(request.clone())
                .or_default()
                .prefix_events
                .get_or_insert_with(AHashMap::new)
                .entry(key)
                .or_default()
                .push(event.clone());
        }
        let mut actions = self.mark(&delivery, Milestone::ActivationSettled)?;
        if let Some(lease) = lease {
            let reason = match &event {
                Event::DeliverySettlement(v) => v
                    .reason
                    .clone()
                    .unwrap_or_else(|| format!("no-payload contribution {:?}", v.outcome)),
                Event::ActivationTerminalSettlement(v) => v
                    .reason
                    .clone()
                    .unwrap_or_else(|| format!("no-payload contribution {:?}", v.outcome)),
                _ => return Err(Error::Runtime("settlement is not a delivery".into())),
            };
            actions.push(RuntimeAction::Skipped(GroupSkipped {
                request: request.clone(),
                node_key: plan.port.node_key.clone(),
                group_id: plan.port.group_id.clone(),
                delivery_id: delivery.clone(),
                reason,
                source_event: None,
                source_events: vec![event],
                bucket_id: Some(delivery),
                lease_ids: vec![lease],
            }));
        }
        if !self.prefix_buckets.buckets.is_empty() {
            actions.extend(self.after_lease_change(&request)?);
        }
        Ok(actions)
    }
    fn process_data(&mut self, event: DataEvent, plan: &Arc<GroupPlan>) -> Result<Vec<RuntimeAction>> {
        let mut actions = vec![];
        match plan.kind {
            GroupKind::Direct => {
                let direct = DirectGroup::new(plan)?;
                let can_fire = plan
                    .required_fields
                    .iter()
                    .all(|field| event.payload.contains_key(field));
                let delivery_id = if can_fire {
                    None
                } else {
                    Some(event.delivery_id.clone())
                };
                let action = if can_fire {
                    direct.accept_owned(event)
                } else {
                    let mut action = direct.accept(&event);
                    if let RuntimeAction::Skipped(skipped) = &mut action {
                        skipped.lease_ids = event.lease_id.iter().cloned().collect();
                        skipped.source_event = Some(event.clone());
                        skipped.source_events = vec![Event::DataEvent(event)];
                    }
                    action
                };
                let mark_delivery = match &action {
                    RuntimeAction::Activation(activation) => {
                        activation.contributing_events[0].delivery_id.clone()
                    }
                    RuntimeAction::Skipped(_) => delivery_id.unwrap(),
                };
                if self.diagnostics_enabled() {
                    match &action {
                        RuntimeAction::Activation(activation) => {
                            let src = &activation.contributing_events[0];
                            self.diagnostics.push(format!(
                                "runtime bucket direct request={:?} node={} group={} delivery={} transition=COLLECTING->FIRE",
                                src.request, src.target_node, plan.port.group_id, src.delivery_id
                            ));
                        }
                        RuntimeAction::Skipped(skipped) => {
                            self.diagnostics.push(format!(
                                "runtime bucket direct request={:?} node={} group={} delivery={} transition=COLLECTING->SKIP",
                                skipped.request, skipped.node_key, plan.port.group_id, skipped.delivery_id
                            ));
                        }
                    }
                }
                let marked = self.mark(&mark_delivery, Milestone::ContributionCommitted)?;
                if !marked.is_empty() {
                    actions.extend(marked);
                }
                match action {
                    RuntimeAction::Skipped(skipped) => {
                        let event = skipped
                            .source_event
                            .as_ref()
                            .expect("direct skip retains source_event");
                        if self.plan.is_slb(&event.target_node) {
                            self.register_barrier(event, &plan.port.group_id)?;
                            actions.extend(
                                self.settle_barrier(
                                    &event.request,
                                    &event.target_node,
                                    &event.order_lane_id,
                                    event
                                        .order_event_id
                                        .as_deref()
                                        .unwrap_or(&event.delivery_id),
                                    &plan.port.group_id,
                                    ActivationOutcome::Skipped,
                                    None,
                                    None,
                                )?,
                            );
                        } else {
                            actions.extend(
                                self.mark(&event.delivery_id, Milestone::ActivationSettled)?,
                            );
                        }
                        actions.push(RuntimeAction::Skipped(skipped));
                    }
                    RuntimeAction::Activation(activation) => {
                        let emitted = self.emit_or_gate(activation)?;
                        if actions.is_empty() {
                            actions = emitted;
                        } else {
                            actions.extend(emitted);
                        }
                    }
                }
            }
            GroupKind::PrefixJoin => {
                let scope_owned;
                let scope = match self
                    .scope_keys
                    .get(&plan.port.node_key)
                    .and_then(|m| m.get(&plan.port.group_id))
                {
                    Some(cached) => cached.as_str(),
                    None => {
                        scope_owned = plan.join_scope.as_ref().unwrap().sink_port.key();
                        scope_owned.as_str()
                    }
                };
                let resolved = self.prefix_buckets.key_for_with_scope(
                    plan,
                    &DeliveryView::data(&event),
                    Some(scope),
                )?;
                let key = resolved.0.clone();
                if self.leases.scope_slot_resolved(
                    scope,
                    &key.occurrence_key,
                    &event.slot_id,
                    Some(&event.request),
                ) {
                    return Err(Error::Runtime(format!(
                        "data {:?} arrived after its root lease resolved",
                        event.delivery_id
                    )));
                }
                let req_key = event.request.clone();
                let delivery_id = event.delivery_id.clone();
                let occ_key = key.occurrence_key.clone();
                let (_, unstored) =
                    self.prefix_buckets
                        .accept_shared_returning(plan, event, Some(resolved))?;
                if let Some(event) = unstored {
                    self.requests
                        .entry(req_key.clone())
                        .or_default()
                        .prefix_events
                        .get_or_insert_with(AHashMap::new)
                        .entry(key)
                        .or_default()
                        .push(Event::DataEvent(event));
                }
                actions.extend(self.mark(&delivery_id, Milestone::ContributionCommitted)?);
                actions.extend(self.after_lease_change_for(&req_key, Some(&occ_key))?);
            }
            GroupKind::Abc => {
                let node = super::buckets::abc_bucket_key(plan, &event)?;
                if self.abc_buckets.fired(&event.request, &node) {
                    actions.extend(self.mark(&event.delivery_id, Milestone::ActivationSettled)?);
                    if Self::has_leases(&event) {
                        actions.push(Self::abc_skipped(
                            event,
                            plan,
                            "ABC already fired for this graph call",
                        ));
                    }
                    return Ok(actions);
                }
                let delivery_id = event.delivery_id.clone();
                let request_key = event.request.clone();
                if Self::has_leases(&event) {
                    self.requests
                        .entry(request_key.clone())
                        .or_default()
                        .abc_events
                        .get_or_insert_with(AHashMap::new)
                        .entry(node.clone())
                        .or_default()
                        .push(event.clone());
                }
                let action = self.abc_buckets.accept(plan, event)?;
                actions.extend(self.mark(&delivery_id, Milestone::ContributionCommitted)?);
                if let Some(action) = action {
                    let ignored = self
                        .requests
                        .get_mut(&request_key)
                        .and_then(|req| req.abc_events.as_mut())
                        .and_then(|map| map.remove(&node));
                    let selected = ignored.as_ref().map(|_| {
                        action
                            .contributing_events
                            .iter()
                            .map(|v| v.delivery_id.clone())
                            .collect::<HashSet<_>>()
                    });
                    actions.extend(self.emit_or_gate(action)?);
                    if let (Some(ignored), Some(selected)) = (ignored, selected) {
                        for ignored in ignored {
                            if !selected.contains(&ignored.delivery_id) && Self::has_leases(&ignored) {
                                actions.push(Self::abc_skipped(
                                    ignored,
                                    plan,
                                    "ABC contribution was not selected by the first-N trigger",
                                ));
                            }
                        }
                    }
                }
            }
        }
        Ok(actions)
    }
    fn has_leases(event: &DataEvent) -> bool {
        event.lease_id.is_some()
            || !event.inline_lease_memberships.is_empty()
            || event
                .framework_meta
                .get("lease_memberships")
                .is_some_and(|v| !v.is_null() && v.as_array().map_or(true, |v| !v.is_empty()))
    }
    fn abc_skipped(event: DataEvent, plan: &GroupPlan, reason: &str) -> RuntimeAction {
        RuntimeAction::Skipped(GroupSkipped {
            request: event.request.clone(),
            node_key: plan.port.node_key.clone(),
            group_id: plan.port.group_id.clone(),
            delivery_id: event.delivery_id.clone(),
            reason: reason.into(),
            source_event: Some(event.clone()),
            source_events: vec![Event::DataEvent(event.clone())],
            bucket_id: Some(format!("{}#ABC", plan.port.node_key)),
            lease_ids: event.lease_id.iter().cloned().collect(),
        })
    }
    fn mark(&mut self, delivery: &str, milestone: Milestone) -> Result<Vec<RuntimeAction>> {
        let is_slb_node = self
            .node_key
            .as_deref()
            .map_or(true, |n| self.plan.is_slb(n));
        let events = if self.predecessors.is_empty() && !is_slb_node && self.node_key.as_deref().is_some_and(|n| self.plan.is_input_routed(n)) {
            Vec::new()
        } else {
            self.predecessors.mark(delivery, milestone)
        };
        let activations = if is_slb_node {
            self.activation_gates.mark(delivery, milestone)
        } else {
            Vec::new()
        };
        let mut actions = vec![];
        if !events.is_empty() || !activations.is_empty() {
            self.diagnostic(||format!("runtime order release predecessor={delivery} milestone={milestone:?} deliveries={} activations={}",events.len(),activations.len()));
        }
        for event in events {
            let plan = self.group_plan(&DeliveryView::event(&event)?)?;
            actions.extend(self.process_admitted(event, &plan)?);
        }
        for activation in activations {
            actions.extend(self.emit(activation)?);
        }
        Ok(actions)
    }
    fn after_lease_change(&mut self, request: &RequestKey) -> Result<Vec<RuntimeAction>> {
        self.after_lease_change_for(request, None)
    }
    fn after_lease_change_for(
        &mut self,
        request: &RequestKey,
        occurrence_key: Option<&str>,
    ) -> Result<Vec<RuntimeAction>> {
        let mut actions = vec![];
        let ready = match occurrence_key {
            Some(occ) => self
                .prefix_buckets
                .finalize_ready_for_occurrence(&self.leases, request, occ)?,
            None => self
                .prefix_buckets
                .finalize_ready(&self.leases, Some(request))?,
        };
        for activation in ready {
            actions.extend(self.emit_or_gate(activation)?);
        }
        for bucket in self.prefix_buckets.drain_impossible() {
            let mut observed = self
                .requests
                .get_mut(&bucket.key.request)
                .and_then(|state| state.prefix_events.as_mut())
                .and_then(|events| events.remove(&bucket.key))
                .unwrap_or_default();
            for record in bucket.store.records(None) {
                observed.push(Event::DataEvent(record.event.clone()));
            }
            let mut leases = IndexMap::new();
            for event in &observed {
                if let Some(lease) = DeliveryView::event(event)?.lease_id {
                    leases.insert(lease.into(), ());
                }
            }
            actions.push(RuntimeAction::Skipped(GroupSkipped {
                request: bucket.key.request.clone(),
                node_key: bucket.key.owner_node.clone(),
                group_id: bucket.key.group_id.clone(),
                delivery_id: bucket.key.occurrence_key.clone(),
                reason: "all causal input slots closed before the group became complete".into(),
                source_event: observed.iter().find_map(|event| match event {
                    Event::DataEvent(v) => Some(v.clone()),
                    _ => None,
                }),
                source_events: observed.clone(),
                bucket_id: Some(bucket.key.occurrence_key.clone()),
                lease_ids: leases.into_keys().collect(),
            }));
            if bucket.order_lane_id.is_some() && self.plan.is_slb(&bucket.key.owner_node) {
                actions.extend(self.settle_prefix_bucket_skip(&bucket, &observed)?);
            }
        }
        Ok(actions)
    }
    fn settle_prefix_bucket_skip(
        &mut self,
        bucket: &PrefixBucket,
        observed: &[Event],
    ) -> Result<Vec<RuntimeAction>> {
        let lane = bucket.order_lane_id.as_deref().unwrap();
        let order = bucket.order_event_id.as_deref().unwrap();
        let mut deliveries: HashSet<String> = HashSet::new();
        for event in observed {
            deliveries.insert(DeliveryView::event(event)?.delivery_id.into());
        }
        deliveries.insert(order.into());
        for delivery in deliveries {
            self.order_barrier.register(
                &bucket.key.request,
                &bucket.key.owner_node,
                lane,
                order,
                &bucket.key.group_id,
                &delivery,
                &bucket.plan.order_expected_groups,
            )?;
        }
        self.settle_barrier(
            &bucket.key.request,
            &bucket.key.owner_node,
            lane,
            order,
            &bucket.key.group_id,
            ActivationOutcome::Skipped,
            None,
            None,
        )
    }
    pub(crate) fn emit_or_gate(&mut self, action: ActivationRequest) -> Result<Vec<RuntimeAction>> {
        if let Some(state) = self.requests.get_mut(&action.request) {
            state.activations.insert(action.activation_id.clone());
        } else {
            self.requests
                .entry(action.request.clone())
                .or_default()
                .activations
                .insert(action.activation_id.clone());
        }
        if self.plan.is_slb(&action.node_key)
            && action.kind != GroupKind::Abc
            && !action.contributing_events.is_empty()
        {
            let valid = if action.kind == GroupKind::PrefixJoin {
                let group = self.plan.group_plan(&action.node_key, &action.group_id)?;
                action.order_lane_id == group.order_lane_id && action.order_event_id.is_some()
            } else {
                let first = &action.contributing_events[0];
                let first_order = first.order_event_id.as_deref().unwrap_or(&first.delivery_id);
                action.contributing_events[1..].iter().all(|v| {
                    v.order_lane_id == first.order_lane_id
                        && v.order_event_id.as_deref().unwrap_or(&v.delivery_id) == first_order
                        && v.predecessor_delivery_id == first.predecessor_delivery_id
                })
            };
            if !valid {
                return Err(Error::Runtime(
                    "an SLB activation must carry one static logical lane and order event".into(),
                ));
            }
        }
        if self.plan.is_slb(&action.node_key) && action.predecessor_delivery_id.is_some() {
            let id = action.activation_id.clone();
            let predecessor = action.predecessor_delivery_id.clone();
            let bucket = action.bucket_key.clone();
            let Some(action) = self.activation_gates.admit(
                &id,
                predecessor.as_deref(),
                Milestone::ActivationSettled,
                action,
            )?
            else {
                if let Some(bucket) = bucket {
                    self.prefix_buckets.mark_order_wait(&bucket)?;
                }
                return Ok(vec![]);
            };
            return self.emit(action);
        }
        self.emit(action)
    }
    fn emit(&mut self, action: ActivationRequest) -> Result<Vec<RuntimeAction>> {
        if self.running.contains_key(&action.activation_id) {
            return Err(Error::Runtime(format!(
                "activation {:?} emitted twice",
                action.activation_id
            )));
        }
        if let Some(bucket) = &action.bucket_key {
            self.prefix_buckets.mark_running(bucket)?;
        }
        if self.plan.is_slb(&action.node_key)
            && action.order_lane_id.is_some()
            && action.order_event_id.is_some()
        {
            if action.kind == GroupKind::PrefixJoin {
                self.register_action_barrier(&action)?;
            } else if let Some(first) = action.contributing_events.first() {
                self.register_barrier(first, &action.group_id)?;
            }
        }
        self.diagnostic(|| {
            format!(
                "runtime activation start request={:?} node={} group={} activation={}",
                action.request, action.node_key, action.group_id, action.activation_id
            )
        });
        self.running
            .insert(action.activation_id.clone(), action.clone());
        Ok(vec![RuntimeAction::Activation(action)])
    }
    fn register_action_barrier(&mut self, action: &ActivationRequest) -> Result<()> {
        let expected: Vec<String> = action
            .metadata
            .get("order_expected_groups")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let mut deliveries: HashSet<_> = action
            .contributing_events
            .iter()
            .map(|v| v.delivery_id.as_str())
            .collect();
        let order = action.order_event_id.as_deref().unwrap();
        deliveries.insert(order);
        for delivery in deliveries {
            self.order_barrier.register(
                &action.request,
                &action.node_key,
                action.order_lane_id.as_deref().unwrap(),
                order,
                &action.group_id,
                delivery,
                &expected,
            )?;
        }
        Ok(())
    }
    fn register_barrier(&mut self, event: &DataEvent, group: &str) -> Result<()> {
        let expected: Vec<_> = event
            .framework_meta
            .get("parallel_group_ids")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| v.to_string())
            })
            .collect();
        self.order_barrier.register(
            &event.request,
            &event.target_node,
            &event.order_lane_id,
            event
                .order_event_id
                .as_deref()
                .unwrap_or(&event.delivery_id),
            group,
            &event.delivery_id,
            &expected,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn settle_barrier(
        &mut self,
        request: &RequestKey,
        node: &str,
        lane: &str,
        event: &str,
        group: &str,
        outcome: ActivationOutcome,
        activation: Option<&str>,
        reason: Option<&str>,
    ) -> Result<Vec<RuntimeAction>> {
        let (settlement, deliveries) = self.order_barrier.settle_group(
            request, node, lane, event, group, outcome, activation, reason,
        )?;
        let mut actions = vec![];
        if settlement.is_some() {
            for delivery in deliveries {
                actions.extend(self.mark(&delivery, Milestone::ActivationSettled)?);
            }
        }
        Ok(actions)
    }
    pub fn complete_activation(
        &mut self, id:&str, outcome:ActivationOutcome, reason:Option<&str>,
        expected_request:Option<&RequestKey>,
    )->Result<Vec<RuntimeAction>> {
        self.complete_activation_retaining(id,outcome,reason,expected_request).0
    }
    // Complete canonical transitions under the reducer lock, but let its owner
    // destroy the removed immutable input snapshot after releasing that lock.
    pub(crate) fn complete_activation_retaining(
        &mut self,
        id: &str,
        outcome: ActivationOutcome,
        reason: Option<&str>,
        expected_request: Option<&RequestKey>,
    ) -> (Result<Vec<RuntimeAction>>,Option<ActivationRequest>) {
        let mut retired=None;
        let result=(|| {

        let Some(action) = self.running.get(id) else {
            if expected_request.is_some_and(|request| self.fenced.contains_key(request)) {
                return Ok(vec![]);
            }
            return Err(Error::Runtime(format!("unknown running activation {id:?}")));
        };
        if expected_request.is_some_and(|request| request != &action.request) {
            return Err(Error::Runtime(format!(
                "activation {id:?} belongs to request {:?}, not {:?}",
                action.request, expected_request
            )));
        }
        retired=Some(self.running.shift_remove(id).unwrap());
        let action=retired.as_ref().unwrap();
        self.diagnostic(|| {
            format!(
                "runtime activation end request={:?} activation={id} outcome={outcome:?}",
                action.request
            )
        });
        if let Some(bucket) = &action.bucket_key {
            self.prefix_buckets.mark_done(bucket)?;
            if let Some(events) = self
                .requests
                .get_mut(&action.request)
                .and_then(|v| v.prefix_events.as_mut())
            {
                events.remove(bucket);
            }
        }
        if self.plan.is_slb(&action.node_key)
            && action.order_lane_id.is_some()
            && action.order_event_id.is_some()
        {
            return self.settle_barrier(
                &action.request,
                &action.node_key,
                action.order_lane_id.as_deref().unwrap(),
                action.order_event_id.as_deref().unwrap(),
                &action.group_id,
                outcome,
                Some(id),
                reason,
            );
        }
        let mut actions = vec![];
        for event in &action.contributing_events {
            actions.extend(self.mark(&event.delivery_id, Milestone::ActivationSettled)?);
        }
        Ok(actions)
        })();
        (result,retired)
    }
    pub fn discard_request(&mut self, request: &RequestKey) -> Result<()> {
        if let Some(state) = self.requests.get(request) {
            if (!self.running.is_empty()
                && state
                    .activations
                    .iter()
                    .any(|id| self.running.contains_key(id)))
                || self
                    .predecessors
                    .has_pending(state.deliveries.iter().map(String::as_str))
                || self
                    .activation_gates
                    .has_pending(state.activations.iter().map(String::as_str))
            {
                return Err(Error::Runtime("cannot discard active request".into()));
            }
        }
        self.purge_request(request, false);
        Ok(())
    }
    pub fn fence_request(
        &mut self,
        request: &RequestKey,
        outcome: ActivationOutcome,
        reason: Option<String>,
    ) {
        if self.fenced.contains_key(request) {
            return;
        }
        self.fenced.insert(request.clone(), (outcome, reason));
        self.purge_request(request, true);
    }
    pub fn release_request_tombstone(&mut self, request: &RequestKey) {
        self.fenced.remove(request);
    }
    fn purge_request(&mut self, request: &RequestKey, force: bool) {
        if let Some(state) = self.requests.remove(request) {
            self.predecessors
                .forget(state.deliveries.iter().map(String::as_str));
            self.activation_gates.forget(
                state
                    .deliveries
                    .iter()
                    .chain(&state.activations)
                    .map(String::as_str),
            );
            if force {
                for activation in state.activations {
                    self.running.shift_remove(&activation);
                }
            }
        }
        self.leases.discard_request(request);
        self.prefix_buckets.discard_request(request);
        self.abc_buckets.discard_request(request);
        self.order_barrier.discard_request(request);
    }
    pub fn running_activations(&self) -> impl Iterator<Item = &ActivationRequest> {
        self.running.values()
    }
    pub fn retains_request_data(&self, request: &RequestKey) -> bool {
        let Some(state) = self.requests.get(request) else {
            return false;
        };
        self.predecessors
            .has_pending(state.deliveries.iter().map(String::as_str))
            || self
                .activation_gates
                .has_pending(state.activations.iter().map(String::as_str))
            || self.prefix_buckets.has_request(request)
            || self.abc_buckets.has_pending_request(request)
            || state.abc_events.as_ref().is_some_and(|v| !v.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::compiler::compile_graph;
    use crate::graph::model::{Dependency, Node, StrategyInfo, StructuredGraph};
    use crate::protocol::ids::{delivery_id, event_id, root_lease_id, PathToken};
    use serde_json::json;

    fn request() -> RequestKey {
        RequestKey::new("session", "call").unwrap()
    }
    fn direct_graph(slb: bool, parallel: bool) -> Arc<CompiledGraph> {
        let mut graph = StructuredGraph::default();
        graph.add_interface(Node::interface(
            "role",
            "root",
            vec![vec![Dependency::external("seed")]],
        ));
        let mut sink = Node::interface(
            "role",
            "sink",
            vec![vec![Dependency::new("role.interface.root", "x", "x")]],
        );
        if parallel {
            sink.inputs_or
                .push(vec![Dependency::new("role.interface.root", "y", "y")]);
        }
        if slb {
            sink.load_balance = Some(StrategyInfo {
                name: "SessionLoadBalance".into(),
                details: [("keep_sequential_order".into(), json!(true))]
                    .into_iter()
                    .collect(),
            });
        }
        graph.add_interface(sink);
        Arc::new(compile_graph(&graph).unwrap())
    }
    fn facet(
        plan: &CompiledGraph,
        group: &str,
        ordinal: u64,
        payload: serde_json::Value,
        predecessor: Option<String>,
    ) -> DataEvent {
        let target = "role.interface.sink";
        let group_plan = plan.group_plan(target, group).unwrap();
        let slot = &group_plan.slots[0];
        let source = &slot.source_node;
        let activation = format!("act-{source}");
        let event = event_id(&activation, source, ordinal);
        let route = format!("route-{group}");
        DataEvent {
            request: request(),
            event_id: event.clone(),
            delivery_id: delivery_id(&event, &route, target, group, &slot.slot_id, 0),
            activation_id: activation.clone(),
            source_node: source.clone(),
            target_node: target.into(),
            route_id: route,
            group_id: group.into(),
            slot_id: slot.slot_id.clone(),
            path: vec![PathToken::new(source, &activation, ordinal, event).unwrap()],
            payload: payload.as_object().unwrap().clone().into(),
            order_lane_id: "lane".into(),
            predecessor_delivery_id: predecessor,
            order_event_id: None,
            broadcast_ordinal: 0u64.into(),
            lease_id: None,
            user_meta: Fields::new().into(),
            framework_meta: Fields::new(),
            inline_settlements: Vec::new(),
            inline_lease_seals: Vec::new(),
            inline_lease_memberships: Vec::new(),
            inline_order_memberships: Vec::new(),
            inline_work_batch: None,
        }
    }
    fn activation(actions: Vec<RuntimeAction>) -> ActivationRequest {
        match actions.into_iter().next().unwrap() {
            RuntimeAction::Activation(action) => action,
            _ => panic!("expected activation"),
        }
    }

    #[test]
    fn running_shared_mapping_retains_full_query_and_isolates_mutation_and_cancel() {
        let plan=direct_graph(false,false);
        let mut runtime=NodeRuntime::new(plan.clone(),Some("role.interface.sink".into()));
        let ids=serde_json::Value::Array((0..65536u64).map(serde_json::Value::from).collect());
        let action=activation(runtime.handle(Event::DataEvent(facet(&plan,"input_0",0,json!({"x":ids}),None))).unwrap());
        let running=runtime.running_activations().next().unwrap();
        let (ActivationPayload::SharedMapping(executing),ActivationPayload::SharedMapping(snapshot))=(&action.payload,&running.payload)
            else {panic!("runtime Mapping must retain immutable sharing")};
        assert!(std::ptr::eq(executing.get("x").unwrap(),snapshot.get("x").unwrap()));
        assert_eq!(serde_json::to_string(&action.payload).unwrap(),serde_json::to_string(&running.payload).unwrap());
        let mut private=action.payload.clone().into_flat();private["x"][0]=serde_json::Value::from(999);
        assert_eq!(runtime.running_activations().next().unwrap().payload.flat()["x"][0],0);
        let (result,retired)=runtime.complete_activation_retaining(&action.activation_id,ActivationOutcome::Cancelled,
            Some("shared input cancel"),Some(&request()));
        result.unwrap();assert!(runtime.running_activations().next().is_none());
        assert_eq!(retired.unwrap().payload,action.payload);
    }

    #[test]
    fn exact_event_matching_keeps_real_node_running_fanout_query_and_cancel_ownership() {
        let plan=direct_graph(false,false);
        let ids=serde_json::Value::Array((0..65536u64).map(serde_json::Value::from).collect());
        let mut event=facet(&plan,"input_0",0,json!({"x":ids}),None);
        let mut a=NodeRuntime::new(plan.clone(),Some("role.interface.sink".into()));
        let mut b=NodeRuntime::new(plan.clone(),Some("role.interface.sink".into()));
        let first=activation(a.handle(Event::DataEvent(event.clone())).unwrap());
        let second=activation(b.handle(Event::DataEvent(event.clone())).unwrap());
        for action in [&first,&second] {
            let ActivationPayload::SharedMapping(fields)=&action.payload else {panic!("shared")};
            assert!(std::ptr::eq(fields.get("x").unwrap(),&event.payload["x"]));
            assert_eq!(action.contributing_events.len(),1);
            assert!(std::ptr::eq(&action.contributing_events[0].payload["x"],&event.payload["x"]));
        }
        let mut custom=first.payload.clone().into_flat();custom["x"][0]=(-1).into();
        event.payload["x"][0]=999.into(); // Existing EventFields COW isolates retained event+payload.
        assert_eq!(a.running_activations().next().unwrap().payload.flat()["x"][0],0);
        assert_eq!(b.running_activations().next().unwrap().payload.flat()["x"][0],0);
        let (done,retired)=a.complete_activation_retaining(&first.activation_id,ActivationOutcome::Cancelled,
            Some("test cancel"),Some(&request()));done.unwrap();let retired=retired.unwrap();
        assert!(a.running_activations().next().is_none());
        assert_eq!(retired.payload.flat()["x"][0],0);
        assert_eq!(retired.contributing_events[0].payload["x"][0],0);
        assert!(b.running_activations().next().is_some());
        b.complete_activation(&second.activation_id,ActivationOutcome::Done,None,Some(&request())).unwrap();
        // Extra unselected resource-like fields force the original matcher.
        let extra=facet(&plan,"input_0",1,json!({"x":[1],"not_selected":{"source":{"resource":"other"}}}),None);
        let action=activation(a.handle(Event::DataEvent(extra.clone())).unwrap());
        let ActivationPayload::SharedMapping(fields)=&action.payload else {panic!("shared")};
        assert!(!fields.get("not_selected").is_some());
        assert!(!std::ptr::eq(fields.get("x").unwrap(),&extra.payload["x"]));
        assert_eq!(action.contributing_events[0].payload["not_selected"],extra.payload["not_selected"]);
    }

    #[test]
    fn retaining_completion_preserves_validation_and_removes_only_original_activation() {
        let plan=direct_graph(false,false);
        let mut runtime=NodeRuntime::new(plan.clone(),Some("role.interface.sink".into()));
        let action=activation(runtime.handle(Event::DataEvent(facet(&plan,"input_0",0,json!({"x":[1,2,3]}),None))).unwrap());
        let other=RequestKey::new("other","run").unwrap();
        let (result,retired)=runtime.complete_activation_retaining(&action.activation_id,ActivationOutcome::Done,None,Some(&other));
        assert!(result.is_err());assert!(retired.is_none());assert_eq!(runtime.running.len(),1);
        let (result,retired)=runtime.complete_activation_retaining(&action.activation_id,ActivationOutcome::Done,None,Some(&request()));
        result.unwrap();assert!(runtime.running.is_empty());
        assert_eq!(retired.unwrap().payload.flat(),action.payload.flat());
        assert!(runtime.complete_activation(&action.activation_id,ActivationOutcome::Done,None,Some(&request())).is_err());
    }
    #[test]
    #[ignore="local canonical completion reducer lock duration benchmark"]
    fn completion_snapshot_drop_lock_cost() {
        use std::{hint::black_box,time::Instant};
        let plan=direct_graph(false,false);let mut times=[Vec::new(),Vec::new()];
        let body=json!({"x":(0..65536).collect::<Vec<_>>()});
        for round in 0..8 {for mode in [round%2,1-round%2] {
            let mut runtime=NodeRuntime::new(plan.clone(),Some("role.interface.sink".into()));
            let action=activation(runtime.handle(Event::DataEvent(facet(&plan,"input_0",0,body.clone(),None))).unwrap());
            let id=action.activation_id.clone();drop(action);
            let lock=std::sync::Mutex::new(runtime);let mut guard=lock.lock().unwrap();
            let started=Instant::now();
            let retired=if mode==0 {
                black_box(guard.complete_activation(&id,ActivationOutcome::Done,None,Some(&request())).unwrap());None
            } else {
                let (result,retired)=guard.complete_activation_retaining(&id,ActivationOutcome::Done,None,Some(&request()));
                black_box(result.unwrap());retired
            };
            drop(guard);times[mode].push(started.elapsed().as_secs_f64()*1000.);
            drop(retired);assert!(lock.lock().unwrap().running.is_empty());
        }}
        println!("completion_lock rows=65536 pairs=8 prior_locked_ms={:?} move_then_unlock_ms={:?}",times[0],times[1]);
    }
    #[test]
    fn direct_keeps_payload_identity_and_rejects_partial_frames() {
        let plan = direct_graph(false, false);
        let mut runtime = NodeRuntime::new(plan.clone(), Some("role.interface.sink".into()));
        let event = facet(&plan, "input_0", 0, json!({"x":[1,2],"extra":99}), None);
        let action = activation(runtime.handle(Event::DataEvent(event.clone())).unwrap());
        assert_eq!(
            action.payload.flat(),
            json!({"x":[1,2]}).as_object().unwrap().clone()
        );
        assert!(runtime.handle(Event::DataEvent(event.clone())).is_err());
        let mut conflict = event.clone();
        conflict.payload.insert("x".into(), json!(9));
        assert!(runtime.handle(Event::DataEvent(conflict)).is_err());
        runtime
            .complete_activation(
                &action.activation_id,
                ActivationOutcome::Done,
                None,
                Some(&request()),
            )
            .unwrap();
        let actions = runtime
            .handle(Event::DataEvent(facet(
                &plan,
                "input_0",
                1,
                json!({"extra":1}),
                None,
            )))
            .unwrap();
        assert!(
            matches!(&actions[0],RuntimeAction::Skipped(action) if action.source_event.is_some())
        );
        runtime.discard_request(&request()).unwrap();
        assert!(runtime.running_activations().next().is_none());
    }

    #[test]
    fn input_routed_direct_frame_does_not_wait_for_another_replica() {
        let mut plan = (*direct_graph(false, false)).clone();
        plan.interface_nodes.get_mut("role.interface.sink").unwrap().load_balance = Some(StrategyInfo {
            name: "KeyedLoadBalance".into(),
            details: [("input_key_name".into(), json!("x"))].into_iter().collect(),
        });
        let plan = Arc::new(plan);
        let mut runtime = NodeRuntime::new(plan.clone(), Some("role.interface.sink".into()));
        let event = facet(&plan, "input_0", 1, json!({"x":17}), Some("on-another-replica".into()));
        let action = activation(runtime.handle(Event::DataEvent(event)).unwrap());
        assert_eq!(action.payload.flat()["x"], json!(17));
        assert!(runtime.predecessors.is_empty());
        runtime.complete_activation(&action.activation_id, ActivationOutcome::Done, None, Some(&request())).unwrap();
        runtime.discard_request(&request()).unwrap();
    }

    #[test]
    fn slb_waits_for_explicit_predecessor_completion() {
        let plan = direct_graph(true, false);
        let mut runtime = NodeRuntime::new(plan.clone(), None);
        let first = facet(&plan, "input_0", 0, json!({"x":0}), None);
        let second = facet(
            &plan,
            "input_0",
            1,
            json!({"x":1}),
            Some(first.delivery_id.clone()),
        );
        assert!(runtime.handle(Event::DataEvent(second)).unwrap().is_empty());
        assert!(runtime.retains_request_data(&request()));
        let initial = activation(runtime.handle(Event::DataEvent(first)).unwrap());
        assert_eq!(runtime.running_activations().count(), 1);
        let next = activation(
            runtime
                .complete_activation(&initial.activation_id, ActivationOutcome::Done, None, None)
                .unwrap(),
        );
        assert_eq!(next.payload.flat()["x"], json!(1));
        runtime
            .complete_activation(&next.activation_id, ActivationOutcome::Done, None, None)
            .unwrap();
        runtime.discard_request(&request()).unwrap();
    }

    #[test]
    fn slb_parallel_facets_release_next_yield_together() {
        let plan = direct_graph(true, true);
        let mut runtime = NodeRuntime::new(plan.clone(), None);
        let mut left = facet(&plan, "input_0", 0, json!({"x":0}), None);
        let mut right = facet(&plan, "input_1", 0, json!({"y":0}), None);
        for event in [&mut left, &mut right] {
            event.order_event_id = Some(event.event_id.clone());
            event
                .framework_meta
                .insert("parallel_group_ids".into(), json!(["input_0", "input_1"]));
        }
        let mut successor = facet(
            &plan,
            "input_0",
            1,
            json!({"x":1}),
            Some(left.delivery_id.clone()),
        );
        successor.order_event_id = Some(successor.event_id.clone());
        let left_action = activation(runtime.handle(Event::DataEvent(left)).unwrap());
        let right_action = activation(runtime.handle(Event::DataEvent(right)).unwrap());
        assert!(runtime
            .handle(Event::DataEvent(successor))
            .unwrap()
            .is_empty());
        assert!(runtime
            .complete_activation(
                &left_action.activation_id,
                ActivationOutcome::Done,
                None,
                None
            )
            .unwrap()
            .is_empty());
        assert_eq!(
            runtime
                .complete_activation(
                    &right_action.activation_id,
                    ActivationOutcome::Done,
                    None,
                    None
                )
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn fence_removes_pending_and_running_values_before_late_ingress() {
        let plan = direct_graph(true, false);
        let mut runtime = NodeRuntime::new(plan.clone(), None);
        let first = facet(&plan, "input_0", 0, json!({"x":0}), None);
        let second = facet(
            &plan,
            "input_0",
            1,
            json!({"x":1}),
            Some(first.delivery_id.clone()),
        );
        let action = activation(runtime.handle(Event::DataEvent(first.clone())).unwrap());
        runtime.handle(Event::DataEvent(second)).unwrap();
        assert!(runtime.discard_request(&request()).is_err());
        runtime.fence_request(&request(), ActivationOutcome::Cancelled, None);
        assert!(runtime.running_activations().next().is_none());
        assert!(!runtime.retains_request_data(&request()));
        assert!(runtime.predecessors.is_empty());
        assert!(runtime
            .handle(Event::DataEvent(first.clone()))
            .unwrap()
            .is_empty());
        assert!(runtime
            .complete_activation(
                &action.activation_id,
                ActivationOutcome::Done,
                None,
                Some(&request())
            )
            .unwrap()
            .is_empty());
        runtime.release_request_tombstone(&request());
        assert_eq!(runtime.handle(Event::DataEvent(first)).unwrap().len(), 1);
    }

    fn diamond() -> Arc<CompiledGraph> {
        let mut graph = StructuredGraph::default();
        graph.add_interface(Node::interface(
            "role",
            "root",
            vec![vec![Dependency::external("seed")]],
        ));
        graph.add_interface(Node::interface(
            "role",
            "left",
            vec![vec![Dependency::new("role.interface.root", "seed", "seed")]],
        ));
        graph.add_interface(Node::interface(
            "role",
            "right",
            vec![vec![Dependency::new("role.interface.root", "seed", "seed")]],
        ));
        graph.add_interface(Node::interface(
            "role",
            "sink",
            vec![vec![
                Dependency::new("role.interface.left", "x", "x"),
                Dependency::new("role.interface.right", "y", "y"),
            ]],
        ));
        Arc::new(compile_graph(&graph).unwrap())
    }
    fn diamond_event(plan: &CompiledGraph, index: usize, payload: serde_json::Value) -> DataEvent {
        let group = plan.group_plan("role.interface.sink", "input_0").unwrap();
        let slot = &group.slots[index];
        let source = &slot.source_node;
        let activation = format!("act-{source}");
        let event = event_id(&activation, source, 0);
        let root = "role.interface.root";
        let root_event = event_id("act-root", root, 0);
        DataEvent {
            request: request(),
            event_id: event.clone(),
            delivery_id: delivery_id(
                &event,
                "route",
                "role.interface.sink",
                "input_0",
                &slot.slot_id,
                0,
            ),
            activation_id: activation.clone(),
            source_node: source.clone(),
            target_node: "role.interface.sink".into(),
            route_id: "route".into(),
            group_id: "input_0".into(),
            slot_id: slot.slot_id.clone(),
            path: vec![
                PathToken::new(root, "act-root", 0, root_event).unwrap(),
                PathToken::new(source, activation, 0, event).unwrap(),
            ],
            payload: payload.as_object().unwrap().clone().into(),
            order_lane_id: "lane".into(),
            predecessor_delivery_id: None,
            order_event_id: None,
            broadcast_ordinal: 0u64.into(),
            lease_id: None,
            user_meta: Fields::new().into(),
            framework_meta: Fields::new(),
            inline_settlements: Vec::new(),
            inline_lease_seals: Vec::new(),
            inline_lease_memberships: Vec::new(),
            inline_order_memberships: Vec::new(),
            inline_work_batch: None,
        }
    }
    fn root_seal(runtime: &NodeRuntime, event: &DataEvent) -> LeaseSeal {
        let plan = runtime
            .plan
            .group_plan(&event.target_node, &event.group_id)
            .unwrap();
        let (key, _) = runtime
            .prefix_buckets
            .key_for(plan, &DeliveryView::data(event))
            .unwrap();
        let scope = plan.join_scope.as_ref().unwrap().sink_port.key();
        let lease = root_lease_id(&event.request, &scope, &key.occurrence_key, &event.slot_id);
        make_lease_seal(
            event.request.clone(),
            scope,
            key.occurrence_key,
            event.slot_id.clone(),
            lease,
            vec![],
            LeaseOutcome::Success,
            None,
        )
        .unwrap()
    }
    #[test]
    fn prefix_requires_every_root_close_and_releases_its_occurrence() {
        let plan = diamond();
        let mut runtime = NodeRuntime::new(plan.clone(), None);
        let left = diamond_event(&plan, 0, json!({"x":1}));
        let right = diamond_event(&plan, 1, json!({"y":2}));
        assert!(runtime
            .handle(Event::DataEvent(right.clone()))
            .unwrap()
            .is_empty());
        assert!(runtime
            .handle(Event::DataEvent(left.clone()))
            .unwrap()
            .is_empty());
        assert!(runtime
            .handle(Event::LeaseSeal(root_seal(&runtime, &left)))
            .unwrap()
            .is_empty());
        let action = activation(
            runtime
                .handle(Event::LeaseSeal(root_seal(&runtime, &right)))
                .unwrap(),
        );
        assert_eq!(action.base_path.len(), 1);
        assert_eq!(
            action.payload.flat(),
            json!({"y":2,"x":1}).as_object().unwrap().clone()
        );
        let key = action.bucket_key.clone().unwrap();
        assert_eq!(
            runtime.prefix_buckets.state(&key).unwrap(),
            BucketState::Running
        );
        runtime
            .complete_activation(&action.activation_id, ActivationOutcome::Done, None, None)
            .unwrap();
        assert_eq!(
            runtime.prefix_buckets.state(&key).unwrap(),
            BucketState::Done
        );
        let mut late = left;
        late.route_id = "late-route".into();
        late.delivery_id = delivery_id(
            &late.event_id,
            &late.route_id,
            &late.target_node,
            &late.group_id,
            &late.slot_id,
            0,
        );
        assert!(runtime.handle(Event::DataEvent(late)).is_err());
    }
    #[test]
    fn impossible_prefix_closes_without_business_activation() {
        let plan = diamond();
        let mut runtime = NodeRuntime::new(plan.clone(), None);
        let left = diamond_event(&plan, 0, json!({"x":1}));
        let right = diamond_event(&plan, 1, json!({}));
        runtime.handle(Event::DataEvent(left.clone())).unwrap();
        runtime.handle(Event::DataEvent(right.clone())).unwrap();
        runtime
            .handle(Event::LeaseSeal(root_seal(&runtime, &left)))
            .unwrap();
        let actions = runtime
            .handle(Event::LeaseSeal(root_seal(&runtime, &right)))
            .unwrap();
        assert_eq!(actions.len(), 1);
        assert!(matches!(&actions[0],RuntimeAction::Skipped(skip) if skip.source_events.len()==2));
        assert!(runtime.running_activations().next().is_none());
        assert!(!runtime.retains_request_data(&request()));
    }
    #[test]
    #[ignore = "manual production reducer concurrency cost; not a machine-specific performance gate"]
    fn request_owner_reducer_cost() {
        use crate::execution::coordinator::NodeExecutionCoordinator;
        use std::sync::{Barrier,Mutex};
        use std::time::Instant;
        let plan=direct_graph(false,false);
        let requests=(0..128).map(|i|RequestKey::new("reducer-cost",format!("r{i}")).unwrap()).collect::<Vec<_>>();
        let events=Arc::new(requests.iter().enumerate().map(|(i,request)|(0..128).map(|ordinal| {
            let mut event=facet(&plan,"input_0",ordinal,json!({"x":[i,ordinal]}),None);
            event.request=request.clone(); event.activation_id=format!("producer-{i}");
            event.event_id=event_id(&event.activation_id,&event.source_node,ordinal);
            event.delivery_id=delivery_id(&event.event_id,&event.route_id,&event.target_node,&event.group_id,&event.slot_id,0);
            event.path=vec![PathToken::new(&event.source_node,&event.activation_id,ordinal,&event.event_id).unwrap()];
            event
        }).collect::<Vec<_>>()).collect::<Vec<_>>());
        for workers in [1,4] {
            for round in 0..4 {
                for mode in if round%2==0 {[0,1,2]} else {[2,1,0]} {
                    let created=Instant::now();
                    let template=Arc::new(Mutex::new(NodeRuntime::new(plan.clone(),Some("role.interface.sink".into()))));
                    let partitions=(mode==2).then(||crate::execution::coordinator::NodeRuntimePartitions::new(template.lock().unwrap().fork_empty(),16));
                    let coordinators=Arc::new(requests.iter().map(|request|NodeExecutionCoordinator {
                        request:request.clone(), node_key:"role.interface.sink".into(),
                        runtime:match mode {0=>template.clone(),1=>Arc::new(Mutex::new(template.lock().unwrap().fork_empty())),_=>partitions.as_ref().unwrap().for_request(request)},
                    }).collect::<Vec<_>>());
                    let setup=created.elapsed();
                    let barrier=Arc::new(Barrier::new(workers+1));let mut threads=vec![];
                    for worker in 0..workers {
                        let barrier=barrier.clone();let coordinators=coordinators.clone();let events=events.clone();
                        threads.push(std::thread::spawn(move || {
                            barrier.wait();let mut count=0;
                            for ordinal in 0..128 {
                                for i in (worker..128).step_by(workers) {
                                    let action=activation(coordinators[i].receive(Event::DataEvent(events[i][ordinal].clone())).unwrap());
                                    assert_eq!(action.request,coordinators[i].request);
                                    assert!(coordinators[i].complete(&action.activation_id,ActivationOutcome::Done,None).unwrap().is_empty());count+=1;
                                }
                            }count
                        }));
                    }
                    let started=Instant::now();barrier.wait();
                    let count=threads.into_iter().map(|thread|thread.join().unwrap()).sum::<usize>();
                    let elapsed=started.elapsed();assert_eq!(count,128*128);
                    assert!(coordinators.iter().all(|c|c.runtime.lock().unwrap().running_activations().next().is_none()));
                    println!("workers={workers} round={round} mode={mode} setup_us={:.3} ns_per_delivery={:.2}",setup.as_secs_f64()*1e6,elapsed.as_nanos() as f64/count as f64);
                }
            }
        }
    }

    #[test]
    fn partitioned_reducers_preserve_interleaved_actions_and_failed_discard_state() {
        use crate::execution::coordinator::NodeRuntimePartitions;
        for count in [1,16] {for (slb,parallel) in [(false,false),(true,false),(false,true)] {
            let plan=direct_graph(slb,parallel);
            let mut reference=NodeRuntime::new(plan.clone(),Some("role.interface.sink".into()));
            let partitioned=NodeRuntimePartitions::new(reference.fork_empty(),count);
            let requests=(0..3).map(|i|RequestKey::new("partition-parity",format!("r{i}")).unwrap()).collect::<Vec<_>>();
            let groups=if parallel {vec!["input_0","input_1"]}else{vec!["input_0"]};
            let events=requests.iter().enumerate().map(|(i,request)|groups.iter().map(|group| {
                let mut previous=None;
                (0..3).map(|ordinal| {
                    let mut data=facet(&plan,group,ordinal,json!({"x":[i,ordinal],"y":i}),previous.clone());
                    data.request=request.clone();data.activation_id=format!("producer-{i}-{group}");
                    data.event_id=event_id(&data.activation_id,&data.source_node,ordinal);
                    data.delivery_id=delivery_id(&data.event_id,&data.route_id,&data.target_node,&data.group_id,&data.slot_id,0);
                    data.path=vec![PathToken::new(&data.source_node,&data.activation_id,ordinal,&data.event_id).unwrap()];
                    if slb {data.order_event_id=Some(data.event_id.clone());}
                    previous=Some(data.delivery_id.clone());data
                }).collect::<Vec<_>>()
            }).collect::<Vec<_>>()).collect::<Vec<_>>();

            for ordinal in [1,0,2] {for (i,request) in requests.iter().enumerate() {for group in 0..groups.len() {
                let event=Event::DataEvent(events[i][group][ordinal].clone());
                let partition=partitioned.for_request(request);
                let equivalent=RequestKey::new(request.session_id(),request.gc_id()).unwrap();
                assert!(Arc::ptr_eq(&partition,&partitioned.for_request(&equivalent)));
                let mut candidate=partition.lock().unwrap();
                let mut expected=reference.handle(event.clone()).unwrap();
                let mut actual=candidate.handle(event).unwrap();
                loop {
                    assert_eq!(actual,expected,"count={count}, slb={slb}, parallel={parallel}");
                    if expected.is_empty(){break;}
                    let mut next_expected=vec![];let mut next_actual=vec![];
                    for action in expected {
                        if let RuntimeAction::Activation(action)=action {
                            assert!(candidate.discard_request(request).is_err());
                            next_expected.extend(reference.complete_activation(&action.activation_id,ActivationOutcome::Done,None,Some(request)).unwrap());
                            next_actual.extend(candidate.complete_activation(&action.activation_id,ActivationOutcome::Done,None,Some(request)).unwrap());
                        }
                    }
                    expected=next_expected;actual=next_actual;
                }
            }}}
            for request in &requests {
                reference.fence_request(request,ActivationOutcome::Cancelled,Some("test".into()));
                let partition=partitioned.for_request(request);let mut candidate=partition.lock().unwrap();
                candidate.fence_request(request,ActivationOutcome::Cancelled,Some("test".into()));
                reference.discard_request(request).unwrap();candidate.discard_request(request).unwrap();
                reference.release_request_tombstone(request);candidate.release_request_tombstone(request);
            }
            assert_eq!(partitioned.snapshot(),reference.snapshot());
        }}
    }
    #[test]
    fn reducer_partition_retains_uncompleted_state_after_an_observer_drops() {
        use crate::execution::coordinator::NodeRuntimePartitions;
        let plan=direct_graph(false,false);
        let runtime=NodeRuntime::new(plan.clone(),Some("role.interface.sink".into()));
        let store=NodeRuntimePartitions::new(runtime,16);
        let data=facet(&plan,"input_0",0,json!({"x":1}),None);let request=data.request.clone();
        let owned=store.for_request(&request);
        let action=activation(owned.lock().unwrap().handle(Event::DataEvent(data)).unwrap());
        assert!(owned.lock().unwrap().discard_request(&request).is_err());drop(owned);
        assert_eq!(store.snapshot()["running_activations"],json!(1));
        let rebound=store.for_request(&request);let mut runtime=rebound.lock().unwrap();
        runtime.complete_activation(&action.activation_id,ActivationOutcome::Done,None,Some(&request)).unwrap();
        runtime.discard_request(&request).unwrap();drop(runtime);
        assert_eq!(store.snapshot()["runtime_requests"],json!(0));
    }

}

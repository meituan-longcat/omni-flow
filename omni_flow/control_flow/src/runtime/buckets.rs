//! Direct, prefix occurrence and activate-by-count group state machines.
use super::contributions::ContributionStore;
use super::leases::LeaseRegistry;
use super::models::*;
use crate::graph::compiler::{CountTerm, CountThreshold, GroupKind, GroupPlan, ABC_MERGE_GROUP};
use crate::protocol::events::{DataEvent, Event};
use crate::protocol::ids::{
    abc_activation_id, direct_activation_id, occurrence_id, RequestKey,
    TokenPath,
};
use crate::protocol::ordering::{longest_common_prefix, stable_topological_order};
use crate::{Error, Result};
use ahash::AHashMap;
use indexmap::IndexMap;
use serde_json::{json, Value};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};

pub(crate) fn abc_bucket_key(plan: &GroupPlan, event: &DataEvent) -> Result<String> {
    let Some(anchor) = &plan.abc_occurrence_anchor else { return Ok(plan.port.node_key.clone()); };
    let token = event.path.iter().rev().find(|token| token.node_key() == anchor)
        .ok_or_else(|| Error::Runtime(format!("count scope anchor {anchor:?} missing from contribution path")))?;
    // All yields of one provider activation belong together; its next
    // activation is a distinct count window even under the same graph owner.
    crate::protocol::ids::deterministic_id("abc-scope", vec![plan.port.node_key.as_str().into(), token.activation_id().into()])
}

fn matching_fields(
    event: &DataEvent,
    required: impl IntoIterator<Item = impl AsRef<str>>,
) -> Fields {
    required
        .into_iter()
        .filter_map(|field| {
            event
                .payload
                .get(field.as_ref())
                .map(|v| (field.as_ref().to_owned(), v.clone()))
        })
        .collect()
}

pub struct DirectGroup<'a> {
    pub plan: &'a GroupPlan,
}
impl<'a> DirectGroup<'a> {
    pub fn new(plan: &'a GroupPlan) -> Result<Self> {
        if plan.kind != GroupKind::Direct {
            return Err(Error::Runtime("DirectGroup requires a DIRECT plan".into()));
        }
        Ok(Self { plan })
    }
    pub fn accept(&self, event: &DataEvent) -> RuntimeAction {
        self.accept_owned(event.clone())
    }
    pub(crate) fn accept_owned(&self, event: DataEvent) -> RuntimeAction {
        let payload = if let Some(mapping) = SharedMapping::from_complete_event(
            &event.payload,
            self.plan.required_fields.iter().map(String::as_str),
        ) {
            ActivationPayload::SharedMapping(mapping)
        } else {
            let fields = matching_fields(&event, &self.plan.required_fields);
            if self
                .plan
                .required_fields
                .iter()
                .any(|f| !fields.contains_key(f))
            {
                return RuntimeAction::Skipped(GroupSkipped {
                request: event.request.clone(),
                node_key: self.plan.port.node_key.clone(),
                group_id: self.plan.port.group_id.clone(),
                delivery_id: event.delivery_id.clone(),
                reason: "one direct frame did not cover the complete input group".into(),
                source_event: None,
                source_events: vec![],
                bucket_id: None,
                lease_ids: vec![],
                });
            }
            ActivationPayload::shared_mapping(fields)
        };
        let activation_id = direct_activation_id(
            &event.request,
            &self.plan.port.node_key,
            &self.plan.port.group_id,
            &event.delivery_id,
        );
        let request = event.request.clone();
        let base_path = event.path.clone();
        let order_lane_id = Some(event.order_lane_id.clone());
        let order_event_id = Some(
            event
                .order_event_id
                .clone()
                .unwrap_or_else(|| event.delivery_id.clone()),
        );
        let predecessor_delivery_id = event.predecessor_delivery_id.clone();
        RuntimeAction::Activation(ActivationRequest {
            request,
            activation_id,
            node_key: self.plan.port.node_key.clone(),
            group_id: self.plan.port.group_id.clone(),
            kind: GroupKind::Direct,
            payload,
            base_path,
            contributing_events: SharedEvents::new(vec![event]),
            order_lane_id,
            order_event_id,
            predecessor_delivery_id,
            bucket_key: None,
            metadata: Fields::new(),
        })
    }
}

/// A borrowed common view permits zero-yield terminals to use inherited paths.
pub struct DeliveryView<'a> {
    pub request: &'a RequestKey,
    pub source_node: &'a str,
    pub target_node: &'a str,
    pub group_id: &'a str,
    pub slot_id: &'a str,
    pub delivery_id: &'a str,
    pub order_lane_id: &'a str,
    pub order_event_id: Option<&'a str>,
    pub predecessor_delivery_id: Option<&'a str>,
    pub lease_id: Option<&'a str>,
    pub path: &'a TokenPath,
    pub metadata: &'a Fields,
    pub order_memberships: &'a [crate::protocol::OrderMembership],
    pub is_data: bool,
}
impl<'a> DeliveryView<'a> {
    pub fn data(v: &'a DataEvent) -> Self {
        Self {
            request: &v.request,
            source_node: &v.source_node,
            target_node: &v.target_node,
            group_id: &v.group_id,
            slot_id: &v.slot_id,
            delivery_id: &v.delivery_id,
            order_lane_id: &v.order_lane_id,
            order_event_id: v.order_event_id.as_deref(),
            predecessor_delivery_id: v.predecessor_delivery_id.as_deref(),
            lease_id: v.lease_id.as_deref(),
            path: &v.path,
            metadata: &v.framework_meta,
            order_memberships: &v.inline_order_memberships,
            is_data: true,
        }
    }
    pub fn event(event: &'a Event) -> Result<Self> {
        macro_rules! view {
            ($v:ident) => {
                Self {
                    request: &$v.request,
                    source_node: &$v.source_node,
                    target_node: &$v.target_node,
                    group_id: &$v.group_id,
                    slot_id: &$v.slot_id,
                    delivery_id: &$v.delivery_id,
                    order_lane_id: &$v.order_lane_id,
                    order_event_id: $v.order_event_id.as_deref(),
                    predecessor_delivery_id: $v.predecessor_delivery_id.as_deref(),
                    lease_id: $v.lease_id.as_deref(),
                    path: &$v.path,
                    metadata: &$v.detail,
                    order_memberships: &[],
                    is_data: false,
                }
            };
        }
        Ok(match event {
            Event::DataEvent(v) => Self::data(v),
            Event::DeliverySettlement(v) => view!(v),
            Event::ActivationTerminalSettlement(v) => view!(v),
            _ => return Err(Error::Runtime("event is not a delivery facet".into())),
        })
    }
}

#[derive(Clone, Debug)]
pub struct PrefixBucket {
    pub key: BucketKey,
    pub plan: std::sync::Arc<GroupPlan>,
    scope_id_cached: String,
    pub occurrence_prefix: TokenPath,
    pub store: ContributionStore,
    pub state: BucketState,
    pub order_lane_id: Option<String>,
    pub order_event_id: Option<String>,
    pub predecessor_delivery_id: Option<String>,
}
impl PrefixBucket {
    pub fn new(key: BucketKey, plan: impl Into<std::sync::Arc<GroupPlan>>, occurrence_prefix: TokenPath) -> Self {
        let plan = plan.into();
        let scope_id_cached = plan
            .join_scope
            .as_ref()
            .map(|scope| scope.sink_port.key())
            .unwrap_or_default();
        Self {
            key,
            plan,
            scope_id_cached,
            occurrence_prefix,
            store: ContributionStore::default(),
            state: BucketState::Collecting,
            order_lane_id: None,
            order_event_id: None,
            predecessor_delivery_id: None,
        }
    }
    pub fn snapshot(&self) -> Value {
        json!({"key":self.key,"plan":self.plan.as_ref(),"occurrence_prefix":self.occurrence_prefix,
            "records":self.store.records(None),"state":self.state,"scope_id":self.scope_id(),
            "order_lane_id":self.order_lane_id,"order_event_id":self.order_event_id,
            "predecessor_delivery_id":self.predecessor_delivery_id})
    }
    pub fn scope_id(&self) -> String {
        if !self.scope_id_cached.is_empty() {
            return self.scope_id_cached.clone();
        }
        self.plan
            .join_scope
            .as_ref()
            .expect("prefix plan")
            .sink_port
            .key()
    }
    #[inline]
    fn scope_id_str(&self) -> &str {
        self.scope_id_cached.as_str()
    }
    /// Appends a contribution to the bucket store and returns `true` when the
    /// event was retained in `self.store` (i.e. carried required fields).
    pub fn append(&mut self, event: DataEvent) -> Result<bool> {
        if self.state != BucketState::Collecting {
            return Err(Error::Runtime(format!(
                "late contribution for {:?} after state {:?}",
                self.key, self.state
            )));
        }
        if !event.path.starts_with(&self.occurrence_prefix) {
            return Err(Error::Runtime(
                "occurrence prefix is not a prefix of contribution path".into(),
            ));
        }
        let fields = matching_fields(&event, self.plan.slot(&event.slot_id)?.required_fields());
        self.observe_logical_order(&DeliveryView::data(&event))?;
        if !fields.is_empty() {
            let slot_id = event.slot_id.clone();
            self.store.append_discard(&slot_id, event, fields);
            return Ok(true);
        }
        Ok(false)
    }
    pub fn observe_logical_order(&mut self, event: &DeliveryView<'_>) -> Result<()> {
        let Some(expected_lane) = &self.plan.order_lane_id else {
            return Ok(());
        };
        let scope = self.scope_id_str();
        if !event.order_memberships.is_empty() && !event.metadata.contains_key("order_memberships") {
            let mut matched: Option<&crate::protocol::OrderMembership> = None;
            let mut count = 0usize;
            for item in event.order_memberships {
                if item.scope_id == scope && item.slot_id == event.slot_id {
                    matched = Some(item);
                    count += 1;
                }
            }
            if count != 1 {
                return Err(Error::Runtime(format!(
                    "SLB prefix contribution requires one logical order membership; scope={scope:?} slot={:?}",
                    event.slot_id
                )));
            }
            let item = matched.unwrap();
            if item.lane_id != *expected_lane {
                return Err(Error::Runtime(
                    "logical order membership lane disagrees with static plan".into(),
                ));
            }
            let anchor_node = &self.plan.join_scope.as_ref().unwrap().anchor_port.node_key;
            let anchor = self
                .occurrence_prefix
                .iter()
                .rev()
                .find(|token| token.node_key() == anchor_node);
            if !anchor.is_some_and(|token| token.event_id() == item.order_event_id) {
                return Err(Error::Runtime(
                    "logical order event does not identify the matched anchor occurrence".into(),
                ));
            }
            if item.expected_groups != self.plan.order_expected_groups {
                return Err(Error::Runtime(
                    "logical order membership expected groups disagree with static plan".into(),
                ));
            }
            if let Some(current_lane) = &self.order_lane_id {
                if current_lane != &item.lane_id
                    || self.order_event_id.as_deref() != Some(item.order_event_id.as_str())
                    || self.predecessor_delivery_id != item.predecessor_order_event_id
                {
                    return Err(Error::Runtime(
                        "prefix contributions disagree on logical anchor order membership".into(),
                    ));
                }
            } else {
                self.order_lane_id = Some(item.lane_id.clone());
                self.order_event_id = Some(item.order_event_id.clone());
                self.predecessor_delivery_id = item.predecessor_order_event_id.clone();
            }
            return Ok(());
        }
        let raw = event
            .metadata
            .get("order_memberships")
            .and_then(Value::as_array);
        let candidates: Vec<_> = raw
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .filter(|item| {
                item.get("scope_id").and_then(Value::as_str) == Some(scope)
                    && item.get("slot_id").and_then(Value::as_str) == Some(event.slot_id)
            })
            .collect();
        if candidates.len() != 1 {
            return Err(Error::Runtime(format!("SLB prefix contribution requires one logical order membership; scope={scope:?} slot={:?}", event.slot_id)));
        }
        let item = candidates[0];
        let lane = item
            .get("lane_id")
            .and_then(Value::as_str)
            .unwrap_or("None");
        let order = item
            .get("order_event_id")
            .and_then(Value::as_str)
            .unwrap_or("None");
        let predecessor = item
            .get("predecessor_order_event_id")
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| v.to_string())
            });
        if lane != expected_lane {
            return Err(Error::Runtime(
                "logical order membership lane disagrees with static plan".into(),
            ));
        }
        let anchor_node = &self.plan.join_scope.as_ref().unwrap().anchor_port.node_key;
        let anchor = self
            .occurrence_prefix
            .iter()
            .rev()
            .find(|token| token.node_key() == anchor_node);
        if !anchor.is_some_and(|token| token.event_id() == order) {
            return Err(Error::Runtime(
                "logical order event does not identify the matched anchor occurrence".into(),
            ));
        }
        let expected: Vec<_> = item
            .get("expected_groups")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| v.to_string())
            })
            .collect();
        if expected != self.plan.order_expected_groups {
            return Err(Error::Runtime(
                "logical order membership expected groups disagree with static plan".into(),
            ));
        }
        if let Some(current_lane) = &self.order_lane_id {
            if current_lane != lane
                || self.order_event_id.as_deref() != Some(order)
                || self.predecessor_delivery_id != predecessor
            {
                return Err(Error::Runtime(
                    "prefix contributions disagree on logical anchor order membership".into(),
                ));
            }
        } else {
            self.order_lane_id = Some(lane.into());
            self.order_event_id = Some(order.into());
            self.predecessor_delivery_id = predecessor;
        }
        Ok(())
    }
    pub fn all_slots_closed(&self, leases: &LeaseRegistry) -> bool {
        let scope = self.scope_id_str();
        self.plan.slots.iter().all(|slot| {
            leases.scope_slot_resolved(
                scope,
                &self.key.occurrence_key,
                &slot.slot_id,
                Some(&self.key.request),
            )
        })
    }
    pub fn finalize(&mut self, leases: &LeaseRegistry) -> Result<Option<ActivationRequest>> {
        if self.state != BucketState::Collecting || !self.all_slots_closed(leases) {
            return Ok(None);
        }
        if self
            .plan
            .required_fields
            .iter()
            .any(|f| !self.store.has_field(f))
        {
            self.state = BucketState::Impossible;
            return Ok(None);
        }
        let records = self.store.records(None);
        let base_path =
            longest_common_prefix(records.iter().map(|record| record.event.path.as_slice()))
                .to_vec();
        self.state = BucketState::Ready;
        let merged = ContributionStore::merge_records_sorted(&records);
        let mut metadata = Fields::new();
        metadata.insert(
            "order_expected_groups".into(),
            Value::Array(
                self.plan
                    .order_expected_groups
                    .iter()
                    .cloned()
                    .map(Value::String)
                    .collect(),
            ),
        );
        Ok(Some(ActivationRequest {
            request: self.key.request.clone(),
            activation_id: crate::protocol::ids::prefix_activation_id_fields(
                &self.key.request,
                &self.key.owner_node,
                &self.key.group_id,
                &self.key.occurrence_key,
            ),
            node_key: self.key.owner_node.clone(),
            group_id: self.key.group_id.clone(),
            kind: GroupKind::PrefixJoin,
            payload: ActivationPayload::shared_mapping(merged),
            base_path,
            contributing_events: SharedEvents::new(
                records.into_iter().map(|r| r.event.clone()).collect(),
            ),
            order_lane_id: self.order_lane_id.clone(),
            order_event_id: Some(
                self.order_event_id
                    .clone()
                    .unwrap_or_else(|| self.key.occurrence_key.clone()),
            ),
            predecessor_delivery_id: self.predecessor_delivery_id.clone(),
            bucket_key: Some(self.key.clone()),
            metadata,
        }))
    }
}

#[derive(Default)]
pub struct PrefixBucketRegistry {
    pub buckets: IndexMap<BucketKey, PrefixBucket>,
    requests: AHashMap<RequestKey, IndexMap<BucketKey, Option<BucketState>>>,
    collecting: AHashMap<RequestKey, IndexMap<BucketKey, ()>>,
    impossible: Vec<PrefixBucket>,
    pub trace_enabled: bool,
    pub match_count: std::sync::atomic::AtomicU64,
    pub scan_trace: Vec<(Option<RequestKey>, Vec<BucketKey>)>,
    sdk_views: AHashMap<BucketKey, Vec<std::sync::Weak<dyn Fn(Value) + Send + Sync>>>,
}
impl PrefixBucketRegistry {
    pub fn retain_sdk_view(
        &mut self,
        key: BucketKey,
        consumer: &std::sync::Arc<dyn Fn(Value) + Send + Sync>,
    ) -> bool {
        if !self.buckets.contains_key(&key) {
            return false;
        }
        let consumers = self.sdk_views.entry(key).or_default();
        consumers.retain(|consumer| consumer.strong_count() > 0);
        consumers.push(std::sync::Arc::downgrade(consumer));
        true
    }
    fn detach_sdk_view(&mut self, key: &BucketKey) {
        if let Some(consumers) = self.sdk_views.remove(key) {
            let consumers = consumers
                .into_iter()
                .filter_map(|consumer| consumer.upgrade())
                .collect::<Vec<_>>();
            if !consumers.is_empty() {
                if let Some(bucket) = self.buckets.get(key) {
                    let snapshot = bucket.snapshot();
                    for consumer in consumers {
                        consumer(snapshot.clone());
                    }
                }
            }
        }
    }
    pub fn snapshot(&self) -> Value {
        json!({"buckets": self.buckets.values().map(PrefixBucket::snapshot).collect::<Vec<_>>(),
            "requests":self.requests.iter().map(|(request,keys)|json!([request,keys.iter().map(|(key,state)|json!([key,state])).collect::<Vec<_>>()])).collect::<Vec<_>>(),
            "collecting":self.collecting.iter().map(|(request,keys)|json!([request,keys.keys().collect::<Vec<_>>()])).collect::<Vec<_>>(),
            "match_count":self.match_count.load(std::sync::atomic::Ordering::Relaxed),"scan_trace":self.scan_trace})
    }
    pub fn request_count(&self) -> usize {
        self.requests.len()
    }
    pub fn key_for(
        &self,
        plan: &GroupPlan,
        event: &DeliveryView<'_>,
    ) -> Result<(BucketKey, TokenPath)> {
        self.key_for_with_scope(plan, event, None)
    }
    pub(crate) fn key_for_with_scope(
        &self,
        plan: &GroupPlan,
        event: &DeliveryView<'_>,
        cached_scope: Option<&str>,
    ) -> Result<(BucketKey, TokenPath)> {
        if self.trace_enabled {
            self.match_count
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if plan.kind != GroupKind::PrefixJoin {
            return Err(Error::Runtime(
                "prefix bucket requires a PREFIX_JOIN plan".into(),
            ));
        }
        let scope = plan
            .join_scope
            .as_ref()
            .ok_or_else(|| Error::Runtime("prefix plan has no join scope".into()))?;
        let matcher = scope.matcher_for(event.slot_id)?;
        let prefix = match matcher.occurrence_prefix(event.path, Some(event.source_node)) {
            Ok(prefix) => prefix,
            Err(error)
                if !event.is_data
                    && matcher.anchor_node == matcher.provider_node
                    && event.source_node == matcher.provider_node =>
            {
                let _ = error;
                event.path.clone()
            }
            Err(error) => return Err(error),
        };
        let scope_owned;
        let scope_key = match cached_scope {
            Some(s) => s,
            None => {
                scope_owned = scope.sink_port.key();
                scope_owned.as_str()
            }
        };
        let occurrence = occurrence_id(scope_key, &prefix);
        Ok((
            BucketKey {
                request: event.request.clone(),
                owner_node: plan.port.node_key.clone(),
                group_id: plan.port.group_id.clone(),
                occurrence_key: occurrence,
            },
            prefix,
        ))
    }
    fn materialize(
        &mut self,
        plan: &std::sync::Arc<GroupPlan>,
        key: BucketKey,
        prefix: TokenPath,
    ) -> Result<&mut PrefixBucket> {
        let history = self.requests.entry(key.request.clone()).or_default();
        if matches!(history.get(&key), Some(None)) {
            return Err(Error::Runtime(format!(
                "late contribution after bucket {key:?} completed"
            )));
        }
        if !history.contains_key(&key) {
            history.insert(key.clone(), Some(BucketState::Collecting));
            self.collecting
                .entry(key.request.clone())
                .or_default()
                .insert(key.clone(), ());
            self.buckets.insert(
                key.clone(),
                PrefixBucket::new(key.clone(), plan.clone(), prefix.clone()),
            );
        }
        let bucket = self
            .buckets
            .get_mut(&key)
            .expect("active bucket in request history");
        if bucket.occurrence_prefix != prefix {
            return Err(Error::Runtime(
                "occurrence hash collision with different token prefix".into(),
            ));
        }
        Ok(bucket)
    }
    pub fn accept(
        &mut self,
        plan: &GroupPlan,
        event: DataEvent,
        resolved: Option<(BucketKey, TokenPath)>,
    ) -> Result<BucketKey> {
        self.accept_shared(&std::sync::Arc::new(plan.clone()), event, resolved)
    }
    pub(crate) fn accept_shared(
        &mut self,
        plan: &std::sync::Arc<GroupPlan>,
        event: DataEvent,
        resolved: Option<(BucketKey, TokenPath)>,
    ) -> Result<BucketKey> {
        let (key, _) = self.accept_shared_returning(plan, event, resolved)?;
        Ok(key)
    }
    pub(crate) fn accept_shared_returning(
        &mut self,
        plan: &std::sync::Arc<GroupPlan>,
        event: DataEvent,
        resolved: Option<(BucketKey, TokenPath)>,
    ) -> Result<(BucketKey, Option<DataEvent>)> {
        let (key, prefix) = match resolved {
            Some(value) => value,
            None => self.key_for(plan, &DeliveryView::data(&event))?,
        };
        let bucket = self.materialize(plan, key.clone(), prefix)?;
        if bucket.state != BucketState::Collecting {
            return Err(Error::Runtime(format!(
                "late contribution for {:?} after state {:?}",
                bucket.key, bucket.state
            )));
        }
        if !event.path.starts_with(&bucket.occurrence_prefix) {
            return Err(Error::Runtime(
                "occurrence prefix is not a prefix of contribution path".into(),
            ));
        }
        let fields = matching_fields(&event, bucket.plan.slot(&event.slot_id)?.required_fields());
        bucket.observe_logical_order(&DeliveryView::data(&event))?;
        if !fields.is_empty() {
            let slot_id = event.slot_id.clone();
            bucket.store.append_discard(&slot_id, event, fields);
            Ok((key, None))
        } else {
            Ok((key, Some(event)))
        }
    }
    pub fn observe_settlement(&mut self, plan: &GroupPlan, event: &Event) -> Result<BucketKey> {
        self.observe_settlement_shared(&std::sync::Arc::new(plan.clone()), event)
    }
    pub(crate) fn observe_settlement_shared(
        &mut self,
        plan: &std::sync::Arc<GroupPlan>,
        event: &Event,
    ) -> Result<BucketKey> {
        let view = DeliveryView::event(event)?;
        let (key, prefix) = self.key_for(plan, &view)?;
        if self
            .requests
            .get(&key.request)
            .is_some_and(|values| matches!(values.get(&key), Some(None)))
        {
            return Err(Error::Runtime(format!(
                "late settlement after bucket {key:?} completed"
            )));
        }
        // A zero-yield terminal from the join anchor carries the inherited
        // activation path, not an anchor yield occurrence. It closes causality
        // but cannot contribute a logical order event. Keep the empty bucket
        // for lease closure; all actual contributions still require membership.
        let anchor_terminal = if matches!(event, Event::ActivationTerminalSettlement(_)) {
            let matcher = plan.join_scope.as_ref().unwrap().matcher_for(view.slot_id)?;
            matcher.anchor_node == matcher.provider_node
                && view.source_node == matcher.provider_node
                && matcher.occurrence_prefix(view.path, Some(view.source_node)).is_err()
        } else {
            false
        };
        let bucket = self.materialize(plan, key.clone(), prefix)?;
        if !anchor_terminal {
            bucket.observe_logical_order(&view)?;
        }
        Ok(key)
    }
    fn remove_collecting(&mut self, key: &BucketKey) {
        if let Some(values) = self.collecting.get_mut(&key.request) {
            values.shift_remove(key);
            if values.is_empty() {
                self.collecting.remove(&key.request);
            }
        }
    }
    pub fn finalize_ready(
        &mut self,
        leases: &LeaseRegistry,
        request: Option<&RequestKey>,
    ) -> Result<Vec<ActivationRequest>> {
        self.finalize_ready_filtered(leases, request, None)
    }
    pub fn finalize_ready_for_occurrence(
        &mut self,
        leases: &LeaseRegistry,
        request: &RequestKey,
        occurrence_key: &str,
    ) -> Result<Vec<ActivationRequest>> {
        self.finalize_ready_filtered(leases, Some(request), Some(occurrence_key))
    }
    fn finalize_ready_filtered(
        &mut self,
        leases: &LeaseRegistry,
        request: Option<&RequestKey>,
        occurrence_key: Option<&str>,
    ) -> Result<Vec<ActivationRequest>> {
        if let (false, Some(request), Some(occ)) = (self.trace_enabled, request, occurrence_key) {
            let mut matched: SmallVec<[BucketKey; 2]> = SmallVec::new();
            if let Some(collecting) = self.collecting.get(request) {
                for key in collecting.keys() {
                    if key.occurrence_key == occ {
                        if let Some(bucket) = self.buckets.get(key) {
                            if bucket.state == BucketState::Collecting
                                && bucket.all_slots_closed(leases)
                            {
                                matched.push(key.clone());
                            }
                        }
                    }
                }
            }
            if matched.is_empty() {
                return Ok(Vec::new());
            }
            let mut ready = Vec::with_capacity(matched.len());
            for key in matched {
                let bucket = self.buckets.get_mut(&key).unwrap();
                if let Some(action) = bucket.finalize(leases)? {
                    self.remove_collecting(&key);
                    ready.push(action);
                } else if bucket.state == BucketState::Impossible {
                    self.remove_collecting(&key);
                    self.buckets.get_mut(&key).unwrap().state = BucketState::Done;
                    self.detach_sdk_view(&key);
                    let bucket = self.buckets.shift_remove(&key).unwrap();
                    self.requests
                        .get_mut(&key.request)
                        .unwrap()
                        .insert(key, None);
                    self.impossible.push(bucket);
                }
            }
            return Ok(ready);
        }
        let keys: Vec<_> = match request {
            Some(request) => self
                .collecting
                .get(request)
                .map(|v| {
                    v.keys()
                        .filter(|k| {
                            occurrence_key.is_none_or(|occ| k.occurrence_key == occ)
                        })
                        .cloned()
                        .collect()
                })
                .unwrap_or_default(),
            None => self.buckets.keys().cloned().collect(),
        };
        if self.trace_enabled {
            self.scan_trace.push((request.cloned(), keys.clone()));
        }
        let mut ready = vec![];
        for key in keys {
            let bucket = self.buckets.get_mut(&key).unwrap();
            if let Some(action) = bucket.finalize(leases)? {
                self.remove_collecting(&key);
                ready.push(action);
            } else if bucket.state == BucketState::Impossible {
                self.remove_collecting(&key);
                self.buckets.get_mut(&key).unwrap().state = BucketState::Done;
                self.detach_sdk_view(&key);
                let bucket = self.buckets.shift_remove(&key).unwrap();
                self.requests
                    .get_mut(&key.request)
                    .unwrap()
                    .insert(key, None);
                self.impossible.push(bucket);
            }
        }
        Ok(ready)
    }
    pub fn drain_impossible(&mut self) -> Vec<PrefixBucket> {
        std::mem::take(&mut self.impossible)
    }
    pub fn mark_order_wait(&mut self, key: &BucketKey) -> Result<()> {
        self.buckets
            .get_mut(key)
            .ok_or_else(|| Error::Runtime("unknown prefix bucket".into()))?
            .state = BucketState::OrderWait;
        Ok(())
    }
    pub fn mark_running(&mut self, key: &BucketKey) -> Result<()> {
        let bucket = self
            .buckets
            .get_mut(key)
            .ok_or_else(|| Error::Runtime("unknown prefix bucket".into()))?;
        if !matches!(bucket.state, BucketState::Ready | BucketState::OrderWait) {
            return Err(Error::Runtime(format!("bucket {key:?} is not ready")));
        }
        bucket.state = BucketState::Running;
        self.remove_collecting(key);
        Ok(())
    }
    pub fn mark_done(&mut self, key: &BucketKey) -> Result<()> {
        self.buckets
            .get_mut(key)
            .ok_or_else(|| Error::Runtime("unknown prefix bucket".into()))?
            .state = BucketState::Done;
        self.detach_sdk_view(key);
        self.buckets
            .shift_remove(key)
            .ok_or_else(|| Error::Runtime("unknown prefix bucket".into()))?;
        self.remove_collecting(key);
        self.requests
            .get_mut(&key.request)
            .unwrap()
            .insert(key.clone(), None);
        Ok(())
    }
    pub fn state(&self, key: &BucketKey) -> Result<BucketState> {
        if let Some(bucket) = self.buckets.get(key) {
            return Ok(bucket.state);
        }
        if self
            .requests
            .get(&key.request)
            .is_some_and(|values| matches!(values.get(key), Some(None)))
        {
            return Ok(BucketState::Done);
        }
        Err(Error::Runtime("unknown prefix bucket".into()))
    }
    pub fn has_request(&self, request: &RequestKey) -> bool {
        self.requests
            .get(request)
            .is_some_and(|v| v.values().any(Option::is_some))
    }
    pub fn discard_request(&mut self, request: &RequestKey) {
        self.collecting.remove(request);
        if let Some(history) = self.requests.remove(request) {
            for key in history.keys() {
                self.detach_sdk_view(key);
                self.buckets.shift_remove(key);
            }
        }
        self.impossible
            .retain(|bucket| &bucket.key.request != request);
    }
}

/// Exact decimal counts retain Python's unbounded integer semantics without
/// allocating a bignum for the common machine-sized threshold.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CountAmount(pub String);
impl CountAmount {
    fn zero() -> Self {
        Self("0".into())
    }
    fn from_value(value: &Value, name: &str) -> Result<Self> {
        let decoded = value
            .as_object()
            .filter(|v| {
                v.contains_key(crate::protocol::constants::PY_OBJECT_REF_KEY)
                    && v.contains_key(crate::protocol::constants::CONTROL_SCALAR_KEY)
            })
            .map(|v| &v[crate::protocol::constants::CONTROL_SCALAR_KEY])
            .or_else(|| {
                // Native input preparation preserves the SDK allocation
                // envelope instead of interning a Python object. Inspect only
                // an explicitly tagged, source-free scalar; never unwrap a
                // business dictionary or read a physical tensor for counting.
                let items = value.as_array().filter(|items| items.len() == 1)?;
                let envelope = items[0].as_object().filter(|v| v.len() == 2)?;
                if envelope.get("__omni_transport_adapter_v1__")?.as_str()?
                    != "omni.allocation-info/v1" { return None; }
                let allocation = envelope.get("value")?.as_object()?;
                if allocation.get("is_tensor")?.as_bool()? ||
                    !allocation.get("source")?.is_null() ||
                    !allocation.get("shape")?.as_array()?.is_empty() { return None; }
                allocation.get("value")
            })
            .unwrap_or(value);
        let digits = match decoded {
            Value::Number(number) => number.to_string(),
            _ => {
                return Err(Error::Runtime(format!(
                    "ABC dynamic threshold {name:?} must be a non-negative int"
                )))
            }
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(Error::Runtime(format!(
                "ABC dynamic threshold {name:?} must be a non-negative int"
            )));
        }
        Ok(Self(digits.trim_start_matches('0').to_owned()).normalized())
    }
    fn normalized(mut self) -> Self {
        if self.0.is_empty() {
            self.0.push('0');
        }
        self
    }
    fn add(&self, other: &Self) -> Self {
        let mut left = self.0.bytes().rev();
        let mut right = other.0.bytes().rev();
        let mut carry = 0u8;
        let mut digits = vec![];
        loop {
            let a = left.next();
            let b = right.next();
            if a.is_none() && b.is_none() && carry == 0 {
                break;
            }
            let value = a.map(|v| v - b'0').unwrap_or(0) + b.map(|v| v - b'0').unwrap_or(0) + carry;
            digits.push(b'0' + value % 10);
            carry = value / 10;
        }
        digits.reverse();
        Self(String::from_utf8(digits).unwrap()).normalized()
    }
    fn as_u64(&self) -> Option<u64> {
        self.0.parse().ok()
    }
    fn value(&self) -> Value {
        serde_json::from_str(&self.0).expect("canonical integer")
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ABCEntry {
    pub event: DataEvent,
    pub facet_id: String,
    pub fields: crate::protocol::EventFields,
    pub arrival_index: u64,
}
#[derive(Clone, Debug)]
pub struct ABCBucket {
    pub request: RequestKey,
    pub plan: GroupPlan,
    pub thresholds: IndexMap<String, Option<CountAmount>>,
    pub dynamic_sources: IndexMap<String, Vec<String>>,
    pub static_counts: IndexMap<String, CountAmount>,
    pub dynamic_values: HashMap<String, CountAmount>,
    pub entries: Vec<ABCEntry>,
    entries_by_facet: AHashMap<String, Vec<usize>>,
    pub selected: IndexMap<String, Vec<usize>>,
    pub(crate) selected_event_ids: HashMap<String, HashSet<String>>,
    pub(crate) selection_cursors: HashMap<String, usize>,
    pub frozen_fields: HashSet<String>,
    pub fired: bool,
    blocked_on: Option<(String, String, usize)>,
}
impl ABCBucket {
    pub fn new(request: RequestKey, plan: GroupPlan) -> Self {
        let mut thresholds = IndexMap::new();
        let mut dynamic_sources = IndexMap::new();
        let mut static_counts = IndexMap::new();
        for (field, threshold) in &plan.count_thresholds {
            let terms = match threshold {
                CountThreshold::Static(v) => vec![CountTerm::Static(*v)],
                CountThreshold::BigStatic(v) => vec![CountTerm::BigStatic(v.clone())],
                CountThreshold::Dynamic(v) => vec![CountTerm::Dynamic(v.clone())],
                CountThreshold::Sum(v) => v.clone(),
            };
            let mut static_count = CountAmount::zero();
            let mut dynamic = vec![];
            for term in terms {
                match term {
                    CountTerm::Static(v) => {
                        static_count = static_count.add(&CountAmount(v.to_string()))
                    }
                    CountTerm::BigStatic(v) => static_count = static_count.add(&CountAmount(v)),
                    CountTerm::Dynamic(v) => dynamic.push(v),
                }
            }
            thresholds.insert(
                field.clone(),
                if dynamic.is_empty() {
                    Some(static_count.clone())
                } else {
                    None
                },
            );
            static_counts.insert(field.clone(), static_count);
            if !dynamic.is_empty() {
                dynamic_sources.insert(field.clone(), dynamic);
            }
        }
        Self {
            request,
            plan,
            thresholds,
            dynamic_sources,
            static_counts,
            dynamic_values: HashMap::new(),
            entries: vec![],
            entries_by_facet: AHashMap::new(),
            selected: IndexMap::new(),
            selected_event_ids: HashMap::new(),
            selection_cursors: HashMap::new(),
            frozen_fields: HashSet::new(),
            fired: false,
            blocked_on: None,
        }
    }
    pub(crate) fn learn_dynamic(&mut self, fields: &Fields) -> Result<()> {
        for (trigger, count_fields) in &self.dynamic_sources {
            for count_field in count_fields {
                let Some(raw) = fields.get(count_field) else {
                    continue;
                };
                let value = CountAmount::from_value(raw, count_field)?;
                if let Some(existing) = self.dynamic_values.get(count_field) {
                    if existing != &value {
                        return Err(Error::Runtime(format!(
                            "ABC dynamic threshold {count_field:?} changed from {} to {}",
                            existing.0, value.0
                        )));
                    }
                }
                self.dynamic_values.insert(count_field.clone(), value);
            }
            if count_fields
                .iter()
                .all(|v| self.dynamic_values.contains_key(v))
            {
                let total = count_fields
                    .iter()
                    .fold(self.static_counts[trigger].clone(), |sum, name| {
                        sum.add(&self.dynamic_values[name])
                    });
                self.thresholds.insert(trigger.clone(), Some(total));
            }
        }
        Ok(())
    }
    pub fn accept(&mut self, event: DataEvent, arrival: u64) -> Result<Option<ActivationRequest>> {
        self.accept_inner(event, arrival, false)
    }
    pub(crate) fn accept_consuming(
        &mut self,
        event: DataEvent,
        arrival: u64,
    ) -> Result<Option<ActivationRequest>> {
        self.accept_inner(event, arrival, true)
    }
    fn accept_inner(
        &mut self,
        event: DataEvent,
        arrival: u64,
        consume: bool,
    ) -> Result<Option<ActivationRequest>> {
        if self.fired {
            return Ok(None);
        }
        let slot = self.plan.slot(&event.slot_id)?;
        let facet_id = slot.source_group.clone();
        let required = slot.required_fields();
        let fields = if event.payload.keys().all(|k| required.contains(k)) {
            event.payload.clone()
        } else {
            crate::protocol::EventFields::from(matching_fields(&event, required))
        };
        self.learn_dynamic(&fields)?;
        let blocked_still = if let Some((ref blk_facet, ref blk_field, blk_anchor)) = self.blocked_on {
            if facet_id != *blk_facet || !fields.contains_key(blk_field) {
                true
            } else {
                let ep = event.path.as_slice();
                let ap = self.entries[blk_anchor].event.path.as_slice();
                !(ep == ap || ap.starts_with(ep) || ep.starts_with(ap))
            }
        } else {
            false
        };
        let entry_idx = self.entries.len();
        self.entries_by_facet
            .entry(facet_id.clone())
            .or_default()
            .push(entry_idx);
        self.entries.push(ABCEntry {
            event,
            facet_id,
            fields,
            arrival_index: arrival,
        });
        if blocked_still {
            return Ok(None);
        }
        self.blocked_on = None;
        self.refresh_selected();
        self.try_fire_inner(consume)
    }
    pub(crate) fn refresh_selected(&mut self) {
        let end = self.entries.len();
        for (field, threshold) in &self.thresholds {
            let Some(threshold) = threshold.as_ref().and_then(CountAmount::as_u64) else {
                continue;
            };
            if self.frozen_fields.contains(field) {
                continue;
            }
            if !self.selected.contains_key(field) {
                self.selected.insert(field.clone(), Vec::new());
            }
            if !self.selected_event_ids.contains_key(field) {
                self.selected_event_ids.insert(field.clone(), HashSet::new());
            }
            let selected = self.selected.get_mut(field).unwrap();
            let seen = self.selected_event_ids.get_mut(field).unwrap();
            let start = self.selection_cursors.get(field).copied().unwrap_or(0);
            for (index, entry) in self.entries.iter().enumerate().take(end).skip(start) {
                if !entry.fields.contains_key(field) || !seen.insert(entry.event.event_id.clone()) {
                    continue;
                }
                if (selected.len() as u64) < threshold {
                    selected.push(index);
                }
            }
            if let Some(cursor) = self.selection_cursors.get_mut(field) {
                *cursor = end;
            } else {
                self.selection_cursors.insert(field.clone(), end);
            }
            if selected.len() as u64 == threshold {
                self.frozen_fields.insert(field.clone());
                self.selected_event_ids.remove(field);
                self.selection_cursors.remove(field);
            }
        }
    }
    fn ordered(&self, indices: impl IntoIterator<Item = usize>) -> Vec<usize> {
        let entries: Vec<_> = indices.into_iter().collect();
        let paths: Vec<_> = entries
            .iter()
            .map(|index| {
                (
                    self.entries[*index].event.path.as_slice(),
                    self.entries[*index].arrival_index,
                )
            })
            .collect();
        stable_topological_order(&paths)
            .into_iter()
            .map(|index| entries[index])
            .collect()
    }
    fn match_facet_bucket<'a>(
        &'a self,
        candidates: &[usize],
        field: &str,
    ) -> Result<Option<(usize, &'a str)>> {
        let mut found: Option<(usize, &'a str)> = None;
        for &idx in candidates {
            let entry = &self.entries[idx];
            if !entry.fields.contains_key(field) {
                continue;
            }
            let delivery = entry.event.delivery_id.as_str();
            match found {
                None => found = Some((idx, delivery)),
                Some((_, prev)) if prev == delivery => found = Some((idx, delivery)),
                Some(_) => {
                    return Err(Error::Runtime(format!(
                        "ABC companion {field:?} for trigger path has multiple equally near ancestor/descendant candidates"
                    )));
                }
            }
        }
        Ok(found)
    }
    #[allow(clippy::too_many_arguments)]
    fn resolve_companion_for_anchor<'a, 'b>(
        &'a self,
        path: &'a [crate::protocol::PathToken],
        field: &str,
        exact_bucket: Option<&[usize]>,
        facet_by_path: &'b AHashMap<&'a [crate::protocol::PathToken], SmallVec<[usize; 2]>>,
        ancestor_buckets: &mut SmallVec<[Option<&'b [usize]>; 4]>,
        ancestor_probed: &mut SmallVec<[bool; 4]>,
        facet_indices: &[usize],
        max_entry_len: usize,
    ) -> Result<Option<usize>> {
        let anchor_len = path.len();
        // Exact path match (distance 0) cannot be beaten or tied by any strict
        // ancestor or descendant.
        if let Some(candidates) = exact_bucket {
            if let Some((index, _)) = self.match_facet_bucket(candidates, field)? {
                return Ok(Some(index));
            }
        }
        // Find nearest strict ancestor, caching hash lookups per prefix length
        // across all companion fields of this anchor.
        let mut best_distance = usize::MAX;
        let mut best_index: Option<usize> = None;
        let mut best_delivery: Option<&str> = None;
        let mut ambiguous = false;
        for prefix_len in (0..anchor_len).rev() {
            if !ancestor_probed[prefix_len] {
                ancestor_probed[prefix_len] = true;
                ancestor_buckets[prefix_len] =
                    facet_by_path.get(&path[..prefix_len]).map(|v| v.as_slice());
            }
            if let Some(candidates) = ancestor_buckets[prefix_len] {
                if let Some((index, delivery)) = self.match_facet_bucket(candidates, field)? {
                    best_distance = anchor_len - prefix_len;
                    best_index = Some(index);
                    best_delivery = Some(delivery);
                    break;
                }
            }
        }
        // Only scan for strict descendants when longer paths actually exist.
        if max_entry_len > anchor_len {
            for &index in facet_indices {
                let entry = &self.entries[index];
                let entry_len = entry.event.path.len();
                if entry_len <= anchor_len || !entry.fields.contains_key(field) {
                    continue;
                }
                let distance = entry_len - anchor_len;
                if distance > best_distance || !entry.event.path.starts_with(path) {
                    continue;
                }
                if distance < best_distance {
                    best_distance = distance;
                    best_index = Some(index);
                    best_delivery = Some(&entry.event.delivery_id);
                    ambiguous = false;
                } else if best_delivery != Some(entry.event.delivery_id.as_str()) {
                    ambiguous = true;
                } else {
                    best_index = Some(index);
                }
            }
        }
        if ambiguous {
            return Err(Error::Runtime(format!("ABC companion {field:?} for trigger path has multiple equally near ancestor/descendant candidates")));
        }
        Ok(best_index)
    }
    pub fn try_fire(&mut self) -> Result<Option<ActivationRequest>> {
        self.try_fire_inner(false)
    }
    fn try_fire_inner(&mut self, consume: bool) -> Result<Option<ActivationRequest>> {
        if self.fired
            || self.thresholds.values().any(Option::is_none)
            || self
                .thresholds
                .keys()
                .any(|v| !self.frozen_fields.contains(v))
        {
            return Ok(None);
        }
        let mut blocked: Option<(String, String, usize)> = None;
        let resolved = {
            let mut contributing: IndexMap<&str, usize> = IndexMap::with_capacity(self.entries.len());
            for field in self.plan.count_thresholds.keys() {
                for &index in self.selected.get(field).into_iter().flatten() {
                    contributing
                        .entry(self.entries[index].event.event_id.as_str())
                        .or_insert(index);
                }
            }
            let mut grouped_payload = Vec::with_capacity(self.plan.abc_facets.len());
            let mut ready = true;
            'facets: for facet in &self.plan.abc_facets {
                let mut anchors_map: IndexMap<&str, usize> = IndexMap::new();
                for field in &facet.trigger_fields {
                    if self
                        .thresholds
                        .get(field)
                        .and_then(Option::as_ref)
                        .and_then(CountAmount::as_u64)
                        .unwrap_or(0)
                        == 0
                    {
                        continue;
                    }
                    for &index in self.selected.get(field).into_iter().flatten() {
                        let entry = &self.entries[index];
                        if entry.facet_id == facet.group_id {
                            anchors_map
                                .entry(entry.event.event_id.as_str())
                                .or_insert(index);
                        }
                    }
                }
                let anchors = self.ordered(anchors_map.into_values());
                if anchors.is_empty() {
                    continue;
                }
                let mut payload = Fields::with_capacity(facet.required_fields.len());
                if facet.trigger_fields.len() == 1 {
                    let field = facet.trigger_fields.iter().next().unwrap();
                    let values: Vec<_> = anchors
                        .iter()
                        .map(|&index| self.entries[index].fields[field].clone())
                        .collect();
                    if !values.is_empty() {
                        payload.insert(field.clone(), Value::Array(values));
                    }
                } else {
                    for field in &facet.trigger_fields {
                        let selected = self.ordered(
                            self.selected
                                .get(field)
                                .into_iter()
                                .flatten()
                                .copied()
                                .filter(|index| self.entries[*index].facet_id == facet.group_id),
                        );
                        let values: Vec<_> = selected
                            .into_iter()
                            .map(|index| self.entries[index].fields[field].clone())
                            .collect();
                        if !values.is_empty() {
                            payload.insert(field.clone(), Value::Array(values));
                        }
                    }
                }
                let companion_fields: SmallVec<[&String; 8]> = facet
                    .required_fields
                    .difference(&facet.trigger_fields)
                    .collect();
                if !companion_fields.is_empty() {
                    let Some(facet_indices) = self.entries_by_facet.get(&facet.group_id) else {
                        blocked = Some((
                            facet.group_id.clone(),
                            companion_fields[0].clone(),
                            anchors[0],
                        ));
                        ready = false;
                        break 'facets;
                    };
                    let mut facet_by_path: AHashMap<
                        &[crate::protocol::PathToken],
                        SmallVec<[usize; 2]>,
                    > = AHashMap::with_capacity(facet_indices.len());
                    let mut max_entry_len = 0usize;
                    for &index in facet_indices {
                        let entry_path = self.entries[index].event.path.as_slice();
                        max_entry_len = max_entry_len.max(entry_path.len());
                        facet_by_path.entry(entry_path).or_default().push(index);
                    }
                    let mut field_values: SmallVec<[Vec<Value>; 8]> = (0..companion_fields.len())
                        .map(|_| Vec::with_capacity(anchors.len()))
                        .collect();
                    for &anchor in &anchors {
                        let path = self.entries[anchor].event.path.as_slice();
                        let anchor_len = path.len();
                        let exact_bucket = facet_by_path.get(path).map(|v| v.as_slice());
                        let mut ancestor_buckets: SmallVec<[Option<&[usize]>; 4]> =
                            smallvec::smallvec![None; anchor_len];
                        let mut ancestor_probed: SmallVec<[bool; 4]> =
                            smallvec::smallvec![false; anchor_len];
                        for (fi, &field) in companion_fields.iter().enumerate() {
                            let Some(companion) = self.resolve_companion_for_anchor(
                                path,
                                field,
                                exact_bucket,
                                &facet_by_path,
                                &mut ancestor_buckets,
                                &mut ancestor_probed,
                                facet_indices,
                                max_entry_len,
                            )?
                            else {
                                blocked = Some((facet.group_id.clone(), field.clone(), anchor));
                                ready = false;
                                break 'facets;
                            };
                            let entry = &self.entries[companion];
                            field_values[fi].push(entry.fields[field].clone());
                            contributing
                                .entry(entry.event.event_id.as_str())
                                .or_insert(companion);
                        }
                    }
                    for (field, values) in companion_fields.into_iter().zip(field_values) {
                        payload.insert(field.clone(), Value::Array(values));
                    }
                }
                grouped_payload.push(payload);
            }
            if ready {
                Some((grouped_payload, self.ordered(contributing.into_values())))
            } else {
                None
            }
        };
        let Some((grouped_payload, contributing)) = resolved else {
            self.blocked_on = blocked;
            return Ok(None);
        };
        let base_path = longest_common_prefix(
            contributing
                .iter()
                .map(|index| self.entries[*index].event.path.as_slice()),
        )
        .to_vec();
        let activation_id = abc_activation_id(
            &self.request,
            &match self.plan.abc_occurrence_anchor {
                None => self.plan.port.node_key.clone(),
                Some(_) => abc_bucket_key(
                    &self.plan,
                    &self
                        .entries
                        .first()
                        .ok_or_else(|| {
                            Error::Runtime("scoped ABC activation requires an input event".into())
                        })?
                        .event,
                )?,
            },
        );
        self.fired = true;
        self.blocked_on = None;
        let thresholds: Fields = self
            .thresholds
            .iter()
            .map(|(field, value)| (field.clone(), value.as_ref().unwrap().value()))
            .collect();
        let contributing_events = if consume {
            let mut moved: Vec<Option<ABCEntry>> = std::mem::take(&mut self.entries)
                .into_iter()
                .map(Some)
                .collect();
            contributing
                .into_iter()
                .map(|index| moved[index].take().unwrap().event)
                .collect()
        } else {
            contributing
                .into_iter()
                .map(|index| self.entries[index].event.clone())
                .collect()
        };
        Ok(Some(ActivationRequest {
            request: self.request.clone(),
            activation_id,
            node_key: self.plan.port.node_key.clone(),
            group_id: ABC_MERGE_GROUP.into(),
            kind: GroupKind::Abc,
            payload: ActivationPayload::Grouped(GroupedInputs::new(grouped_payload)),
            base_path,
            contributing_events: SharedEvents::new(contributing_events),
            order_lane_id: None,
            order_event_id: None,
            predecessor_delivery_id: None,
            bucket_key: None,
            metadata: [("thresholds".into(), Value::Object(thresholds))]
                .into_iter()
                .collect(),
        }))
    }
}

#[derive(Default)]
pub struct ABCBucketRegistry {
    buckets: AHashMap<RequestKey, IndexMap<String, Option<ABCBucket>>>,
    arrival: u64,
}
impl ABCBucketRegistry {
    pub fn snapshot(&self) -> Value {
        json!({"buckets":self.buckets.iter().map(|(request,entries)|json!([request,entries.iter().map(|(node,bucket)|json!([node,bucket.as_ref().map(|bucket|json!({"fired":bucket.fired,"entries":bucket.entries.iter().map(|entry|json!({"event":entry.event,"fields":entry.fields,"facet_id":entry.facet_id,"arrival_index":entry.arrival_index})).collect::<Vec<_>>()}))])).collect::<Vec<_>>()])).collect::<Vec<_>>()})
    }

    pub fn request_count(&self) -> usize {
        self.buckets.len()
    }
    pub fn bucket_count(&self) -> usize {
        self.buckets.values().map(IndexMap::len).sum()
    }
    pub fn has_pending_request(&self, request: &RequestKey) -> bool {
        self.buckets.get(request).is_some_and(|nodes| {
            nodes
                .values()
                .any(|bucket| bucket.as_ref().is_some_and(|b| !b.fired && !b.entries.is_empty()))
        })
    }
    pub fn accept(
        &mut self,
        plan: &GroupPlan,
        event: DataEvent,
    ) -> Result<Option<ActivationRequest>> {
        if plan.kind != GroupKind::Abc {
            return Err(Error::Runtime("ABC registry requires an ABC plan".into()));
        }
        let history = self.buckets.entry(event.request.clone()).or_default();
        let key = abc_bucket_key(plan, &event)?;
        if matches!(history.get(&key), Some(None)) {
            return Ok(None);
        }
        let bucket = history
            .entry(key.clone())
            .or_insert_with(|| Some(ABCBucket::new(event.request.clone(), plan.clone())))
            .as_mut()
            .unwrap();
        let action = bucket.accept_consuming(event, self.arrival)?;
        self.arrival += 1;
        if action.is_some() {
            history.insert(key.clone(), None);
        }
        Ok(action)
    }
    pub fn fired(&self, request: &RequestKey, node: &str) -> bool {
        self.buckets
            .get(request)
            .is_some_and(|v| matches!(v.get(node), Some(None)))
    }
    pub fn discard_request(&mut self, request: &RequestKey) {
        self.buckets.remove(request);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::compiler::{ABCFacetPlan, ActivationPort, FieldMapping, SlotPlan};
    use crate::protocol::ids::{delivery_id, event_id, PathToken};
    use std::collections::BTreeSet;

    fn plan(threshold: CountThreshold, required: &[&str]) -> GroupPlan {
        let fields: BTreeSet<_> = required.iter().map(|v| v.to_string()).collect();
        GroupPlan {
            port: ActivationPort::new("sink", ABC_MERGE_GROUP),
            kind: GroupKind::Abc,
            required_fields: fields.clone(),
            slots: vec![SlotPlan {
                slot_id: "slot".into(),
                source_node: "source".into(),
                source_group: "input_0".into(),
                fields: required
                    .iter()
                    .map(|field| FieldMapping {
                        source_field: field.to_string(),
                        target_field: field.to_string(),
                    })
                    .collect(),
                route_matcher: None,
                target_slice: BTreeSet::new(),
            }],
            join_scope: None,
            count_thresholds: [("x".into(), threshold)].into_iter().collect(),
            source_groups: vec!["input_0".into()],
            order_lane_id: None,
            order_expected_groups: vec![],
            abc_occurrence_anchor: None,
            abc_facets: vec![ABCFacetPlan {
                group_id: "input_0".into(),
                required_fields: fields,
                trigger_fields: ["x".into()].into_iter().collect(),
                slot_ids: vec!["slot".into()],
            }],
        }
    }
    mod matching_event_tests { include!("matching_event_tests.rs"); }

    #[test]
    fn counted_activation_scopes_do_not_mix_interleaved_turns() {
        let mut plan=plan(CountThreshold::Static(2), &["x"]);
        plan.abc_occurrence_anchor=Some("source".into());
        let mut registry=ABCBucketRegistry::default();
        let scoped=|activation:&str, ordinal:u64, value:i64| {
            let mut item=event(ordinal,json!({"x":value}));
            item.path=vec![PathToken::new("source",activation,ordinal,item.event_id.clone()).unwrap()];
            item
        };
        assert!(registry.accept(&plan,scoped("first",0,1)).unwrap().is_none());
        assert!(registry.accept(&plan,scoped("second",2,3)).unwrap().is_none());
        let first=registry.accept(&plan,scoped("first",1,2)).unwrap().unwrap();
        let second=registry.accept(&plan,scoped("second",3,4)).unwrap().unwrap();
        assert_ne!(first.activation_id,second.activation_id);
        assert_eq!(first.contributing_events.len(),2);
        assert_eq!(second.contributing_events.len(),2);
        assert!(registry.accept(&plan,scoped("first",4,99)).unwrap().is_none());
        assert!(registry.accept(&plan,scoped("second",5,99)).unwrap().is_none());
        registry.discard_request(&first.request);
        assert_eq!(registry.bucket_count(),0);
    }

    fn event(ordinal: u64, payload: Value) -> DataEvent {
        let event = event_id("act", "source", ordinal);
        DataEvent {
            request: RequestKey::new("session", "call").unwrap(),
            event_id: event.clone(),
            delivery_id: delivery_id(&event, "route", "sink", "input_0", "slot", 0),
            activation_id: "act".into(),
            source_node: "source".into(),
            target_node: "sink".into(),
            route_id: "route".into(),
            group_id: "input_0".into(),
            slot_id: "slot".into(),
            path: vec![PathToken::new("source", "act", ordinal, event).unwrap()],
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

    #[test]
    fn abc_first_n_distinct_events_then_path_order() {
        let plan = plan(CountThreshold::Static(2), &["x"]);
        let mut bucket = ABCBucket::new(event(0, json!({})).request, plan);
        assert!(bucket
            .accept(event(3, json!({"x":30})), 0)
            .unwrap()
            .is_none());
        let mut sibling = event(3, json!({"x":999}));
        sibling.route_id = "another-route".into();
        sibling.delivery_id = delivery_id(
            &sibling.event_id,
            &sibling.route_id,
            &sibling.target_node,
            &sibling.group_id,
            &sibling.slot_id,
            0,
        );
        assert!(bucket.accept(sibling, 1).unwrap().is_none());
        let action = bucket
            .accept(event(1, json!({"x":10})), 2)
            .unwrap()
            .unwrap();
        let ActivationPayload::Grouped(groups) = action.payload else {
            panic!("ABC should preserve grouping")
        };
        assert_eq!(groups.groups[0]["x"], json!([10, 30]));
        assert_eq!(action.contributing_events.len(), 2);
        assert!(action.base_path.is_empty());
        assert!(bucket
            .accept(event(0, json!({"x":0})), 3)
            .unwrap()
            .is_none());
    }
    #[test]
    fn abc_learns_late_dynamic_threshold_and_freezes_selection() {
        let plan = plan(CountThreshold::Dynamic("count".into()), &["x", "count"]);
        let mut bucket = ABCBucket::new(event(0, json!({})).request, plan);
        assert!(bucket
            .accept(event(2, json!({"x":20})), 0)
            .unwrap()
            .is_none());
        assert!(bucket
            .accept(event(1, json!({"x":10,"count":2})), 1)
            .unwrap()
            .is_none());
        assert!(bucket.frozen_fields.contains("x"));
        // Count is an ABC companion as well as threshold metadata, and must
        // share a structural ancestor/descendant path with each selected frame.
        let mut count = event(0, json!({"count":2}));
        count.path = vec![];
        let action = bucket.accept(count, 2).unwrap().unwrap();
        assert_eq!(action.payload.flat()["x"], json!([10, 20]));
        assert_eq!(action.metadata["thresholds"]["x"], json!(2));
    }
    #[test]
    fn abc_zero_trigger_leaves_facet_inactive() {
        let plan = plan(CountThreshold::Static(0), &["x", "missing"]);
        let mut bucket = ABCBucket::new(event(0, json!({})).request, plan);
        let action = bucket.accept(event(0, json!({"x":1})), 0).unwrap().unwrap();
        assert_eq!(action.payload.flat(), Fields::new());
        assert!(action.contributing_events.is_empty());
        assert!(action.base_path.is_empty());
    }
    #[test]
    fn abc_rejects_invalid_or_changing_dynamic_counts() {
        for value in [json!(true), json!(-1), json!(1.5), json!("2")] {
            let mut bucket = ABCBucket::new(
                event(0, json!({})).request,
                plan(CountThreshold::Dynamic("count".into()), &["x", "count"]),
            );
            assert!(bucket.accept(event(0, json!({"count":value})), 0).is_err());
        }
        let mut bucket = ABCBucket::new(
            event(0, json!({})).request,
            plan(CountThreshold::Dynamic("count".into()), &["x", "count"]),
        );
        assert!(bucket
            .accept(event(0, json!({"count":2})), 0)
            .unwrap()
            .is_none());
        assert!(bucket.accept(event(1, json!({"count":3})), 1).is_err());
    }
    #[test]
    fn abc_native_inline_count_preserves_payload_and_exact_integer() {
        let huge: Value = serde_json::from_str("184467440737095516160000").unwrap();
        let wrap = |value: Value| json!([{
            "__omni_transport_adapter_v1__": "omni.allocation-info/v1",
            "value": {"shape": [], "dtype": "int", "device": "cpu",
                      "source": null, "is_tensor": false, "value": value}
        }]);
        for value in [json!(0), json!(2), huge] {
            let wrapped = wrap(value.clone());
            assert_eq!(CountAmount::from_value(&wrapped, "count").unwrap().0, value.to_string());
            let mut bucket = ABCBucket::new(
                event(0, json!({})).request,
                plan(CountThreshold::Dynamic("count".into()), &["x", "count"]),
            );
            let fields = serde_json::from_value(json!({"count": wrapped})).unwrap();
            bucket.learn_dynamic(&fields).unwrap();
            assert_eq!(fields["count"], wrap(value));
        }
        for value in [json!(true), json!(-1), json!(1.5), json!("2"), json!([2])] {
            assert!(CountAmount::from_value(&wrap(value), "count").is_err());
        }
        let wrapped = wrap(json!(2));
        for invalid in [
            json!([]), json!([wrapped[0], wrapped[0]]),
            json!([wrapped[0]["value"]]),
        ] { assert!(CountAmount::from_value(&invalid, "count").is_err()); }
        for (key, value) in [("source", json!({"name":"physical"})),
                             ("is_tensor", json!(true)), ("shape", json!([1]))] {
            let mut invalid = wrapped.clone(); invalid[0]["value"][key] = value;
            assert!(CountAmount::from_value(&invalid, "count").is_err());
        }
        let mut invalid = wrapped.clone();
        invalid[0]["__omni_transport_adapter_v1__"] = json!("business-object");
        assert!(CountAmount::from_value(&invalid, "count").is_err());
    }

    #[test]
    fn abc_unbounded_count_and_legacy_inline_scalar_are_exact() {
        assert!(CountAmount::from_value(&json!([{"dtype":"int64","value":1}]), "count").is_err());
        assert!(
            CountAmount::from_value(&json!({"__omni_flow_control_scalar__":1}), "count").is_err()
        );
        assert!(CountAmount::from_value(
            &json!({"__omni_flow_python_object__":"sdk","__omni_flow_control_scalar__":true}),
            "count"
        )
        .is_err());

        let huge = "184467440737095516160000";
        let huge_value: Value = serde_json::from_str(huge).unwrap();
        let mut bucket = ABCBucket::new(
            event(0, json!({})).request,
            plan(
                CountThreshold::Sum(vec![
                    CountTerm::Static(1),
                    CountTerm::Dynamic("count".into()),
                ]),
                &["x", "count"],
            ),
        );
        assert!(bucket
            .accept(
                event(
                    0,
                    json!({"x":1,"count":{"__omni_flow_python_object__":"test-sdk-ref","__omni_flow_control_scalar__":huge_value}})
                ),
                0
            )
            .unwrap()
            .is_none());
        assert_eq!(
            bucket.thresholds["x"].as_ref().unwrap().0,
            "184467440737095516160001"
        );
    }
    #[test]
    fn abc_rejects_equally_near_distinct_companions() {
        let mut bucket = ABCBucket::new(
            event(0, json!({})).request,
            plan(CountThreshold::Static(1), &["x", "tag"]),
        );
        let anchor = event(0, json!({"x":1}));
        let mut one = event(1, json!({"tag":"a"}));
        one.path = anchor.path.clone();
        let mut two = event(2, json!({"tag":"b"}));
        two.path = anchor.path.clone();
        bucket.accept(one, 0).unwrap();
        bucket.accept(two, 1).unwrap();
        assert!(bucket.accept(anchor, 2).is_err());
    }
    #[test]
    fn contribution_store_preserves_frames_and_arrival_interleaving() {
        let mut store = ContributionStore::default();
        let first = event(0, json!({"x":[1,2]}));
        store.append("left", first.clone(), first.payload.clone().into_owned());
        let second = event(1, json!({"x":3}));
        store.append("right", second.clone(), second.payload.clone().into_owned());
        let third = event(2, json!({"x":4}));
        store.append("left", third.clone(), third.payload.clone().into_owned());
        assert!(store
            .append("right", first.clone(), first.payload.clone().into_owned())
            .is_none());
        assert_eq!(store.len(), 3);
        assert_eq!(store.merged()["x"], json!([[1, 2], 3, 4]));
        store.clear();
        assert!(store.is_empty());
        assert_eq!(
            store
                .append("left", third.clone(), third.payload.into_owned())
                .unwrap()
                .arrival_index,
            3
        );
    }
}

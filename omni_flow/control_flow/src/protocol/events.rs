use super::ids::*;
use super::Index;
use crate::{nonempty, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;
pub const SYSTEM_FINISH: &str = "__system_finish__";
// One-hop destination binding, stamped by transport after route resolution.
// It belongs to each activation's inputs, never the request-global metadata.
pub(crate) const ROUTED_DP_INDEX: &str = "routed_dp_index";
/// Request-scoped explicit system prompt prefix hash, carried via `framework_meta`
/// across graph hops so any upstream node can perform cache-aware routing without
/// mutating business payload fields or coupling routing to Entry.
pub const SYSTEM_PROMPT_HASH: &str = "sys_prompt_hash";
/// Compact request-scoped routing control hints (`pinned_targets`, `excluded_target_roles`)
/// propagated via `framework_meta` across intermediate hops so fan-out nodes skip unchosen
/// branches and converge onto the same pinned target replica without mutating business payloads.
pub const ROUTE_DECISION_HINTS: &str = "_omni_route_hints";
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DeliveryOutcome {
    Skipped,
    Unreachable,
    Failed,
    Cancelled,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TerminalOutcome {
    Success,
    Empty,
    Skipped,
    Unreachable,
    Failed,
    Cancelled,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ActivationOutcome {
    Done,
    Skipped,
    Impossible,
    Failed,
    Cancelled,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum LeaseOutcome {
    Success,
    Empty,
    Skipped,
    Unreachable,
    Failed,
    Cancelled,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ResultKind {
    #[serde(rename = "wait")]
    Wait,
    #[serde(rename = "finish")]
    BusinessFinish,
    #[serde(rename = "error")]
    Error,
    #[serde(rename = "system_finish")]
    SystemFinish,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TerminalStatus {
    Succeeded,
    Failed,
    Cancelled,
}
impl TerminalStatus {
    /// Merge local candidates before settlement. An accepted graph terminal
    /// remains immutable and must never be reconciled with this operation.
    pub(crate) fn merge_candidate(self, other: Self) -> Self {
        match (self, other) {
            (Self::Cancelled, _) | (_, Self::Cancelled) => Self::Cancelled,
            (Self::Failed, _) | (_, Self::Failed) => Self::Failed,
            _ => Self::Succeeded,
        }
    }
}
/// Immutable event snapshots share business fields in memory. Mutating a
/// snapshot detaches its map; the wire representation remains an ordinary map.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EventFields(std::sync::Arc<Map<String, Value>>);
impl PartialEq for EventFields {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}
impl PartialEq<Map<String, Value>> for EventFields {
    fn eq(&self, other: &Map<String, Value>) -> bool {
        *self.0 == *other
    }
}
impl EventFields {
    /// Share immutable data only. Does not transfer a lease/ACK or IO owner.
    pub(crate) fn shared_fields(&self) -> std::sync::Arc<Map<String, Value>> {
        self.0.clone()
    }
    pub fn ptr_eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn into_owned(self) -> Map<String, Value> {
        std::sync::Arc::unwrap_or_clone(self.0)
    }
}
impl From<Map<String, Value>> for EventFields {
    fn from(fields: Map<String, Value>) -> Self { Self(std::sync::Arc::new(fields)) }
}
impl std::ops::Deref for EventFields {
    type Target = Map<String, Value>;
    fn deref(&self) -> &Self::Target { &self.0 }
}
impl std::ops::DerefMut for EventFields {
    fn deref_mut(&mut self) -> &mut Self::Target { std::sync::Arc::make_mut(&mut self.0) }
}
impl IntoIterator for EventFields {
    type Item = (String, Value);
    type IntoIter = serde_json::map::IntoIter;
    fn into_iter(self) -> Self::IntoIter { self.into_owned().into_iter() }
}
impl<'a> IntoIterator for &'a EventFields {
    type Item = (&'a String, &'a Value);
    type IntoIter = serde_json::map::Iter<'a>;
    fn into_iter(self) -> Self::IntoIter { self.0.iter() }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataEvent {
    pub request: RequestKey,
    pub event_id: String,
    pub delivery_id: String,
    pub activation_id: String,
    pub source_node: String,
    pub target_node: String,
    pub route_id: String,
    pub group_id: String,
    pub slot_id: String,
    pub path: TokenPath,
    pub payload: EventFields,
    pub order_lane_id: String,
    pub predecessor_delivery_id: Option<String>,
    pub order_event_id: Option<String>,
    pub broadcast_ordinal: Index,
    pub lease_id: Option<String>,
    pub user_meta: EventFields,
    pub framework_meta: Map<String, Value>,
    #[serde(skip)]
    pub inline_settlements: Vec<DeliverySettlement>,
    #[serde(skip)]
    pub inline_lease_seals: Vec<LeaseSeal>,
    #[serde(skip)]
    pub inline_lease_memberships: Vec<LeaseMembership>,
    #[serde(skip)]
    pub inline_order_memberships: Vec<OrderMembership>,
    #[serde(skip)]
    pub inline_work_batch: Option<WorkBatch>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataEventBatch {
    pub request: RequestKey,
    pub batch_id: String,
    pub events: Vec<DataEvent>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeliverySettlement {
    pub request: RequestKey,
    pub event_id: String,
    pub delivery_id: String,
    pub activation_id: String,
    pub source_node: String,
    pub target_node: String,
    pub route_id: String,
    pub group_id: String,
    pub slot_id: String,
    pub path: TokenPath,
    pub outcome: DeliveryOutcome,
    pub order_lane_id: String,
    pub predecessor_delivery_id: Option<String>,
    pub order_event_id: Option<String>,
    pub broadcast_ordinal: Index,
    pub lease_id: Option<String>,
    pub reason: Option<String>,
    pub detail: Map<String, Value>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActivationTerminalSettlement {
    pub request: RequestKey,
    pub event_id: String,
    pub delivery_id: String,
    pub activation_id: String,
    pub source_node: String,
    pub target_node: String,
    pub route_id: String,
    pub group_id: String,
    pub slot_id: String,
    pub path: TokenPath,
    pub outcome: TerminalOutcome,
    pub order_lane_id: String,
    pub predecessor_delivery_id: Option<String>,
    pub order_event_id: Option<String>,
    pub broadcast_ordinal: Index,
    pub lease_id: Option<String>,
    pub reason: Option<String>,
    pub detail: Map<String, Value>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActivationSettlement {
    pub request: RequestKey,
    pub settlement_id: String,
    pub node_key: String,
    pub order_lane_id: String,
    pub order_event_id: String,
    pub outcome: ActivationOutcome,
    pub activation_ids: Vec<String>,
    pub reason: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeaseSeal {
    pub request: RequestKey,
    pub seal_id: String,
    pub scope_id: String,
    pub occurrence_key: String,
    pub slot_id: String,
    pub lease_id: String,
    pub child_ids: Vec<String>,
    pub outcome: LeaseOutcome,
    pub reason: Option<String>,
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LeaseMembership {
    pub scope_id: String,
    pub occurrence_key: String,
    pub slot_id: String,
    pub lease_id: String,
    pub sink_node: String,
    pub target_slice: Vec<String>,
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OrderMembership {
    pub scope_id: String,
    pub slot_id: String,
    pub sink_node: String,
    pub target_slice: Vec<String>,
    pub lane_id: String,
    pub order_event_id: String,
    pub predecessor_order_event_id: Option<String>,
    pub expected_groups: Vec<String>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeaseSealBatch {
    pub request: RequestKey,
    pub batch_id: String,
    pub seals: Vec<LeaseSeal>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkBatch {
    pub request: RequestKey,
    pub message_id: String,
    pub opened: Vec<String>,
    pub closed: Vec<String>,
    pub terminal_status: Option<TerminalStatus>,
    pub reason: String,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultEnvelope {
    pub request: RequestKey,
    pub result_id: String,
    pub sequence: Index,
    pub kind: ResultKind,
    /// Immutable payload shared by retries, stream replay and result consumers.
    /// Serde keeps the existing map wire representation; ownership stays local.
    pub data: std::sync::Arc<Map<String, Value>>,
    pub success: Option<bool>,
    pub terminal_status: Option<TerminalStatus>,
    pub error: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "message_type", rename_all = "snake_case")]
pub enum Event {
    DataEvent(DataEvent),
    DataEventBatch(DataEventBatch),
    DeliverySettlement(DeliverySettlement),
    ActivationTerminalSettlement(ActivationTerminalSettlement),
    ActivationSettlement(ActivationSettlement),
    LeaseSeal(LeaseSeal),
    LeaseSealBatch(LeaseSealBatch),
    WorkBatch(WorkBatch),
    ResultEnvelope(ResultEnvelope),
}

impl<'de> Deserialize<'de> for Event {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        // Serde's internally tagged enum buffer rejects integer visitors
        // above u64 when decoding a serde_json::Value. Decode the actual
        // JSON map once and dispatch to the same strict event structs.
        Self::from_owned_fields(Map::<String, Value>::deserialize(deserializer)?)
            .map_err(serde::de::Error::custom)
    }
}

impl Event {
    /// Consume an already-owned JSON object without rebuilding its value tree.
    /// Both wire decoding and general Serde decoding share this variant dispatch.
    pub(crate) fn from_owned_fields(mut fields: Map<String, Value>) -> serde_json::Result<Self> {
        let kind = fields
            .remove("message_type")
            .ok_or_else(|| serde::de::Error::missing_field("message_type"))?;
        let fields = Value::Object(fields);
        match kind.as_str() {
            Some("data_event") => serde_json::from_value(fields).map(Self::DataEvent),
            Some("data_event_batch") => serde_json::from_value(fields).map(Self::DataEventBatch),
            Some("delivery_settlement") => {
                serde_json::from_value(fields).map(Self::DeliverySettlement)
            }
            Some("activation_terminal_settlement") => {
                serde_json::from_value(fields).map(Self::ActivationTerminalSettlement)
            }
            Some("activation_settlement") => {
                serde_json::from_value(fields).map(Self::ActivationSettlement)
            }
            Some("lease_seal") => serde_json::from_value(fields).map(Self::LeaseSeal),
            Some("lease_seal_batch") => serde_json::from_value(fields).map(Self::LeaseSealBatch),
            Some("work_batch") => serde_json::from_value(fields).map(Self::WorkBatch),
            Some("result_envelope") => serde_json::from_value(fields).map(Self::ResultEnvelope),
            _ => return Err(serde::de::Error::custom("unknown message_type")),
        }
    }
}

fn optional_text(value: &Option<String>, name: &str) -> Result<()> {
    if let Some(value) = value {
        nonempty(value, name)?;
    }
    Ok(())
}
fn canonical(actual: &str, expected: String, name: &str) -> Result<()> {
    if actual != expected {
        return Err(Error::Protocol(format!("{name} is not canonical")));
    }
    Ok(())
}
#[inline]
fn canonical_hex(actual: &str, expected: [u8; 32], name: &str) -> Result<()> {
    if actual.as_bytes() != expected.as_slice() {
        return Err(Error::Protocol(format!("{name} is not canonical")));
    }
    Ok(())
}
fn unique(values: &[String], name: &str) -> Result<()> {
    for value in values {
        nonempty(value, name)?;
    }
    // A bounded comparison avoids allocating a hash table for short lists.
    // Validate every identity first to preserve empty-field error precedence.
    let duplicates = if values.len() <= 4 {
        values.iter().enumerate().any(|(i, value)| values[..i].contains(value))
    } else {
        values.iter().collect::<HashSet<_>>().len() != values.len()
    };
    if duplicates {
        return Err(Error::Protocol(format!("{name} contains duplicates")));
    }
    Ok(())
}
macro_rules! validate_route {
    ($event:expr, $terminal:expr) => {{
        let v = $event;
        for (name, value) in [
            ("event_id", &v.event_id),
            ("delivery_id", &v.delivery_id),
            ("activation_id", &v.activation_id),
            ("source_node", &v.source_node),
            ("target_node", &v.target_node),
            ("route_id", &v.route_id),
            ("group_id", &v.group_id),
            ("slot_id", &v.slot_id),
            ("order_lane_id", &v.order_lane_id),
        ] {
            nonempty(value, name)?;
        }
        optional_text(&v.predecessor_delivery_id, "predecessor_delivery_id")?;
        optional_text(&v.order_event_id, "order_event_id")?;
        optional_text(&v.lease_id, "lease_id")?;
        if v.predecessor_delivery_id.as_deref() == Some(&v.delivery_id) {
            return Err(Error::Protocol(
                "a delivery cannot be its own predecessor".into(),
            ));
        }
        if $terminal {
            canonical(
                &v.event_id,
                terminal_event_id(&v.activation_id, &v.source_node),
                "terminal event_id",
            )?;
            canonical_hex(
                &v.delivery_id,
                terminal_delivery_id_index_bytes(
                    &v.event_id,
                    &v.route_id,
                    &v.target_node,
                    &v.group_id,
                    &v.slot_id,
                    &v.broadcast_ordinal,
                ),
                "terminal delivery_id",
            )?;
        } else {
            let tail = v
                .path
                .last()
                .ok_or_else(|| Error::Protocol("delivery path cannot be empty".into()))?;
            if tail.node_key() != v.source_node
                || tail.activation_id() != v.activation_id
                || tail.event_id() != v.event_id
            {
                return Err(Error::Protocol(
                    "path tail node, activation_id or event_id does not match delivery identity"
                        .into(),
                ));
            }
            canonical_hex(
                &v.event_id,
                event_id_index_bytes(&v.activation_id, &v.source_node, tail.yield_ordinal()),
                "event_id",
            )?;
            canonical_hex(
                &v.delivery_id,
                delivery_id_index_bytes(
                    &v.event_id,
                    &v.route_id,
                    &v.target_node,
                    &v.group_id,
                    &v.slot_id,
                    &v.broadcast_ordinal,
                ),
                "delivery_id",
            )?;
        }
    }};
}
impl DataEvent {
    pub fn validate(&self) -> Result<()> {
        validate_route!(self, false);
        for settlement in &self.inline_settlements {
            settlement.validate()?;
        }
        for seal in &self.inline_lease_seals {
            seal.validate()?;
        }
        if let Some(work) = &self.inline_work_batch {
            work.validate()?;
        }
        Ok(())
    }
    pub(crate) fn validate_without_inlines(&self) -> Result<()> {
        validate_route!(self, false);
        Ok(())
    }
    pub(crate) fn validate_without_inlines_hinted(
        &self,
        event_prefix: Option<&EventIdPrefix>,
        delivery_suffix_zero: Option<&DeliverySuffix>,
    ) -> Result<()> {
        let v = self;
        for (name, value) in [
            ("event_id", &v.event_id),
            ("delivery_id", &v.delivery_id),
            ("activation_id", &v.activation_id),
            ("source_node", &v.source_node),
            ("target_node", &v.target_node),
            ("route_id", &v.route_id),
            ("group_id", &v.group_id),
            ("slot_id", &v.slot_id),
            ("order_lane_id", &v.order_lane_id),
        ] {
            nonempty(value, name)?;
        }
        optional_text(&v.predecessor_delivery_id, "predecessor_delivery_id")?;
        optional_text(&v.order_event_id, "order_event_id")?;
        optional_text(&v.lease_id, "lease_id")?;
        if v.predecessor_delivery_id.as_deref() == Some(&v.delivery_id) {
            return Err(Error::Protocol(
                "a delivery cannot be its own predecessor".into(),
            ));
        }
        let tail = v
            .path
            .last()
            .ok_or_else(|| Error::Protocol("delivery path cannot be empty".into()))?;
        if tail.node_key() != v.source_node
            || tail.activation_id() != v.activation_id
            || tail.event_id() != v.event_id
        {
            return Err(Error::Protocol(
                "path tail node, activation_id or event_id does not match delivery identity"
                    .into(),
            ));
        }
        let expected_event = match event_prefix {
            Some(prefix) => prefix.finish_index_bytes(tail.yield_ordinal()),
            None => event_id_index_bytes(&v.activation_id, &v.source_node, tail.yield_ordinal()),
        };
        canonical_hex(&v.event_id, expected_event, "event_id")?;
        let expected_delivery = match delivery_suffix_zero {
            Some(suffix) if v.broadcast_ordinal == Index::ZERO => {
                suffix.finish_delivery_bytes(&v.event_id)
            }
            _ => delivery_id_index_bytes(
                &v.event_id,
                &v.route_id,
                &v.target_node,
                &v.group_id,
                &v.slot_id,
                &v.broadcast_ordinal,
            ),
        };
        canonical_hex(&v.delivery_id, expected_delivery, "delivery_id")?;
        Ok(())
    }
}
impl DataEventBatch {
    pub fn validate(&self) -> Result<()> {
        nonempty(&self.batch_id, "batch_id")?;
        if self.events.is_empty() {
            return Err(Error::Protocol("data event batch must not be empty".into()));
        }
        for event in &self.events {
            event.validate()?;
            if event.request != self.request {
                return Err(Error::Protocol(
                    "data event batch crosses requests".into(),
                ));
            }
        }
        Ok(())
    }
}
impl DeliverySettlement {
    pub fn validate(&self) -> Result<()> {
        validate_route!(self, false);
        optional_text(&self.reason, "reason")?;
        if self.outcome == DeliveryOutcome::Failed && self.reason.is_none() {
            return Err(Error::Protocol(
                "FAILED settlement requires a reason".into(),
            ));
        }
        Ok(())
    }
    /// Validate a sibling settlement whose `event_id` matches an already
    /// validated parent `DataEvent` (same `source_node`, `activation_id`,
    /// `event_id`, and `path` tail), skipping the duplicate `event_id` hash.
    pub(crate) fn validate_with_verified_event(&self, parent: &DataEvent) -> Result<()> {
        self.validate_with_verified_event_hinted(parent, None)
    }
    pub(crate) fn validate_with_verified_event_hinted(
        &self,
        parent: &DataEvent,
        delivery_suffix_zero: Option<&DeliverySuffix>,
    ) -> Result<()> {
        let same_event = self.event_id == parent.event_id
            && self.activation_id == parent.activation_id
            && self.source_node == parent.source_node
            && self.path.last() == parent.path.last();
        if !same_event {
            return self.validate();
        }
        for (name, value) in [
            ("delivery_id", &self.delivery_id),
            ("target_node", &self.target_node),
            ("route_id", &self.route_id),
            ("group_id", &self.group_id),
            ("slot_id", &self.slot_id),
            ("order_lane_id", &self.order_lane_id),
        ] {
            nonempty(value, name)?;
        }
        optional_text(&self.predecessor_delivery_id, "predecessor_delivery_id")?;
        optional_text(&self.order_event_id, "order_event_id")?;
        optional_text(&self.lease_id, "lease_id")?;
        if self.predecessor_delivery_id.as_deref() == Some(&self.delivery_id) {
            return Err(Error::Protocol(
                "a delivery cannot be its own predecessor".into(),
            ));
        }
        let expected_delivery = match delivery_suffix_zero {
            Some(suffix) if self.broadcast_ordinal == Index::ZERO => {
                suffix.finish_delivery_bytes(&self.event_id)
            }
            _ => delivery_id_index_bytes(
                &self.event_id,
                &self.route_id,
                &self.target_node,
                &self.group_id,
                &self.slot_id,
                &self.broadcast_ordinal,
            ),
        };
        canonical_hex(
            &self.delivery_id,
            expected_delivery,
            "delivery_id",
        )?;
        optional_text(&self.reason, "reason")?;
        if self.outcome == DeliveryOutcome::Failed && self.reason.is_none() {
            return Err(Error::Protocol(
                "FAILED settlement requires a reason".into(),
            ));
        }
        Ok(())
    }
}
impl ActivationTerminalSettlement {
    pub fn validate(&self) -> Result<()> {
        validate_route!(self, true);
        optional_text(&self.reason, "reason")?;
        if matches!(
            self.outcome,
            TerminalOutcome::Failed | TerminalOutcome::Cancelled
        ) && self.reason.is_none()
        {
            return Err(Error::Protocol(
                "FAILED/CANCELLED terminal requires a reason".into(),
            ));
        }
        Ok(())
    }
}
impl ActivationSettlement {
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("settlement_id", &self.settlement_id),
            ("node_key", &self.node_key),
            ("order_lane_id", &self.order_lane_id),
            ("order_event_id", &self.order_event_id),
        ] {
            nonempty(v, name)?;
        }
        optional_text(&self.reason, "reason")?;
        unique(&self.activation_ids, "activation_ids")?;
        canonical(
            &self.settlement_id,
            deterministic_id(
                "activation-settlement",
                vec![
                    self.request.canonical(),
                    self.node_key.as_str().into(),
                    self.order_lane_id.as_str().into(),
                    self.order_event_id.as_str().into(),
                ],
            )?,
            "settlement_id",
        )?;
        if self.outcome == ActivationOutcome::Failed && self.reason.is_none() {
            return Err(Error::Protocol(
                "FAILED settlement requires a reason".into(),
            ));
        }
        Ok(())
    }
}
impl LeaseSeal {
    pub fn validate(&self) -> Result<()> {
        self.validate_without_seal_hash()?;
        canonical_hex(
            &self.seal_id,
            lease_seal_id_bytes(&self.request, &self.lease_id),
            "seal_id",
        )?;
        Ok(())
    }
    pub(crate) fn validate_hinted(&self, prefix: Option<&LeaseSealPrefix>) -> Result<()> {
        self.validate_without_seal_hash()?;
        let expected = match prefix {
            Some(prefix) => prefix.finish_bytes(&self.lease_id),
            None => lease_seal_id_bytes(&self.request, &self.lease_id),
        };
        canonical_hex(&self.seal_id, expected, "seal_id")?;
        Ok(())
    }
    pub(crate) fn validate_without_seal_hash(&self) -> Result<()> {
        for (name, v) in [
            ("seal_id", &self.seal_id),
            ("scope_id", &self.scope_id),
            ("occurrence_key", &self.occurrence_key),
            ("slot_id", &self.slot_id),
            ("lease_id", &self.lease_id),
        ] {
            nonempty(v, name)?;
        }
        optional_text(&self.reason, "reason")?;
        unique(&self.child_ids, "child_ids")?;
        if self.child_ids.contains(&self.lease_id) {
            return Err(Error::Protocol("a lease cannot contain itself".into()));
        }
        if self.child_ids.windows(2).any(|p| p[0] >= p[1]) {
            return Err(Error::Protocol(
                "child_ids must use canonical sorted order".into(),
            ));
        }
        if self.outcome == LeaseOutcome::Failed && self.reason.is_none() {
            return Err(Error::Protocol("FAILED seal requires a reason".into()));
        }
        Ok(())
    }
}
impl LeaseSealBatch {
    pub fn validate(&self) -> Result<()> {
        nonempty(&self.batch_id, "batch_id")?;
        if self.seals.is_empty() {
            return Err(Error::Protocol("lease seal batch must not be empty".into()));
        }
        let mut ids = HashSet::new();
        for seal in &self.seals {
            seal.validate()?;
            if seal.request != self.request || !ids.insert(&seal.lease_id) {
                return Err(Error::Protocol(
                    "lease batch crosses requests or contains duplicate leases".into(),
                ));
            }
        }
        canonical(
            &self.batch_id,
            deterministic_id(
                "lease-seal-batch",
                vec![
                    self.request.canonical(),
                    Canonical::Tuple(
                        self.seals
                            .iter()
                            .map(|s| s.seal_id.as_str().into())
                            .collect(),
                    ),
                ],
            )?,
            "batch_id",
        )
    }
}
impl WorkBatch {
    pub fn validate(&self) -> Result<()> {
        nonempty(&self.message_id, "message_id")?;
        unique(&self.opened, "opened")?;
        unique(&self.closed, "closed")?;
        if self.terminal_status.is_some() && (!self.opened.is_empty() || !self.closed.is_empty()) {
            return Err(Error::Protocol(
                "work fence cannot contain ownership updates".into(),
            ));
        }
        if let Some(status) = self.terminal_status {
            if status == TerminalStatus::Succeeded
                || self.reason.is_empty()
                || !self.opened.is_empty()
                || !self.closed.is_empty()
            {
                return Err(Error::Protocol("invalid work fence".into()));
            }
        } else if !self.reason.is_empty() || (self.opened.is_empty() && self.closed.is_empty()) {
            return Err(Error::Protocol(
                "work batch requires ownership updates or a fence".into(),
            ));
        }
        Ok(())
    }
}
impl ResultKind {
    // Python ResultKind derives from str; its canonical identity uses the string
    // value rather than the Enum tag (str is checked before Enum).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wait => "wait",
            Self::BusinessFinish => "finish",
            Self::Error => "error",
            Self::SystemFinish => "system_finish",
        }
    }
}
impl ResultEnvelope {
    pub fn validate(&self) -> Result<()> {
        nonempty(&self.result_id, "result_id")?;
        optional_text(&self.error, "error")?;
        canonical_hex(
            &self.result_id,
            result_id_streaming_bytes(&self.request, &self.sequence, self.kind.as_str()),
            "result_id",
        )?;
        if self.kind == ResultKind::SystemFinish {
            if self.data.len() != 1 || self.data.get(SYSTEM_FINISH) != Some(&Value::Array(vec![])) {
                return Err(Error::Protocol(
                    "SYSTEM_FINISH has an invalid data payload".into(),
                ));
            }
            let status = self
                .terminal_status
                .ok_or_else(|| Error::Protocol("SYSTEM_FINISH requires terminal_status".into()))?;
            if self.success != Some(status == TerminalStatus::Succeeded) {
                return Err(Error::Protocol(
                    "SYSTEM_FINISH success conflicts with terminal_status".into(),
                ));
            }
            if status != TerminalStatus::Succeeded && self.error.is_none() {
                return Err(Error::Protocol(
                    "failed/cancelled SYSTEM_FINISH requires an error or reason".into(),
                ));
            }
        } else if self.terminal_status.is_some()
            || (self.kind == ResultKind::Error && self.error.is_none())
        {
            return Err(Error::Protocol("invalid business result status".into()));
        }
        Ok(())
    }
}
pub fn result_id(request: &RequestKey, sequence: impl Into<Canonical>, kind: ResultKind) -> String {
    deterministic_id(
        "result",
        vec![request.canonical(), sequence.into(), kind.as_str().into()],
    )
    .unwrap()
}
pub fn make_result(
    request: RequestKey,
    sequence: impl TryInto<Index, Error: std::fmt::Display>,
    kind: ResultKind,
    data: impl Into<std::sync::Arc<Map<String, Value>>>,
    error: Option<String>,
) -> Result<ResultEnvelope> {
    let sequence = sequence
        .try_into()
        .map_err(|error| Error::Protocol(error.to_string()))?;
    make_result_with_prefix(request, sequence, kind, data.into(), error, None)
}
pub(crate) fn make_result_with_prefix(
    request: RequestKey,
    sequence: Index,
    kind: ResultKind,
    data: std::sync::Arc<Map<String, Value>>,
    error: Option<String>,
    prefix: Option<&ResultIdPrefix>,
) -> Result<ResultEnvelope> {
    if kind == ResultKind::SystemFinish {
        return Err(Error::Protocol("use make_system_finish".into()));
    }
    optional_text(&error, "error")?;
    if kind == ResultKind::Error && error.is_none() {
        return Err(Error::Protocol("invalid business result status".into()));
    }
    let result_id = match prefix {
        Some(prefix) => prefix.finish(&sequence, kind.as_str()),
        None => result_id_streaming(&request, &sequence, kind.as_str()),
    };
    Ok(ResultEnvelope {
        result_id,
        request,
        sequence,
        kind,
        data,
        success: None,
        terminal_status: None,
        error,
    })
}
pub fn make_system_finish(
    request: RequestKey,
    sequence: impl TryInto<Index, Error: std::fmt::Display>,
    status: TerminalStatus,
    error: Option<String>,
) -> Result<ResultEnvelope> {
    let sequence = sequence
        .try_into()
        .map_err(|error| Error::Protocol(error.to_string()))?;
    let v = ResultEnvelope {
        result_id: result_id_streaming(&request, &sequence, ResultKind::SystemFinish.as_str()),
        request,
        sequence,
        kind: ResultKind::SystemFinish,
        data: Map::from_iter([(SYSTEM_FINISH.into(), Value::Array(vec![]))]).into(),
        success: Some(status == TerminalStatus::Succeeded),
        terminal_status: Some(status),
        error,
    };
    v.validate()?;
    Ok(v)
}
pub fn make_lease_seal(
    request: RequestKey,
    scope_id: String,
    occurrence_key: String,
    slot_id: String,
    lease_id: String,
    child_ids: Vec<String>,
    outcome: LeaseOutcome,
    reason: Option<String>,
) -> Result<LeaseSeal> {
    make_lease_seal_with_prefix(
        request,
        scope_id,
        occurrence_key,
        slot_id,
        lease_id,
        child_ids,
        outcome,
        reason,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn make_lease_seal_with_prefix(
    request: RequestKey,
    scope_id: String,
    occurrence_key: String,
    slot_id: String,
    lease_id: String,
    mut child_ids: Vec<String>,
    outcome: LeaseOutcome,
    reason: Option<String>,
    prefix: Option<&RequestLeasePrefix>,
) -> Result<LeaseSeal> {
    child_ids.sort();
    let seal_id = match prefix {
        Some(prefix) => prefix.lease_seal_id(&lease_id),
        None => lease_seal_id(&request, &lease_id),
    };
    let v = LeaseSeal {
        seal_id,
        request,
        scope_id,
        occurrence_key,
        slot_id,
        lease_id,
        child_ids,
        outcome,
        reason,
    };
    v.validate_without_seal_hash()?;
    Ok(v)
}
pub fn make_activation_settlement(
    request: RequestKey,
    node_key: String,
    order_lane_id: String,
    order_event_id: String,
    outcome: ActivationOutcome,
    activation_ids: Vec<String>,
    reason: Option<String>,
) -> Result<ActivationSettlement> {
    let v = ActivationSettlement {
        settlement_id: deterministic_id(
            "activation-settlement",
            vec![
                request.canonical(),
                node_key.as_str().into(),
                order_lane_id.as_str().into(),
                order_event_id.as_str().into(),
            ],
        )?,
        request,
        node_key,
        order_lane_id,
        order_event_id,
        outcome,
        activation_ids,
        reason,
    };
    v.validate()?;
    Ok(v)
}
macro_rules! event_match {
    ($event:expr, $v:ident, $body:expr) => {
        match $event {
            Event::DataEvent($v) => $body,
            Event::DataEventBatch($v) => $body,
            Event::DeliverySettlement($v) => $body,
            Event::ActivationTerminalSettlement($v) => $body,
            Event::ActivationSettlement($v) => $body,
            Event::LeaseSeal($v) => $body,
            Event::LeaseSealBatch($v) => $body,
            Event::WorkBatch($v) => $body,
            Event::ResultEnvelope($v) => $body,
        }
    };
}
impl Event {
    pub fn validate(&self) -> Result<()> {
        event_match!(self, v, v.validate())
    }
    pub fn request(&self) -> &RequestKey {
        event_match!(self, v, &v.request)
    }
    pub fn message_id(&self) -> &str {
        match self {
            Self::DataEvent(v) => &v.delivery_id,
            Self::DataEventBatch(v) => &v.batch_id,
            Self::DeliverySettlement(v) => &v.delivery_id,
            Self::ActivationTerminalSettlement(v) => &v.delivery_id,
            Self::ActivationSettlement(v) => &v.settlement_id,
            Self::LeaseSeal(v) => &v.seal_id,
            Self::LeaseSealBatch(v) => &v.batch_id,
            Self::WorkBatch(v) => &v.message_id,
            Self::ResultEnvelope(v) => &v.result_id,
        }
    }
    pub fn delivery_key(&self) -> String {
        let prefix = match self {
            Self::DataEvent(_)
            | Self::DeliverySettlement(_)
            | Self::ActivationTerminalSettlement(_) => "delivery",
            Self::DataEventBatch(_) => "data-event-batch",
            Self::ActivationSettlement(_) => "activation-settlement",
            Self::LeaseSeal(_) => "lease-seal",
            Self::LeaseSealBatch(_) => "lease-seal-batch",
            Self::WorkBatch(_) => "work",
            Self::ResultEnvelope(_) => "result",
        };
        format!("{prefix}:{}", self.message_id())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EarlyKvPrefetchSpec {
    pub dp_rank: u32,
    pub page_size: usize,
    pub total_tokens: usize,
    pub page_ids: Vec<u64>,
}

pub fn extract_early_kv_prefetch(event: &DataEvent) -> Option<EarlyKvPrefetchSpec> {
    let raw_hints = event.payload.get("cache_affinity_hints")?;
    let hints_obj = raw_hints.as_object().or_else(|| {
        raw_hints
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(Value::as_object)
    })?;
    let spec = hints_obj
        .get(omni_native_runtime::limits::EARLY_KV_PREFETCH_HINT_KEY)?
        .as_object()?;
    let target_role = spec.get("target_role").and_then(Value::as_str)?;
    let event_role = event.target_node.split('.').next().unwrap_or("");
    if target_role.is_empty() || target_role != event_role {
        return None;
    }
    let page_size = spec
        .get("page_size")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)?;
    let total_tokens = spec
        .get("total_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)?;
    let page_ids_raw = spec.get("page_ids").and_then(Value::as_array)?;
    if page_ids_raw.is_empty() {
        return None;
    }
    let mut page_ids = Vec::with_capacity(page_ids_raw.len());
    for item in page_ids_raw {
        page_ids.push(item.as_u64()?);
    }
    let dp_rank = event
        .framework_meta
        .get(ROUTED_DP_INDEX)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    Some(EarlyKvPrefetchSpec {
        dp_rank,
        page_size,
        total_tokens,
        page_ids,
    })
}

pub fn has_early_kv_prefetch(event: &DataEvent) -> bool {
    extract_early_kv_prefetch(event).is_some()
}

#[cfg(test)]
mod early_kv_prefetch_tests {
    use super::*;

    #[test]
    fn extract_early_kv_prefetch_filters_target_role_and_reads_routed_dp() {
        let request = RequestKey::new("sess-ep", "gc-ep").unwrap();
        let mut event: DataEvent = serde_json::from_value(serde_json::json!({
            "request": request,
            "event_id": "event",
            "delivery_id": "delivery",
            "activation_id": "activation",
            "source_node": "entry.interface.cache_route",
            "target_node": "llm_prefill.interface.generate",
            "route_id": "route",
            "group_id": "group",
            "slot_id": "slot",
            "path": [],
            "payload": {},
            "order_lane_id": "lane",
            "broadcast_ordinal": 0,
            "user_meta": {},
            "framework_meta": {}
        }))
        .unwrap();
        event.framework_meta.insert(
            ROUTED_DP_INDEX.into(),
            serde_json::json!(2),
        );
        event.payload.insert(
            "cache_affinity_hints".into(),
            serde_json::json!({
                omni_native_runtime::limits::EARLY_KV_PREFETCH_HINT_KEY: {
                    "target_role": "llm_prefill",
                    "page_size": 64,
                    "total_tokens": 130,
                    "page_ids": [11, 22, 33]
                }
            }),
        );
        let spec = extract_early_kv_prefetch(&event).expect("matching target role extracts spec");
        assert_eq!(spec.dp_rank, 2);
        assert_eq!(spec.page_size, 64);
        assert_eq!(spec.total_tokens, 130);
        assert_eq!(spec.page_ids, vec![11, 22, 33]);

        let mut decode_event = event.clone();
        decode_event.target_node = "llm.interface.generate".into();
        assert!(extract_early_kv_prefetch(&decode_event).is_none());

        let mut wrapped = event.clone();
        let inner = wrapped.payload.remove("cache_affinity_hints").unwrap();
        wrapped.payload.insert("cache_affinity_hints".into(), serde_json::json!([inner]));
        assert!(extract_early_kv_prefetch(&wrapped).is_some());
    }
}

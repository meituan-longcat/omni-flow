use super::models::*;
use crate::protocol::{
    codec::{event_from_wire, event_from_wire_owned, event_to_wire},
    Event, PROTOCOL_VERSION,
};
use crate::{nonempty, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransportEnvelope<B = Value> {
    pub transport_version: String,
    pub protocol_version: String,
    pub capabilities: Vec<String>,
    pub family: MessageFamily,
    pub graph_id: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub graph_call: Option<String>,
    pub target_node: String,
    pub sender_boot_id: String,
    pub target_boot_id: String,
    pub origin: Option<Endpoint>,
    pub body: B,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub work_id: Option<String>,
}
pub struct DecodedEnvelope {
    pub family: MessageFamily,
    pub graph_id: String,
    pub graph_call: Option<String>,
    pub target_node: String,
    pub sender_boot_id: String,
    pub origin: Option<Endpoint>,
    pub message: Event,
    pub work_id: Option<String>,
}
pub struct TransportWireCodec {
    pub capabilities: Vec<String>,
}
impl Default for TransportWireCodec {
    fn default() -> Self {
        Self {
            capabilities: vec![PROTOCOL_VERSION.into()],
        }
    }
}
pub(crate) struct BorrowedTransportEnvelope<'a, B: Serialize> {
    pub transport_version: &'static str,
    pub protocol_version: &'static str,
    pub capabilities: &'a [String],
    pub family: MessageFamily,
    pub graph_id: &'a str,
    pub graph_call: Option<&'a str>,
    pub target_node: &'a str,
    pub sender_boot_id: &'a str,
    pub target_boot_id: &'a str,
    pub origin: Option<&'a Endpoint>,
    pub body: B,
    pub work_id: Option<&'a str>,
}

// Match `TransportWireCodec::encode_graph_call` field insertion order exactly
// (`graph_call` appended after `work_id`, omitted when `None`).
impl<B: Serialize> Serialize for BorrowedTransportEnvelope<'_, B> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let len = 10 + usize::from(self.work_id.is_some()) + usize::from(self.graph_call.is_some());
        let mut map = serializer.serialize_map(Some(len))?;
        map.serialize_entry("transport_version", self.transport_version)?;
        map.serialize_entry("protocol_version", self.protocol_version)?;
        map.serialize_entry("capabilities", self.capabilities)?;
        map.serialize_entry("family", &self.family)?;
        map.serialize_entry("graph_id", self.graph_id)?;
        map.serialize_entry("target_node", self.target_node)?;
        map.serialize_entry("sender_boot_id", self.sender_boot_id)?;
        map.serialize_entry("target_boot_id", self.target_boot_id)?;
        map.serialize_entry("origin", &self.origin)?;
        map.serialize_entry("body", &self.body)?;
        if let Some(work_id) = self.work_id {
            map.serialize_entry("work_id", work_id)?;
        }
        if let Some(graph_call) = self.graph_call {
            map.serialize_entry("graph_call", graph_call)?;
        }
        map.end()
    }
}

pub(crate) struct BorrowedWireEvent<'a> {
    pub(crate) event: &'a Event,
    /// Optional override for `framework_meta["__omni_routed_dp_idx__"]`:
    /// `None` preserves existing `framework_meta`, `Some(None)` strips it,
    /// `Some(Some(dp))` sets it without cloning `DataEvent`/`DataEventBatch`.
    pub(crate) routed_dp: Option<Option<i64>>,
}

struct VersionedLeaseSeal<'a>(&'a crate::protocol::LeaseSeal);
impl Serialize for VersionedLeaseSeal<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let s = self.0;
        let mut map = serializer.serialize_map(Some(11))?;
        map.serialize_entry("message_type", "lease_seal")?;
        map.serialize_entry("request", &s.request)?;
        map.serialize_entry("seal_id", &s.seal_id)?;
        map.serialize_entry("scope_id", &s.scope_id)?;
        map.serialize_entry("occurrence_key", &s.occurrence_key)?;
        map.serialize_entry("slot_id", &s.slot_id)?;
        map.serialize_entry("lease_id", &s.lease_id)?;
        map.serialize_entry("child_ids", &s.child_ids)?;
        map.serialize_entry("outcome", &s.outcome)?;
        map.serialize_entry("reason", &s.reason)?;
        map.serialize_entry("version", PROTOCOL_VERSION)?;
        map.end()
    }
}

struct VersionedSeals<'a>(&'a [crate::protocol::LeaseSeal]);
impl Serialize for VersionedSeals<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for seal in self.0 {
            seq.serialize_element(&VersionedLeaseSeal(seal))?;
        }
        seq.end()
    }
}

struct BorrowedCompactInlineSettlement<'a> {
    settlement: &'a crate::protocol::DeliverySettlement,
    parent: &'a crate::protocol::DataEvent,
}
impl Serialize for BorrowedCompactInlineSettlement<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let s = self.settlement;
        let p = self.parent;
        let diff_req = s.request != p.request;
        let diff_ev = s.event_id != p.event_id;
        let diff_act = s.activation_id != p.activation_id;
        let diff_src = s.source_node != p.source_node;
        let diff_tgt = s.target_node != p.target_node;
        let diff_path = s.path != p.path;
        let emit_pred = s.predecessor_delivery_id.is_some();
        let diff_order_ev = s.order_event_id != p.order_event_id;
        let emit_broadcast = s.broadcast_ordinal != crate::protocol::Index::ZERO;
        let emit_lease = s.lease_id.is_some();
        let emit_reason = s.reason.is_some();
        let emit_detail = !s.detail.is_empty();
        let len = 6
            + usize::from(diff_req)
            + usize::from(diff_ev)
            + usize::from(diff_act)
            + usize::from(diff_src)
            + usize::from(diff_tgt)
            + usize::from(diff_path)
            + usize::from(emit_pred)
            + usize::from(diff_order_ev)
            + usize::from(emit_broadcast)
            + usize::from(emit_lease)
            + usize::from(emit_reason)
            + usize::from(emit_detail);
        let mut map = serializer.serialize_map(Some(len))?;
        if diff_req {
            map.serialize_entry("request", &s.request)?;
        }
        if diff_ev {
            map.serialize_entry("event_id", &s.event_id)?;
        }
        map.serialize_entry("delivery_id", &s.delivery_id)?;
        if diff_act {
            map.serialize_entry("activation_id", &s.activation_id)?;
        }
        if diff_src {
            map.serialize_entry("source_node", &s.source_node)?;
        }
        if diff_tgt {
            map.serialize_entry("target_node", &s.target_node)?;
        }
        map.serialize_entry("route_id", &s.route_id)?;
        map.serialize_entry("group_id", &s.group_id)?;
        map.serialize_entry("slot_id", &s.slot_id)?;
        if diff_path {
            map.serialize_entry("path", &s.path)?;
        }
        map.serialize_entry("outcome", &s.outcome)?;
        map.serialize_entry("order_lane_id", &s.order_lane_id)?;
        if emit_pred {
            map.serialize_entry("predecessor_delivery_id", &s.predecessor_delivery_id)?;
        }
        if diff_order_ev {
            map.serialize_entry("order_event_id", &s.order_event_id)?;
        }
        if emit_broadcast {
            map.serialize_entry("broadcast_ordinal", &s.broadcast_ordinal)?;
        }
        if emit_lease {
            map.serialize_entry("lease_id", &s.lease_id)?;
        }
        if emit_reason {
            map.serialize_entry("reason", &s.reason)?;
        }
        if emit_detail {
            map.serialize_entry("detail", &s.detail)?;
        }
        map.end()
    }
}
struct BorrowedCompactInlineSettlements<'a>(&'a crate::protocol::DataEvent);
impl Serialize for BorrowedCompactInlineSettlements<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.inline_settlements.len()))?;
        for s in &self.0.inline_settlements {
            seq.serialize_element(&BorrowedCompactInlineSettlement {
                settlement: s,
                parent: self.0,
            })?;
        }
        seq.end()
    }
}
struct BorrowedCompactFrameworkMeta<'a> {
    event: &'a crate::protocol::DataEvent,
    strip_routed_dp: bool,
}
impl Serialize for BorrowedCompactFrameworkMeta<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let v = self.event;
        let dp_key = crate::protocol::events::ROUTED_DP_INDEX;
        let add_settlements = !v.inline_settlements.is_empty()
            && !v.framework_meta.contains_key("inline_settlements");
        let add_seals = !v.inline_lease_seals.is_empty()
            && !v.framework_meta.contains_key("inline_lease_seals");
        let add_lease_memberships = !v.inline_lease_memberships.is_empty()
            && !v.framework_meta.contains_key("lease_memberships");
        let add_order_memberships = !v.inline_order_memberships.is_empty()
            && !v.framework_meta.contains_key("order_memberships");
        let add_work_batch = v.inline_work_batch.is_some()
            && !v.framework_meta.contains_key("inline_work_batch");
        let dropped_dp = self.strip_routed_dp && v.framework_meta.contains_key(dp_key);
        let len = v.framework_meta.len() - usize::from(dropped_dp)
            + usize::from(add_settlements)
            + usize::from(add_seals)
            + usize::from(add_lease_memberships)
            + usize::from(add_order_memberships)
            + usize::from(add_work_batch);
        let mut map = serializer.serialize_map(Some(len))?;
        for (k, val) in &v.framework_meta {
            if self.strip_routed_dp && k == dp_key {
                continue;
            }
            map.serialize_entry(k, val)?;
        }
        if add_settlements {
            map.serialize_entry("inline_settlements_c", &BorrowedCompactInlineSettlements(v))?;
        }
        if add_seals {
            map.serialize_entry("inline_lease_seals", &v.inline_lease_seals)?;
        }
        if add_lease_memberships {
            map.serialize_entry("lease_memberships", &v.inline_lease_memberships)?;
        }
        if add_order_memberships {
            map.serialize_entry("order_memberships", &v.inline_order_memberships)?;
        }
        if add_work_batch {
            map.serialize_entry("inline_work_batch", v.inline_work_batch.as_ref().unwrap())?;
        }
        map.end()
    }
}
struct BorrowedFrameworkMeta<'a> {
    event: &'a crate::protocol::DataEvent,
    routed_dp: Option<Option<i64>>,
}
impl Serialize for BorrowedFrameworkMeta<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let v = self.event;
        let dp_key = crate::protocol::events::ROUTED_DP_INDEX;
        let add_settlements = !v.inline_settlements.is_empty()
            && !v.framework_meta.contains_key("inline_settlements");
        let add_seals = !v.inline_lease_seals.is_empty()
            && !v.framework_meta.contains_key("inline_lease_seals");
        let add_lease_memberships = !v.inline_lease_memberships.is_empty()
            && !v.framework_meta.contains_key("lease_memberships");
        let add_order_memberships = !v.inline_order_memberships.is_empty()
            && !v.framework_meta.contains_key("order_memberships");
        let add_work_batch = v.inline_work_batch.is_some()
            && !v.framework_meta.contains_key("inline_work_batch");
        let has_dp = v.framework_meta.contains_key(dp_key);
        let (skip_dp, emit_dp) = match self.routed_dp {
            None => (false, None),
            Some(None) => (has_dp, None),
            Some(Some(dp)) => (has_dp, Some(dp)),
        };
        let len = v.framework_meta.len() - usize::from(skip_dp)
            + usize::from(emit_dp.is_some())
            + usize::from(add_settlements)
            + usize::from(add_seals)
            + usize::from(add_lease_memberships)
            + usize::from(add_order_memberships)
            + usize::from(add_work_batch);
        let mut map = serializer.serialize_map(Some(len))?;
        for (k, val) in &v.framework_meta {
            if skip_dp && k == dp_key {
                continue;
            }
            map.serialize_entry(k, val)?;
        }
        if let Some(dp) = emit_dp {
            map.serialize_entry(dp_key, &dp)?;
        }
        if add_settlements {
            map.serialize_entry("inline_settlements", &v.inline_settlements)?;
        }
        if add_seals {
            map.serialize_entry("inline_lease_seals", &v.inline_lease_seals)?;
        }
        if add_lease_memberships {
            map.serialize_entry("lease_memberships", &v.inline_lease_memberships)?;
        }
        if add_order_memberships {
            map.serialize_entry("order_memberships", &v.inline_order_memberships)?;
        }
        if add_work_batch {
            map.serialize_entry("inline_work_batch", v.inline_work_batch.as_ref().unwrap())?;
        }
        map.end()
    }
}
struct BorrowedDataEvent<'a> {
    event: &'a crate::protocol::DataEvent,
    routed_dp: Option<Option<i64>>,
}
impl Serialize for BorrowedDataEvent<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let v = self.event;
        let mut map = serializer.serialize_map(Some(20))?;
        map.serialize_entry("message_type", "data_event")?;
        map.serialize_entry("request", &v.request)?;
        map.serialize_entry("event_id", &v.event_id)?;
        map.serialize_entry("delivery_id", &v.delivery_id)?;
        map.serialize_entry("activation_id", &v.activation_id)?;
        map.serialize_entry("source_node", &v.source_node)?;
        map.serialize_entry("target_node", &v.target_node)?;
        map.serialize_entry("route_id", &v.route_id)?;
        map.serialize_entry("group_id", &v.group_id)?;
        map.serialize_entry("slot_id", &v.slot_id)?;
        map.serialize_entry("path", &v.path)?;
        map.serialize_entry("payload", &v.payload)?;
        map.serialize_entry("order_lane_id", &v.order_lane_id)?;
        map.serialize_entry("predecessor_delivery_id", &v.predecessor_delivery_id)?;
        map.serialize_entry("order_event_id", &v.order_event_id)?;
        map.serialize_entry("broadcast_ordinal", &v.broadcast_ordinal)?;
        map.serialize_entry("lease_id", &v.lease_id)?;
        map.serialize_entry("user_meta", &v.user_meta)?;
        if self.routed_dp.is_none()
            && v.inline_settlements.is_empty()
            && v.inline_lease_seals.is_empty()
            && v.inline_lease_memberships.is_empty()
            && v.inline_order_memberships.is_empty()
            && v.inline_work_batch.is_none()
        {
            map.serialize_entry("framework_meta", &v.framework_meta)?;
        } else {
            map.serialize_entry(
                "framework_meta",
                &BorrowedFrameworkMeta {
                    event: v,
                    routed_dp: self.routed_dp,
                },
            )?;
        }
        map.serialize_entry("version", PROTOCOL_VERSION)?;
        map.end()
    }
}
struct BorrowedCompactDataEvent<'a> {
    event: &'a crate::protocol::DataEvent,
    shared_source: Option<&'a str>,
    shared_target: Option<&'a str>,
    shared_activation: Option<&'a str>,
    shared_route: Option<&'a str>,
    shared_group: Option<&'a str>,
    shared_slot: Option<&'a str>,
    shared_lane: Option<&'a str>,
    shared_user_meta: Option<&'a crate::protocol::EventFields>,
    shared_path_prefix_len: usize,
    strip_routed_dp: bool,
}
impl Serialize for BorrowedCompactDataEvent<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let v = self.event;
        let emit_source = self.shared_source.is_none();
        let emit_target = self.shared_target.is_none();
        let emit_activation = self.shared_activation.is_none();
        let emit_route = self.shared_route.is_none();
        let emit_group = self.shared_group.is_none();
        let emit_slot = self.shared_slot.is_none();
        let emit_lane = self.shared_lane.is_none();
        let emit_user_meta = self.shared_user_meta.is_none();
        let emit_pred = v.predecessor_delivery_id.is_some();
        let emit_order_ev = v.order_event_id.is_some();
        let emit_broadcast = v.broadcast_ordinal != crate::protocol::Index::ZERO;
        let emit_lease = v.lease_id.is_some();
        // When the path tail is the canonical self-token (matching source_node,
        // activation_id, event_id), emit only the remaining prefix tokens (if
        // any beyond `shared_path_prefix_len`) plus `tail_yield_ordinal` instead
        // of repeating node_key/activation_id/event_id inside every tail token.
        let tail_compact_ordinal = v.path.last().and_then(|tail| {
            (tail.node_key() == v.source_node
                && tail.activation_id() == v.activation_id
                && tail.event_id() == v.event_id
                && v.path.len() > self.shared_path_prefix_len)
                .then_some(tail.yield_ordinal())
        });
        let path_suffix_slice = if tail_compact_ordinal.is_some() {
            &v.path[self.shared_path_prefix_len..v.path.len() - 1]
        } else {
            &v.path[self.shared_path_prefix_len..]
        };
        let emit_path = if tail_compact_ordinal.is_some() {
            !path_suffix_slice.is_empty()
        } else {
            true
        };
        let fw_effective_len = v.framework_meta.len()
            - usize::from(
                self.strip_routed_dp
                    && v.framework_meta
                        .contains_key(crate::protocol::events::ROUTED_DP_INDEX),
            );
        let has_fw = fw_effective_len > 0
            || !v.inline_settlements.is_empty()
            || !v.inline_lease_seals.is_empty()
            || !v.inline_lease_memberships.is_empty()
            || !v.inline_order_memberships.is_empty()
            || v.inline_work_batch.is_some();
        let len = 3
            + usize::from(emit_path)
            + usize::from(tail_compact_ordinal.is_some())
            + usize::from(emit_source)
            + usize::from(emit_target)
            + usize::from(emit_activation)
            + usize::from(emit_route)
            + usize::from(emit_group)
            + usize::from(emit_slot)
            + usize::from(emit_lane)
            + usize::from(emit_user_meta)
            + usize::from(emit_pred)
            + usize::from(emit_order_ev)
            + usize::from(emit_broadcast)
            + usize::from(emit_lease)
            + usize::from(has_fw);
        let mut map = serializer.serialize_map(Some(len))?;
        map.serialize_entry("event_id", &v.event_id)?;
        map.serialize_entry("delivery_id", &v.delivery_id)?;
        if emit_activation {
            map.serialize_entry("activation_id", &v.activation_id)?;
        }
        if emit_source {
            map.serialize_entry("source_node", &v.source_node)?;
        }
        if emit_target {
            map.serialize_entry("target_node", &v.target_node)?;
        }
        if emit_route {
            map.serialize_entry("route_id", &v.route_id)?;
        }
        if emit_group {
            map.serialize_entry("group_id", &v.group_id)?;
        }
        if emit_slot {
            map.serialize_entry("slot_id", &v.slot_id)?;
        }
        if emit_path {
            map.serialize_entry("path", path_suffix_slice)?;
        }
        if let Some(ordinal) = tail_compact_ordinal {
            map.serialize_entry("tail_yield_ordinal", ordinal)?;
        }
        map.serialize_entry("payload", &v.payload)?;
        if emit_lane {
            map.serialize_entry("order_lane_id", &v.order_lane_id)?;
        }
        if emit_pred {
            map.serialize_entry("predecessor_delivery_id", &v.predecessor_delivery_id)?;
        }
        if emit_order_ev {
            map.serialize_entry("order_event_id", &v.order_event_id)?;
        }
        if emit_broadcast {
            map.serialize_entry("broadcast_ordinal", &v.broadcast_ordinal)?;
        }
        if emit_lease {
            map.serialize_entry("lease_id", &v.lease_id)?;
        }
        if emit_user_meta {
            map.serialize_entry("user_meta", &v.user_meta)?;
        }
        if has_fw {
            if !self.strip_routed_dp
                && v.inline_settlements.is_empty()
                && v.inline_lease_seals.is_empty()
                && v.inline_lease_memberships.is_empty()
                && v.inline_order_memberships.is_empty()
                && v.inline_work_batch.is_none()
            {
                map.serialize_entry("framework_meta", &v.framework_meta)?;
            } else {
                map.serialize_entry(
                    "framework_meta",
                    &BorrowedCompactFrameworkMeta {
                        event: v,
                        strip_routed_dp: self.strip_routed_dp,
                    },
                )?;
            }
        }
        map.end()
    }
}
struct BorrowedDataEvents<'a> {
    events: &'a [crate::protocol::DataEvent],
    shared_source: Option<&'a str>,
    shared_target: Option<&'a str>,
    shared_activation: Option<&'a str>,
    shared_route: Option<&'a str>,
    shared_group: Option<&'a str>,
    shared_slot: Option<&'a str>,
    shared_lane: Option<&'a str>,
    shared_user_meta: Option<&'a crate::protocol::EventFields>,
    shared_path_prefix_len: usize,
    strip_routed_dp: bool,
}
impl Serialize for BorrowedDataEvents<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.events.len()))?;
        for event in self.events {
            seq.serialize_element(&BorrowedCompactDataEvent {
                event,
                shared_source: self.shared_source,
                shared_target: self.shared_target,
                shared_activation: self.shared_activation,
                shared_route: self.shared_route,
                shared_group: self.shared_group,
                shared_slot: self.shared_slot,
                shared_lane: self.shared_lane,
                shared_user_meta: self.shared_user_meta,
                shared_path_prefix_len: self.shared_path_prefix_len,
                strip_routed_dp: self.strip_routed_dp,
            })?;
        }
        seq.end()
    }
}

impl Serialize for BorrowedWireEvent<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        match self.event {
            Event::DataEvent(v) => BorrowedDataEvent {
                event: v,
                routed_dp: self.routed_dp,
            }
            .serialize(serializer),
            Event::DataEventBatch(v) => {
                let (
                    shared_source,
                    shared_target,
                    shared_activation,
                    shared_route,
                    shared_group,
                    shared_slot,
                    shared_lane,
                    shared_user_meta,
                    shared_path_prefix,
                ) = if let Some(first) = v.events.first() {
                    let (mut src, mut tgt, mut act, mut rt, mut grp, mut sl, mut ln, mut um) =
                        (true, true, true, true, true, true, true, true);
                    // Longest common path prefix across all events (excluding
                    // the final self-token so each event keeps its tail).
                    let mut prefix_len = first.path.len().saturating_sub(1);
                    for e in &v.events[1..] {
                        if src && e.source_node != first.source_node { src = false; }
                        if tgt && e.target_node != first.target_node { tgt = false; }
                        if act && e.activation_id != first.activation_id { act = false; }
                        if rt && e.route_id != first.route_id { rt = false; }
                        if grp && e.group_id != first.group_id { grp = false; }
                        if sl && e.slot_id != first.slot_id { sl = false; }
                        if ln && e.order_lane_id != first.order_lane_id { ln = false; }
                        if um && e.user_meta != first.user_meta { um = false; }
                        if prefix_len > 0 {
                            let limit = prefix_len.min(e.path.len().saturating_sub(1));
                            let mut common = 0usize;
                            while common < limit && e.path[common] == first.path[common] {
                                common += 1;
                            }
                            prefix_len = common;
                        }
                    }
                    (
                        src.then_some(first.source_node.as_str()),
                        tgt.then_some(first.target_node.as_str()),
                        act.then_some(first.activation_id.as_str()),
                        rt.then_some(first.route_id.as_str()),
                        grp.then_some(first.group_id.as_str()),
                        sl.then_some(first.slot_id.as_str()),
                        ln.then_some(first.order_lane_id.as_str()),
                        um.then_some(&first.user_meta),
                        (prefix_len > 0).then_some(&first.path[..prefix_len]),
                    )
                } else {
                    (None, None, None, None, None, None, None, None, None)
                };
                let shared_path_prefix_len = shared_path_prefix.map_or(0, |p| p.len());
                let shared_routed_dp: Option<i64> = match self.routed_dp {
                    Some(dp) => dp,
                    None => None,
                };
                let strip_routed_dp = self.routed_dp.is_some();
                let len = 6
                    + usize::from(shared_source.is_some())
                    + usize::from(shared_target.is_some())
                    + usize::from(shared_activation.is_some())
                    + usize::from(shared_route.is_some())
                    + usize::from(shared_group.is_some())
                    + usize::from(shared_slot.is_some())
                    + usize::from(shared_lane.is_some())
                    + usize::from(shared_user_meta.is_some())
                    + usize::from(shared_path_prefix.is_some())
                    + usize::from(shared_routed_dp.is_some());
                let mut map = serializer.serialize_map(Some(len))?;
                map.serialize_entry("message_type", "data_event_batch")?;
                map.serialize_entry("request", &v.request)?;
                map.serialize_entry("batch_id", &v.batch_id)?;
                map.serialize_entry("compact", &true)?;
                if let Some(s) = shared_source {
                    map.serialize_entry("shared_source_node", s)?;
                }
                if let Some(t) = shared_target {
                    map.serialize_entry("shared_target_node", t)?;
                }
                if let Some(a) = shared_activation {
                    map.serialize_entry("shared_activation_id", a)?;
                }
                if let Some(r) = shared_route {
                    map.serialize_entry("shared_route_id", r)?;
                }
                if let Some(g) = shared_group {
                    map.serialize_entry("shared_group_id", g)?;
                }
                if let Some(sl) = shared_slot {
                    map.serialize_entry("shared_slot_id", sl)?;
                }
                if let Some(l) = shared_lane {
                    map.serialize_entry("shared_order_lane_id", l)?;
                }
                if let Some(um) = shared_user_meta {
                    map.serialize_entry("shared_user_meta", um)?;
                }
                if let Some(prefix) = shared_path_prefix {
                    map.serialize_entry("shared_path_prefix", prefix)?;
                }
                if let Some(dp) = shared_routed_dp {
                    map.serialize_entry("shared_routed_dp", &dp)?;
                }
                map.serialize_entry(
                    "events",
                    &BorrowedDataEvents {
                        events: &v.events,
                        shared_source,
                        shared_target,
                        shared_activation,
                        shared_route,
                        shared_group,
                        shared_slot,
                        shared_lane,
                        shared_user_meta,
                        shared_path_prefix_len,
                        strip_routed_dp,
                    },
                )?;
                map.serialize_entry("version", PROTOCOL_VERSION)?;
                map.end()
            }
            Event::DeliverySettlement(v) => {
                let mut map = serializer.serialize_map(Some(20))?;
                map.serialize_entry("message_type", "delivery_settlement")?;
                map.serialize_entry("request", &v.request)?;
                map.serialize_entry("event_id", &v.event_id)?;
                map.serialize_entry("delivery_id", &v.delivery_id)?;
                map.serialize_entry("activation_id", &v.activation_id)?;
                map.serialize_entry("source_node", &v.source_node)?;
                map.serialize_entry("target_node", &v.target_node)?;
                map.serialize_entry("route_id", &v.route_id)?;
                map.serialize_entry("group_id", &v.group_id)?;
                map.serialize_entry("slot_id", &v.slot_id)?;
                map.serialize_entry("path", &v.path)?;
                map.serialize_entry("outcome", &v.outcome)?;
                map.serialize_entry("order_lane_id", &v.order_lane_id)?;
                map.serialize_entry("predecessor_delivery_id", &v.predecessor_delivery_id)?;
                map.serialize_entry("order_event_id", &v.order_event_id)?;
                map.serialize_entry("broadcast_ordinal", &v.broadcast_ordinal)?;
                map.serialize_entry("lease_id", &v.lease_id)?;
                map.serialize_entry("reason", &v.reason)?;
                map.serialize_entry("detail", &v.detail)?;
                map.serialize_entry("version", PROTOCOL_VERSION)?;
                map.end()
            }
            Event::ActivationTerminalSettlement(v) => {
                let mut map = serializer.serialize_map(Some(20))?;
                map.serialize_entry("message_type", "activation_terminal_settlement")?;
                map.serialize_entry("request", &v.request)?;
                map.serialize_entry("event_id", &v.event_id)?;
                map.serialize_entry("delivery_id", &v.delivery_id)?;
                map.serialize_entry("activation_id", &v.activation_id)?;
                map.serialize_entry("source_node", &v.source_node)?;
                map.serialize_entry("target_node", &v.target_node)?;
                map.serialize_entry("route_id", &v.route_id)?;
                map.serialize_entry("group_id", &v.group_id)?;
                map.serialize_entry("slot_id", &v.slot_id)?;
                map.serialize_entry("path", &v.path)?;
                map.serialize_entry("outcome", &v.outcome)?;
                map.serialize_entry("order_lane_id", &v.order_lane_id)?;
                map.serialize_entry("predecessor_delivery_id", &v.predecessor_delivery_id)?;
                map.serialize_entry("order_event_id", &v.order_event_id)?;
                map.serialize_entry("broadcast_ordinal", &v.broadcast_ordinal)?;
                map.serialize_entry("lease_id", &v.lease_id)?;
                map.serialize_entry("reason", &v.reason)?;
                map.serialize_entry("detail", &v.detail)?;
                map.serialize_entry("version", PROTOCOL_VERSION)?;
                map.end()
            }
            Event::ActivationSettlement(v) => {
                let mut map = serializer.serialize_map(Some(10))?;
                map.serialize_entry("message_type", "activation_settlement")?;
                map.serialize_entry("request", &v.request)?;
                map.serialize_entry("settlement_id", &v.settlement_id)?;
                map.serialize_entry("node_key", &v.node_key)?;
                map.serialize_entry("order_lane_id", &v.order_lane_id)?;
                map.serialize_entry("order_event_id", &v.order_event_id)?;
                map.serialize_entry("outcome", &v.outcome)?;
                map.serialize_entry("activation_ids", &v.activation_ids)?;
                map.serialize_entry("reason", &v.reason)?;
                map.serialize_entry("version", PROTOCOL_VERSION)?;
                map.end()
            }
            Event::LeaseSeal(v) => VersionedLeaseSeal(v).serialize(serializer),
            Event::LeaseSealBatch(v) => {
                let mut map = serializer.serialize_map(Some(5))?;
                map.serialize_entry("message_type", "lease_seal_batch")?;
                map.serialize_entry("request", &v.request)?;
                map.serialize_entry("batch_id", &v.batch_id)?;
                map.serialize_entry("seals", &VersionedSeals(&v.seals))?;
                map.serialize_entry("version", PROTOCOL_VERSION)?;
                map.end()
            }
            Event::WorkBatch(v) => {
                let mut map = serializer.serialize_map(Some(8))?;
                map.serialize_entry("message_type", "work_batch")?;
                map.serialize_entry("request", &v.request)?;
                map.serialize_entry("message_id", &v.message_id)?;
                map.serialize_entry("opened", &v.opened)?;
                map.serialize_entry("closed", &v.closed)?;
                map.serialize_entry("terminal_status", &v.terminal_status)?;
                map.serialize_entry("reason", &v.reason)?;
                map.serialize_entry("version", PROTOCOL_VERSION)?;
                map.end()
            }
            Event::ResultEnvelope(v) => {
                let mut map = serializer.serialize_map(Some(10))?;
                map.serialize_entry("message_type", "result_envelope")?;
                map.serialize_entry("request", &v.request)?;
                map.serialize_entry("result_id", &v.result_id)?;
                map.serialize_entry("sequence", &v.sequence)?;
                map.serialize_entry("kind", &v.kind)?;
                map.serialize_entry("data", &v.data)?;
                map.serialize_entry("success", &v.success)?;
                map.serialize_entry("terminal_status", &v.terminal_status)?;
                map.serialize_entry("error", &v.error)?;
                map.serialize_entry("version", PROTOCOL_VERSION)?;
                map.end()
            }
        }
    }
}

impl TransportWireCodec {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_and_borrow<'a>(
        &'a self,
        message: &'a Event,
        family: MessageFamily,
        graph_id: &'a str,
        target_node: &'a str,
        sender_boot_id: &'a str,
        target_boot_id: &'a str,
        origin: Option<&'a Endpoint>,
        work_id: Option<&'a str>,
        graph_call: Option<&'a str>,
    ) -> Result<BorrowedTransportEnvelope<'a, BorrowedWireEvent<'a>>> {
        self.borrow_with_validation(
            message,
            family,
            graph_id,
            target_node,
            sender_boot_id,
            target_boot_id,
            origin,
            work_id,
            graph_call,
            true,
            None,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn borrow_with_validation<'a>(
        &'a self,
        message: &'a Event,
        family: MessageFamily,
        graph_id: &'a str,
        target_node: &'a str,
        sender_boot_id: &'a str,
        target_boot_id: &'a str,
        origin: Option<&'a Endpoint>,
        work_id: Option<&'a str>,
        graph_call: Option<&'a str>,
        validate_message: bool,
        routed_dp: Option<Option<i64>>,
    ) -> Result<BorrowedTransportEnvelope<'a, BorrowedWireEvent<'a>>> {
        for (value, name) in [
            (graph_id, "graph_id"),
            (target_node, "target_node"),
            (sender_boot_id, "sender_boot_id"),
            (target_boot_id, "target_boot_id"),
        ] {
            nonempty(value, name)?;
        }
        if let Some(id) = work_id {
            nonempty(id, "work_id")?;
        }
        if let Some(call) = graph_call {
            nonempty(call, "graph_call")?;
        }
        if family != MessageFamily::for_event(message) {
            let actual = serde_json::to_value(MessageFamily::for_event(message)).unwrap();
            return Err(Error::Protocol(format!(
                "message must use {} family",
                actual.as_str().unwrap()
            )));
        }
        if validate_message {
            message.validate()?;
        }
        Ok(BorrowedTransportEnvelope {
            transport_version: TRANSPORT_VERSION,
            protocol_version: PROTOCOL_VERSION,
            capabilities: &self.capabilities,
            family,
            graph_id,
            graph_call,
            target_node,
            sender_boot_id,
            target_boot_id,
            origin,
            body: BorrowedWireEvent {
                event: message,
                routed_dp,
            },
            work_id,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        message: &Event,
        family: MessageFamily,
        graph_id: &str,
        target_node: &str,
        sender_boot_id: &str,
        target_boot_id: &str,
        origin: Option<Endpoint>,
        work_id: Option<String>,
    ) -> Result<Value> {
        for (value, name) in [
            (graph_id, "graph_id"),
            (target_node, "target_node"),
            (sender_boot_id, "sender_boot_id"),
            (target_boot_id, "target_boot_id"),
        ] {
            nonempty(value, name)?;
        }
        if let Some(id) = &work_id {
            nonempty(id, "work_id")?;
        }
        if family != MessageFamily::for_event(message) {
            let actual = serde_json::to_value(MessageFamily::for_event(message)).unwrap();
            return Err(Error::Protocol(format!(
                "message must use {} family",
                actual.as_str().unwrap()
            )));
        }
        let body = event_to_wire(message)?;
        let envelope = TransportEnvelope {
            transport_version: TRANSPORT_VERSION.into(),
            protocol_version: PROTOCOL_VERSION.into(),
            capabilities: self.capabilities.clone(),
            family,
            graph_id: graph_id.into(),
            graph_call: None,
            target_node: target_node.into(),
            sender_boot_id: sender_boot_id.into(),
            target_boot_id: target_boot_id.into(),
            origin,
            body: (),
            work_id,
        };
        // Preserve the derived metadata schema while transferring the already
        // encoded body. Serializing Value again would rebuild the entire tree.
        let mut wire = serde_json::to_value(envelope).map_err(|e| Error::Protocol(e.to_string()))?;
        *wire.get_mut("body").expect("TransportEnvelope always serializes body") = body;
        Ok(wire)
    }
    /// Carry the selected compiled call explicitly. Request IDs and target
    /// nodes cannot identify a call when several calls share downstream nodes.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_graph_call(
        &self, message: &Event, family: MessageFamily, graph_id: &str,
        target_node: &str, sender_boot_id: &str, target_boot_id: &str,
        origin: Option<Endpoint>, work_id: Option<String>, graph_call: Option<&str>,
    ) -> Result<Value> {
        if let Some(call) = graph_call { nonempty(call, "graph_call")?; }
        let mut wire = self.encode(message, family, graph_id, target_node,
            sender_boot_id, target_boot_id, origin, work_id)?;
        if let Some(call) = graph_call { wire["graph_call"] = Value::String(call.into()); }
        Ok(wire)
    }
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn reference_encode(
        &self,
        message: &Event,
        family: MessageFamily,
        graph_id: &str,
        target_node: &str,
        sender_boot_id: &str,
        target_boot_id: &str,
        origin: Option<Endpoint>,
        work_id: Option<String>,
    ) -> Result<Value> {
        for (value, name) in [
            (graph_id, "graph_id"),
            (target_node, "target_node"),
            (sender_boot_id, "sender_boot_id"),
            (target_boot_id, "target_boot_id"),
        ] {
            nonempty(value, name)?;
        }
        if let Some(id) = &work_id {
            nonempty(id, "work_id")?;
        }
        if family != MessageFamily::for_event(message) {
            let actual = serde_json::to_value(MessageFamily::for_event(message)).unwrap();
            return Err(Error::Protocol(format!(
                "message must use {} family",
                actual.as_str().unwrap()
            )));
        }
        let envelope = TransportEnvelope {
            transport_version: TRANSPORT_VERSION.into(),
            protocol_version: PROTOCOL_VERSION.into(),
            capabilities: self.capabilities.clone(),
            family,
            graph_id: graph_id.into(),
            graph_call: None,
            target_node: target_node.into(),
            sender_boot_id: sender_boot_id.into(),
            target_boot_id: target_boot_id.into(),
            origin,
            body: event_to_wire(message)?,
            work_id,
        };
        serde_json::to_value(envelope).map_err(|e| Error::Protocol(e.to_string()))
    }
    fn validate_shape(wire: &Value) -> Result<()> {
        let object = wire
            .as_object()
            .ok_or_else(|| Error::Protocol("transport envelope must be an object".into()))?;
        let required = [
            "transport_version",
            "protocol_version",
            "capabilities",
            "family",
            "graph_id",
            "target_node",
            "sender_boot_id",
            "target_boot_id",
            "origin",
            "body",
        ];
        if let Some(key) = required.iter().find(|key| !object.contains_key(**key)) {
            return Err(Error::Protocol(format!(
                "transport envelope fields conflict: missing {key}"
            )));
        }
        if let Some(key) = object
            .keys()
            .find(|key| !required.contains(&key.as_str()) && *key != "work_id" && *key != "graph_call")
        {
            return Err(Error::Protocol(format!(
                "transport envelope fields conflict: unexpected {key}"
            )));
        }
        if let Some(origin) = object.get("origin").filter(|v| !v.is_null()) {
            let fields = [
                "role",
                "instance_id",
                "boot_id",
                "ip",
                "port",
                "ipc_path",
                "dp_idx",
            ];
            let obj = origin
                .as_object()
                .ok_or_else(|| Error::Protocol("origin must be an object".into()))?;
            if obj.len() != fields.len() || fields.iter().any(|key| !obj.contains_key(*key)) {
                return Err(Error::Protocol("origin endpoint fields conflict".into()));
            }
        }
        Ok(())
    }
    pub fn decode(
        &self,
        wire: &Value,
        local_boot_id: &str,
        expected_family: Option<MessageFamily>,
    ) -> Result<DecodedEnvelope> {
        Self::validate_shape(wire)?;
        // Decode routing metadata from the borrowed tree. The event decoder
        // below owns body validation; materializing body here would copy it
        // only to discard that representation after decoding the event.
        let envelope: TransportEnvelope<serde::de::IgnoredAny> =
            TransportEnvelope::deserialize(wire).map_err(|e| Error::Protocol(e.to_string()))?;
        Self::decode_checked(envelope, local_boot_id, expected_family, ||event_from_wire(&wire["body"]))
    }
    /// Native RPC already owns its decoded wire tree. Move both metadata and
    /// event payload while preserving the borrowed adapter's validation order.
    pub fn decode_owned(
        &self,
        mut wire: Value,
        local_boot_id: &str,
        expected_family: Option<MessageFamily>,
    ) -> Result<DecodedEnvelope> {
        Self::validate_shape(&wire)?;
        let body = wire.get_mut("body").unwrap().take();
        let envelope: TransportEnvelope<serde::de::IgnoredAny> =
            serde_json::from_value(wire).map_err(|e|Error::Protocol(e.to_string()))?;
        Self::decode_checked(envelope,local_boot_id,expected_family,||event_from_wire_owned(body))
    }
    fn decode_checked(
        envelope:TransportEnvelope<serde::de::IgnoredAny>,
        local_boot_id:&str,
        expected_family:Option<MessageFamily>,
        decode_body:impl FnOnce()->Result<Event>,
    )->Result<DecodedEnvelope> {
        nonempty(&envelope.graph_id, "graph_id")?;
        if let Some(call) = &envelope.graph_call { nonempty(call, "graph_call")?; }
        if let Some(id) = &envelope.work_id {
            nonempty(id, "work_id")?;
        }
        if envelope.transport_version != TRANSPORT_VERSION {
            return Err(Error::Protocol(format!(
                "unsupported transport version {:?}",
                envelope.transport_version
            )));
        }
        if envelope.protocol_version != PROTOCOL_VERSION {
            return Err(Error::Protocol(format!(
                "unsupported protocol version {:?}",
                envelope.protocol_version
            )));
        }
        if !envelope.capabilities.iter().any(|v| v == PROTOCOL_VERSION) {
            return Err(Error::Protocol(
                "peer does not advertise token-path/v1".into(),
            ));
        }
        if envelope.target_boot_id != local_boot_id {
            return Err(Error::Protocol(
                "message targets another boot incarnation".into(),
            ));
        }
        if expected_family.is_some_and(|f| f != envelope.family) {
            return Err(Error::Protocol("message family reached wrong route".into()));
        }
        let message = decode_body()?;
        if MessageFamily::for_event(&message) != envelope.family {
            return Err(Error::Protocol(
                "decoded event conflicts with message family".into(),
            ));
        }
        Ok(DecodedEnvelope {
            family: envelope.family,
            graph_id: envelope.graph_id,
            graph_call: envelope.graph_call,
            target_node: envelope.target_node,
            sender_boot_id: envelope.sender_boot_id,
            origin: envelope.origin,
            message,
            work_id: envelope.work_id,
        })
    }
    #[cfg(test)]
    fn reference_decode(
        &self,
        wire: &Value,
        local_boot_id: &str,
        expected_family: Option<MessageFamily>,
    ) -> Result<DecodedEnvelope> {
        let object = wire
            .as_object()
            .ok_or_else(|| Error::Protocol("transport envelope must be an object".into()))?;
        let required = [
            "transport_version",
            "protocol_version",
            "capabilities",
            "family",
            "graph_id",
            "target_node",
            "sender_boot_id",
            "target_boot_id",
            "origin",
            "body",
        ];
        if let Some(key) = required.iter().find(|key| !object.contains_key(**key)) {
            return Err(Error::Protocol(format!(
                "transport envelope fields conflict: missing {key}"
            )));
        }
        if let Some(key) = object
            .keys()
            .find(|key| !required.contains(&key.as_str()) && *key != "work_id" && *key != "graph_call")
        {
            return Err(Error::Protocol(format!(
                "transport envelope fields conflict: unexpected {key}"
            )));
        }
        if let Some(origin) = object.get("origin").filter(|v| !v.is_null()) {
            let fields = [
                "role",
                "instance_id",
                "boot_id",
                "ip",
                "port",
                "ipc_path",
                "dp_idx",
            ];
            let obj = origin
                .as_object()
                .ok_or_else(|| Error::Protocol("origin must be an object".into()))?;
            if obj.len() != fields.len() || fields.iter().any(|key| !obj.contains_key(*key)) {
                return Err(Error::Protocol("origin endpoint fields conflict".into()));
            }
        }
        let envelope: TransportEnvelope =
            serde_json::from_value(wire.clone()).map_err(|e| Error::Protocol(e.to_string()))?;
        nonempty(&envelope.graph_id, "graph_id")?;
        if let Some(call) = &envelope.graph_call { nonempty(call, "graph_call")?; }
        if let Some(id) = &envelope.work_id {
            nonempty(id, "work_id")?;
        }
        if envelope.transport_version != TRANSPORT_VERSION {
            return Err(Error::Protocol(format!(
                "unsupported transport version {:?}",
                envelope.transport_version
            )));
        }
        if envelope.protocol_version != PROTOCOL_VERSION {
            return Err(Error::Protocol(format!(
                "unsupported protocol version {:?}",
                envelope.protocol_version
            )));
        }
        if !envelope.capabilities.iter().any(|v| v == PROTOCOL_VERSION) {
            return Err(Error::Protocol(
                "peer does not advertise token-path/v1".into(),
            ));
        }
        if envelope.target_boot_id != local_boot_id {
            return Err(Error::Protocol(
                "message targets another boot incarnation".into(),
            ));
        }
        if expected_family.is_some_and(|f| f != envelope.family) {
            return Err(Error::Protocol("message family reached wrong route".into()));
        }
        let message = event_from_wire(&envelope.body)?;
        if MessageFamily::for_event(&message) != envelope.family {
            return Err(Error::Protocol(
                "decoded event conflicts with message family".into(),
            ));
        }
        Ok(DecodedEnvelope {
            family: envelope.family,
            graph_id: envelope.graph_id,
            graph_call: envelope.graph_call,
            target_node: envelope.target_node,
            sender_boot_id: envelope.sender_boot_id,
            origin: envelope.origin,
            message,
            work_id: envelope.work_id,
        })
    }
}

#[cfg(test)]
mod view_tests {
use super::*;
#[test]
fn graph_call_roundtrip_is_explicit_and_rejects_empty_or_wrong_type() {
    let codec = TransportWireCodec::default();
    let legacy = wires(0).remove(0);
    assert!(!legacy.as_object().unwrap().contains_key("graph_call"));
    let event = codec.decode(&legacy, "receiver", None).unwrap().message;
    let wire = codec.encode_graph_call(&event, MessageFamily::for_event(&event),
        "graph", "node", "sender", "receiver", None, Some("work".into()),
        Some("entry.graph_call.inspect")).unwrap();
    for decoded in [codec.decode(&wire, "receiver", None).unwrap(),
        codec.decode_owned(wire.clone(), "receiver", None).unwrap()] {
        assert_eq!(decoded.graph_call.as_deref(), Some("entry.graph_call.inspect"));
    }
    for bad in [Value::String(String::new()), serde_json::json!(12)] {
        let mut invalid = wire.clone(); invalid["graph_call"] = bad;
        assert!(codec.decode(&invalid, "receiver", None).is_err());
        assert!(codec.decode_owned(invalid, "receiver", None).is_err());
    }
}
fn wires(width:usize) -> Vec<Value> {
    let f:Value=serde_json::from_str(include_str!("../../../tests/fixtures/protocol.json")).unwrap();
    let codec=TransportWireCodec::default();
    f["events"].as_array().unwrap().iter().map(|wire| {
        let mut wire=wire.clone();
        if let Some(Value::Object(fields))=wire.get_mut("payload") {
            for i in 0..width {fields.insert(format!("field_{i}"),serde_json::json!({"text":"nested 雪".repeat(8),"array":[1,true,null,3.25]}));}
        }
        let event=event_from_wire(&wire).unwrap();
        codec.encode(&event,MessageFamily::for_event(&event),"graph","node","sender","receiver",None,Some("work".into())).unwrap()
    }).collect()
}
fn compare(codec:&TransportWireCodec,wire:&Value,boot:&str,family:Option<MessageFamily>) {
    match (codec.reference_decode(wire,boot,family),codec.decode_owned(wire.clone(),boot,family)) {
        (Ok(a),Ok(b))=>{
            assert_eq!(a.message,b.message);assert_eq!(a.origin,b.origin);assert_eq!(a.family,b.family);
            assert_eq!((a.graph_id,a.target_node,a.sender_boot_id,a.work_id),(b.graph_id,b.target_node,b.sender_boot_id,b.work_id));
        },
        (Err(a),Err(b))=>assert_eq!(a.to_string(),b.to_string()),
        _=>panic!("owned envelope changed acceptance"),
    }
    match (codec.reference_decode(wire,boot,family),codec.decode(wire,boot,family)) {
        (Ok(a),Ok(b))=>{
            assert_eq!(a.message,b.message);assert_eq!(a.origin,b.origin);assert_eq!(a.family,b.family);
            assert_eq!((a.graph_id,a.target_node,a.sender_boot_id,a.work_id),(b.graph_id,b.target_node,b.sender_boot_id,b.work_id));
        },
        (Err(a),Err(b))=>assert_eq!(a.to_string(),b.to_string()),
        _=>panic!("borrowed envelope changed acceptance"),
    }
}
#[test]
fn borrowed_metadata_preserves_all_event_validation_and_envelope_rejections() {
    let codec=TransportWireCodec::default();
    for wire in wires(32) {
        compare(&codec,&wire,"receiver",None);
        compare(&codec,&wire,"stale",None);
        for family in [MessageFamily::Data,MessageFamily::Settlement,MessageFamily::Lease,MessageFamily::Result,MessageFamily::Work] {
            compare(&codec,&wire,"receiver",Some(family));
        }
        for key in wire.as_object().unwrap().keys() {
            let mut changed=wire.clone();changed.as_object_mut().unwrap().remove(key);compare(&codec,&changed,"receiver",None);
            let mut changed=wire.clone();changed[key]=serde_json::json!(["invalid"]);compare(&codec,&changed,"receiver",None);
        }
        let mut changed=wire.clone();changed["unknown"]=Value::Null;compare(&codec,&changed,"receiver",None);
        for key in wire["body"].as_object().unwrap().keys() {
            let mut changed=wire.clone();changed["body"].as_object_mut().unwrap().remove(key);compare(&codec,&changed,"receiver",None);
        }
    }
}
#[test]
fn borrowed_metadata_preserves_arbitrary_precision_event_indices() {
    let fixture:Value=serde_json::from_str(include_str!("../../../tests/fixtures/protocol_big_indices.json")).unwrap();
    let codec=TransportWireCodec::default();
    for case in fixture["cases"].as_array().unwrap() {
        for wire in case["events"].as_array().unwrap() {
            let event=event_from_wire(wire).unwrap();
            let wire=codec.encode(&event,MessageFamily::for_event(&event),"graph","node","sender","receiver",None,None).unwrap();
            compare(&codec,&wire,"receiver",None);
        }
    }
}
#[test]
fn owned_envelope_moves_metadata_and_payload_storage() {
    let codec=TransportWireCodec::default();
    let mut wire=wires(32).into_iter().find(|wire|wire["body"]["message_type"]=="data_event").unwrap();
    wire["body"]["payload"]["owned_storage"]=Value::String("owned native tree 雪".repeat(4096));
    let graph=wire["graph_id"].as_str().unwrap().as_ptr();
    let payload=wire["body"]["payload"]["owned_storage"].as_str().unwrap().as_ptr();
    let decoded=codec.decode_owned(wire,"receiver",Some(MessageFamily::Data)).unwrap();
    assert_eq!(decoded.graph_id.as_ptr(),graph);
    let Event::DataEvent(event)=decoded.message else {panic!("wrong event")};
    assert_eq!(event.payload["owned_storage"].as_str().unwrap().as_ptr(),payload);
}
#[test]
#[ignore="manual owned native decoding comparison; no timing gate"]
fn owned_native_decode_cost() {
    use std::{hint::black_box,time::Instant};
    #[cfg(target_os="linux")]
    fn cpu()->u64 {
        #[repr(C)] struct Time {sec:std::os::raw::c_long,ns:std::os::raw::c_long}
        unsafe extern "C" {fn clock_gettime(clock:std::os::raw::c_int,time:*mut Time)->std::os::raw::c_int;}
        let mut time=Time{sec:0,ns:0};assert_eq!(unsafe{clock_gettime(3,&mut time)},0);
        time.sec as u64*1_000_000_000+time.ns as u64
    }
    #[cfg(not(target_os="linux"))] fn cpu()->u64 {0}
    let codec=TransportWireCodec::default();
    for width in [0,32,256] {
        let fixtures=wires(width);let count=if width<256 {2000}else{256};
        for round in 0..6 {
            for owned in if round%2==0 {[false,true]}else{[true,false]} {
                // Native RPC already owns this tree. Exclude construction from
                // both measurements; include the original wire's destruction.
                let inputs=(0..count).map(|i|fixtures[i%fixtures.len()].clone()).collect::<Vec<_>>();
                let cpu_start=cpu();let start=Instant::now();
                for wire in inputs {
                    let decoded=if owned {codec.decode_owned(wire,"receiver",None)}else{codec.decode(&wire,"receiver",None)};
                    black_box(decoded.unwrap());
                }
                println!("owned_decode width={width} round={round} owned={owned} count={count} wall_ns={:.1} cpu_ns={:.1}",start.elapsed().as_nanos() as f64/count as f64,(cpu()-cpu_start) as f64/count as f64);
            }
        }
    }
}
#[test]
#[ignore="manual release timing; no machine-specific threshold"]
fn envelope_view_cost() {
    use std::{hint::black_box,time::Instant};
    let codec=TransportWireCodec::default();
    for width in [0,32,256] {
        let wires=wires(width);
        for round in 0..4 {
            for mode in if round%2==0 {[0,1]} else {[1,0]} {
                let count=1000;let start=Instant::now();
                for i in 0..count {
                    let wire=black_box(&wires[i%wires.len()]);
                    black_box(if mode==0 {codec.reference_decode(wire,"receiver",None)}else{codec.decode(wire,"receiver",None)}.unwrap());
                }
                println!("width={width} round={round} mode={mode} ns_per_event={:.1}",start.elapsed().as_nanos() as f64/count as f64);
            }
        }
    }
}
}

#[cfg(test)]
mod body_move_tests {
    use super::*;
    fn events(width:usize)->Vec<Event> {
        let mut out=Vec::new();
        for text in [include_str!("../../../tests/fixtures/protocol.json"),include_str!("../../../tests/fixtures/protocol_big_indices.json")] {
            let fixture:Value=serde_json::from_str(text).unwrap();
            let wires:Vec<&Value>=if let Some(events)=fixture["events"].as_array() {events.iter().collect()} else {fixture["cases"].as_array().unwrap().iter().flat_map(|case|case["events"].as_array().unwrap().iter()).collect()};
            for wire in wires {
                let mut wire=wire.clone();
                if let Some(Value::Object(payload))=wire.get_mut("payload") {
                    for i in 0..width {payload.insert(format!("field_{i}"),serde_json::json!({"text":"nested 雪".repeat(8),"array":[1,true,null,3.25]}));}
                }
                out.push(event_from_wire(&wire).unwrap());
            }
        }
        out
    }
    fn encode(codec:&TransportWireCodec,event:&Event,reference:bool)->Result<Value> {
        let f=if reference {TransportWireCodec::reference_encode} else {TransportWireCodec::encode};
        f(codec,event,MessageFamily::for_event(event),"graph","node","sender","receiver",None,Some("work".into()))
    }
    #[test]
    fn moved_body_preserves_wire_bytes_all_families_and_big_indices() {
        let codec=TransportWireCodec::default();
        let origin = Endpoint {
            role: "entry".into(),
            instance_id: "entry-0".into(),
            boot_id: "boot-0".into(),
            ip: "127.0.0.1".into(),
            port: 12345.into(),
            ipc_path: "/tmp/entry.ipc".into(),
            dp_idx: Some(0.into()),
        };
        for width in [0,32,256] {for event in events(width) {
            let old=encode(&codec,&event,true).unwrap();let new=encode(&codec,&event,false).unwrap();
            assert_eq!(old,new);
            assert_eq!(serde_json::to_vec(&old).unwrap(),serde_json::to_vec(&new).unwrap());
            assert_eq!(crate::transport::rpc::Encoding::MessagePack.encode(&old).map_err(|e|e.to_string()),crate::transport::rpc::Encoding::MessagePack.encode(&new).map_err(|e|e.to_string()));
            assert_eq!(codec.decode(&new,"receiver",None).unwrap().message,event);
            for (opt_origin, opt_work, opt_call) in [
                (None, Some("work"), None),
                (Some(&origin), None, Some("entry.graph_call.run")),
                (Some(&origin), Some("work"), Some("entry.graph_call.run")),
            ] {
                let ref_wire = codec.encode_graph_call(
                    &event, MessageFamily::for_event(&event), "graph", "node", "sender", "receiver",
                    opt_origin.cloned(), opt_work.map(str::to_owned), opt_call,
                ).unwrap();
                let borrowed = codec.validate_and_borrow(
                    &event, MessageFamily::for_event(&event), "graph", "node", "sender", "receiver",
                    opt_origin, opt_work, opt_call,
                ).unwrap();
                let direct_json = crate::transport::rpc::Encoding::Json.encode_serializable(&borrowed).unwrap();
                assert_eq!(
                    serde_json::from_slice::<Value>(&direct_json).unwrap(),
                    ref_wire,
                    "direct JSON mismatch for {event:?}"
                );
                let ref_mp = crate::transport::rpc::Encoding::MessagePack.encode(&ref_wire);
                let direct_mp = crate::transport::rpc::Encoding::MessagePack.encode_serializable(&borrowed);
                match (ref_mp, direct_mp) {
                    (Ok(a), Ok(b)) => {
                        assert_eq!(a, b, "direct MessagePack bytes mismatch for {event:?}");
                        let decoded = crate::transport::rpc::Encoding::MessagePack.decode(&b).unwrap();
                        assert_eq!(codec.decode_owned(decoded, "receiver", None).unwrap().message, event);
                    }
                    (Err(_), Err(_)) => {}
                    (a, b) => panic!("direct MessagePack result mismatch: ref={a:?} direct={b:?}"),
                }
            }
        }}
    }
    #[test]
    #[ignore = "manual alternating local encode cost; run without concurrent load"]
    fn moved_body_cost() {
        use std::{hint::black_box,time::Instant};
        let codec=TransportWireCodec::default();
        for width in [0,32,256] {let events=events(width);
            for round in 0..4 {for reference in if round%2==0 {[true,false]}else{[false,true]} {
                let started=Instant::now();let iterations=100;
                for _ in 0..iterations {for event in &events {black_box(encode(&codec,black_box(event),reference).unwrap());}}
                println!("body_move width={width} round={round} reference={reference} ns_per_event={}",started.elapsed().as_nanos() as f64/(iterations*events.len()) as f64);
            }}
        }
    }
}

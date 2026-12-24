//! Zero-tree streaming MessagePack reader over a borrowed `&'a [u8]` slice.
//! Decodes primitive values, UTF-8 slices, map/array headers, and JSON values
//! directly without allocating intermediate `rmpv::ValueRef` containers.
//! Returns `None` on any unsupported/malformed marker so callers fall back
//! cleanly to the generic decoder.
use crate::protocol::Index;
use crate::transport::EndpointNumber;
use serde_json::{Map, Number, Value};

pub(super) struct MsgPackReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

use crate::protocol::{
    events::*,
    ids::{DeliverySuffix, EventIdPrefix, LeaseSealPrefix, PathToken, RequestKey, PROTOCOL_VERSION},
};
use crate::transport::{
    codec::DecodedEnvelope,
    models::{Endpoint, MessageFamily, TRANSPORT_VERSION},
};
use std::time::Duration;

fn read_request_key(r: &mut MsgPackReader<'_>) -> Option<RequestKey> {
    if r.read_map_len()? != 2 {
        return None;
    }
    let (mut session_id, mut gc_id) = (None, None);
    for _ in 0..2 {
        match r.read_str_bytes()? {
            b"session_id" if session_id.is_none() => session_id = Some(r.read_str()?),
            b"gc_id" if gc_id.is_none() => gc_id = Some(r.read_str()?),
            _ => return None,
        }
    }
    RequestKey::from_strs(session_id?, gc_id?).ok()
}

fn read_request_key_hinted(
    r: &mut MsgPackReader<'_>,
    shared: Option<&RequestKey>,
) -> Option<RequestKey> {
    if r.read_map_len()? != 2 {
        return None;
    }
    let (mut session_id, mut gc_id) = (None, None);
    for _ in 0..2 {
        match r.read_str_bytes()? {
            b"session_id" if session_id.is_none() => session_id = Some(r.read_str()?),
            b"gc_id" if gc_id.is_none() => gc_id = Some(r.read_str()?),
            _ => return None,
        }
    }
    let (s, g) = (session_id?, gc_id?);
    if let Some(shared) = shared {
        if shared.session_id() == s && shared.gc_id() == g {
            return Some(shared.clone());
        }
    }
    RequestKey::from_strs(s, g).ok()
}

fn read_endpoint(r: &mut MsgPackReader<'_>) -> Option<Endpoint> {
    if r.read_map_len()? != 7 {
        return None;
    }
    let (mut role, mut instance_id, mut boot_id, mut ip, mut port, mut ipc_path, mut dp_idx) =
        (None, None, None, None, None, None, None);
    for _ in 0..7 {
        match r.read_str_bytes()? {
            b"role" if role.is_none() => role = Some(r.read_str()?),
            b"instance_id" if instance_id.is_none() => instance_id = Some(r.read_str()?),
            b"boot_id" if boot_id.is_none() => boot_id = Some(r.read_str()?),
            b"ip" if ip.is_none() => ip = Some(r.read_str()?),
            b"port" if port.is_none() => port = Some(r.read_endpoint_number()?),
            b"ipc_path" if ipc_path.is_none() => ipc_path = Some(r.read_str()?),
            b"dp_idx" if dp_idx.is_none() => {
                dp_idx = Some(if r.read_nil() {
                    None
                } else {
                    Some(r.read_endpoint_number()?)
                });
            }
            _ => return None,
        }
    }
    Some(Endpoint {
        role: role?.to_owned(),
        instance_id: instance_id?.to_owned(),
        boot_id: boot_id?.to_owned(),
        ip: ip?.to_owned(),
        port: port?,
        ipc_path: ipc_path?.to_owned(),
        dp_idx: dp_idx?,
    })
}

fn read_path(r: &mut MsgPackReader<'_>) -> Option<Vec<PathToken>> {
    let len = r.read_array_len()?;
    let mut tokens = Vec::with_capacity(len.min(64));
    for _ in 0..len {
        if r.read_map_len()? != 4 {
            return None;
        }
        let (mut node_key, mut activation_id, mut yield_ordinal, mut event_id) =
            (None, None, None, None);
        for _ in 0..4 {
            match r.read_str_bytes()? {
                b"node_key" if node_key.is_none() => node_key = Some(r.read_str()?),
                b"activation_id" if activation_id.is_none() => activation_id = Some(r.read_str()?),
                b"yield_ordinal" if yield_ordinal.is_none() => yield_ordinal = Some(r.read_index()?),
                b"event_id" if event_id.is_none() => event_id = Some(r.read_str()?),
                _ => return None,
            }
        }
        tokens.push(PathToken::from_strs(node_key?, activation_id?, yield_ordinal?, event_id?).ok()?);
    }
    Some(tokens)
}

fn read_delivery_outcome(s: &[u8]) -> Option<DeliveryOutcome> {
    match s {
        b"SKIPPED" => Some(DeliveryOutcome::Skipped),
        b"UNREACHABLE" => Some(DeliveryOutcome::Unreachable),
        b"CANCELLED" => Some(DeliveryOutcome::Cancelled),
        b"FAILED" => Some(DeliveryOutcome::Failed),
        _ => None,
    }
}

fn read_lease_outcome(s: &[u8]) -> Option<LeaseOutcome> {
    match s {
        b"SUCCESS" => Some(LeaseOutcome::Success),
        b"SKIPPED" => Some(LeaseOutcome::Skipped),
        b"EMPTY" => Some(LeaseOutcome::Empty),
        b"UNREACHABLE" => Some(LeaseOutcome::Unreachable),
        b"CANCELLED" => Some(LeaseOutcome::Cancelled),
        b"FAILED" => Some(LeaseOutcome::Failed),
        _ => None,
    }
}

fn read_lease_membership(r: &mut MsgPackReader<'_>) -> Option<LeaseMembership> {
    if r.read_map_len()? != 6 {
        return None;
    }
    let (mut scope_id, mut occurrence_key, mut slot_id, mut lease_id, mut sink_node, mut target_slice) =
        (None, None, None, None, None, None);
    for _ in 0..6 {
        match r.read_str_bytes()? {
            b"scope_id" if scope_id.is_none() => scope_id = Some(r.read_str()?.to_owned()),
            b"occurrence_key" if occurrence_key.is_none() => {
                occurrence_key = Some(r.read_str()?.to_owned())
            }
            b"slot_id" if slot_id.is_none() => slot_id = Some(r.read_str()?.to_owned()),
            b"lease_id" if lease_id.is_none() => lease_id = Some(r.read_str()?.to_owned()),
            b"sink_node" if sink_node.is_none() => sink_node = Some(r.read_str()?.to_owned()),
            b"target_slice" if target_slice.is_none() => {
                let n = r.read_array_len()?;
                let mut slice = Vec::with_capacity(n.min(64));
                for _ in 0..n {
                    slice.push(r.read_str()?.to_owned());
                }
                target_slice = Some(slice);
            }
            _ => return None,
        }
    }
    Some(LeaseMembership {
        scope_id: scope_id?,
        occurrence_key: occurrence_key?,
        slot_id: slot_id?,
        lease_id: lease_id?,
        sink_node: sink_node?,
        target_slice: target_slice?,
    })
}

fn read_order_membership(r: &mut MsgPackReader<'_>) -> Option<OrderMembership> {
    if r.read_map_len()? != 8 {
        return None;
    }
    let (
        mut scope_id,
        mut slot_id,
        mut sink_node,
        mut target_slice,
        mut lane_id,
        mut order_event_id,
        mut predecessor_order_event_id,
        mut expected_groups,
    ) = (None, None, None, None, None, None, None, None);
    for _ in 0..8 {
        match r.read_str_bytes()? {
            b"scope_id" if scope_id.is_none() => scope_id = Some(r.read_str()?.to_owned()),
            b"slot_id" if slot_id.is_none() => slot_id = Some(r.read_str()?.to_owned()),
            b"sink_node" if sink_node.is_none() => sink_node = Some(r.read_str()?.to_owned()),
            b"target_slice" if target_slice.is_none() => {
                let n = r.read_array_len()?;
                let mut slice = Vec::with_capacity(n.min(64));
                for _ in 0..n {
                    slice.push(r.read_str()?.to_owned());
                }
                target_slice = Some(slice);
            }
            b"lane_id" if lane_id.is_none() => lane_id = Some(r.read_str()?.to_owned()),
            b"order_event_id" if order_event_id.is_none() => {
                order_event_id = Some(r.read_str()?.to_owned())
            }
            b"predecessor_order_event_id" if predecessor_order_event_id.is_none() => {
                predecessor_order_event_id = Some(r.read_opt_str()?.map(str::to_owned));
            }
            b"expected_groups" if expected_groups.is_none() => {
                let n = r.read_array_len()?;
                let mut groups = Vec::with_capacity(n.min(64));
                for _ in 0..n {
                    groups.push(r.read_str()?.to_owned());
                }
                expected_groups = Some(groups);
            }
            _ => return None,
        }
    }
    Some(OrderMembership {
        scope_id: scope_id?,
        slot_id: slot_id?,
        sink_node: sink_node?,
        target_slice: target_slice?,
        lane_id: lane_id?,
        order_event_id: order_event_id?,
        predecessor_order_event_id: predecessor_order_event_id?,
        expected_groups: expected_groups?,
    })
}

type InlineSuffixCache = Option<(String, String, String, String, DeliverySuffix)>;

fn read_compact_inline_settlement(
    r: &mut MsgPackReader<'_>,
    parent: &DataEvent,
    suffix_cache: &mut InlineSuffixCache,
) -> Option<DeliverySettlement> {
    let len = r.read_map_len()?;
    let mut request: Option<RequestKey> = None;
    let mut event_id: Option<String> = None;
    let mut delivery_id: Option<String> = None;
    let mut activation_id: Option<String> = None;
    let mut source_node: Option<String> = None;
    let mut target_node: Option<String> = None;
    let mut route_id: Option<String> = None;
    let mut group_id: Option<String> = None;
    let mut slot_id: Option<String> = None;
    let mut path: Option<Vec<PathToken>> = None;
    let mut outcome: Option<DeliveryOutcome> = None;
    let mut order_lane_id: Option<String> = None;
    let mut predecessor_delivery_id: Option<String> = None;
    let mut order_event_id: Option<Option<String>> = None;
    let mut broadcast_ordinal = Index::ZERO;
    let mut lease_id: Option<String> = None;
    let mut reason: Option<String> = None;
    let mut detail: Option<Map<String, Value>> = None;
    for _ in 0..len {
        match r.read_str_bytes()? {
            b"request" => request = Some(read_request_key(r)?),
            b"event_id" => event_id = Some(r.read_str()?.to_owned()),
            b"delivery_id" => delivery_id = Some(r.read_str()?.to_owned()),
            b"activation_id" => activation_id = Some(r.read_str()?.to_owned()),
            b"source_node" => source_node = Some(r.read_str()?.to_owned()),
            b"target_node" => target_node = Some(r.read_str()?.to_owned()),
            b"route_id" => route_id = Some(r.read_str()?.to_owned()),
            b"group_id" => group_id = Some(r.read_str()?.to_owned()),
            b"slot_id" => slot_id = Some(r.read_str()?.to_owned()),
            b"path" => path = Some(read_path(r)?),
            b"outcome" => outcome = Some(read_delivery_outcome(r.read_str_bytes()?)?),
            b"order_lane_id" => order_lane_id = Some(r.read_str()?.to_owned()),
            b"predecessor_delivery_id" => predecessor_delivery_id = r.read_opt_str()?.map(str::to_owned),
            b"order_event_id" => order_event_id = Some(r.read_opt_str()?.map(str::to_owned)),
            b"broadcast_ordinal" => broadcast_ordinal = r.read_index()?,
            b"lease_id" => lease_id = r.read_opt_str()?.map(str::to_owned),
            b"reason" => reason = r.read_opt_str()?.map(str::to_owned),
            b"detail" => detail = Some(r.read_json_map()?),
            _ => return None,
        }
    }
    let event = DeliverySettlement {
        request: request.unwrap_or_else(|| parent.request.clone()),
        event_id: event_id.unwrap_or_else(|| parent.event_id.clone()),
        delivery_id: delivery_id?,
        activation_id: activation_id.unwrap_or_else(|| parent.activation_id.clone()),
        source_node: source_node.unwrap_or_else(|| parent.source_node.clone()),
        target_node: target_node.unwrap_or_else(|| parent.target_node.clone()),
        route_id: route_id?,
        group_id: group_id?,
        slot_id: slot_id?,
        path: path.unwrap_or_else(|| parent.path.clone()),
        outcome: outcome?,
        order_lane_id: order_lane_id?,
        predecessor_delivery_id,
        order_event_id: order_event_id.unwrap_or_else(|| parent.order_event_id.clone()),
        broadcast_ordinal,
        lease_id,
        reason,
        detail: detail.unwrap_or_default(),
    };
    let suffix = if event.broadcast_ordinal == Index::ZERO {
        let hit = suffix_cache.as_ref().is_some_and(|(rt, tgt, grp, sl, _)| {
            rt == &event.route_id
                && tgt == &event.target_node
                && grp == &event.group_id
                && sl == &event.slot_id
        });
        if !hit {
            *suffix_cache = Some((
                event.route_id.clone(),
                event.target_node.clone(),
                event.group_id.clone(),
                event.slot_id.clone(),
                DeliverySuffix::new_zero(
                    &event.route_id,
                    &event.target_node,
                    &event.group_id,
                    &event.slot_id,
                ),
            ));
        }
        suffix_cache.as_ref().map(|(_, _, _, _, s)| s)
    } else {
        None
    };
    event
        .validate_with_verified_event_hinted(parent, suffix)
        .ok()?;
    Some(event)
}

fn read_lease_seal_body(
    r: &mut MsgPackReader<'_>,
    expect_versioned: bool,
    allow_unversioned: bool,
    shared_request: Option<&RequestKey>,
    seal_prefix: Option<&LeaseSealPrefix>,
) -> Option<LeaseSeal> {
    let len = r.read_map_len()?;
    let versioned = match len {
        11 if expect_versioned => true,
        9 if allow_unversioned => false,
        _ => return None,
    };
    let mut version_ok = !versioned;
    let mut type_ok = !versioned;
    let mut request = None;
    let mut seal_id = None;
    let mut scope_id = None;
    let mut occurrence_key = None;
    let mut slot_id = None;
    let mut lease_id = None;
    let mut child_ids = None;
    let mut outcome = None;
    let mut reason = None;
    for _ in 0..len {
        match r.read_str_bytes()? {
            b"message_type" if !type_ok => {
                if r.read_str_bytes()? != b"lease_seal" {
                    return None;
                }
                type_ok = true;
            }
            b"version" if !version_ok => {
                if r.read_str_bytes()? != PROTOCOL_VERSION.as_bytes() {
                    return None;
                }
                version_ok = true;
            }
            b"request" if request.is_none() => {
                request = Some(read_request_key_hinted(r, shared_request)?);
            }
            b"seal_id" if seal_id.is_none() => seal_id = Some(r.read_str()?.to_owned()),
            b"scope_id" if scope_id.is_none() => scope_id = Some(r.read_str()?.to_owned()),
            b"occurrence_key" if occurrence_key.is_none() => occurrence_key = Some(r.read_str()?.to_owned()),
            b"slot_id" if slot_id.is_none() => slot_id = Some(r.read_str()?.to_owned()),
            b"lease_id" if lease_id.is_none() => lease_id = Some(r.read_str()?.to_owned()),
            b"child_ids" if child_ids.is_none() => child_ids = Some(r.read_string_vec()?),
            b"outcome" if outcome.is_none() => outcome = Some(read_lease_outcome(r.read_str_bytes()?)?),
            b"reason" if reason.is_none() => reason = Some(r.read_opt_str()?.map(str::to_owned)),
            _ => return None,
        }
    }
    if !version_ok || !type_ok {
        return None;
    }
    let seal = LeaseSeal {
        request: request?,
        seal_id: seal_id?,
        scope_id: scope_id?,
        occurrence_key: occurrence_key?,
        slot_id: slot_id?,
        lease_id: lease_id?,
        child_ids: child_ids?,
        outcome: outcome?,
        reason: reason?,
    };
    let use_prefix = shared_request.is_some_and(|shared| shared == &seal.request);
    seal.validate_hinted(if use_prefix { seal_prefix } else { None })
        .ok()?;
    Some(seal)
}

fn read_inline_lease_seal(
    r: &mut MsgPackReader<'_>,
    shared_request: &RequestKey,
    seal_prefix: Option<&LeaseSealPrefix>,
) -> Option<LeaseSeal> {
    read_lease_seal_body(r, false, true, Some(shared_request), seal_prefix)
}

fn read_lease_event(r: &mut MsgPackReader<'_>) -> Option<Event> {
    let save = r.pos;
    let len = r.read_map_len()?;
    if len == 11 {
        r.pos = save;
        return read_lease_seal_body(r, true, false, None, None).map(Event::LeaseSeal);
    }
    if len != 5 {
        return None;
    }
    let mut version_ok = false;
    let mut type_ok = false;
    let mut request = None;
    let mut batch_id = None;
    let mut seals = None;
    for _ in 0..5 {
        match r.read_str_bytes()? {
            b"message_type" if !type_ok => {
                if r.read_str_bytes()? != b"lease_seal_batch" {
                    return None;
                }
                type_ok = true;
            }
            b"version" if !version_ok => {
                if r.read_str_bytes()? != PROTOCOL_VERSION.as_bytes() {
                    return None;
                }
                version_ok = true;
            }
            b"request" if request.is_none() => request = Some(read_request_key(r)?),
            b"batch_id" if batch_id.is_none() => batch_id = Some(r.read_str()?.to_owned()),
            b"seals" if seals.is_none() => {
                let n = r.read_array_len()?;
                if n == 0 {
                    return None;
                }
                let mut out = Vec::with_capacity(n.min(64));
                let shared_req = request.as_ref();
                let seal_prefix = if n > 1 {
                    shared_req.map(LeaseSealPrefix::new)
                } else {
                    None
                };
                for _ in 0..n {
                    out.push(read_lease_seal_body(
                        r,
                        true,
                        true,
                        shared_req,
                        seal_prefix.as_ref(),
                    )?);
                }
                seals = Some(out);
            }
            _ => return None,
        }
    }
    if !version_ok || !type_ok {
        return None;
    }
    let batch = LeaseSealBatch {
        request: request?,
        batch_id: batch_id?,
        seals: seals?,
    };
    batch.validate().ok()?;
    Some(Event::LeaseSealBatch(batch))
}

fn read_compact_data_event(
    r: &mut MsgPackReader<'_>,
    shared_request: &RequestKey,
    shared_source: Option<&str>,
    shared_target: Option<&str>,
    shared_activation: Option<&str>,
    shared_route: Option<&str>,
    shared_group: Option<&str>,
    shared_slot: Option<&str>,
    shared_lane: Option<&str>,
    shared_user_meta: Option<&EventFields>,
    shared_path_prefix: Option<&[PathToken]>,
    shared_routed_dp: Option<i64>,
    shared_event_prefix: Option<&EventIdPrefix>,
    shared_delivery_suffix: Option<&DeliverySuffix>,
    event_prefix_cache: &mut Option<(String, String, EventIdPrefix)>,
    delivery_suffix_cache: &mut InlineSuffixCache,
    inline_suffix_cache: &mut InlineSuffixCache,
) -> Option<DataEvent> {
    let len = r.read_map_len()?;
    let mut event_id = None;
    let mut delivery_id = None;
    let mut activation_id: Option<String> = None;
    let mut source_node: Option<String> = None;
    let mut target_node: Option<String> = None;
    let mut route_id: Option<String> = None;
    let mut group_id: Option<String> = None;
    let mut slot_id: Option<String> = None;
    let mut path = None;
    let mut tail_yield_ordinal: Option<Index> = None;
    let mut payload = None;
    let mut order_lane_id: Option<String> = None;
    let mut predecessor_delivery_id = None;
    let mut order_event_id = None;
    let mut broadcast_ordinal = Index::ZERO;
    let mut lease_id = None;
    let mut user_meta: Option<EventFields> = None;
    let mut fw_slice: Option<&[u8]> = None;
    let mut fw_inline_last = false;

    for idx in 0..len {
        match r.read_str_bytes()? {
            b"event_id" if event_id.is_none() => event_id = Some(r.read_str()?.to_owned()),
            b"delivery_id" if delivery_id.is_none() => delivery_id = Some(r.read_str()?.to_owned()),
            b"activation_id" if activation_id.is_none() => activation_id = Some(r.read_str()?.to_owned()),
            b"source_node" if source_node.is_none() => source_node = Some(r.read_str()?.to_owned()),
            b"target_node" if target_node.is_none() => target_node = Some(r.read_str()?.to_owned()),
            b"route_id" if route_id.is_none() => route_id = Some(r.read_str()?.to_owned()),
            b"group_id" if group_id.is_none() => group_id = Some(r.read_str()?.to_owned()),
            b"slot_id" if slot_id.is_none() => slot_id = Some(r.read_str()?.to_owned()),
            b"path" if path.is_none() => path = Some(read_path(r)?),
            b"tail_yield_ordinal" if tail_yield_ordinal.is_none() => {
                tail_yield_ordinal = Some(r.read_index()?);
            }
            b"payload" if payload.is_none() => payload = Some(EventFields::from(r.read_json_map()?)),
            b"order_lane_id" if order_lane_id.is_none() => order_lane_id = Some(r.read_str()?.to_owned()),
            b"predecessor_delivery_id" if predecessor_delivery_id.is_none() => {
                predecessor_delivery_id = r.read_opt_str()?.map(str::to_owned);
            }
            b"order_event_id" if order_event_id.is_none() => {
                order_event_id = r.read_opt_str()?.map(str::to_owned);
            }
            b"broadcast_ordinal" => broadcast_ordinal = r.read_index()?,
            b"lease_id" if lease_id.is_none() => lease_id = r.read_opt_str()?.map(str::to_owned),
            b"user_meta" if user_meta.is_none() => user_meta = Some(EventFields::from(r.read_json_map()?)),
            b"framework_meta" if fw_slice.is_none() => {
                if idx + 1 == len {
                    fw_inline_last = true;
                    break;
                }
                fw_slice = Some(r.skip_value_slice()?);
            }
            _ => return None,
        }
    }
    let use_event_prefix = activation_id.is_none() && source_node.is_none();
    let use_delivery_suffix = route_id.is_none()
        && target_node.is_none()
        && group_id.is_none()
        && slot_id.is_none();
    let event_id = event_id?;
    let activation_id = activation_id.or_else(|| shared_activation.map(str::to_owned))?;
    let source_node = source_node.or_else(|| shared_source.map(str::to_owned))?;
    let path = if shared_path_prefix.is_some() || tail_yield_ordinal.is_some() {
        let prefix = shared_path_prefix.unwrap_or(&[]);
        let suffix = path.unwrap_or_default();
        let mut full = Vec::with_capacity(
            prefix.len() + suffix.len() + usize::from(tail_yield_ordinal.is_some()),
        );
        full.extend_from_slice(prefix);
        full.extend(suffix);
        if let Some(ord) = tail_yield_ordinal {
            full.push(PathToken::from_strs(&source_node, &activation_id, ord, &event_id).ok()?);
        }
        full
    } else {
        path?
    };
    let mut event = DataEvent {
        request: shared_request.clone(),
        event_id,
        delivery_id: delivery_id?,
        activation_id,
        source_node,
        target_node: target_node.or_else(|| shared_target.map(str::to_owned))?,
        route_id: route_id.or_else(|| shared_route.map(str::to_owned))?,
        group_id: group_id.or_else(|| shared_group.map(str::to_owned))?,
        slot_id: slot_id.or_else(|| shared_slot.map(str::to_owned))?,
        path,
        payload: payload?,
        order_lane_id: order_lane_id.or_else(|| shared_lane.map(str::to_owned))?,
        predecessor_delivery_id,
        order_event_id,
        broadcast_ordinal,
        lease_id,
        user_meta: user_meta.or_else(|| shared_user_meta.cloned())?,
        framework_meta: Map::new(),
        inline_settlements: Vec::new(),
        inline_lease_seals: Vec::new(),
        inline_lease_memberships: Vec::new(),
        inline_order_memberships: Vec::new(),
        inline_work_batch: None,
    };
    let effective_event_prefix = if use_event_prefix {
        shared_event_prefix
    } else {
        let hit = event_prefix_cache
            .as_ref()
            .is_some_and(|(act, src, _)| act == &event.activation_id && src == &event.source_node);
        if !hit {
            *event_prefix_cache = Some((
                event.activation_id.clone(),
                event.source_node.clone(),
                EventIdPrefix::new(&event.activation_id, &event.source_node),
            ));
        }
        event_prefix_cache.as_ref().map(|(_, _, p)| p)
    };
    let effective_delivery_suffix = if use_delivery_suffix {
        shared_delivery_suffix
    } else if event.broadcast_ordinal == Index::ZERO {
        let hit = delivery_suffix_cache.as_ref().is_some_and(|(rt, tgt, grp, sl, _)| {
            rt == &event.route_id
                && tgt == &event.target_node
                && grp == &event.group_id
                && sl == &event.slot_id
        });
        if !hit {
            *delivery_suffix_cache = Some((
                event.route_id.clone(),
                event.target_node.clone(),
                event.group_id.clone(),
                event.slot_id.clone(),
                DeliverySuffix::new_zero(
                    &event.route_id,
                    &event.target_node,
                    &event.group_id,
                    &event.slot_id,
                ),
            ));
        }
        delivery_suffix_cache.as_ref().map(|(_, _, _, _, s)| s)
    } else {
        None
    };
    event
        .validate_without_inlines_hinted(
            effective_event_prefix,
            effective_delivery_suffix,
        )
        .ok()?;
    if fw_inline_last {
        read_compact_framework_meta_body(r, &mut event, inline_suffix_cache)?;
    } else if let Some(slice) = fw_slice {
        let mut fr = MsgPackReader::new(slice);
        read_compact_framework_meta_body(&mut fr, &mut event, inline_suffix_cache)?;
        if !fr.is_empty() {
            return None;
        }
    }
    if let Some(dp) = shared_routed_dp {
        event
            .framework_meta
            .insert(ROUTED_DP_INDEX.into(), Value::Number(dp.into()));
    }
    Some(event)
}

fn read_compact_framework_meta_body(
    fr: &mut MsgPackReader<'_>,
    event: &mut DataEvent,
    inline_suffix_cache: &mut InlineSuffixCache,
) -> Option<()> {
    let fw_len = fr.read_map_len()?;
    let mut map: Option<Map<String, Value>> = None;
    let mut seen_settlements = false;
    let mut seen_seals = false;
    let mut seen_lease_memberships = false;
    let mut seen_order_memberships = false;
    let mut seen_work_batch = false;
    for _ in 0..fw_len {
        let key_bytes = fr.read_str_bytes()?;
        match key_bytes {
            b"inline_settlements_c" if !seen_settlements => {
                seen_settlements = true;
                let n = fr.read_array_len()?;
                event.inline_settlements.reserve(n.min(64));
                for _ in 0..n {
                    event.inline_settlements.push(read_compact_inline_settlement(
                        fr,
                        event,
                        inline_suffix_cache,
                    )?);
                }
            }
            b"inline_lease_seals" if !seen_seals => {
                seen_seals = true;
                let n = fr.read_array_len()?;
                event.inline_lease_seals.reserve(n.min(64));
                let seal_prefix = (n > 1).then(|| LeaseSealPrefix::new(&event.request));
                for _ in 0..n {
                    event.inline_lease_seals.push(read_inline_lease_seal(
                        fr,
                        &event.request,
                        seal_prefix.as_ref(),
                    )?);
                }
            }
            b"lease_memberships" if !seen_lease_memberships => {
                seen_lease_memberships = true;
                let n = fr.read_array_len()?;
                event.inline_lease_memberships.reserve(n.min(64));
                for _ in 0..n {
                    event
                        .inline_lease_memberships
                        .push(read_lease_membership(fr)?);
                }
            }
            b"order_memberships" if !seen_order_memberships => {
                seen_order_memberships = true;
                let n = fr.read_array_len()?;
                event.inline_order_memberships.reserve(n.min(64));
                for _ in 0..n {
                    event
                        .inline_order_memberships
                        .push(read_order_membership(fr)?);
                }
            }
            b"inline_work_batch" if !seen_work_batch => {
                seen_work_batch = true;
                event.inline_work_batch =
                    Some(read_inline_work_batch(fr, Some(&event.request))?);
            }
            b"inline_settlements" => return None,
            _ => {
                let key = std::str::from_utf8(key_bytes).ok()?;
                let val = fr.read_json_value()?;
                if map
                    .get_or_insert_with(|| Map::with_capacity(fw_len.min(16)))
                    .insert(key.to_owned(), val)
                    .is_some()
                {
                    return None;
                }
            }
        }
    }
    if let Some(map) = map {
        event.framework_meta = map;
    }
    Some(())
}

fn read_compact_data_event_batch(r: &mut MsgPackReader<'_>) -> Option<Event> {
    let len = r.read_map_len()?;
    if len == 20 {
        return read_single_data_event(r).map(Event::DataEvent);
    }
    if !(6..=16).contains(&len) {
        return None;
    }
    let mut version_ok = false;
    let mut type_ok = false;
    let mut request: Option<RequestKey> = None;
    let mut batch_id: Option<String> = None;
    let mut compact = false;
    let mut shared_source: Option<&str> = None;
    let mut shared_target: Option<&str> = None;
    let mut shared_activation: Option<&str> = None;
    let mut shared_route: Option<&str> = None;
    let mut shared_group: Option<&str> = None;
    let mut shared_slot: Option<&str> = None;
    let mut shared_lane: Option<&str> = None;
    let mut shared_user_meta: Option<EventFields> = None;
    let mut shared_path_prefix: Option<Vec<PathToken>> = None;
    let mut shared_routed_dp: Option<i64> = None;
    let mut events: Option<Vec<DataEvent>> = None;
    let mut events_slice: Option<&[u8]> = None;

    for _ in 0..len {
        match r.read_str_bytes()? {
            b"message_type" if !type_ok => {
                if r.read_str_bytes()? != b"data_event_batch" {
                    return None;
                }
                type_ok = true;
            }
            b"version" if !version_ok => {
                if r.read_str_bytes()? != PROTOCOL_VERSION.as_bytes() {
                    return None;
                }
                version_ok = true;
            }
            b"request" if request.is_none() => request = Some(read_request_key(r)?),
            b"batch_id" if batch_id.is_none() => batch_id = Some(r.read_str()?.to_owned()),
            b"compact" => compact = r.read_bool()?,
            b"shared_source_node" if shared_source.is_none() => shared_source = Some(r.read_str()?),
            b"shared_target_node" if shared_target.is_none() => shared_target = Some(r.read_str()?),
            b"shared_activation_id" if shared_activation.is_none() => shared_activation = Some(r.read_str()?),
            b"shared_route_id" if shared_route.is_none() => shared_route = Some(r.read_str()?),
            b"shared_group_id" if shared_group.is_none() => shared_group = Some(r.read_str()?),
            b"shared_slot_id" if shared_slot.is_none() => shared_slot = Some(r.read_str()?),
            b"shared_order_lane_id" if shared_lane.is_none() => shared_lane = Some(r.read_str()?),
            b"shared_user_meta" if shared_user_meta.is_none() => shared_user_meta = Some(EventFields::from(r.read_json_map()?)),
            b"shared_path_prefix" if shared_path_prefix.is_none() => {
                shared_path_prefix = Some(read_path(r)?);
            }
            b"shared_routed_dp" if shared_routed_dp.is_none() => {
                shared_routed_dp = Some(i64::try_from(r.read_u64()?).ok()?);
            }
            b"events" if events.is_none() && events_slice.is_none() => {
                if compact && request.is_some() {
                    let req_ref = request.as_ref().unwrap();
                    let n = r.read_array_len()?;
                    if n == 0 {
                        return None;
                    }
                    let event_prefix = shared_activation
                        .zip(shared_source)
                        .map(|(act, src)| EventIdPrefix::new(act, src));
                    let delivery_suffix = match (shared_route, shared_target, shared_group, shared_slot) {
                        (Some(rt), Some(tgt), Some(grp), Some(sl)) => {
                            Some(DeliverySuffix::new_zero(rt, tgt, grp, sl))
                        }
                        _ => None,
                    };
                    let mut inline_suffix_cache: InlineSuffixCache = None;
                    let mut event_prefix_cache: Option<(String, String, EventIdPrefix)> = None;
                    let mut delivery_suffix_cache: InlineSuffixCache = None;
                    let mut out = Vec::with_capacity(n.min(256));
                    for _ in 0..n {
                        out.push(read_compact_data_event(
                            r,
                            req_ref,
                            shared_source,
                            shared_target,
                            shared_activation,
                            shared_route,
                            shared_group,
                            shared_slot,
                            shared_lane,
                            shared_user_meta.as_ref(),
                            shared_path_prefix.as_deref(),
                            shared_routed_dp,
                            event_prefix.as_ref(),
                            delivery_suffix.as_ref(),
                            &mut event_prefix_cache,
                            &mut delivery_suffix_cache,
                            &mut inline_suffix_cache,
                        )?);
                    }
                    events = Some(out);
                } else {
                    events_slice = Some(r.skip_value_slice()?);
                }
            }
            _ => return None,
        }
    }
    if !version_ok || !type_ok || !compact {
        return None;
    }
    let request = request?;
    let batch_id = batch_id?;
    if batch_id.is_empty() {
        return None;
    }
    let events = match (events, events_slice) {
        (Some(evs), None) => evs,
        (None, Some(slice)) => {
            let mut er = MsgPackReader::new(slice);
            let n = er.read_array_len()?;
            if n == 0 {
                return None;
            }
            let event_prefix = shared_activation
                .zip(shared_source)
                .map(|(act, src)| EventIdPrefix::new(act, src));
            let delivery_suffix = match (shared_route, shared_target, shared_group, shared_slot) {
                (Some(rt), Some(tgt), Some(grp), Some(sl)) => {
                    Some(DeliverySuffix::new_zero(rt, tgt, grp, sl))
                }
                _ => None,
            };
            let mut inline_suffix_cache: InlineSuffixCache = None;
            let mut event_prefix_cache: Option<(String, String, EventIdPrefix)> = None;
            let mut delivery_suffix_cache: InlineSuffixCache = None;
            let mut out = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                out.push(read_compact_data_event(
                    &mut er,
                    &request,
                    shared_source,
                    shared_target,
                    shared_activation,
                    shared_route,
                    shared_group,
                    shared_slot,
                    shared_lane,
                    shared_user_meta.as_ref(),
                    shared_path_prefix.as_deref(),
                    shared_routed_dp,
                    event_prefix.as_ref(),
                    delivery_suffix.as_ref(),
                    &mut event_prefix_cache,
                    &mut delivery_suffix_cache,
                    &mut inline_suffix_cache,
                )?);
            }
            if !er.is_empty() {
                return None;
            }
            out
        }
        _ => return None,
    };
    Some(Event::DataEventBatch(DataEventBatch {
        request,
        batch_id,
        events,
    }))
}

fn read_single_data_event(r: &mut MsgPackReader<'_>) -> Option<DataEvent> {
    let mut version_ok = false;
    let mut type_ok = false;
    let mut request = None;
    let mut event_id = None;
    let mut delivery_id = None;
    let mut activation_id = None;
    let mut source_node = None;
    let mut target_node = None;
    let mut route_id = None;
    let mut group_id = None;
    let mut slot_id = None;
    let mut path = None;
    let mut payload = None;
    let mut order_lane_id = None;
    let mut predecessor_delivery_id = None;
    let mut order_event_id = None;
    let mut broadcast_ordinal = None;
    let mut lease_id = None;
    let mut user_meta = None;
    let mut fw_slice: Option<&[u8]> = None;
    for _ in 0..20 {
        match r.read_str_bytes()? {
            b"message_type" if !type_ok => {
                if r.read_str_bytes()? != b"data_event" {
                    return None;
                }
                type_ok = true;
            }
            b"version" if !version_ok => {
                if r.read_str_bytes()? != PROTOCOL_VERSION.as_bytes() {
                    return None;
                }
                version_ok = true;
            }
            b"request" if request.is_none() => request = Some(read_request_key(r)?),
            b"event_id" if event_id.is_none() => event_id = Some(r.read_str()?.to_owned()),
            b"delivery_id" if delivery_id.is_none() => delivery_id = Some(r.read_str()?.to_owned()),
            b"activation_id" if activation_id.is_none() => activation_id = Some(r.read_str()?.to_owned()),
            b"source_node" if source_node.is_none() => source_node = Some(r.read_str()?.to_owned()),
            b"target_node" if target_node.is_none() => target_node = Some(r.read_str()?.to_owned()),
            b"route_id" if route_id.is_none() => route_id = Some(r.read_str()?.to_owned()),
            b"group_id" if group_id.is_none() => group_id = Some(r.read_str()?.to_owned()),
            b"slot_id" if slot_id.is_none() => slot_id = Some(r.read_str()?.to_owned()),
            b"path" if path.is_none() => path = Some(read_path(r)?),
            b"payload" if payload.is_none() => payload = Some(EventFields::from(r.read_json_map()?)),
            b"order_lane_id" if order_lane_id.is_none() => order_lane_id = Some(r.read_str()?.to_owned()),
            b"predecessor_delivery_id" if predecessor_delivery_id.is_none() => {
                predecessor_delivery_id = Some(r.read_opt_str()?.map(str::to_owned));
            }
            b"order_event_id" if order_event_id.is_none() => {
                order_event_id = Some(r.read_opt_str()?.map(str::to_owned));
            }
            b"broadcast_ordinal" if broadcast_ordinal.is_none() => {
                broadcast_ordinal = Some(r.read_index()?);
            }
            b"lease_id" if lease_id.is_none() => {
                lease_id = Some(r.read_opt_str()?.map(str::to_owned));
            }
            b"user_meta" if user_meta.is_none() => user_meta = Some(r.read_json_map()?),
            b"framework_meta" if fw_slice.is_none() => fw_slice = Some(r.skip_value_slice()?),
            _ => return None,
        }
    }
    if !version_ok || !type_ok {
        return None;
    }
    let mut event = DataEvent {
        request: request?,
        event_id: event_id?,
        delivery_id: delivery_id?,
        activation_id: activation_id?,
        source_node: source_node?,
        target_node: target_node?,
        route_id: route_id?,
        group_id: group_id?,
        slot_id: slot_id?,
        path: path?,
        payload: payload?,
        order_lane_id: order_lane_id?,
        predecessor_delivery_id: predecessor_delivery_id?,
        order_event_id: order_event_id?,
        broadcast_ordinal: broadcast_ordinal?,
        lease_id: lease_id?,
        user_meta: EventFields::from(user_meta?),
        framework_meta: Map::new(),
        inline_settlements: Vec::new(),
        inline_lease_seals: Vec::new(),
        inline_lease_memberships: Vec::new(),
        inline_order_memberships: Vec::new(),
        inline_work_batch: None,
    };
    event.validate_without_inlines().ok()?;
    let mut fr = MsgPackReader::new(fw_slice?);
    let fw_len = fr.read_map_len()?;
    let mut map: Option<Map<String, Value>> = None;
    let mut seen_seals = false;
    let mut seen_lease_memberships = false;
    let mut seen_order_memberships = false;
    let mut seen_work_batch = false;
    for _ in 0..fw_len {
        let key = fr.read_str()?;
        match key {
            "inline_settlements" | "inline_settlements_c" => return None,
            "inline_lease_seals" if !seen_seals => {
                seen_seals = true;
                let n = fr.read_array_len()?;
                event.inline_lease_seals.reserve(n.min(64));
                let seal_prefix = (n > 1).then(|| LeaseSealPrefix::new(&event.request));
                for _ in 0..n {
                    event.inline_lease_seals.push(read_inline_lease_seal(
                        &mut fr,
                        &event.request,
                        seal_prefix.as_ref(),
                    )?);
                }
            }
            "lease_memberships" if !seen_lease_memberships => {
                seen_lease_memberships = true;
                let n = fr.read_array_len()?;
                event.inline_lease_memberships.reserve(n.min(64));
                for _ in 0..n {
                    event
                        .inline_lease_memberships
                        .push(read_lease_membership(&mut fr)?);
                }
            }
            "order_memberships" if !seen_order_memberships => {
                seen_order_memberships = true;
                let n = fr.read_array_len()?;
                event.inline_order_memberships.reserve(n.min(64));
                for _ in 0..n {
                    event
                        .inline_order_memberships
                        .push(read_order_membership(&mut fr)?);
                }
            }
            "inline_work_batch" if !seen_work_batch => {
                seen_work_batch = true;
                event.inline_work_batch =
                    Some(read_inline_work_batch(&mut fr, Some(&event.request))?);
            }
            _ => {
                let val = fr.read_json_value()?;
                if map
                    .get_or_insert_with(|| Map::with_capacity(fw_len.min(16)))
                    .insert(key.to_owned(), val)
                    .is_some()
                {
                    return None;
                }
            }
        }
    }
    if !fr.is_empty() {
        return None;
    }
    if let Some(map) = map {
        event.framework_meta = map;
    }
    Some(event)
}

fn read_terminal_status(r: &mut MsgPackReader<'_>) -> Option<Option<TerminalStatus>> {
    if r.read_nil() {
        return Some(None);
    }
    match r.read_str_bytes()? {
        b"SUCCEEDED" => Some(Some(TerminalStatus::Succeeded)),
        b"FAILED" => Some(Some(TerminalStatus::Failed)),
        b"CANCELLED" => Some(Some(TerminalStatus::Cancelled)),
        _ => None,
    }
}

fn read_work_batch(r: &mut MsgPackReader<'_>) -> Option<Event> {
    if r.read_map_len()? != 8 {
        return None;
    }
    let mut version_ok = false;
    let mut type_ok = false;
    let mut request = None;
    let mut message_id = None;
    let mut opened = None;
    let mut closed = None;
    let mut terminal_status = None;
    let mut reason = None;
    for _ in 0..8 {
        match r.read_str_bytes()? {
            b"message_type" if !type_ok => {
                if r.read_str_bytes()? != b"work_batch" {
                    return None;
                }
                type_ok = true;
            }
            b"version" if !version_ok => {
                if r.read_str_bytes()? != PROTOCOL_VERSION.as_bytes() {
                    return None;
                }
                version_ok = true;
            }
            b"request" if request.is_none() => request = Some(read_request_key(r)?),
            b"message_id" if message_id.is_none() => message_id = Some(r.read_str()?.to_owned()),
            b"opened" if opened.is_none() => opened = Some(r.read_string_vec()?),
            b"closed" if closed.is_none() => closed = Some(r.read_string_vec()?),
            b"terminal_status" if terminal_status.is_none() => {
                terminal_status = Some(read_terminal_status(r)?);
            }
            b"reason" if reason.is_none() => reason = Some(r.read_str()?.to_owned()),
            _ => return None,
        }
    }
    if !version_ok || !type_ok {
        return None;
    }
    let batch = WorkBatch {
        request: request?,
        message_id: message_id?,
        opened: opened?,
        closed: closed?,
        terminal_status: terminal_status?,
        reason: reason?,
    };
    batch.validate().ok()?;
    Some(Event::WorkBatch(batch))
}

fn read_inline_work_batch(
    r: &mut MsgPackReader<'_>,
    shared_request: Option<&RequestKey>,
) -> Option<WorkBatch> {
    if r.read_map_len()? != 6 {
        return None;
    }
    let mut request = None;
    let mut message_id = None;
    let mut opened = None;
    let mut closed = None;
    let mut terminal_status = None;
    let mut reason = None;
    for _ in 0..6 {
        match r.read_str_bytes()? {
            b"request" if request.is_none() => {
                request = Some(read_request_key_hinted(r, shared_request)?);
            }
            b"message_id" if message_id.is_none() => message_id = Some(r.read_str()?.to_owned()),
            b"opened" if opened.is_none() => opened = Some(r.read_string_vec()?),
            b"closed" if closed.is_none() => closed = Some(r.read_string_vec()?),
            b"terminal_status" if terminal_status.is_none() => {
                terminal_status = Some(read_terminal_status(r)?);
            }
            b"reason" if reason.is_none() => reason = Some(r.read_str()?.to_owned()),
            _ => return None,
        }
    }
    let batch = WorkBatch {
        request: request?,
        message_id: message_id?,
        opened: opened?,
        closed: closed?,
        terminal_status: terminal_status?,
        reason: reason?,
    };
    batch.validate().ok()?;
    Some(batch)
}

fn read_result_envelope(r: &mut MsgPackReader<'_>) -> Option<Event> {
    if r.read_map_len()? != 10 {
        return None;
    }
    let mut version_ok = false;
    let mut type_ok = false;
    let mut request = None;
    let mut result_id = None;
    let mut sequence = None;
    let mut kind = None;
    let mut data = None;
    let mut success = None;
    let mut terminal_status = None;
    let mut error = None;
    for _ in 0..10 {
        match r.read_str_bytes()? {
            b"message_type" if !type_ok => {
                if r.read_str_bytes()? != b"result_envelope" {
                    return None;
                }
                type_ok = true;
            }
            b"version" if !version_ok => {
                if r.read_str_bytes()? != PROTOCOL_VERSION.as_bytes() {
                    return None;
                }
                version_ok = true;
            }
            b"request" if request.is_none() => request = Some(read_request_key(r)?),
            b"result_id" if result_id.is_none() => result_id = Some(r.read_str()?.to_owned()),
            b"sequence" if sequence.is_none() => sequence = Some(r.read_index()?),
            b"kind" if kind.is_none() => {
                kind = Some(match r.read_str_bytes()? {
                    b"wait" => ResultKind::Wait,
                    b"finish" => ResultKind::BusinessFinish,
                    b"error" => ResultKind::Error,
                    b"system_finish" => ResultKind::SystemFinish,
                    _ => return None,
                });
            }
            b"data" if data.is_none() => data = Some(std::sync::Arc::new(r.read_json_map()?)),
            b"success" if success.is_none() => success = Some(r.read_opt_bool()?),
            b"terminal_status" if terminal_status.is_none() => {
                terminal_status = Some(read_terminal_status(r)?);
            }
            b"error" if error.is_none() => error = Some(r.read_opt_str()?.map(str::to_owned)),
            _ => return None,
        }
    }
    if !version_ok || !type_ok {
        return None;
    }
    let env = ResultEnvelope {
        request: request?,
        result_id: result_id?,
        sequence: sequence?,
        kind: kind?,
        data: data?,
        success: success?,
        terminal_status: terminal_status?,
        error: error?,
    };
    env.validate().ok()?;
    Some(Event::ResultEnvelope(env))
}

fn read_delivery_settlement(r: &mut MsgPackReader<'_>) -> Option<Event> {
    let len = r.read_map_len()?;
    if len != 20 {
        return None;
    }
    let mut version_ok = false;
    let mut type_ok = false;
    let mut request = None;
    let mut event_id = None;
    let mut delivery_id = None;
    let mut activation_id = None;
    let mut source_node = None;
    let mut target_node = None;
    let mut route_id = None;
    let mut group_id = None;
    let mut slot_id = None;
    let mut path = None;
    let mut outcome = None;
    let mut order_lane_id = None;
    let mut predecessor_delivery_id = None;
    let mut order_event_id = None;
    let mut broadcast_ordinal = None;
    let mut lease_id = None;
    let mut reason = None;
    let mut detail = None;
    for _ in 0..len {
        match r.read_str_bytes()? {
            b"message_type" if !type_ok => {
                if r.read_str_bytes()? != b"delivery_settlement" {
                    return None;
                }
                type_ok = true;
            }
            b"version" if !version_ok => {
                if r.read_str_bytes()? != PROTOCOL_VERSION.as_bytes() {
                    return None;
                }
                version_ok = true;
            }
            b"request" if request.is_none() => request = Some(read_request_key(r)?),
            b"event_id" if event_id.is_none() => event_id = Some(r.read_str()?.to_owned()),
            b"delivery_id" if delivery_id.is_none() => delivery_id = Some(r.read_str()?.to_owned()),
            b"activation_id" if activation_id.is_none() => activation_id = Some(r.read_str()?.to_owned()),
            b"source_node" if source_node.is_none() => source_node = Some(r.read_str()?.to_owned()),
            b"target_node" if target_node.is_none() => target_node = Some(r.read_str()?.to_owned()),
            b"route_id" if route_id.is_none() => route_id = Some(r.read_str()?.to_owned()),
            b"group_id" if group_id.is_none() => group_id = Some(r.read_str()?.to_owned()),
            b"slot_id" if slot_id.is_none() => slot_id = Some(r.read_str()?.to_owned()),
            b"path" if path.is_none() => path = Some(read_path(r)?),
            b"outcome" if outcome.is_none() => outcome = Some(read_delivery_outcome(r.read_str_bytes()?)?),
            b"order_lane_id" if order_lane_id.is_none() => order_lane_id = Some(r.read_str()?.to_owned()),
            b"predecessor_delivery_id" if predecessor_delivery_id.is_none() => {
                predecessor_delivery_id = Some(r.read_opt_str()?.map(str::to_owned));
            }
            b"order_event_id" if order_event_id.is_none() => {
                order_event_id = Some(r.read_opt_str()?.map(str::to_owned));
            }
            b"broadcast_ordinal" if broadcast_ordinal.is_none() => {
                broadcast_ordinal = Some(r.read_index()?);
            }
            b"lease_id" if lease_id.is_none() => {
                lease_id = Some(r.read_opt_str()?.map(str::to_owned));
            }
            b"reason" if reason.is_none() => reason = Some(r.read_opt_str()?.map(str::to_owned)),
            b"detail" if detail.is_none() => detail = Some(r.read_json_map()?),
            _ => return None,
        }
    }
    if !version_ok || !type_ok {
        return None;
    }
    let event = DeliverySettlement {
        request: request?,
        event_id: event_id?,
        delivery_id: delivery_id?,
        activation_id: activation_id?,
        source_node: source_node?,
        target_node: target_node?,
        route_id: route_id?,
        group_id: group_id?,
        slot_id: slot_id?,
        path: path?,
        outcome: outcome?,
        order_lane_id: order_lane_id?,
        predecessor_delivery_id: predecessor_delivery_id?,
        order_event_id: order_event_id?,
        broadcast_ordinal: broadcast_ordinal?,
        lease_id: lease_id?,
        reason: reason?,
        detail: detail?,
    };
    event.validate().ok()?;
    Some(Event::DeliverySettlement(event))
}

/// Zero-tree streaming fast path for all native control-flow routes
/// (`/_omni_flow_`, `/_control_flow_settlement_`, `/_control_flow_lease_`,
/// `/_control_flow_work_`, `/_graph_call_callback_`).
pub(super) fn try_decode_streaming_data_batch(
    bytes: &[u8],
    local_boot_id: &str,
) -> Option<super::direct_decode::DirectRpcFrame> {
    let mut r = MsgPackReader::new(bytes);
    let root_len = r.read_map_len()?;
    let mut expected_family: Option<MessageFamily> = None;
    let mut seen_path = false;
    let mut envelope: Option<DecodedEnvelope> = None;
    let mut data_slice: Option<&[u8]> = None;
    let mut progress_token: Option<&str> = None;
    let mut observer_timeout_ms: Option<f64> = None;

    for _ in 0..root_len {
        match r.read_str_bytes()? {
            b"__path__" if !seen_path => {
                seen_path = true;
                expected_family = Some(match r.read_str_bytes()? {
                    b"/_omni_flow_" => MessageFamily::Data,
                    b"/_control_flow_settlement_" => MessageFamily::Settlement,
                    b"/_control_flow_work_" => MessageFamily::Work,
                    b"/_graph_call_callback_" => MessageFamily::Result,
                    b"/_control_flow_lease_" => MessageFamily::Lease,
                    _ => return None,
                });
            }
            b"data" if envelope.is_none() && data_slice.is_none() => {
                if let Some(fam) = expected_family {
                    envelope = Some(read_streaming_envelope(&mut r, fam, local_boot_id)?);
                } else {
                    data_slice = Some(r.skip_value_slice()?);
                }
            }
            b"__rpc_progress_v1__" if progress_token.is_none() => {
                progress_token = Some(r.read_str()?);
            }
            b"__observer_timeout_ms__" if observer_timeout_ms.is_none() => {
                observer_timeout_ms = Some(r.read_f64()?);
            }
            b"__ts__" | b"__timeout_ms__" => {
                r.skip_value_slice()?;
            }
            _ => return None,
        }
    }
    if !r.is_empty() {
        return None;
    }
    let expected_family = expected_family?;
    let progress = match (progress_token, observer_timeout_ms) {
        (Some(token), Some(ms)) if ms.is_finite() && ms > 0.0 => {
            let interval = crate::support::deadline::duration_from_seconds(ms / 3000.0).ok()?;
            Some((token.to_owned(), interval.max(Duration::from_millis(1))))
        }
        _ => None,
    };
    let envelope = match (envelope, data_slice) {
        (Some(env), None) => env,
        (None, Some(slice)) => {
            let mut dr = MsgPackReader::new(slice);
            let env = read_streaming_envelope(&mut dr, expected_family, local_boot_id)?;
            if !dr.is_empty() {
                return None;
            }
            env
        }
        _ => return None,
    };
    Some(super::direct_decode::DirectRpcFrame { progress, envelope })
}

fn read_streaming_envelope(
    r: &mut MsgPackReader<'_>,
    expected_family: MessageFamily,
    local_boot_id: &str,
) -> Option<DecodedEnvelope> {
    let len = r.read_map_len()?;
    if !(10..=12).contains(&len) {
        return None;
    }
    let mut transport_ok = false;
    let mut protocol_ok = false;
    let mut caps_ok = false;
    let mut family_ok = false;
    let mut graph_id = None;
    let mut graph_call = None;
    let mut target_node = None;
    let mut sender_boot_id = None;
    let mut target_boot_ok = false;
    let mut origin = None;
    let mut message = None;
    let mut work_id = None;

    for _ in 0..len {
        match r.read_str_bytes()? {
            b"transport_version" if !transport_ok => {
                if r.read_str_bytes()? != TRANSPORT_VERSION.as_bytes() {
                    return None;
                }
                transport_ok = true;
            }
            b"protocol_version" if !protocol_ok => {
                if r.read_str_bytes()? != PROTOCOL_VERSION.as_bytes() {
                    return None;
                }
                protocol_ok = true;
            }
            b"capabilities" if !caps_ok => {
                let n = r.read_array_len()?;
                let mut has_v1 = false;
                for _ in 0..n {
                    if r.read_str_bytes()? == PROTOCOL_VERSION.as_bytes() {
                        has_v1 = true;
                    }
                }
                if !has_v1 {
                    return None;
                }
                caps_ok = true;
            }
            b"family" if !family_ok => {
                let f = match r.read_str_bytes()? {
                    b"data" => MessageFamily::Data,
                    b"settlement" => MessageFamily::Settlement,
                    b"work" => MessageFamily::Work,
                    b"result" => MessageFamily::Result,
                    b"lease" => MessageFamily::Lease,
                    _ => return None,
                };
                if f != expected_family {
                    return None;
                }
                family_ok = true;
            }
            b"graph_id" if graph_id.is_none() => {
                let s = r.read_str()?;
                if s.is_empty() {
                    return None;
                }
                graph_id = Some(s.to_owned());
            }
            b"graph_call" if graph_call.is_none() => {
                let s = r.read_opt_str()?;
                if s.is_some_and(str::is_empty) {
                    return None;
                }
                graph_call = Some(s.map(str::to_owned));
            }
            b"target_node" if target_node.is_none() => target_node = Some(r.read_str()?.to_owned()),
            b"sender_boot_id" if sender_boot_id.is_none() => sender_boot_id = Some(r.read_str()?.to_owned()),
            b"target_boot_id" if !target_boot_ok => {
                if r.read_str_bytes()? != local_boot_id.as_bytes() {
                    return None;
                }
                target_boot_ok = true;
            }
            b"origin" if origin.is_none() => {
                origin = Some(if r.read_nil() {
                    None
                } else {
                    Some(read_endpoint(r)?)
                });
            }
            b"body" if message.is_none() => {
                message = Some(match expected_family {
                    MessageFamily::Data => read_compact_data_event_batch(r)?,
                    MessageFamily::Settlement => read_delivery_settlement(r)?,
                    MessageFamily::Work => read_work_batch(r)?,
                    MessageFamily::Result => read_result_envelope(r)?,
                    MessageFamily::Lease => read_lease_event(r)?,
                });
            }
            b"work_id" if work_id.is_none() => {
                let s = r.read_opt_str()?;
                if s.is_some_and(str::is_empty) {
                    return None;
                }
                work_id = Some(s.map(str::to_owned));
            }
            _ => return None,
        }
    }
    if !transport_ok || !protocol_ok || !caps_ok || !family_ok || !target_boot_ok {
        return None;
    }
    Some(DecodedEnvelope {
        family: expected_family,
        graph_id: graph_id?,
        graph_call: graph_call.flatten(),
        target_node: target_node?,
        sender_boot_id: sender_boot_id?,
        origin: origin?,
        message: message?,
        work_id: work_id.flatten(),
    })
}

impl<'a> MsgPackReader<'a> {
    #[inline]
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.pos == self.bytes.len()
    }
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    #[inline]
    fn take_u8(&mut self) -> Option<u8> {
        let b = *self.bytes.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }
    #[inline]
    fn take_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }
    #[inline]
    fn take_u16(&mut self) -> Option<u16> {
        let s = self.take_bytes(2)?;
        Some(u16::from_be_bytes([s[0], s[1]]))
    }
    #[inline]
    fn take_u32(&mut self) -> Option<u32> {
        let s = self.take_bytes(4)?;
        Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }
    #[inline]
    fn take_u64(&mut self) -> Option<u64> {
        let s = self.take_bytes(8)?;
        Some(u64::from_be_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }
    #[inline]
    pub(super) fn read_map_len(&mut self) -> Option<usize> {
        let b = self.take_u8()?;
        match b {
            0x80..=0x8f => Some((b & 0x0f) as usize),
            0xde => Some(self.take_u16()? as usize),
            0xdf => usize::try_from(self.take_u32()?).ok(),
            _ => None,
        }
    }
    #[inline]
    pub(super) fn read_array_len(&mut self) -> Option<usize> {
        let b = self.take_u8()?;
        match b {
            0x90..=0x9f => Some((b & 0x0f) as usize),
            0xdc => Some(self.take_u16()? as usize),
            0xdd => usize::try_from(self.take_u32()?).ok(),
            _ => None,
        }
    }
    #[inline]
    pub(super) fn read_str_bytes(&mut self) -> Option<&'a [u8]> {
        let b = self.take_u8()?;
        let len = match b {
            0xa0..=0xbf => (b & 0x1f) as usize,
            0xd9 => self.take_u8()? as usize,
            0xda => self.take_u16()? as usize,
            0xdb => usize::try_from(self.take_u32()?).ok()?,
            _ => return None,
        };
        self.take_bytes(len)
    }
    #[inline]
    pub(super) fn read_str(&mut self) -> Option<&'a str> {
        std::str::from_utf8(self.read_str_bytes()?).ok()
    }
    #[inline]
    pub(super) fn read_opt_str(&mut self) -> Option<Option<&'a str>> {
        if self.peek()? == 0xc0 {
            self.pos += 1;
            return Some(None);
        }
        self.read_str().map(Some)
    }
    #[inline]
    pub(super) fn read_bool(&mut self) -> Option<bool> {
        match self.take_u8()? {
            0xc2 => Some(false),
            0xc3 => Some(true),
            _ => None,
        }
    }
    #[inline]
    pub(super) fn read_opt_bool(&mut self) -> Option<Option<bool>> {
        match self.take_u8()? {
            0xc0 => Some(None),
            0xc2 => Some(Some(false)),
            0xc3 => Some(Some(true)),
            _ => None,
        }
    }
    #[inline]
    pub(super) fn read_nil(&mut self) -> bool {
        if self.peek() == Some(0xc0) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    #[inline]
    pub(super) fn read_u64(&mut self) -> Option<u64> {
        match self.take_u8()? {
            b @ 0x00..=0x7f => Some(u64::from(b)),
            0xcc => Some(u64::from(self.take_u8()?)),
            0xcd => Some(u64::from(self.take_u16()?)),
            0xce => Some(u64::from(self.take_u32()?)),
            0xcf => self.take_u64(),
            0xd0 => u64::try_from(self.take_u8()? as i8).ok(),
            0xd1 => u64::try_from(self.take_u16()? as i16).ok(),
            0xd2 => u64::try_from(self.take_u32()? as i32).ok(),
            0xd3 => u64::try_from(self.take_u64()? as i64).ok(),
            _ => None,
        }
    }
    #[inline]
    pub(super) fn read_index(&mut self) -> Option<Index> {
        self.read_u64().map(Index::from)
    }
    #[inline]
    pub(super) fn read_f64(&mut self) -> Option<f64> {
        match self.take_u8()? {
            0xca => Some(f64::from(f32::from_bits(self.take_u32()?))),
            0xcb => Some(f64::from_bits(self.take_u64()?)),
            b @ 0x00..=0x7f => Some(f64::from(b)),
            b @ 0xe0..=0xff => Some(f64::from(b as i8)),
            0xcc => Some(f64::from(self.take_u8()?)),
            0xcd => Some(f64::from(self.take_u16()?)),
            0xce => Some(f64::from(self.take_u32()?)),
            0xcf => Some(self.take_u64()? as f64),
            0xd0 => Some(f64::from(self.take_u8()? as i8)),
            0xd1 => Some(f64::from(self.take_u16()? as i16)),
            0xd2 => Some(f64::from(self.take_u32()? as i32)),
            0xd3 => Some((self.take_u64()? as i64) as f64),
            _ => None,
        }
    }
    #[inline]
    pub(super) fn read_endpoint_number(&mut self) -> Option<EndpointNumber> {
        match self.take_u8()? {
            b @ 0x00..=0x7f => Some(EndpointNumber::from(i64::from(b))),
            b @ 0xe0..=0xff => Some(EndpointNumber::from(i64::from(b as i8))),
            0xc2 => Some(EndpointNumber::from(false)),
            0xc3 => Some(EndpointNumber::from(true)),
            0xcc => Some(EndpointNumber::from(i64::from(self.take_u8()?))),
            0xcd => Some(EndpointNumber::from(i64::from(self.take_u16()?))),
            0xce => Some(EndpointNumber::from(i64::from(self.take_u32()?))),
            0xcf => {
                let v = self.take_u64()?;
                if let Ok(n) = i64::try_from(v) {
                    Some(EndpointNumber::from(n))
                } else {
                    Some(EndpointNumber::from(v))
                }
            }
            0xd0 => Some(EndpointNumber::from(i64::from(self.take_u8()? as i8))),
            0xd1 => Some(EndpointNumber::from(i64::from(self.take_u16()? as i16))),
            0xd2 => Some(EndpointNumber::from(i64::from(self.take_u32()? as i32))),
            0xd3 => Some(EndpointNumber::from(self.take_u64()? as i64)),
            _ => None,
        }
    }
    pub(super) fn skip_value_slice(&mut self) -> Option<&'a [u8]> {
        let start = self.pos;
        self.skip_value_depth(0)?;
        Some(&self.bytes[start..self.pos])
    }
    fn skip_value_depth(&mut self, depth: usize) -> Option<()> {
        if depth > 64 {
            return None;
        }
        let b = self.take_u8()?;
        match b {
            0x00..=0x7f | 0xe0..=0xff | 0xc0 | 0xc2 | 0xc3 => Some(()),
            0xcc | 0xd0 => self.take_bytes(1).map(|_| ()),
            0xcd | 0xd1 => self.take_bytes(2).map(|_| ()),
            0xce | 0xd2 | 0xca => self.take_bytes(4).map(|_| ()),
            0xcf | 0xd3 | 0xcb => self.take_bytes(8).map(|_| ()),
            0xa0..=0xbf => self.take_bytes((b & 0x1f) as usize).map(|_| ()),
            0xd9 | 0xc4 => { let n = self.take_u8()? as usize; self.take_bytes(n).map(|_| ()) }
            0xda | 0xc5 => { let n = self.take_u16()? as usize; self.take_bytes(n).map(|_| ()) }
            0xdb | 0xc6 => { let n = usize::try_from(self.take_u32()?).ok()?; self.take_bytes(n).map(|_| ()) }
            0x90..=0x9f => { for _ in 0..(b & 0x0f) { self.skip_value_depth(depth + 1)?; } Some(()) }
            0xdc => { let n = self.take_u16()?; for _ in 0..n { self.skip_value_depth(depth + 1)?; } Some(()) }
            0xdd => { let n = usize::try_from(self.take_u32()?).ok()?; for _ in 0..n { self.skip_value_depth(depth + 1)?; } Some(()) }
            0x80..=0x8f => { for _ in 0..(b & 0x0f) { self.skip_value_depth(depth + 1)?; self.skip_value_depth(depth + 1)?; } Some(()) }
            0xde => { let n = self.take_u16()?; for _ in 0..n { self.skip_value_depth(depth + 1)?; self.skip_value_depth(depth + 1)?; } Some(()) }
            0xdf => { let n = usize::try_from(self.take_u32()?).ok()?; for _ in 0..n { self.skip_value_depth(depth + 1)?; self.skip_value_depth(depth + 1)?; } Some(()) }
            _ => None,
        }
    }
    pub(super) fn read_json_value(&mut self) -> Option<Value> {
        self.read_json_value_depth(0)
    }
    fn read_json_value_depth(&mut self, depth: usize) -> Option<Value> {
        if depth > 64 {
            return None;
        }
        let b = self.take_u8()?;
        match b {
            0x00..=0x7f => Some(Value::Number(Number::from(b))),
            0xe0..=0xff => Some(Value::Number(Number::from(b as i8))),
            0xc0 => Some(Value::Null),
            0xc2 => Some(Value::Bool(false)),
            0xc3 => Some(Value::Bool(true)),
            0xcc => Some(Value::Number(Number::from(self.take_u8()?))),
            0xcd => Some(Value::Number(Number::from(self.take_u16()?))),
            0xce => Some(Value::Number(Number::from(self.take_u32()?))),
            0xcf => Some(Value::Number(Number::from(self.take_u64()?))),
            0xd0 => Some(Value::Number(Number::from(self.take_u8()? as i8))),
            0xd1 => Some(Value::Number(Number::from(self.take_u16()? as i16))),
            0xd2 => Some(Value::Number(Number::from(self.take_u32()? as i32))),
            0xd3 => Some(Value::Number(Number::from(self.take_u64()? as i64))),
            0xca => Number::from_f64(f64::from(f32::from_bits(self.take_u32()?))).map(Value::Number),
            0xcb => Number::from_f64(f64::from_bits(self.take_u64()?)).map(Value::Number),
            0xa0..=0xbf => std::str::from_utf8(self.take_bytes((b & 0x1f) as usize)?).ok().map(|s| Value::String(s.to_owned())),
            0xd9 => { let n = self.take_u8()? as usize; std::str::from_utf8(self.take_bytes(n)?).ok().map(|s| Value::String(s.to_owned())) }
            0xda => { let n = self.take_u16()? as usize; std::str::from_utf8(self.take_bytes(n)?).ok().map(|s| Value::String(s.to_owned())) }
            0xdb => { let n = usize::try_from(self.take_u32()?).ok()?; std::str::from_utf8(self.take_bytes(n)?).ok().map(|s| Value::String(s.to_owned())) }
            0x90..=0x9f => self.read_json_array_body((b & 0x0f) as usize, depth + 1),
            0xdc => { let n = self.take_u16()? as usize; self.read_json_array_body(n, depth + 1) }
            0xdd => { let n = usize::try_from(self.take_u32()?).ok()?; self.read_json_array_body(n, depth + 1) }
            0x80..=0x8f => self.read_json_map_body((b & 0x0f) as usize, depth + 1).map(Value::Object),
            0xde => { let n = self.take_u16()? as usize; self.read_json_map_body(n, depth + 1).map(Value::Object) }
            0xdf => { let n = usize::try_from(self.take_u32()?).ok()?; self.read_json_map_body(n, depth + 1).map(Value::Object) }
            _ => None,
        }
    }
    fn read_json_array_body(&mut self, len: usize, depth: usize) -> Option<Value> {
        let mut out = Vec::with_capacity(len.min(1024));
        for _ in 0..len {
            out.push(self.read_json_value_depth(depth)?);
        }
        Some(Value::Array(out))
    }
    pub(super) fn read_json_map(&mut self) -> Option<Map<String, Value>> {
        let len = self.read_map_len()?;
        self.read_json_map_body(len, 1)
    }
    fn read_json_map_body(&mut self, len: usize, depth: usize) -> Option<Map<String, Value>> {
        let mut map = Map::with_capacity(len.min(256));
        for _ in 0..len {
            let key = self.read_str()?.to_owned();
            let val = self.read_json_value_depth(depth)?;
            if map.insert(key, val).is_some() {
                return None;
            }
        }
        Some(map)
    }
    pub(super) fn read_string_vec(&mut self) -> Option<Vec<String>> {
        let len = self.read_array_len()?;
        let mut out = Vec::with_capacity(len.min(256));
        for _ in 0..len {
            out.push(self.read_str()?.to_owned());
        }
        Some(out)
    }
}

//! Strict wire adapter. Every optional field must still be present on the wire.
use super::{events::*, PROTOCOL_VERSION};
use crate::{Error, Result};
use serde_json::Value;
use serde::Serialize;
#[path = "field_check.rs"]
mod field_check;

pub fn event_to_wire(event: &Event) -> Result<Value> {
    event.validate()?;
    let mut value = serde_json::to_value(event).map_err(|e| Error::Protocol(e.to_string()))?;
    value
        .as_object_mut()
        .unwrap()
        .insert("version".into(), PROTOCOL_VERSION.into());
    if let Event::DataEvent(data) = event {
        if !data.inline_settlements.is_empty() {
            value["framework_meta"]["inline_settlements"] =
                serde_json::to_value(&data.inline_settlements)
                    .map_err(|e| Error::Protocol(e.to_string()))?;
        }
        if !data.inline_lease_seals.is_empty() {
            value["framework_meta"]["inline_lease_seals"] =
                serde_json::to_value(&data.inline_lease_seals)
                    .map_err(|e| Error::Protocol(e.to_string()))?;
        }
        if !data.inline_lease_memberships.is_empty() {
            value["framework_meta"]["lease_memberships"] =
                serde_json::to_value(&data.inline_lease_memberships)
                    .map_err(|e| Error::Protocol(e.to_string()))?;
        }
        if !data.inline_order_memberships.is_empty() {
            value["framework_meta"]["order_memberships"] =
                serde_json::to_value(&data.inline_order_memberships)
                    .map_err(|e| Error::Protocol(e.to_string()))?;
        }
        if let Some(work) = &data.inline_work_batch {
            value["framework_meta"]["inline_work_batch"] =
                serde_json::to_value(work)
                    .map_err(|e| Error::Protocol(e.to_string()))?;
        }
    }
    if let Event::DataEventBatch(batch) = event {
        value["events"] = Value::Array(
            batch
                .events
                .iter()
                .map(|e| event_to_wire(&Event::DataEvent(e.clone())))
                .collect::<Result<Vec<_>>>()?,
        );
    }
    if let Event::LeaseSealBatch(batch) = event {
        value["seals"] = Value::Array(
            batch
                .seals
                .iter()
                .map(|s| event_to_wire(&Event::LeaseSeal(s.clone())))
                .collect::<Result<Vec<_>>>()?,
        );
    }
    Ok(value)
}

pub fn event_from_wire(value: &Value) -> Result<Event> {
    let raw = value
        .as_object()
        .cloned()
        .ok_or_else(|| Error::Protocol("event must be an object".into()))?;
    event_from_fields(raw, value.as_object().unwrap())
}

/// Transfer a native receiver's value tree into the event. Only top-level
/// field names are validated before consuming `raw`, avoiding cloning keys
/// into a second `serde_json::Map`.
pub fn event_from_wire_owned(value: Value) -> Result<Event> {
    let Value::Object(raw) = value else {
        return Err(Error::Protocol("event must be an object".into()));
    };
    event_from_owned_map(raw)
}

const DATA_EVENT_FIELDS: [&str; 20] = [
    "message_type", "request", "event_id", "delivery_id", "activation_id",
    "source_node", "target_node", "route_id", "group_id", "slot_id",
    "path", "payload", "order_lane_id", "predecessor_delivery_id",
    "order_event_id", "broadcast_ordinal", "lease_id", "user_meta",
    "framework_meta", "version",
];
const RESULT_ENVELOPE_FIELDS: [&str; 10] = [
    "message_type", "request", "result_id", "sequence", "kind",
    "data", "success", "terminal_status", "error", "version",
];
const WORK_BATCH_FIELDS: [&str; 8] = [
    "message_type", "request", "message_id", "opened", "closed",
    "terminal_status", "reason", "version",
];

fn has_exact_fields(raw: &serde_json::Map<String, Value>, expected: &[&str]) -> bool {
    raw.len() == expected.len() && expected.iter().all(|key| raw.contains_key(*key))
}

fn event_from_owned_map(mut raw: serde_json::Map<String, Value>) -> Result<Event> {
    // Fast path for hot event families: check exact top-level field shape
    // directly against `raw` before removing `version` / consuming `raw`.
    let kind_check = match raw.get("message_type").and_then(Value::as_str) {
        Some("data_event") => Some(DATA_EVENT_FIELDS.as_slice()),
        Some("result_envelope") => Some(RESULT_ENVELOPE_FIELDS.as_slice()),
        Some("work_batch") => Some(WORK_BATCH_FIELDS.as_slice()),
        _ => None,
    };
    if let Some(expected) = kind_check {
        if raw.get("version").and_then(Value::as_str) != Some(PROTOCOL_VERSION) {
            return Err(Error::Protocol("unsupported protocol version".into()));
        }
        let shape_ok = has_exact_fields(&raw, expected);
        raw.remove("version");
        let event = Event::from_owned_fields(raw)
            .map_err(|e| Error::Protocol(format!("event fields conflict: {e}")))?;
        event.validate()?;
        if !shape_ok {
            return Err(Error::Protocol("event fields conflict".into()));
        }
        return Ok(event);
    }
    let shape = raw.keys().map(|key| (key.clone(), Value::Null)).collect();
    event_from_fields(raw, &shape)
}

fn event_from_fields(mut raw: serde_json::Map<String,Value>, shape:&serde_json::Map<String,Value>) -> Result<Event> {
    if raw.remove("version").as_ref().and_then(Value::as_str) != Some(PROTOCOL_VERSION) {
        return Err(Error::Protocol("unsupported protocol version".into()));
    }
    if !matches!(
        raw.get("message_type").and_then(Value::as_str),
        Some(
            "data_event"
                | "data_event_batch"
                | "delivery_settlement"
                | "activation_terminal_settlement"
                | "activation_settlement"
                | "lease_seal"
                | "lease_seal_batch"
                | "work_batch"
                | "result_envelope"
        )
    ) {
        return Err(Error::Protocol("unknown message_type".into()));
    }
    if raw.get("message_type").and_then(Value::as_str) == Some("data_event_batch") {
        let compact = raw
            .remove("compact")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let shared_source = raw.remove("shared_source_node");
        let shared_target = raw.remove("shared_target_node");
        let shared_activation = raw.remove("shared_activation_id");
        let shared_route = raw.remove("shared_route_id");
        let shared_group = raw.remove("shared_group_id");
        let shared_slot = raw.remove("shared_slot_id");
        let shared_lane = raw.remove("shared_order_lane_id");
        let shared_user_meta = raw.remove("shared_user_meta");
        let shared_path_prefix = raw.remove("shared_path_prefix");
        let shared_routed_dp = raw.remove("shared_routed_dp");
        let shared_request = raw.get("request").cloned();
        let events = raw
            .get_mut("events")
            .map(Value::take)
            .ok_or_else(|| Error::Protocol("events must be an array".into()))?;
        let Value::Array(events) = events else {
            return Err(Error::Protocol("events must be an array".into()));
        };
        let values = events
            .into_iter()
            .map(|mut ev| {
                if compact {
                    if let Some(obj) = ev.as_object_mut() {
                        obj.entry("message_type").or_insert_with(|| "data_event".into());
                        obj.entry("version").or_insert_with(|| PROTOCOL_VERSION.into());
                        if let Some(req) = &shared_request {
                            obj.entry("request").or_insert_with(|| req.clone());
                        }
                        if let Some(s) = &shared_source {
                            obj.entry("source_node").or_insert_with(|| s.clone());
                        }
                        if let Some(t) = &shared_target {
                            obj.entry("target_node").or_insert_with(|| t.clone());
                        }
                        if let Some(a) = &shared_activation {
                            obj.entry("activation_id").or_insert_with(|| a.clone());
                        }
                        if let Some(r) = &shared_route {
                            obj.entry("route_id").or_insert_with(|| r.clone());
                        }
                        if let Some(g) = &shared_group {
                            obj.entry("group_id").or_insert_with(|| g.clone());
                        }
                        if let Some(sl) = &shared_slot {
                            obj.entry("slot_id").or_insert_with(|| sl.clone());
                        }
                        if let Some(l) = &shared_lane {
                            obj.entry("order_lane_id").or_insert_with(|| l.clone());
                        }
                        if let Some(um) = &shared_user_meta {
                            obj.entry("user_meta").or_insert_with(|| um.clone());
                        }
                        let tail_ordinal = obj.remove("tail_yield_ordinal");
                        if shared_path_prefix.is_some() || tail_ordinal.is_some() {
                            let mut full_path = match &shared_path_prefix {
                                Some(Value::Array(prefix)) => prefix.clone(),
                                Some(_) => {
                                    return Err(Error::Protocol(
                                        "shared_path_prefix must be an array".into(),
                                    ));
                                }
                                None => Vec::new(),
                            };
                            match obj.remove("path") {
                                Some(Value::Array(suffix)) => full_path.extend(suffix),
                                Some(_) => {
                                    return Err(Error::Protocol("path must be an array".into()));
                                }
                                None => {}
                            }
                            if let Some(ord) = tail_ordinal {
                                let mut tail = serde_json::Map::with_capacity(4);
                                if let Some(src) = obj.get("source_node").cloned() {
                                    tail.insert("node_key".into(), src);
                                }
                                if let Some(act) = obj.get("activation_id").cloned() {
                                    tail.insert("activation_id".into(), act);
                                }
                                tail.insert("yield_ordinal".into(), ord);
                                if let Some(ev) = obj.get("event_id").cloned() {
                                    tail.insert("event_id".into(), ev);
                                }
                                full_path.push(Value::Object(tail));
                            }
                            obj.insert("path".into(), Value::Array(full_path));
                        }
                        obj.entry("predecessor_delivery_id").or_insert(Value::Null);
                        obj.entry("order_event_id").or_insert(Value::Null);
                        obj.entry("broadcast_ordinal").or_insert_with(|| 0u64.into());
                        obj.entry("lease_id").or_insert(Value::Null);
                        obj.entry("framework_meta")
                            .or_insert_with(|| Value::Object(Default::default()));
                        let parent_req = obj.get("request").cloned();
                        let parent_ev = obj.get("event_id").cloned();
                        let parent_act = obj.get("activation_id").cloned();
                        let parent_src = obj.get("source_node").cloned();
                        let parent_tgt = obj.get("target_node").cloned();
                        let parent_path = obj.get("path").cloned();
                        let parent_order_ev = obj.get("order_event_id").cloned();
                        if let Some(fw) = obj.get_mut("framework_meta").and_then(Value::as_object_mut) {
                            if let Some(dp) = &shared_routed_dp {
                                fw.entry(ROUTED_DP_INDEX).or_insert_with(|| dp.clone());
                            }
                            if let Some(Value::Array(mut items)) = fw.remove("inline_settlements_c") {
                                for item in &mut items {
                                    if let Some(sobj) = item.as_object_mut() {
                                        if let Some(v) = &parent_req { sobj.entry("request").or_insert_with(|| v.clone()); }
                                        if let Some(v) = &parent_ev { sobj.entry("event_id").or_insert_with(|| v.clone()); }
                                        if let Some(v) = &parent_act { sobj.entry("activation_id").or_insert_with(|| v.clone()); }
                                        if let Some(v) = &parent_src { sobj.entry("source_node").or_insert_with(|| v.clone()); }
                                        if let Some(v) = &parent_tgt { sobj.entry("target_node").or_insert_with(|| v.clone()); }
                                        if let Some(v) = &parent_path { sobj.entry("path").or_insert_with(|| v.clone()); }
                                        sobj.entry("predecessor_delivery_id").or_insert(Value::Null);
                                        if let Some(v) = &parent_order_ev { sobj.entry("order_event_id").or_insert_with(|| v.clone()); }
                                        sobj.entry("broadcast_ordinal").or_insert_with(|| 0u64.into());
                                        sobj.entry("lease_id").or_insert(Value::Null);
                                        sobj.entry("reason").or_insert(Value::Null);
                                        sobj.entry("detail").or_insert_with(|| Value::Object(Default::default()));
                                    }
                                }
                                fw.insert("inline_settlements".into(), Value::Array(items));
                            }
                        }
                    }
                }
                match event_from_wire_owned(ev)? {
                Event::DataEvent(d) => {
                    let mut val =
                        serde_json::to_value(&d).map_err(|e| Error::Protocol(e.to_string()))?;
                    if !d.inline_settlements.is_empty() {
                        val["framework_meta"]["inline_settlements"] =
                            serde_json::to_value(&d.inline_settlements)
                                .map_err(|e| Error::Protocol(e.to_string()))?;
                    }
                    if !d.inline_lease_seals.is_empty() {
                        val["framework_meta"]["inline_lease_seals"] =
                            serde_json::to_value(&d.inline_lease_seals)
                                .map_err(|e| Error::Protocol(e.to_string()))?;
                    }
                    if !d.inline_lease_memberships.is_empty() {
                        val["framework_meta"]["lease_memberships"] =
                            serde_json::to_value(&d.inline_lease_memberships)
                                .map_err(|e| Error::Protocol(e.to_string()))?;
                    }
                    if !d.inline_order_memberships.is_empty() {
                        val["framework_meta"]["order_memberships"] =
                            serde_json::to_value(&d.inline_order_memberships)
                                .map_err(|e| Error::Protocol(e.to_string()))?;
                    }
                    if let Some(work) = &d.inline_work_batch {
                        val["framework_meta"]["inline_work_batch"] =
                            serde_json::to_value(work)
                                .map_err(|e| Error::Protocol(e.to_string()))?;
                    }
                    Ok(val)
                }
                _ => Err(Error::Protocol("batch contains a non-data event".into())),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        raw.insert("events".into(), Value::Array(values));
        if compact {
            let event = Event::from_owned_fields(raw)
                .map_err(|e| Error::Protocol(format!("event fields conflict: {e}")))?;
            event.validate()?;
            return Ok(event);
        }
    }
    if raw.get("message_type").and_then(Value::as_str) == Some("lease_seal_batch") {
        let seals = raw.get_mut("seals").map(Value::take)
            .ok_or_else(||Error::Protocol("seals must be an array".into()))?;
        let Value::Array(seals) = seals else {return Err(Error::Protocol("seals must be an array".into()));};
        let values = seals
            .into_iter()
            .map(|seal| match event_from_wire_owned(seal)? {
                Event::LeaseSeal(s) => {
                    serde_json::to_value(s).map_err(|e| Error::Protocol(e.to_string()))
                }
                _ => Err(Error::Protocol("batch contains a non-seal event".into())),
            })
            .collect::<Result<Vec<_>>>()?;
        raw.insert("seals".into(), Value::Array(values));
    }
    let event = Event::from_owned_fields(raw)
        .map_err(|e| Error::Protocol(format!("event fields conflict: {e}")))?;
    event.validate()?;
    // Serde accepts absent nullable fields. Check the derived field shape
    // without serializing payloads or validating the event a second time.
    event.serialize(field_check::FieldCheck::new(shape))
        .map_err(|e| Error::Protocol(e.to_string()))?;
    Ok(event)
}

#[cfg(test)]
mod field_tests {
use super::*;
fn reference_from_wire(value: &Value) -> Result<Event> {
    let mut raw = value
        .as_object()
        .cloned()
        .ok_or_else(|| Error::Protocol("event must be an object".into()))?;
    if raw.remove("version").as_ref().and_then(Value::as_str) != Some(PROTOCOL_VERSION) {
        return Err(Error::Protocol("unsupported protocol version".into()));
    }
    if !matches!(
        raw.get("message_type").and_then(Value::as_str),
        Some(
            "data_event"
                | "delivery_settlement"
                | "activation_terminal_settlement"
                | "activation_settlement"
                | "lease_seal"
                | "lease_seal_batch"
                | "work_batch"
                | "result_envelope"
        )
    ) {
        return Err(Error::Protocol("unknown message_type".into()));
    }
    if raw.get("message_type").and_then(Value::as_str) == Some("lease_seal_batch") {
        let seals = raw
            .get("seals")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Protocol("seals must be an array".into()))?;
        let values = seals
            .iter()
            .map(|seal| match reference_from_wire(seal)? {
                Event::LeaseSeal(s) => {
                    serde_json::to_value(s).map_err(|e| Error::Protocol(e.to_string()))
                }
                _ => Err(Error::Protocol("batch contains a non-seal event".into())),
            })
            .collect::<Result<Vec<_>>>()?;
        raw.insert("seals".into(), Value::Array(values));
    }
    let event: Event = serde_json::from_value(Value::Object(raw))
        .map_err(|e| Error::Protocol(format!("event fields conflict: {e}")))?;
    event.validate()?;
    event.serialize(field_check::FieldCheck::new(value.as_object().unwrap()))
        .map_err(|e| Error::Protocol(e.to_string()))?;
    Ok(event)
}

// Independent pre-optimization oracle; do not reuse FieldCheck here.
fn roundtrip_reference_from_wire(value: &Value) -> Result<Event> {
    let mut raw = value
        .as_object()
        .cloned()
        .ok_or_else(|| Error::Protocol("event must be an object".into()))?;
    if raw.remove("version").as_ref().and_then(Value::as_str) != Some(PROTOCOL_VERSION) {
        return Err(Error::Protocol("unsupported protocol version".into()));
    }
    if !matches!(
        raw.get("message_type").and_then(Value::as_str),
        Some(
            "data_event"
                | "delivery_settlement"
                | "activation_terminal_settlement"
                | "activation_settlement"
                | "lease_seal"
                | "lease_seal_batch"
                | "work_batch"
                | "result_envelope"
        )
    ) {
        return Err(Error::Protocol("unknown message_type".into()));
    }
    if raw.get("message_type").and_then(Value::as_str) == Some("lease_seal_batch") {
        let seals = raw
            .get("seals")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Protocol("seals must be an array".into()))?;
        let values = seals
            .iter()
            .map(|seal| match roundtrip_reference_from_wire(seal)? {
                Event::LeaseSeal(s) => {
                    serde_json::to_value(s).map_err(|e| Error::Protocol(e.to_string()))
                }
                _ => Err(Error::Protocol("batch contains a non-seal event".into())),
            })
            .collect::<Result<Vec<_>>>()?;
        raw.insert("seals".into(), Value::Array(values));
    }
    let event: Event = serde_json::from_value(Value::Object(raw))
        .map_err(|e| Error::Protocol(format!("event fields conflict: {e}")))?;
    event.validate()?;
    let encoded = event_to_wire(&event)?;
    let incoming = value.as_object().unwrap();
    let expected = encoded.as_object().unwrap();
    if incoming.len() != expected.len() || incoming.keys().any(|k| !expected.contains_key(k)) {
        return Err(Error::Protocol("event fields conflict".into()));
    }
    Ok(event)
}

fn fixtures() -> Vec<Value> {
    let ordinary:Value=serde_json::from_str(include_str!("../../tests/fixtures/protocol.json")).unwrap();
    let large:Value=serde_json::from_str(include_str!("../../tests/fixtures/protocol_big_indices.json")).unwrap();
    let mut values=ordinary["events"].as_array().unwrap().clone();
    for case in large["cases"].as_array().unwrap() { values.extend(case["events"].as_array().unwrap().iter().cloned()); }
    values
}
#[test]
fn derived_shape_matches_full_roundtrip_for_every_event_and_missing_field() {
    for wire in fixtures() {
        assert_eq!(event_from_wire(&wire).unwrap(), roundtrip_reference_from_wire(&wire).unwrap());
        assert_eq!(event_from_wire_owned(wire.clone()).unwrap(), roundtrip_reference_from_wire(&wire).unwrap());
        for key in wire.as_object().unwrap().keys() {
            let mut missing=wire.clone(); missing.as_object_mut().unwrap().remove(key);
            assert!(roundtrip_reference_from_wire(&missing).is_err(), "reference accepted missing {key}");
            assert!(event_from_wire(&missing).is_err(), "accepted missing {key}");
            assert!(event_from_wire_owned(missing).is_err(), "owned accepted missing {key}");
        }
        let mut extra=wire.clone(); extra["unexpected"]=Value::Null;
        assert!(event_from_wire(&extra).is_err());
        assert!(event_from_wire_owned(extra).is_err());
        let mut invalid=wire.clone(); invalid["version"]=Value::Null;
        assert!(event_from_wire(&invalid).is_err());
        assert!(event_from_wire_owned(invalid).is_err());
        if let Some(seals)=wire.get("seals").and_then(Value::as_array) {
            for (i, seal) in seals.iter().enumerate() {
                for key in seal.as_object().unwrap().keys() {
                    let mut missing=wire.clone();missing["seals"][i].as_object_mut().unwrap().remove(key);
                    assert!(roundtrip_reference_from_wire(&missing).is_err());assert!(event_from_wire(&missing).is_err());
                    assert!(event_from_wire_owned(missing).is_err());
                }
            }
        }
    }
}
#[test]
fn owned_map_preserves_wire_errors_for_changed_fields() {
    for wire in fixtures() {
        for key in wire.as_object().unwrap().keys() {
            for replacement in [Value::Null, serde_json::json!([]), serde_json::json!({}), serde_json::json!(false), serde_json::json!(1), serde_json::json!("invalid")] {
                let mut changed = wire.clone();
                changed[key] = replacement;
                let actual = event_from_wire(&changed).map_err(|e| e.to_string());
                let expected = reference_from_wire(&changed).map_err(|e| e.to_string());
                assert_eq!(actual, expected, "changed {key}: {changed}");
                assert_eq!(event_from_wire_owned(changed.clone()).map_err(|e|e.to_string()),expected,"owned changed {key}: {changed}");
            }
        }
    }
}
#[test]
fn owned_event_retains_payload_and_identity_storage() {
    let mut wire=fixtures().into_iter().find(|wire|wire["message_type"]=="data_event").unwrap();
    wire["payload"]["owned_storage"]=Value::String("owned storage 雪".repeat(4096));
    let payload=wire["payload"]["owned_storage"].as_str().unwrap().as_ptr();
    let identity=wire["event_id"].as_str().unwrap().as_ptr();
    let Event::DataEvent(event)=event_from_wire_owned(wire).unwrap() else {panic!("wrong event")};
    assert_eq!(event.payload["owned_storage"].as_str().unwrap().as_ptr(),payload);
    assert_eq!(event.event_id.as_ptr(),identity);
}
#[test]
fn field_check_does_not_visit_values() {
    struct NoVisit;
    impl serde::Serialize for NoVisit {
        fn serialize<S:serde::Serializer>(&self,_:S)->std::result::Result<S::Ok,S::Error>{panic!("field value was visited")}
    }
    #[derive(serde::Serialize)] struct Record { value:NoVisit, nullable:Option<u64> }
    let wire=serde_json::json!({"version":"v","value":{},"nullable":null});
    Record{value:NoVisit,nullable:None}.serialize(field_check::FieldCheck::new(wire.as_object().unwrap())).unwrap();
}
#[test]
#[ignore = "manual release timing; no machine-specific threshold"]
fn field_decode_cost() {
    use std::{hint::black_box,time::Instant};
    let fixtures=fixtures();
    for width in [0,32,256] {
        let mut wires=fixtures.clone();
        for wire in &mut wires {
            for key in ["payload","data"] {
                if key == "data" && wire["kind"] == "system_finish" { continue; }
                if let Some(Value::Object(fields))=wire.get_mut(key) {
                    for i in 0..width {fields.insert(format!("payload_{i}"),serde_json::json!({"text":"unicode 雪".repeat(8),"nested":[1,true,null,3.5]}));}
                }
            }
            assert_eq!(event_from_wire(wire).unwrap(),reference_from_wire(wire).unwrap());
        }
        for round in 0..4 {
            for mode in if round%2==0 {[0,1]}else{[1,0]} {
                let start=Instant::now();let count=1000;
                for i in 0..count {let wire=black_box(&wires[i%wires.len()]);black_box(if mode==0 {reference_from_wire(wire)}else{event_from_wire(wire)}.unwrap());}
                println!("width={width} round={round} mode={mode} ns_per_event={:.1}",start.elapsed().as_nanos() as f64/count as f64);
            }
        }
    }
}
}

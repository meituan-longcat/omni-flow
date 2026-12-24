//! Direct zero-tree MessagePack decoding entry point for native control-flow envelopes.
//!
//! Delegates to `msgpack_reader::try_decode_streaming_data_batch`, which streams
//! `DataEvent`, `DataEventBatch`, `DeliverySettlement`, `LeaseSeal`, `LeaseSealBatch`,
//! `WorkBatch`, and `ResultEnvelope` directly from raw MessagePack bytes without
//! allocating an intermediate `rmpv::ValueRef` or `serde_json::Value` tree.
//!
//! Returns `None` on any non-matching route, malformed wire, boot mismatch, or
//! uncommon edge case so callers fall back to `Encoding::decode` +
//! `TransportWireCodec::decode_owned` with identical error semantics.
use crate::transport::codec::DecodedEnvelope;
use std::time::Duration;

pub(crate) struct DirectRpcFrame {
    pub progress: Option<(String, Duration)>,
    pub envelope: DecodedEnvelope,
}

pub(crate) fn try_decode_msgpack_control_frame(
    bytes: &[u8],
    local_boot_id: &str,
) -> Option<DirectRpcFrame> {
    super::msgpack_reader::try_decode_streaming_data_batch(bytes, local_boot_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        events::*,
        ids::{PathToken, RequestKey},
        Index,
    };
    use crate::transport::{
        codec::TransportWireCodec,
        models::{Endpoint, MessageFamily},
        rpc::Encoding,
    };
    use serde_json::{json, Map, Value};

    #[test]
    fn direct_msgpack_decode_matches_generic_decode_for_hot_families() {
        let fixtures: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/protocol.json")).unwrap();
        let codec = TransportWireCodec::default();
        let origin = Endpoint {
            role: "entry".into(),
            instance_id: "entry-0".into(),
            boot_id: "sender".into(),
            ip: "127.0.0.1".into(),
            port: 31000.into(),
            ipc_path: "/tmp/entry.ipc".into(),
            dp_idx: Some(0.into()),
        };
        for raw_event in fixtures["events"].as_array().unwrap() {
            let event = crate::protocol::codec::event_from_wire(raw_event).unwrap();
            let family = MessageFamily::for_event(&event);
            if matches!(
                event,
                Event::ActivationSettlement(_) | Event::ActivationTerminalSettlement(_)
            ) {
                continue;
            }
            let path = match family {
                MessageFamily::Data => "/_omni_flow_",
                MessageFamily::Settlement => "/_control_flow_settlement_",
                MessageFamily::Lease => "/_control_flow_lease_",
                MessageFamily::Work => "/_control_flow_work_",
                MessageFamily::Result => "/_graph_call_callback_",
            };
            let wire = codec
                .encode_graph_call(
                    &event,
                    family,
                    "graph",
                    "target.node",
                    "sender",
                    "receiver",
                    Some(origin.clone()),
                    Some("work-1".into()),
                    Some("entry.graph_call.run"),
                )
                .unwrap();
            let rpc_frame = json!({
                "__path__": path,
                "data": wire,
                "__ts__": 1.25,
                "__timeout_ms__": 30000.0,
                "__observer_timeout_ms__": 30000.0,
                "__rpc_progress_v1__": "tok-7",
            });
            let bytes = Encoding::MessagePack.encode(&rpc_frame).unwrap();
            let direct = try_decode_msgpack_control_frame(&bytes, "receiver")
                .unwrap_or_else(|| panic!("expected direct decode hit for {family:?}"));
            assert_eq!(
                direct.progress,
                Some(("tok-7".into(), Duration::from_secs(10)))
            );
            assert_eq!(direct.envelope.family, family);
            assert_eq!(direct.envelope.graph_id, "graph");
            assert_eq!(
                direct.envelope.graph_call.as_deref(),
                Some("entry.graph_call.run")
            );
            assert_eq!(direct.envelope.target_node, "target.node");
            assert_eq!(direct.envelope.sender_boot_id, "sender");
            assert_eq!(direct.envelope.origin, Some(origin.clone()));
            assert_eq!(direct.envelope.work_id.as_deref(), Some("work-1"));
            assert_eq!(direct.envelope.message, event);
            assert!(try_decode_msgpack_control_frame(&bytes, "wrong-boot").is_none());
        }
    }

    #[test]
    fn streaming_msgpack_roundtrips_typed_inline_memberships_and_work_batch() {
        use crate::protocol::codec::event_from_wire;

        let fixture: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/protocol.json")).unwrap();
        let Event::DataEvent(mut data) = event_from_wire(&fixture["events"][0]).unwrap() else {
            panic!("expected DataEvent fixture");
        };
        data.inline_lease_memberships = vec![LeaseMembership {
            scope_id: "entry.graph_call.run#wait_0".into(),
            occurrence_key: "occ-1".into(),
            slot_id: "slot-a".into(),
            lease_id: "lease-1".into(),
            sink_node: "entry.graph_call.run".into(),
            target_slice: vec!["audio_decoder.interface.decode".into()],
        }];
        data.inline_order_memberships = vec![OrderMembership {
            scope_id: "entry.graph_call.run#wait_0".into(),
            slot_id: "slot-a".into(),
            sink_node: "entry.graph_call.run".into(),
            target_slice: vec!["audio_decoder.interface.decode".into()],
            lane_id: "lane-0".into(),
            order_event_id: "ev-0".into(),
            predecessor_order_event_id: None,
            expected_groups: vec!["wait_0".into()],
        }];
        data.inline_work_batch = Some(WorkBatch {
            request: data.request.clone(),
            message_id: "work-inline-1".into(),
            opened: vec!["w-out".into()],
            closed: vec!["w-in".into()],
            terminal_status: None,
            reason: String::new(),
        });
        let codec = TransportWireCodec::default();
        let origin = Endpoint {
            role: "entry".into(),
            instance_id: "entry-0".into(),
            boot_id: "origin".into(),
            ip: "127.0.0.1".into(),
            port: 8000u16.into(),
            ipc_path: "".into(),
            dp_idx: None,
        };
        let event = Event::DataEvent(data.clone());
        let wire = codec
            .encode_graph_call(
                &event,
                MessageFamily::Data,
                "graph",
                "entry.graph_call.run",
                "sender",
                "receiver",
                Some(origin.clone()),
                Some("w-out".into()),
                Some("entry.graph_call.run"),
            )
            .unwrap();
        let rpc_frame = json!({
            "__path__": "/_omni_flow_",
            "data": wire,
        });
        let bytes = Encoding::MessagePack.encode(&rpc_frame).unwrap();
        let direct = try_decode_msgpack_control_frame(&bytes, "receiver")
            .expect("expected streaming decode hit");
        let Event::DataEvent(decoded) = direct.envelope.message else {
            panic!("expected DataEvent");
        };
        assert_eq!(decoded.inline_lease_memberships, data.inline_lease_memberships);
        assert_eq!(decoded.inline_order_memberships, data.inline_order_memberships);
        assert_eq!(decoded.inline_work_batch, data.inline_work_batch);
        assert!(decoded.framework_meta.is_empty());
    }

    #[test]
    fn compact_data_event_batch_roundtrips_shared_path_prefix_and_tail_ordinal_across_all_decoders() {
        use crate::protocol::ids::{delivery_id, event_id};

        let req = RequestKey::new("sess-batch", "gc-batch").unwrap();
        let origin = Endpoint {
            role: "entry".into(),
            instance_id: "entry-0".into(),
            boot_id: "origin".into(),
            ip: "127.0.0.1".into(),
            port: 8000u16.into(),
            ipc_path: "".into(),
            dp_idx: None,
        };
        let p0 = PathToken::from_strs("entry.graph_call.run", "act-root", Index::ZERO, "ev-root").unwrap();
        let p1 = PathToken::from_strs("entry.interface.parse", "act-parse", Index::ZERO, "ev-parse").unwrap();
        let mut events = Vec::new();
        for idx in 0..4u64 {
            let act = format!("act-enc-{idx}");
            let ev_id = event_id(&act, "vision_encoder.interface.encode", idx);
            let del_id = delivery_id(
                &ev_id,
                "route-ve-worker",
                "worker.interface.generate",
                "input_0",
                "slot-0",
                0u64,
            );
            let mid = PathToken::from_strs("entry.interface.parse", "act-parse", idx, &format!("ev-p-{idx}")).unwrap();
            let tail = PathToken::from_strs("vision_encoder.interface.encode", &act, idx, &ev_id).unwrap();
            let mut payload = Map::new();
            payload.insert("visual_emb".into(), json!(idx));
            events.push(DataEvent {
                request: req.clone(),
                event_id: ev_id.clone(),
                delivery_id: del_id,
                activation_id: act,
                source_node: "vision_encoder.interface.encode".into(),
                target_node: "worker.interface.generate".into(),
                route_id: "route-ve-worker".into(),
                group_id: "input_0".into(),
                slot_id: "slot-0".into(),
                path: vec![p0.clone(), p1.clone(), mid, tail],
                payload: EventFields::from(payload),
                order_lane_id: "lane-0".into(),
                predecessor_delivery_id: None,
                order_event_id: Some(ev_id),
                broadcast_ordinal: Index::ZERO,
                lease_id: None,
                user_meta: EventFields::default(),
                framework_meta: Map::new(),
                inline_settlements: Vec::new(),
                inline_lease_seals: Vec::new(),
                inline_lease_memberships: Vec::new(),
                inline_order_memberships: Vec::new(),
                inline_work_batch: None,
            });
        }
        let batch = Event::DataEventBatch(DataEventBatch {
            request: req.clone(),
            batch_id: "batch:test".into(),
            events: events.clone(),
        });
        let codec = TransportWireCodec::default();
        let borrowed = codec
            .borrow_with_validation(
                &batch,
                MessageFamily::Data,
                "graph",
                "worker.interface.generate",
                "sender",
                "receiver",
                Some(&origin),
                Some("w-1"),
                Some("entry.graph_call.run"),
                true,
                None,
            )
            .unwrap();
        #[derive(serde::Serialize)]
        struct RpcWrap<'a, T: serde::Serialize> {
            __path__: &'a str,
            data: &'a T,
        }
        let bytes = Encoding::MessagePack
            .encode_serializable(&RpcWrap {
                __path__: "/_omni_flow_",
                data: &borrowed,
            })
            .unwrap();
        let streamed = super::super::msgpack_reader::try_decode_streaming_data_batch(&bytes, "receiver")
            .expect("expected streaming decode hit");
        assert_eq!(streamed.envelope.message, batch);
        let direct = try_decode_msgpack_control_frame(&bytes, "receiver")
            .expect("expected direct decode hit");
        assert_eq!(direct.envelope.message, batch);
        let generic_val = Encoding::MessagePack.decode(&bytes).unwrap();
        let generic = codec
            .decode(&generic_val["data"], "receiver", Some(MessageFamily::Data))
            .unwrap();
        assert_eq!(generic.message, batch);
    }
}

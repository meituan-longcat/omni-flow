use omni_flow_control_core::runtime::models::{ActivationPayload, Fields, GroupedInputs};
use serde_json::json;
use std::collections::HashSet;

#[test]
fn owned_and_selected_fields_preserve_facets_and_extra_precedence() {
    let grouped =
        GroupedInputs {
            groups: vec![
            json!({"scalar": 1, "many": [2,3], "nested": [[4,5]], "empty": [], "override": [1]})
                .as_object().unwrap().clone(),
            json!({"scalar": [6], "many": [7], "override": [2]})
                .as_object().unwrap().clone(),
        ]
        .into(),
            extras: json!({"override": 9, "extra": null})
                .as_object()
                .unwrap()
                .clone(),
        };
    let expected =
        json!({"scalar":[1,6],"many":[2,3,7],"nested":[4,5],"empty":[],"override":9,"extra":null})
            .as_object()
            .unwrap()
            .clone();
    assert_eq!(grouped.flat(), expected);
    assert_eq!(grouped.clone().into_flat(), expected);
    for payload in [
        ActivationPayload::Grouped(grouped),
        ActivationPayload::Mapping(expected.clone()),
    ] {
        assert_eq!(payload.clone().into_flat(), expected);
        for names in [
            vec![],
            vec!["absent"],
            vec!["nested", "empty", "override", "extra"],
            vec!["scalar", "many"],
        ] {
            let names: HashSet<&str> = names.into_iter().collect();
            let selected: Fields = expected
                .iter()
                .filter(|(key, _)| names.contains(key.as_str()))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            assert_eq!(payload.selected_fields(&names), selected);
        }
        for name in [
            "scalar", "many", "nested", "empty", "override", "extra", "absent",
        ] {
            assert_eq!(payload.contains_field(name), expected.contains_key(name));
        }
    }
}

#[test]
#[ignore = "explicit local benchmark of production payload field checks"]
fn selected_payload_benchmark() {
    use std::{hint::black_box, time::Instant};
    let payload = ActivationPayload::Mapping(
        json!({"input_ids": (0..65536).collect::<Vec<_>>(),
        "hash_ids": (0..65536).collect::<Vec<_>>(), "session": "s", "other": [1,2]})
        .as_object()
        .unwrap()
        .clone(),
    );
    let selected = HashSet::from(["session"]);
    let mut times = [vec![], vec![]];
    for round in 0..8 {
        for mode in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            for _ in 0..8 {
                if mode == 0 {
                    black_box(payload.flat().contains_key("input_ids"));
                    let all = payload.flat();
                    black_box(all.get("session"));
                } else {
                    black_box(payload.contains_field("input_ids"));
                    black_box(payload.selected_fields(&selected));
                }
            }
            times[mode].push(start.elapsed().as_secs_f64() * 1000. / 8.);
        }
    }
    println!(
        "payload_field_checks rows=65536 pairs=8 old_ms={:?} selected_ms={:?}",
        times[0], times[1]
    );
}

#[test]
fn event_snapshot_shares_reads_but_isolates_mutation_and_preserves_wire_format() {
    use omni_flow_control_core::protocol::EventFields;
    let map = json!({"ids": [1, 2, 3], "nested": {"value": "initial"}})
        .as_object().unwrap().clone();
    let source: EventFields = map.clone().into();
    let mut changed = source.clone();
    assert!(std::ptr::eq(&*source, &*changed));
    changed.get_mut("nested").unwrap()["value"] = json!("changed");
    assert!(!std::ptr::eq(&*source, &*changed));
    assert_eq!(source["nested"]["value"], "initial");
    assert_eq!(changed["nested"]["value"], "changed");
    let encoded = serde_json::to_vec(&source).unwrap();
    assert_eq!(encoded, serde_json::to_vec(&map).unwrap());
    let decoded: EventFields = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded, source);
    drop(source);
    let pointer = decoded["ids"].as_array().unwrap().as_ptr();
    let owned = decoded.into_owned();
    assert_eq!(owned["ids"].as_array().unwrap().as_ptr(), pointer);
    assert!(serde_json::from_str::<EventFields>("[]").is_err());
}

#[test]
#[ignore = "explicit local benchmark of production event snapshot representation"]
fn shared_event_payload_benchmark() {
    use omni_flow_control_core::protocol::EventFields;
    use std::{hint::black_box, time::Instant};
    let owned = json!({"input_ids": (0..65536).collect::<Vec<_>>(),
        "hash_ids": (0..65536).collect::<Vec<_>>(), "policy": {"stream":true}})
        .as_object().unwrap().clone();
    let shared: EventFields = owned.clone().into();
    let mut times = [vec![], vec![]];
    for round in 0..8 {
        for mode in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            for _ in 0..16 {
                if mode == 0 { black_box(owned.clone()); }
                else { black_box(shared.clone()); }
            }
            times[mode].push(start.elapsed().as_secs_f64() * 1000. / 16.);
        }
    }
    println!("event_snapshot rows=65536 pairs=8 old_ms={:?} shared_ms={:?}", times[0], times[1]);
}

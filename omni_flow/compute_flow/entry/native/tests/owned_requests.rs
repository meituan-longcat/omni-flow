use omni_flow_compute_entry::{chat_request, http_request};
use serde_json::{json, Map, Value};

fn request() -> Map<String, Value> {
    json!({"messages":[],"input_ids":[1,2,3],"business_tensor":{"shape":[4,2048]},
        "sampling_params":{"temperature":0.3},
        "extra_body":{"top_p":0.8,"sampling_params":{"temperature":0.9}}})
    .as_object()
    .unwrap()
    .clone()
}

#[test]
fn owned_normalization_preserves_nested_precedence_extensions_and_rejection() {
    let body = request();
    let normalized = chat_request::normalize_owned(body.clone()).unwrap();
    assert_eq!(normalized["sampling_params"]["temperature"], json!(0.3));
    assert_eq!(normalized["sampling_params"]["top_p"], json!(0.8));
    assert_eq!(normalized["business_tensor"], body["business_tensor"]);
    assert_eq!(normalized["extra_body"], body["extra_body"]);
    assert_eq!(
        chat_request::normalize_owned(normalized.clone()).unwrap(),
        normalized
    );
    for bad in [json!(false), json!([]), json!(1)] {
        let mut bad_body = body.clone();
        bad_body.insert("extra_body".into(), bad);
        assert!(chat_request::normalize_owned(bad_body).is_err());
    }
}

#[test]
fn output_projection_keeps_all_normalization_controls_and_excludes_business_arrays() {
    let mut body = request();
    body.insert("skip_unrelated".into(), json!([4, 5, 6]));
    let projected = chat_request::output_request(&body).unwrap();
    assert!(!projected.contains_key("input_ids"));
    assert!(!projected.contains_key("business_tensor"));
    assert!(!projected.contains_key("skip_unrelated"));
    let full = chat_request::normalize(&body).unwrap();
    let small = chat_request::normalize_owned(projected).unwrap();
    assert_eq!(full["sampling_params"], small["sampling_params"]);
    assert_eq!(
        chat_request::output_protocol(&body, None).unwrap().1,
        Vec::<String>::new()
    );
    assert!(chat_request::output_protocol(&body, None)
        .unwrap()
        .0
        .is_none());
    for patch in [
        json!({"extra_body":{"chat_template_kwargs":{"tokenize":true}}}),
        json!({"extra_body":{"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"tool_choice":"required"}}),
        json!({"regex":"abc","sampling_params":{"json_schema":{"type":"object"}}}),
        json!({"response_format":{"type":"unsupported"}}),
        json!({"parallel_tool_calls":"true"}),
    ] {
        let mut value = body.clone();
        value.extend(patch.as_object().unwrap().clone());
        let full = chat_request::normalize(&value);
        let small = chat_request::normalize_owned(chat_request::output_request(&value).unwrap());
        assert_eq!(
            full.is_ok(),
            small.is_ok(),
            "lost output control: {value:?}"
        );
        if let (Ok(full), Ok(small)) = (full, small) {
            assert_eq!(full["sampling_params"], small["sampling_params"]);
        }
    }
}

#[test]
fn consuming_http_envelope_preserves_graph_controls_and_omni_input_precedence() {
    let mut body = request();
    body.insert("model".into(), json!("declared"));
    body.insert("session_id".into(), json!("s"));
    body.insert("session_hold".into(), json!(true));
    body.insert("release_session".into(), json!(false));
    body.insert("user_meta".into(), json!({"business":"kept"}));
    body.insert("timeout".into(), json!(17));
    body.insert(
        "omni_input".into(),
        json!({"business_tensor":{"shape":[2,4096]},"sampling_params":{"temperature":0.7}}),
    );
    let graph = http_request::graph_request_owned(body, &json!([]), &[]).unwrap();
    assert_eq!(graph["meta"]["session_id"], json!("s"));
    assert_eq!(graph["session_hold"], json!(true));
    assert_eq!(graph["timeout"], json!(17));
    assert_eq!(graph["user_meta"], json!({"business":"kept"}));
    assert_eq!(
        graph["input_params"]["input_request"]["business_tensor"]["shape"],
        json!([2, 4096])
    );
    // Explicit sampling remains authoritative over omni_input sampling.
    assert_eq!(
        graph["input_params"]["input_request"]["sampling_params"]["temperature"],
        json!(0.3)
    );
    assert!(graph["input_params"]["input_request"]
        .get("session_hold")
        .is_none());
}

#[test]
#[ignore = "local real shared policy projection benchmark; run explicitly"]
fn output_policy_snapshot_benchmark() {
    use std::{hint::black_box, time::Instant};
    for count in [128, 65536] {
        let mut body = request();
        body.insert(
            "input_ids".into(),
            json!((0..count).map(|i| i % 100000).collect::<Vec<_>>()),
        );
        body.insert("hash_ids".into(), body["input_ids"].clone());
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..8 {
            for mode in [round % 2, 1 - round % 2] {
                let begin = Instant::now();
                for _ in 0..8 {
                    if mode == 0 {
                        // Previous graph-result setup retained two full snapshots,
                        // then Factory::stream cloned/normalized the full request,
                        // and output_protocol normalized it again.
                        let source = Value::Object(body.clone());
                        let snapshot = source.as_object().unwrap().clone();
                        let mut formatter = snapshot.clone();
                        formatter.entry("messages").or_insert(json!([]));
                        let normalized = chat_request::normalize(&formatter).unwrap();
                        let policy = chat_request::normalize(&normalized).unwrap();
                        black_box(policy);
                    } else {
                        let snapshot = chat_request::output_request(&body).unwrap();
                        let formatter = chat_request::normalize_owned(
                            chat_request::output_request(&snapshot).unwrap(),
                        )
                        .unwrap();
                        black_box(formatter);
                    }
                }
                times[mode].push(begin.elapsed().as_secs_f64() * 1000. / 8.);
            }
        }
        println!(
            "policy_snapshot rows={count} repeats=8 pairs=8 old_ms={:?} owned_ms={:?}",
            times[0], times[1]
        );
    }
}

#[test]
fn http_envelope_moves_plain_and_explicit_fields_without_rebuilding_their_values() {
    for selected in [vec![],vec!["input_ids".to_owned(),"input_ids".to_owned()]] {
        let mut body=request();
        let pointer=body["input_ids"].as_array().unwrap().as_ptr();
        body.insert("omni_input".into(),json!({"input_ids":[9,8]}));
        let graph=http_request::graph_request_owned(body,&json!([]),&selected).unwrap();
        let ids=&graph["input_params"]["input_request"]["input_ids"];
        if selected.is_empty() {assert_eq!(ids,&json!([9,8]));}
        else {assert_eq!(ids,&json!([1,2,3]));assert_eq!(ids.as_array().unwrap().as_ptr(),pointer);}
    }
    let body=request();let pointer=body["input_ids"].as_array().unwrap().as_ptr();
    let graph=http_request::graph_request_owned(body.clone(),&json!([]),&[]).unwrap();
    let selected=http_request::graph_request_owned(body.clone(),&json!([]),&["input_ids".into(),"business_tensor".into()]).unwrap();
    assert_eq!(graph["input_params"]["input_request"].as_object().unwrap().keys().collect::<Vec<_>>(),
        selected["input_params"]["input_request"].as_object().unwrap().keys().collect::<Vec<_>>());
    let graph=http_request::graph_request_owned(body,&json!([]),&[]).unwrap();
    assert_eq!(graph["input_params"]["input_request"]["input_ids"].as_array().unwrap().as_ptr(),pointer);
}

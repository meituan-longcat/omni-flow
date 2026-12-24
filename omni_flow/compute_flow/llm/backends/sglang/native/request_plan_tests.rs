use super::*;
use serde_json::json;

fn binding(kv_enabled: bool) -> WorkerBinding {
    WorkerBinding {
        rank: 0,
        page_size: 64,
        kv_pools: vec!["keys".into(), "values".into()],
        kv_enabled,
        tp_size: 1,
        attn_tp_size: 1,
        default_cuda_ordinal: 2,
    }
}

fn cap(operation: u64) -> Value {
    json!({"owner":{"epoch":7,"id":9},"request":3,"operation":operation,
        "participant":{"rank":0,"component":1}})
}

fn tensor(operation: u64, device: &str, read_only: bool) -> Value {
    json!({"native_tmp":{"capability":cap(operation),"index":0,
        "spec":{"dtype":"f32","shape":[4,2]},"read_only":read_only},"device":device})
}

fn metadata() -> Map<String, Value> {
    json!({"prefill_len":4,"prefix_len":0})
        .as_object()
        .unwrap()
        .clone()
}

fn handoff() -> Value {
    json!({"authority":"{}","ticket":"{\"publication_delegate\":0}",
        "capabilities":serde_json::to_string(&vec![cap(1)]).unwrap(),"first":0,
        "completion_templates":"[]","slots":[5,6]})
}

fn output(operation: u64, name: &str) -> Value {
    json!({"format":"prepared_stream_v1","names":[name],"max_rows":8,
        "allocations_by_rank":[{name:{"capability":cap(operation),"index":0,
            "spec":{"dtype":"i64","shape":[8,1]}}}]})
}

fn parse(info: Map<String, Value>, binding: &WorkerBinding) -> Result<RequestPlan> {
    RequestPlan::parse(&info, binding)
}

#[test]
fn request_plan_nested_inputs_deduplicate_full_capability_and_preserve_occurrences() {
    let mut info = metadata();
    let first = tensor(10, "cuda", true);
    let mut equivalent = first.clone();
    // A fresh JSON object with a different source key order has the same typed
    // capability identity; each occurrence still has a distinct tensor view.
    equivalent["native_tmp"]["capability"]=serde_json::from_str(
        "{\"participant\":{\"component\":1,\"rank\":0},\"operation\":10,\"request\":3,\"owner\":{\"id\":9,\"epoch\":7}}" ).unwrap();
    info.insert(
        "native_input_views".into(),
        json!({"a":[first,17,equivalent]}),
    );
    info.insert("native_input_retained".into(), json!(true));
    let plan = parse(info, &binding(false)).unwrap();
    assert_eq!(plan.workspaces.len(), 1);
    assert_eq!(plan.workspaces[0].device, Device::cuda(2));
    assert_eq!(plan.workspaces[0].capabilities.len(), 1);
    assert_eq!(plan.close.retained_inputs.len(), 1);
    assert_eq!(plan.close.checkpoint_inputs, plan.close.retained_inputs);
    assert!(plan.close.transient.is_empty());
    let InputTree::Object(fields) = plan.inputs.unwrap() else {
        panic!("object projection")
    };
    let InputTree::Array(items) = &fields[0].1 else {
        panic!("array projection")
    };
    assert_eq!(items.len(), 3);
    assert!(matches!(&items[1],InputTree::Literal(value) if value==&json!(17)));
    for index in [0, 2] {
        assert!(matches!(&items[index],InputTree::Tensor(view)
        if view.workspace==0 && view.capability==0 && view.spec.shape==[4,2]));
    }
}

#[test]
fn request_plan_selects_consumer_by_worker_rank_and_rejects_missing_consumer() {
    let mut info = metadata();
    info.insert(
        "native_input_views".into(),
        json!({"__native_consumers__":[tensor(1,"cpu",true),tensor(2,"cuda:3",true)]}),
    );
    let mut worker = binding(false);
    worker.rank = 1;
    let plan = parse(info.clone(), &worker).unwrap();
    assert_eq!(plan.workspaces[0].device, Device::cuda(3));
    assert_eq!(plan.workspaces[0].capabilities[0].operation, 2);
    worker.rank = 2;
    assert!(parse(info, &worker).is_err());
}

#[test]
fn request_plan_rejects_binding_aliases_before_any_registry_or_io() {
    for other in [tensor(1, "cuda:0", true), tensor(1, "cpu", false)] {
        let mut info = metadata();
        info.insert(
            "native_input_views".into(),
            json!([tensor(1, "cpu", true), other]),
        );
        assert!(parse(info, &binding(false)).is_err());
    }
    let mut info = metadata();
    info.insert("native_input_views".into(), tensor(1, "cpu", false));
    info.insert("native_output_stream".into(), output(1, "ids"));
    assert!(parse(info, &binding(false)).is_err());
}

#[test]
fn request_plan_output_close_is_capability_wide_and_retained_safe() {
    let mut info = metadata();
    let mut primary = output(10, "ids");
    primary["names"] = json!(["ids", "other"]);
    primary["allocations_by_rank"][0]["other"] = primary["allocations_by_rank"][0]["ids"].clone();
    info.insert("native_output_stream".into(), primary);
    info.insert(
        "native_auxiliary_output_stream".into(),
        output(11, "hidden"),
    );
    info.insert("native_output_retained_groups".into(), json!(["auxiliary"]));
    let plan = parse(info, &binding(false)).unwrap();
    assert_eq!(plan.outputs.len(), 2);
    assert_eq!(plan.workspaces.len(), 1);
    assert_eq!(plan.workspaces[0].capabilities.len(), 2);
    assert_eq!(plan.outputs[0].fields.len(), 2);
    assert_eq!(
        plan.close.transient,
        vec![CapabilityRef {
            workspace: 0,
            capability: 0
        }]
    );
    assert!(plan.outputs[1].retained);
}

#[test]
fn request_plan_output_alias_errors_keep_retention_and_copy_contracts() {
    for (other, retained) in [
        ("native_auxiliary_output_stream", true),
        ("native_state_output_stream", false),
    ] {
        let mut info = metadata();
        info.insert("native_output_stream".into(), output(10, "ids"));
        info.insert(other.into(), output(10, "hidden"));
        if retained {
            info.insert("native_output_retained_groups".into(), json!(["auxiliary"]));
        }
        assert!(parse(info, &binding(false)).is_err());
    }
    let mut info = metadata();
    let mut value = output(1, "ids");
    value["names"] = json!(["ids", "missing"]);
    info.insert("native_output_stream".into(), value);
    assert!(parse(info, &binding(false)).is_err());
}

#[test]
fn request_plan_named_resources_slots_and_pool_coverage_preserve_full_domain() {
    let mut info = metadata();
    info.insert(
        "resources".into(),
        json!({"cache":{"kind":"kv","slots_by_pool":{"keys":[3,5],"values":[3,5]},
        "native_forward_handoff":handoff()}}),
    );
    let plan = parse(info.clone(), &binding(true)).unwrap();
    assert_eq!(plan.slots, vec![3, 5]);
    assert_eq!(plan.writers.len(), 1);
    assert_eq!(plan.writers[0].slots, vec![3, 5]);
    assert_eq!(plan.writers[0].local_pools, vec!["keys", "values"]);
    info.insert("slots".into(), json!([3, 5]));
    // A distinct flat field does not conflict with named slots_by_pool: the
    // selected pool table takes precedence, exactly as the existing adapter.
    assert!(parse(info.clone(), &binding(true)).is_ok());
    info.insert("slots_by_pool".into(), json!({}));
    assert!(parse(info, &binding(true)).is_err());
}

#[test]
fn request_plan_null_optional_slot_maps_preserve_production_fallback() {
    let mut info = metadata();
    info.insert("slots".into(), json!([5, 6]));
    info.insert("slots_by_pool".into(), Value::Null);
    info.insert("slots_by_rank".into(), Value::Null);
    info.insert("native_forward_handoff".into(), handoff());
    let plan = parse(info.clone(), &binding(true)).unwrap();
    assert_eq!(plan.slots, vec![5, 6]);
    info.insert("slots_by_rank".into(), json!({"0":[7,8]}));
    assert_eq!(parse(info, &binding(true)).unwrap().slots, vec![7, 8]);
}

#[test]
fn request_plan_input_range_is_checked_without_materializing_tensors() {
    let mut info = metadata();
    info.insert("input_start_len".into(), json!(2));
    assert_eq!(
        parse(info.clone(), &binding(false)).unwrap().input_range,
        2..4
    );
    for value in [json!(-1), json!(true), Value::Null, json!(5)] {
        let mut bad = info.clone();
        bad.insert("input_end_len".into(), value);
        assert!(parse(bad, &binding(false)).is_err());
    }
}

#[test]
fn request_plan_device_binding_uses_explicit_launch_ordinal_not_rank() {
    let mut worker = binding(false);
    worker.rank = 7;
    worker.default_cuda_ordinal = 3;
    for (value, expected) in [
        ("cpu", Device::Cpu),
        ("cuda:1", Device::cuda(1)),
        ("cuda", Device::cuda(3)),
        ("npu:2", Device::npu(2)),
        ("npu", Device::npu(3)),
    ] {
        let mut info = metadata();
        info.insert("native_input_views".into(), tensor(1, value, true));
        assert_eq!(parse(info, &worker).unwrap().workspaces[0].device, expected);
    }
    for value in ["ssd", "mps", "cuda:-1", "cuda:4294967296", ""] {
        let mut info = metadata();
        info.insert("native_input_views".into(), tensor(1, value, true));
        assert!(parse(info, &worker).is_err());
    }
}

#[test]
fn request_plan_grouped_state_does_not_require_token_completion_templates() {
    let mut info = metadata();
    info.insert("slots".into(), json!([5, 6]));
    let mut state = handoff();
    state.as_object_mut().unwrap().remove("first");
    state
        .as_object_mut()
        .unwrap()
        .remove("completion_templates");
    info.insert("native_forward_handoff".into(),json!({"version":2,"groups":[
        {"pools":["values"],"resource_group":{"group_id":"state","kind":"state_slots"},"handoff":state},
        {"pools":["keys"],"resource_group":{"group_id":"tokens","kind":"token_pages"},"handoff":handoff()}]}));
    let plan = parse(info, &binding(true)).unwrap();
    assert!(!plan.writers[0].publishable);
    assert!(plan.writers[0].completion.is_none());
    assert!(plan.writers[1].completion.is_some());
}

#[test]
fn request_plan_held_spans_keep_order_and_reject_gap_or_missing_history_delegate() {
    let mut info = metadata();
    info.insert("session_hold".into(), json!(true));
    let first = handoff();
    let mut second = handoff();
    second["first"] = json!(2);
    info.insert("native_forward_handoffs".into(), json!([first, second]));
    let plan = parse(info.clone(), &binding(true)).unwrap();
    assert_eq!(
        plan.writers
            .iter()
            .map(|writer| writer.first)
            .collect::<Vec<_>>(),
        vec![0, 2]
    );
    info["native_forward_handoffs"][1]["first"] = json!(3);
    assert!(parse(info.clone(), &binding(true)).is_err());
    info["native_forward_handoffs"][1]["first"] = json!(2);
    info.insert("sequence_has_history".into(), json!(true));
    info["native_forward_handoffs"][0]["ticket"] = json!("{}");
    assert!(parse(info, &binding(true)).is_err());
}

#[test]
fn request_plan_rejects_bad_tensors_legacy_inputs_and_strict_activation_fields() {
    let mut info = metadata();
    info.insert("native_input_views".into(), tensor(1, "cpu", true));
    for (field, value) in [("index", json!(-1)), ("read_only", Value::Null)] {
        let mut bad = info.clone();
        bad["native_input_views"]["native_tmp"][field] = value;
        assert!(parse(bad, &binding(false)).is_err());
    }
    let mut bad = info.clone();
    bad["native_input_views"]["native_tmp"]["spec"]["strides"] = json!([1]);
    assert!(parse(bad, &binding(false)).is_err());
    let mut legacy = metadata();
    legacy.insert("request_cache_input_tensors".into(), json!({}));
    assert!(parse(legacy, &binding(false)).is_err());
    info.insert(
        "native_activation_fences".into(),
        json!([{"capabilities":"[]","extra":0}]),
    );
    assert!(parse(info, &binding(false)).is_err());
}

fn restore_field(name: &str, operation: u64) -> Value {
    json!({"key":{"rank":0,"field":name},"bytes":32,
        "spec":{"dtype":"f32","shape":[4,2]},"index":0,"offset":0,
        "capability":cap(operation),"segments":[
            {"index":0,"offset":8,"bytes":16},
            {"index":1,"offset":0,"bytes":16}]})
}

#[test]
fn checkpoint_restore_uses_original_read_only_host_batch_and_deduplicated_claims() {
    let mut info = metadata();
    info.insert("native_input_retained".into(), json!(true));
    let mut remote = restore_field("other", 77);
    remote["key"]["rank"] = json!(1);
    info.insert(
        "native_state_restore".into(),
        json!({"kind":"checkpoint_restore",
        "end":64,"version":1,"chain":"state","fields":[
            restore_field("left",55),restore_field("right",55),remote]}),
    );
    let plan = parse(info, &binding(false)).unwrap();
    let restore = plan.restore.as_ref().unwrap();
    assert_eq!(restore.end, 64);
    assert_eq!(restore.fields.len(), 2);
    assert_eq!(restore.fields[0].source, restore.fields[1].source);
    assert_eq!(restore.fields[0].segments.len(), 2);
    assert_eq!(plan.workspaces.len(), 1);
    assert_eq!(plan.workspaces[0].device, Device::Cpu);
    assert!(plan.workspaces[0].read_only);
    assert_eq!(plan.workspaces[0].capabilities.len(), 1);
    assert_eq!(plan.close.transient, vec![restore.fields[0].source]);
    assert!(plan.close.retained_inputs.is_empty());
    assert!(!plan.metadata.contains_key("native_state_restore"));
}

#[test]
fn checkpoint_restore_rejects_incomplete_or_overflowed_segments_before_admission() {
    for corrupt in 0..4 {
        let mut info = metadata();
        let mut field = restore_field("state", 55);
        match corrupt {
            0 => field["segments"][1]["bytes"] = json!(15),
            1 => field["segments"][0]["offset"] = json!(u64::MAX),
            2 => field["segments"][0]["bytes"] = json!(0),
            _ => field["spec"]["shape"] = json!([4, 3]),
        }
        info.insert(
            "native_state_restore".into(),
            json!({"kind":"checkpoint_restore",
            "end":64,"fields":[field]}),
        );
        assert!(parse(info, &binding(false)).is_err());
    }
}

#[test]
fn checkpoint_restore_keeps_original_separate_batch_alias_exclusion() {
    for read_only in [false, true] {
        let mut info = metadata();
        info.insert("native_input_views".into(), tensor(55, "cpu", read_only));
        info.insert(
            "native_state_restore".into(),
            json!({"kind":"checkpoint_restore",
            "end":64,"fields":[restore_field("state",55)]}),
        );
        assert!(parse(info, &binding(false)).is_err());
    }
    let mut info = metadata();
    let mut field = restore_field("state", 55);
    field.as_object_mut().unwrap().remove("segments");
    info.insert(
        "native_state_restore".into(),
        json!({"kind":"checkpoint_restore",
        "end":64,"fields":[field]}),
    );
    let plan = parse(info, &binding(false)).unwrap();
    let field = &plan.restore.as_ref().unwrap().fields[0];
    assert_eq!(field.segments.len(), 1);
    assert_eq!(field.segments[0].bytes, 32);
}

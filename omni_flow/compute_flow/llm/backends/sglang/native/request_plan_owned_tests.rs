//! Compare owned normalization with the exact former implementation. The
//! remaining parser is shared, including every slot and authority check.
use super::*;
use serde_json::json;

fn original_normalized(info: &Map<String, Value>) -> Result<Map<String, Value>> {
    let mut result = info.clone();
    let Some(resources) = result.remove("resources") else {
        return Ok(result);
    };
    let resources = object(&resources, "resources")?;
    if resources.is_empty() {
        return Err(invalid("native resources must be nonempty"));
    }
    let mut kinds = BTreeSet::new();
    for (name, descriptor) in resources {
        if name.is_empty() {
            return Err(invalid("empty resource name"));
        }
        let descriptor = object(descriptor, "resource descriptor")?;
        let kind = required(descriptor, "kind")?
            .as_str()
            .ok_or_else(|| invalid("resource kind must be a string"))?;
        let allowed: &[&str] = match kind {
            "history" => &["history_read", "history_read_by_rank", "history_write"],
            "kv" => &[
                "allocation_layout", "slots", "slots_by_rank", "slots_by_pool",
                "slot_token_offset", "page_ids", "kv_content_lookahead",
                "native_forward_handoff", "native_forward_handoffs",
            ],
            _ => return Err(invalid("unsupported resource kind")),
        };
        if !kinds.insert(kind) {
            return Err(invalid("duplicate resource kind"));
        }
        for (key, value) in descriptor {
            if key == "kind" { continue; }
            if !allowed.contains(&key.as_str()) || result.contains_key(key) {
                return Err(invalid("unknown or duplicated resource authority field"));
            }
            result.insert(key.clone(), value.clone());
        }
    }
    Ok(result)
}

fn binding(kv_enabled: bool) -> WorkerBinding {
    WorkerBinding { rank: 0, page_size: 64, kv_pools: vec!["keys".into(), "values".into()],
        kv_enabled, tp_size: 1, attn_tp_size: 1, default_cuda_ordinal: 0 }
}

fn original_parse(info: &Map<String, Value>, binding: &WorkerBinding) -> Result<RequestPlan> {
    if binding.page_size == 0 {
        return Err(invalid("worker page size must be positive"));
    }
    RequestPlan::parse_normalized(original_normalized(info)?, binding)
}

fn assert_plans_same(current: RequestPlan, original: RequestPlan) {
    assert_eq!(serde_json::to_vec(&current.metadata).unwrap(), serde_json::to_vec(&original.metadata).unwrap());
    assert_eq!(current.slots, original.slots);
    assert_eq!(current.session_hold, original.session_hold);
    assert_eq!(current.prefix_len, original.prefix_len);
    assert_eq!(current.prefill_len, original.prefill_len);
    assert_eq!(current.input_range, original.input_range);
    assert_eq!(current.activation_capabilities, original.activation_capabilities);
    assert_eq!(current.writers.len(), original.writers.len());
    for (current, original) in current.writers.iter().zip(&original.writers) {
        assert_eq!(current.original_authority, original.original_authority);
        assert_eq!(current.original_ticket, original.original_ticket);
        assert_eq!(current.capabilities, original.capabilities);
        assert_eq!(current.local_pools, original.local_pools);
        assert_eq!(current.first, original.first);
        assert_eq!(current.slots, original.slots);
        assert_eq!(current.publication_delegate, original.publication_delegate);
        assert_eq!(current.publishable, original.publishable);
        assert_eq!(current.resource_group.is_some(), original.resource_group.is_some());
        if let (Some(current), Some(original)) = (&current.resource_group, &original.resource_group) {
            assert_eq!(current.group_id, original.group_id);
            assert_eq!(current.kind, original.kind);
        }
        assert_eq!(current.completion.is_some(), original.completion.is_some());
        if let (Some(current), Some(original)) = (&current.completion, &original.completion) {
            assert_eq!(current.first, original.first);
            assert_eq!(current.original_wire, original.original_wire);
        }
    }
    // These fixtures deliberately have no tensor IO. Other request_plan_tests
    // exercise input/output/history parsing through the same owned entry point.
    assert!(current.inputs.is_none() && original.inputs.is_none());
    assert!(current.outputs.is_empty() && original.outputs.is_empty());
    assert!(current.restore.is_none() && original.restore.is_none());
    assert!(current.workspaces.is_empty() && original.workspaces.is_empty());
    assert_eq!(current.close.transient, original.close.transient);
    assert_eq!(current.close.retained_inputs, original.close.retained_inputs);
    assert_eq!(current.close.checkpoint_inputs, original.close.checkpoint_inputs);
}

fn assert_same(info: Map<String, Value>, binding: &WorkerBinding) {
    match (original_normalized(&info), normalized_owned(info.clone())) {
        (Ok(original), Ok(current)) => assert_eq!(serde_json::to_vec(&current).unwrap(), serde_json::to_vec(&original).unwrap()),
        (Err(original), Err(current)) => assert_eq!(format!("{current:?}"), format!("{original:?}")),
        _ => panic!("owned normalization changed success/error semantics: {info:?}"),
    }
    match (original_parse(&info, binding), RequestPlan::parse_owned(info, binding)) {
        (Ok(original), Ok(current)) => assert_plans_same(current, original),
        (Err(original), Err(current)) => assert_eq!(format!("{current:?}"), format!("{original:?}")),
        _ => panic!("owned request parsing changed success/error semantics"),
    }
}

#[test]
fn request_plan_owned_normalization_matches_original_named_flat_and_errors() {
    for resources in [
        None, Some(Value::Null), Some(json!([])), Some(json!("kv")), Some(json!({})),
        Some(json!({"":null})), Some(json!({"cache":null})), Some(json!({"cache":{}})),
        Some(json!({"cache":{"kind":null}})), Some(json!({"cache":{"kind":"unknown"}})),
        Some(json!({"cache":{"kind":"kv","slots":[3,5]}})),
        Some(json!({"cache":{"kind":"kv","slots_by_pool":{"keys":[3,5],"values":[3,5]}}})),
        Some(json!({"history":{"kind":"history","history_read":{},"history_write":{"note":u128::MAX}}})),
        Some(json!({"history":{"kind":"history","history_read":{}},"cache":{"kind":"kv","slots":[3,5]}})),
        Some(json!({"cache":{"kind":"kv","slots":[3,5],"unknown":0}})),
        Some(json!({"history":{"kind":"history","slots":[3,5]}})),
        Some(json!({"a":{"kind":"kv"},"b":{"kind":"kv","unknown":0}})),
        Some(json!({"a":{"kind":"history"},"b":{"kind":"history"}})),
    ] {
        for flat in [false, true] { for invalid_page_size in [false, true] {
            let mut info = json!({"prefill_len":4,"prefix_len":0,"business":{"opaque":u128::MAX}}).as_object().unwrap().clone();
            if let Some(resources) = &resources { info.insert("resources".into(), resources.clone()); }
            if flat { info.insert("slots".into(), json!([7,9])); }
            let mut worker = binding(false);
            if invalid_page_size { worker.page_size = 0; }
            assert_same(info, &worker);
        }}
    }
}

fn large_metadata(named: bool) -> (Map<String, Value>, WorkerBinding) {
    let pools = (0..27).map(|index| format!("pool-{index}")).collect::<Vec<_>>();
    let slots_by_pool = pools.iter().map(|pool| (pool.clone(), json!((0..1024u32).collect::<Vec<_>>())))
        .collect::<Map<_, _>>();
    let caps = pools.iter().enumerate().map(|(index, pool)| json!({"owner":{"epoch":7,"id":9},
        "request":3,"operation":1,"participant":{"rank":0,"component":index},"pool":pool})).collect::<Vec<_>>();
    let authority = serde_json::to_string(&json!({"receipt":{"branches":(0..27).map(|index|
        json!({"branch":index,"assignment":{"read_slots":(0..960).collect::<Vec<_>>(),"cow_slot":null,
            "private_slots":(960..1024).collect::<Vec<_>>()}})).collect::<Vec<_>>()}})).unwrap();
    let mut resource = Map::from_iter([
        ("kind".into(), json!("kv")),
        ("slots_by_pool".into(), Value::Object(slots_by_pool)),
        ("native_forward_handoff".into(), json!({"authority":null,"ticket":"{\"publication_delegate\":0}",
            "capabilities":serde_json::to_string(&caps).unwrap(),"first":960,"slots":[],"completion_templates":"[]"})),
    ]);
    resource.get_mut("native_forward_handoff").unwrap()["authority"] = Value::String(authority);
    let mut info = json!({"prefill_len":65536,"prefix_len":61440,"business":{"ids":[u128::MAX,17],"text":"owned🙂"}})
        .as_object().unwrap().clone();
    if named {
        info.insert("resources".into(), Value::Object(Map::from_iter([("cache".into(), Value::Object(resource))])));
    } else {
        resource.remove("kind");
        info.extend(resource);
    }
    let mut worker = binding(true);
    worker.kv_pools = pools;
    (info, worker)
}

#[test]
fn request_plan_owned_keeps_27_component_vec_and_string_storage() {
    for named in [false, true] {
        let (info, worker) = large_metadata(named);
        let resource = if named { info["resources"]["cache"].as_object().unwrap() } else { &info };
        let pointers = resource["slots_by_pool"].as_object().unwrap().iter().map(|(pool, slots)|
            (pool.clone(), slots.as_array().unwrap().as_ptr(), slots[0].as_number().unwrap().as_str().as_ptr()))
            .collect::<Vec<_>>();
        let authority = resource["native_forward_handoff"]["authority"].as_str().unwrap().as_ptr();
        let business_array = info["business"]["ids"].as_array().unwrap().as_ptr();
        let business_number = info["business"]["ids"][0].as_number().unwrap().as_str().as_ptr();
        let business_text = info["business"]["text"].as_str().unwrap().as_ptr();
        let original = original_normalized(&info).unwrap();
        let normalized = normalized_owned(info).unwrap();
        assert_eq!(serde_json::to_vec(&normalized).unwrap(), serde_json::to_vec(&original).unwrap());
        for (pool, array, number) in pointers {
            let slots = &normalized["slots_by_pool"][&pool];
            assert_eq!(slots.as_array().unwrap().as_ptr(), array);
            assert_eq!(slots[0].as_number().unwrap().as_str().as_ptr(), number);
        }
        assert_eq!(normalized["native_forward_handoff"]["authority"].as_str().unwrap().as_ptr(), authority);
        let current = RequestPlan::parse_owned(normalized, &worker).unwrap();
        let original = RequestPlan::parse_normalized(original, &worker).unwrap();
        assert_eq!(current.metadata["business"]["ids"].as_array().unwrap().as_ptr(), business_array);
        assert_eq!(current.metadata["business"]["ids"][0].as_number().unwrap().as_str().as_ptr(), business_number);
        assert_eq!(current.metadata["business"]["text"].as_str().unwrap().as_ptr(), business_text);
        assert_plans_same(current, original);
    }
}

#[test]
fn request_plan_owned_preserves_native_slot_and_handoff_failures() {
    let (info, worker) = large_metadata(true);
    assert_same(info.clone(), &worker);
    for (key, value) in [
        ("slots_by_pool", json!({"pool-0":[1]})),
        ("slots_by_pool", json!({"pool-0":[-1]})),
        ("native_forward_handoff", Value::Null),
        ("native_forward_handoff", json!({"authority":"not-json","ticket":"{}","capabilities":"[]","completion_templates":"[]"})),
    ] {
        let mut invalid = info.clone();
        invalid.get_mut("resources").unwrap()["cache"][key] = value;
        assert_same(invalid, &worker);
    }
    for (key, value) in [
        ("authority", json!("not-json")),
        ("ticket", json!("{")),
        ("capabilities", json!("[]")),
        ("completion_templates", json!("{")),
    ] {
        let mut invalid = info.clone();
        invalid.get_mut("resources").unwrap()["cache"]["native_forward_handoff"][key] = value;
        assert_same(invalid, &worker);
    }
    let mut mismatched = info;
    mismatched.get_mut("resources").unwrap()["cache"]["slots_by_pool"]["pool-26"][0] = json!(2048);
    assert_same(mismatched, &worker);
}

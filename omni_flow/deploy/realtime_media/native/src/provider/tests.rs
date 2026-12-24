use super::*;
#[test]
fn native_compute_frame_preserves_body_and_rejects_truncation() {
    let header =
        serde_json::to_vec(&json!({"owner":"owner","operation":"probability","options":{}}))
            .unwrap();
    let mut bytes = (header.len() as u32).to_le_bytes().to_vec();
    bytes.extend(&header);
    bytes.extend([0, 128, 255, 127]);
    let frame = decode(bytes.clone()).unwrap();
    assert_eq!(frame.body, [0, 128, 255, 127]);
    assert_eq!(frame.id, "owner");
    bytes[..4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode(bytes).is_err());
    assert!(decode(vec![0, 0, 0]).is_err());
}
#[test]
fn auto_fallback_matches_original_exception_classes_and_not_physical_unknown() {
    for kind in [Kind::Load, Kind::Runtime] {
        assert!(Failure::new(kind, "expected constructor capability failure").permits_fallback());
    }
    for kind in [Kind::Assertion, Kind::Invalid] {
        assert!(!Failure::new(kind, "original exception not caught by auto").permits_fallback());
    }
    let unknown = Outcome::unknown("physical completion unavailable");
    assert!(!unknown.physical_confirmed);
    assert!(!unknown.result.unwrap_err().permits_fallback());
    assert!(
        Outcome::from_result(Err(Failure::new(Kind::Runtime, "known error"))).physical_confirmed
    );
}
#[test]
fn option_conversion_preserves_python_truthiness_and_threshold() {
    for value in [
        json!(false),
        Value::Null,
        json!(0),
        json!(""),
        json!([]),
        json!({}),
    ] {
        assert!(!truthy(&value));
    }
    for value in [json!(true), json!(1), json!("false"), json!([0])] {
        assert!(truthy(&value));
    }
    assert_eq!(threshold(&json!({})).unwrap(), 0.5);
    assert_eq!(threshold(&json!({"threshold":"0.62"})).unwrap(), 0.62);
    assert!(threshold(&json!({"threshold":null})).is_err());
}
fn frame(id: &str, operation: &str, options: Value, body: &[u8]) -> Vec<u8> {
    let header =
        serde_json::to_vec(&json!({"owner":id,"operation":operation,"options":options})).unwrap();
    let mut bytes = (header.len() as u32).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(body);
    bytes
}
fn golden() -> Value {
    pyo3::prepare_freethreaded_python();
    let path = std::env::var_os("OMNI_FLOW_REALTIME_MEDIA_PARITY")
        .expect("actual SDK/checkpoint/audio parity fixture required; no fake detector fallback");
    let data:Value=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(data["numerical_abi"],2,"stale provider corpus cannot validate the VAD-only ABI");
    data
}
async fn observed(
    service: &ComputeService,
    id: &str,
    op: &str,
    options: Value,
    body: &[u8],
) -> Value {
    serde_json::from_slice(&service.call(frame(id, op, options, body)).await).unwrap()
}
fn assert_probability(actual: &Value, expected: &Value) {
    let actual = actual["value"]
        .as_f64()
        .expect("native probability success");
    let expected = expected.as_f64().unwrap();
    assert_eq!(
        (actual as f32).to_bits(),
        (expected as f32).to_bits(),
        "native and original provider probabilities differ"
    );
}
#[test]
#[ignore = "actual standalone ORT/TEN/LibTorch component and unchanged-Python generated parity corpus required"]
fn actual_provider_probabilities_and_reset_match_original() {
    let data = golden();
    task::block_on(async {
        for row in data["cases"].as_array().unwrap() {
            let mut config = data["configuration"].clone();
            config["provider"] = row["provider"].clone();
            let service = ComputeService::new(config, None).unwrap();
            let opened = observed(&service, "parity", "open", row["options"].clone(), &[]).await;
            assert_eq!(opened["value"], row["descriptor"]);
            for (index,operation) in row["operations"].as_array().unwrap().iter().enumerate() {
                let body: Vec<u8> = serde_json::from_value(operation["bytes"].clone()).unwrap();
                let op = operation["operation"].as_str().unwrap();
                assert!(matches!(op,"probability"|"reset"),"unexpected/stale parity operation");
                let actual = observed(&service, "parity", op, Value::Null, &body).await;
                if op == "probability" {
                    assert_eq!(actual["value"].as_f64().map(|v|(v as f32).to_bits()),
                        operation["value"].as_f64().map(|v|(v as f32).to_bits()),
                        "provider={} options={} operation={index} actual={actual} expected={}",
                        row["provider"],row["options"],operation["value"]);
                    assert_probability(&actual, &operation["value"]);
                } else {
                    assert_eq!(actual["value"], operation["value"]);
                    assert!(actual.get("error").is_none());
                }
            }
            assert_eq!(
                observed(&service, "parity", "close", Value::Null, &[]).await,
                json!({"value":null})
            );
            assert_eq!(service.statistics().unwrap()["active_instances"], 0);
            assert_eq!(service.statistics().unwrap()["python_calls"], 0);
        }
    });
}
#[test]
#[ignore = "actual native provider + original PCM parity corpus; tests accepted FIFO and observer cancellation, not simulated inference"]
fn actual_fifo_keeps_dropped_observer_execution_and_cross_session_state_independent() {
    let data = golden();
    let row = &data["cases"][0];
    let operations = row["operations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|op| op["operation"] == "probability")
        .take(2)
        .collect::<Vec<_>>();
    assert_eq!(operations.len(), 2);
    let mut config = data["configuration"].clone();
    config["provider"] = row["provider"].clone();
    let service = ComputeService::new(config, None).unwrap();
    task::block_on(async {
        for id in ["first", "second"] {
            let opened = service.call(frame(id, "open", row["options"].clone(), &[]));
            drop(opened);
        }
        for (index, operation) in operations.iter().enumerate() {
            let bytes: Vec<u8> = serde_json::from_value(operation["bytes"].clone()).unwrap();
            for id in ["first", "second"] {
                let observer = service.call(frame(id, "probability", Value::Null, &bytes));
                if index == 0 {
                    drop(observer);
                } else {
                    let actual: Value = serde_json::from_slice(&observer.await).unwrap();
                    assert_probability(&actual, &operation["value"]);
                }
            }
        }
        for id in ["first", "second"] {
            assert!(observed(&service, id, "close", Value::Null, &[])
                .await
                .get("error")
                .is_none());
        }
        assert_eq!(service.statistics().unwrap()["active_instances"], 0);
    });
}
#[test]
#[ignore = "actual native provider component; accepted service Drop must join original FIFO without a new owner"]
fn actual_service_drop_drains_original_instance_and_releases_retained_root() {
    let data = golden();
    let mut config = data["configuration"].clone();
    config["provider"] = json!("silero");
    let service = ComputeService::new(config, None).unwrap();
    let owner = service.owner.clone();
    let weak = Arc::downgrade(&owner);
    let observer = service.call(frame("drop", "open", json!({"onnx":true}), &[]));
    drop(observer);
    let instance = owner.state.lock().unwrap().instances["drop"].clone();
    drop(service);
    let receipt = instance.admission.lock().unwrap().tail.clone().unwrap();
    let outcome = task::block_on(receipt.observe(true)).unwrap().unwrap();
    assert!(outcome.physical_confirmed);
    assert!(outcome.result.is_ok());
    assert!(owner.state.lock().unwrap().instances.is_empty());
    assert!(owner.retained.lock().unwrap().is_none());
    drop(owner);
    assert!(weak.upgrade().is_none());
}
#[test]
#[ignore = "actual component required; known operation failure must not poison original instance or bypass close"]
fn actual_known_error_allows_next_operation_and_original_close() {
    let data = golden();
    let service = ComputeService::new(data["configuration"].clone(), None).unwrap();
    task::block_on(async {
        assert!(
            observed(&service, "error", "open", json!({"onnx":true}), &[])
                .await
                .get("error")
                .is_none()
        );
        let error = observed(&service, "error", "unsupported", Value::Null, &[]).await;
        assert_eq!(error["native_error"]["physical_confirmed"], true);
        assert!(observed(&service, "error", "reset", Value::Null, &[])
            .await
            .get("error")
            .is_none());
        assert!(observed(&service, "error", "close", Value::Null, &[])
            .await
            .get("error")
            .is_none());
        assert_eq!(service.statistics().unwrap()["active_instances"], 0);
    });
}
#[test]
#[ignore = "run in isolated libtest process: injected Unknown is intentionally fatal, not normal drain evidence"]
fn actual_unknown_keeps_original_model_instance_and_retained_root() {
    let data = golden();
    let service = ComputeService::new(data["configuration"].clone(), None).unwrap();
    task::block_on(async {
        assert!(
            observed(&service, "unknown", "open", json!({"onnx":true}), &[])
                .await
                .get("error")
                .is_none()
        );
        let instance = service.owner.state.lock().unwrap().instances["unknown"].clone();
        instance.admission.lock().unwrap().unknown = Some(Failure::unknown(
            "injected original physical outcome unavailable",
        ));
        let close = observed(&service, "unknown", "close", Value::Null, &[]).await;
        assert_eq!(close["native_error"]["physical_confirmed"], false);
        assert!(instance.model.lock().unwrap().detector.is_some());
        assert!(service.owner.retained.lock().unwrap().is_some());
        let statistics = service.statistics().unwrap();
        assert_eq!(statistics["unconfirmed_instances"][0]["owner"], "unknown");
        assert_eq!(
            statistics["unconfirmed_instances"][0]["physical_confirmed"],
            false
        );
        assert!(statistics["unconfirmed_instances"][0]["diagnostic"]
            .as_str()
            .unwrap()
            .contains("injected original physical"));
    });
    // No fake recovery/close. This isolated process intentionally retains its
    // original owner; it does not claim an actual crashed native kernel fence.
}

#[test]
fn explicit_ten_without_library_rejects_before_native_assets_or_owner_creation() {
    // No library path is supplied: this must return before loading any shim or
    // allocating an Owner, not manufacture a self-root for a startup rejection.
    let error = ComputeService::new(json!({"provider":"ten_vad"}), None)
        .err()
        .unwrap();
    assert_eq!(error.kind, Kind::Load);
    assert!(error.physical_confirmed);
}

#[test]
#[ignore = "actual native component required; no accepted operation must create an owner self-root"]
fn actual_never_accepted_or_already_closed_owner_has_no_retained_root() {
    let data = golden();
    let service = ComputeService::new(data["configuration"].clone(), None).unwrap();
    let weak = Arc::downgrade(&service.owner);
    assert!(service.owner.retained.lock().unwrap().is_none());
    task::block_on(async {
        let rejected = observed(&service, "not-open", "probability", Value::Null, &[]).await;
        assert!(rejected.get("error").is_some());
        for _ in 0..2 {
            assert_eq!(
                observed(&service, "not-open", "close", Value::Null, &[]).await,
                json!({"value": null})
            );
        }
    });
    assert_eq!(service.statistics().unwrap()["accepted_executions"], 0);
    assert!(service.owner.retained.lock().unwrap().is_none());
    drop(service);
    assert!(weak.upgrade().is_none());
}

#[test]
#[ignore = "actual original ONNX and JIT checkpoints required; TEN absence is a real load error, not a fake detector"]
fn actual_auto_missing_ten_preserves_selected_silero_backend_and_original_close() {
    let data = golden();
    task::block_on(async {
        for row in data["cases"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["provider"] == "silero")
        {
            let mut config = data["configuration"].clone();
            config["provider"] = json!("auto");
            config["ten_vad_library"] = json!("");
            let service = ComputeService::new(config, None).unwrap();
            assert_eq!(
                observed(&service, "auto", "open", row["options"].clone(), &[]).await["value"],
                row["descriptor"]
            );
            for operation in row["operations"].as_array().unwrap().iter().take(2) {
                let bytes: Vec<u8> = serde_json::from_value(operation["bytes"].clone()).unwrap();
                assert_probability(
                    &observed(&service, "auto", "probability", Value::Null, &bytes).await,
                    &operation["value"],
                );
            }
            assert_eq!(
                observed(&service, "auto", "close", Value::Null, &[]).await,
                json!({"value": null})
            );
            assert!(service.owner.retained.lock().unwrap().is_none());
        }
    });
}

#[test]
#[ignore = "actual component required; accepted failed initialization remains an original instance until real close"]
fn actual_known_open_failure_keeps_original_instance_until_confirmed_close() {
    let data = golden();
    let mut configuration = data["configuration"].clone();
    configuration["provider"] = json!("auto");
    let service = ComputeService::new(configuration, None).unwrap();
    task::block_on(async {
        // Original TEN float(None) is not an auto-fallback exception. It is
        // accepted work but no model/kernel has started, not physical Unknown.
        let rejected = observed(
            &service,
            "bad-init",
            "open",
            json!({"threshold": null}),
            &[],
        )
        .await;
        assert_eq!(rejected["native_error"]["physical_confirmed"], true);
        assert_eq!(rejected["native_error"]["kind"], "Invalid");
        let instance = service.owner.state.lock().unwrap().instances["bad-init"].clone();
        assert!(instance.model.lock().unwrap().detector.is_none());
        assert!(service.owner.retained.lock().unwrap().is_some());
        assert_eq!(
            observed(&service, "bad-init", "close", Value::Null, &[]).await,
            json!({"value": null})
        );
        assert!(service.owner.state.lock().unwrap().instances.is_empty());
        assert!(service.owner.retained.lock().unwrap().is_none());
    });
}

#[test]
#[ignore = "actual provider required; observer holds GIL throughout native inference and physical close"]
fn actual_probability_and_original_close_complete_while_observer_holds_gil() {
    let data = golden();
    let row = &data["cases"][0];
    let mut config = data["configuration"].clone();
    config["provider"] = row["provider"].clone();
    let service = ComputeService::new(config, None).unwrap();
    let opened = task::block_on(observed(
        &service,
        "gil",
        "open",
        row["options"].clone(),
        &[],
    ));
    assert_eq!(opened["value"], row["descriptor"]);
    let first = &row["operations"][0];
    let bytes: Vec<u8> = serde_json::from_value(first["bytes"].clone()).unwrap();
    pyo3::Python::with_gil(|_py| {
        for (operation, body) in [("probability", bytes.as_slice()), ("close", &[][..])] {
            let future = service.call(frame("gil", operation, Value::Null, body));
            let (sent, received) = std::sync::mpsc::channel();
            let pending = task::submit_owned(async move {
                sent.send(future.await).unwrap();
            })
            .unwrap();
            let response = received
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap();
            let result: Value = serde_json::from_slice(&response).unwrap();
            assert!(result.get("error").is_none(), "{result}");
            if operation == "probability" {
                assert_probability(&result, &first["value"]);
            }
            drop(pending);
        }
    });
    assert_eq!(service.statistics().unwrap()["active_instances"], 0);
    assert!(service.owner.retained.lock().unwrap().is_none());
}

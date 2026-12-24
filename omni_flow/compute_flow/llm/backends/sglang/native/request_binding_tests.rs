use super::*;
use crate::request_plan::WorkerBinding;
use serde_json::json;

fn capability() -> ProducerAttach {
    serde_json::from_value(json!({"owner":{"epoch":2,"id":3},"request":4,
        "operation":5,"participant":{"rank":0,"component":1}}))
    .unwrap()
}

fn plan(inputs: Option<serde_json::Value>) -> Arc<RequestPlan> {
    let mut info = json!({"prefix_len":0,"prefill_len":4})
        .as_object()
        .unwrap()
        .clone();
    if let Some(inputs) = inputs {
        info.insert("native_input_views".into(), inputs);
    }
    Arc::new(
        RequestPlan::parse(
            &info,
            &WorkerBinding {
                rank: 0,
                page_size: 64,
                kv_pools: vec![],
                kv_enabled: false,
                tp_size: 1,
                attn_tp_size: 1,
                default_cuda_ordinal: 1,
            },
        )
        .unwrap(),
    )
}

fn tensor(device: &str, operation: u64) -> serde_json::Value {
    let mut cap = serde_json::to_value(capability()).unwrap();
    cap["operation"] = json!(operation);
    json!({"device":device,"native_tmp":{"capability":cap,"index":0,
        "read_only":true,"spec":{"dtype":"f32","shape":[4,1]}}})
}

#[test]
fn resolved_workspace_binding_checks_cpu_cuda_stream_and_read_only_contracts() {
    let cpu = WorkspacePlan {
        device: Device::Cpu,
        read_only: true,
        capabilities: vec![],
    };
    let cpu_binding = ResolvedWorkspaceBinding {
        ordinal: 0,
        host: true,
        stream: 0,
        read_only: true,
    };
    assert!(cpu_binding.validate(&cpu).is_ok());
    assert!(ResolvedWorkspaceBinding {
        stream: 1,
        ..cpu_binding
    }
    .validate(&cpu)
    .is_err());
    assert!(ResolvedWorkspaceBinding {
        ordinal: 1,
        ..cpu_binding
    }
    .validate(&cpu)
    .is_err());
    assert!(ResolvedWorkspaceBinding {
        read_only: false,
        ..cpu_binding
    }
    .validate(&cpu)
    .is_err());
    let cuda = WorkspacePlan {
        device: Device::cuda(2),
        read_only: false,
        capabilities: vec![],
    };
    let cuda_binding = ResolvedWorkspaceBinding {
        ordinal: 2,
        host: false,
        stream: 17,
        read_only: false,
    };
    assert!(cuda_binding.validate(&cuda).is_ok());
    assert!(ResolvedWorkspaceBinding {
        ordinal: 0,
        ..cuda_binding
    }
    .validate(&cuda)
    .is_err());
    assert!(ResolvedWorkspaceBinding {
        host: true,
        ..cuda_binding
    }
    .validate(&cuda)
    .is_err());
}

#[test]
fn native_claim_of_missing_entry_never_imports_or_creates_a_registry_entry() {
    let registry = Arc::new(Registry::default());
    let result = registry.claim_prepared(
        capability(),
        ResolvedWorkspaceBinding {
            ordinal: 0,
            host: true,
            stream: 0,
            read_only: true,
        },
    );
    assert!(result.is_err());
    assert!(registry.entries.lock().is_empty());
}

#[test]
fn malformed_workspace_batch_is_rejected_before_claiming_any_entry() {
    pyo3::prepare_freethreaded_python();
    let registry = Arc::new(Registry::default());
    let plan = plan(Some(json!([tensor("cpu", 5), tensor("cuda:1", 6)])));
    assert!(PreparedRequestProjection::claim(&registry, plan.clone(), &[]).is_err());
    let result = PreparedRequestProjection::claim(
        &registry,
        plan,
        &[
            ResolvedWorkspaceBinding {
                ordinal: 0,
                host: true,
                stream: 0,
                read_only: true,
            },
            ResolvedWorkspaceBinding {
                ordinal: 0,
                host: true,
                stream: 0,
                read_only: true,
            },
        ],
    );
    let error = match result {
        Ok(_) => panic!("mismatched topology accepted"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("binding differs"));
    assert!(registry.entries.lock().is_empty());
}

#[test]
fn rpc_only_projection_needs_no_synthetic_anchor_and_cannot_reopen_after_clear() {
    pyo3::prepare_freethreaded_python();
    omni_native_runtime::bindings::python::with_python(|py| {
        let registry = Arc::new(Registry::default());
        let mut projection = PreparedRequestProjection::claim(&registry, plan(None), &[]).unwrap();
        assert_eq!(projection.plan().prefill_len, 4);
        assert!(projection.take_terminal_claims().is_err());
        projection.clear_compute_views(py).unwrap();
        assert!(projection.take_terminal_claims().unwrap().is_empty());
        assert!(projection.materialize_compute_views(py).is_err());
        assert!(registry.entries.lock().is_empty());
    });
}

#[test]
fn shared_compute_container_clear_is_visible_to_all_borrowers() {
    // Container ownership only. This test makes no physical IO/fence claim.
    pyo3::prepare_freethreaded_python();
    omni_native_runtime::bindings::python::with_python(|py| {
        let registry = Arc::new(Registry::default());
        let mut projection = PreparedRequestProjection::claim(&registry, plan(None), &[]).unwrap();
        let root = PyDict::new(py);
        let child = PyDict::new(py);
        child.set_item("numerical_leaf", 7).unwrap();
        let sequence = PyList::empty(py);
        sequence.append(&child).unwrap();
        root.set_item("nested", &sequence).unwrap();
        let outputs = PyDict::new(py);
        outputs.set_item("ids", 11).unwrap();
        projection.views = Some(MaterializedComputeViews {
            inputs: Some(root.clone().into_any().unbind()),
            outputs: vec![ComputeOutputTensors {
                name: "primary".into(),
                tensors: outputs.clone().unbind(),
            }],
        });
        projection.state = ProjectionState::Materialized;
        projection.clear_compute_views(py).unwrap();
        assert!(root.is_empty());
        assert!(child.is_empty());
        assert!(sequence.is_empty());
        assert!(outputs.is_empty());
        assert!(projection.take_terminal_claims().unwrap().is_empty());
    });
}

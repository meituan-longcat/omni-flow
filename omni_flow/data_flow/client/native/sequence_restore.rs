//! Thin pure-data boundary; restore semantics live in the shared Rust contract.
use omni_flow_data_flow_v2::global_param::checkpoint::restore::{
    RestoreContract, RestoreEvidence, RestoreMember,
};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::PyValueError, prelude::*};
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    max_end: u64,
    members: Vec<RestoreMember>,
    evidence: Vec<RestoreEvidence>,
}
#[pyfunction]
pub fn resolve_sequence_restore(py: Python<'_>, query_json: String) -> PyResult<Option<u64>> {
    if query_json.len() > 1024 * 1024 {
        return Err(PyValueError::new_err("restore query exceeds 1 MiB"));
    }
    py.without_gil(|| {
        let query: Query =
            serde_json::from_str(&query_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        RestoreContract::new(query.members)
            .and_then(|contract| contract.select(query.max_end, &query.evidence))
            .map_err(crate::client::error)
    })
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CaptureQuery {
    policy: omni_flow_data_flow_v2::global_param::checkpoint::retention::RetentionPolicy,
    previous_end: u64,
    accepted_end: u64,
    terminal: bool,
}
/// Pure pre-compute plan. No Python retention state or IO executor is created.
#[pyfunction]
pub fn plan_sequence_capture(py: Python<'_>, query_json: String) -> PyResult<Vec<u64>> {
    if query_json.len() > 4096 {
        return Err(PyValueError::new_err("capture query exceeds 4 KiB"));
    }
    py.without_gil(|| {
        let query: CaptureQuery = serde_json::from_str(&query_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        query.policy.capture_ends(query.previous_end, query.accepted_end, query.terminal)
            .map_err(crate::client::error)
    })
}

#[pyfunction]
#[pyo3(signature=(query_json,bounded=false))]
pub fn plan_checkpoint_staging(py: Python<'_>, query_json: String, bounded:bool) -> PyResult<String> {
    if query_json.len() > 4096 {
        return Err(PyValueError::new_err("staging query exceeds 4 KiB"));
    }
    py.without_gil(|| {
        use omni_flow_data_flow_v2::global_param::checkpoint::retention::CheckpointStagingSpec;
        let spec: CheckpointStagingSpec = serde_json::from_str(&query_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        serde_json::to_string(&(if bounded {spec.plan_bounded()} else {spec.plan()}).map_err(crate::client::error)?)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })
}

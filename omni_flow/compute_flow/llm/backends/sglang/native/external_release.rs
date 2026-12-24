//! Startup-bound direct-forward release endpoints. No Python coroutine, task
//! list or resource owner: the original Registry and endpoint receipt drain.
use crate::{client::Client, endpoint_completion::NativeEndpointCompletion};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyDict};
use serde::Deserialize;

#[derive(Clone, Copy)]
enum Operation {
    Retained,
    Workspace,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Retained {
    capabilities: Vec<serde_json::Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Workspace {
    capabilities_by_consumer: Vec<serde_json::Value>,
    #[serde(default)]
    kv_capabilities: Option<Vec<serde_json::Value>>,
}

#[pyclass(frozen)]
pub(crate) struct NativeExternalReleaseEndpoint {
    pid: u32,
    // Original Rust handles bound once at startup; native dispatch never
    // borrows a Python Client or calls a Python resource method.
    client: Client,
    rank: u32,
    operation: Operation,
    stage_scope: Py<PyAny>,
}

pub(crate) struct PreparedRelease {
    // An UNPOLLED original finish Future. Building it validates full capability
    // identity and duplicates; it does not touch the Registry or start IO.
    future: std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<(), crate::sequence_cleanup::Failure>> + Send>,
    >,
}

impl NativeExternalReleaseEndpoint {
    pub(crate) fn operation_contract(&self) -> &'static str {
        match self.operation {
            Operation::Retained => "external.retained.release/v1",
            Operation::Workspace => "external.workspace.release/v1",
        }
    }

    pub(crate) fn stage_scope_owned(&self, py: Python<'_>) -> Py<PyAny> {
        self.stage_scope.clone_ref(py)
    }

    pub(crate) fn validate_native(
        &self,
        value: &serde_json::Value,
    ) -> omni_flow_data_flow_v2::types::Result<PreparedRelease> {
        if self.pid != std::process::id() {
            return Err(omni_flow_data_flow_v2::DataFlowError::Quarantined(
                "external release endpoint inherited across fork".into(),
            ));
        }
        let (wire, kv_wire) = parameters_with_kv(value.clone(), self.operation, self.rank)?;
        let future = match self.operation {
            Operation::Retained => self
                .client
                .finish_retained_forward_owned(&wire, self.rank)?,
            Operation::Workspace => match kv_wire {
                Some(kv) => self
                    .client
                    .finish_workspace_and_retained_owned(&wire, &kv, self.rank)?,
                None => self.client.finish_workspace_grants_owned(&wire)?,
            },
        };
        Ok(PreparedRelease { future })
    }

    pub(crate) fn invoke_native(
        &self,
        prepared: PreparedRelease,
    ) -> PyResult<NativeEndpointCompletion> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "external release endpoint inherited across fork",
            ));
        }
        NativeEndpointCompletion::submit_owned(prepared.future)
    }
}

/// Pure protocol projection, BEFORE looking up/claiming/submitting any IO.
/// Actual capability selection remains selected_owned in the original Client.
#[cfg(test)]
fn parameters(
    value: serde_json::Value,
    operation: Operation,
    rank: u32,
) -> Result<String, omni_flow_data_flow_v2::DataFlowError> {
    parameters_with_kv(value, operation, rank).map(|(wire, _)| wire)
}

fn parameters_with_kv(
    value: serde_json::Value,
    operation: Operation,
    rank: u32,
) -> Result<(String, Option<String>), omni_flow_data_flow_v2::DataFlowError> {
    match operation {
        Operation::Retained => {
            let v = serde_json::to_value(serde_json::from_value::<Retained>(value)?.capabilities)?;
            Ok((serde_json::to_string(&v)?, None))
        }
        Operation::Workspace => {
            let row: Workspace = serde_json::from_value(value)?;
            let ws = row
                .capabilities_by_consumer
                .get(rank as usize)
                .cloned()
                .ok_or_else(|| {
                    omni_flow_data_flow_v2::DataFlowError::Invalid(
                        "workspace release capabilities do not cover worker rank".into(),
                    )
                })?;
            let kv = match row.kv_capabilities {
                Some(caps) if !caps.is_empty() => Some(serde_json::to_string(&caps)?),
                _ => None,
            };
            Ok((serde_json::to_string(&ws)?, kv))
        }
    }
}

#[pymethods]
impl NativeExternalReleaseEndpoint {
    #[getter]
    fn _sglang_rpc_node_local(&self) -> bool {
        true
    }
    #[getter]
    fn _sglang_native_completion_version(&self) -> u32 {
        1
    }
    #[getter]
    fn _sglang_rpc_scope(&self, py: Python<'_>) -> Py<PyAny> {
        self.stage_scope_owned(py)
    }
    #[pyo3(signature=(**kwargs))]
    fn __call__(
        &self,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<NativeEndpointCompletion> {
        // Fork/PID rejection is not a settled parameter rejection: touching
        // an inherited Registry/owner would be unsafe.
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "external release endpoint inherited across fork",
            ));
        }
        let checked = (|| {
            let value = match kwargs {
                Some(value) => crate::value::capture(value.as_any())?,
                None => serde_json::json!({}),
            };
            py.without_gil(|| self.validate_native(&value))
                .map_err(crate::client::error)
        })();
        let future = match checked {
            Ok(future) => future,
            // Only schema + selected_owned have run. No claim, operation or
            // Registry finish has started; keep the original error category.
            Err(error) => {
                return Ok(NativeEndpointCompletion::rejected_before_submission(
                    py, error,
                ))
            }
        };
        // From this exact boundary onward a failure is original native drain
        // truth. Never catch/convert it into the settled rejection above.
        self.invoke_native(future)
    }
}

#[pyfunction]
pub(crate) fn bind_external_release_endpoints(
    py: Python<'_>,
    client: Py<Client>,
    rank: u32,
    stage_scope: Py<PyAny>,
) -> PyResult<(NativeExternalReleaseEndpoint, NativeExternalReleaseEndpoint)> {
    client.borrow(py).inner.owner().map_err(crate::client::error)?;
    let make = |operation| NativeExternalReleaseEndpoint {
        pid: std::process::id(),
        client: {
            let original = client.borrow(py);
            Client {
                retained_forwards: original.retained_forwards.clone(),
                inner: original.inner.clone(),
                completions: original.completions.clone(),
                streams: original.streams.clone(),
            }
        },
        rank,
        operation,
        stage_scope: stage_scope.clone_ref(py),
    };
    Ok((make(Operation::Retained), make(Operation::Workspace)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn release_operations_keep_distinct_exact_wire_keywords_and_rank_projection() {
        let caps = serde_json::json!([{"participant":{"rank":1},"wire":"unchanged"}]);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                &parameters(
                    serde_json::json!({"capabilities":caps}),
                    Operation::Retained,
                    1
                )
                .unwrap()
            )
            .unwrap(),
            caps
        );
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                &parameters(
                    serde_json::json!({"capabilities_by_consumer":[[],caps]}),
                    Operation::Workspace,
                    1
                )
                .unwrap()
            )
            .unwrap(),
            caps
        );
        for value in [
            serde_json::json!({}),
            serde_json::json!({"capabilities":[],"rank":0}),
            serde_json::json!({"capabilities_by_consumer":[[]]}),
        ] {
            assert!(parameters(value, Operation::Retained, 0).is_err());
        }
        assert!(parameters(
            serde_json::json!({"capabilities_by_consumer":[[]]}),
            Operation::Workspace,
            1
        )
        .is_err());
        assert!(parameters(
            serde_json::json!({"capabilities_by_consumer":[]}),
            Operation::Workspace,
            0
        )
        .is_err());
        assert!(parameters(
            serde_json::json!({"capabilities_by_consumer":[[]],"capabilities":[]}),
            Operation::Workspace,
            0
        )
        .is_err());
    }
}

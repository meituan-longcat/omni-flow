//! SDK coroutine and value boundary for native endpoint verification.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::discovery::verification::{inspect_status, VerificationCache, VerificationTicket};
use crate::python_execution::future_to_python;
use crate::transport::Endpoint;
use crate::Error;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
type Failure = Mutex<Option<PyErr>>;

#[pyclass(
    name = "EndpointVerification",
    module = "omni_flow.control_flow._native"
)]
struct PythonEndpointVerification {
    cache: VerificationCache,
    failures: Mutex<HashMap<u64, Weak<Failure>>>,
}
#[pyclass(
    name = "EndpointVerificationAttempt",
    module = "omni_flow.control_flow._native"
)]
struct PythonVerificationAttempt {
    ticket: Arc<VerificationTicket>,
    failure: Arc<Failure>,
}
#[pymethods]
impl PythonVerificationAttempt {
    fn raise_error(&self, py: Python<'_>, message: &str) -> PyResult<()> {
        if let Some(error) = self.failure.lock().unwrap().as_ref() {
            return Err(error.clone_ref(py));
        }
        Err(PyRuntimeError::new_err(message.to_owned()))
    }
}
fn status_value(py: Python<'_>, raw: &Bound<'_, PyAny>) -> PyResult<Value> {
    if !raw.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
        // Only the mapping shape is significant to native malformed-IPC retry.
        return Ok(Value::Null);
    }
    let copied = py.import("builtins")?.getattr("dict")?.call1((raw,))?;
    let copied = copied.downcast::<PyDict>()?;
    let keys = copied.keys();
    let wrapped = keys.iter().all(|key| {
        key.extract::<String>()
            .is_ok_and(|key| key == "result" || key == "error")
    });
    if wrapped {
        let mut result = serde_json::Map::new();
        if let Some(error) = copied.get_item("error")? {
            if error.is_truthy()? {
                return Ok(json!({"error":error.str()?.to_str()?,"result":null}));
            }
            result.insert("error".into(), Value::Null);
        }
        let value = copied
            .get_item("result")?
            .map(|value| status_value(py, &value))
            .transpose()?
            .unwrap_or(Value::Null);
        result.insert("result".into(), value);
        return Ok(Value::Object(result));
    }
    // Unknown status fields have no protocol meaning. Keep their names so the
    // native envelope-shape test remains exact, without serializing opaque SDK
    // values which the old probe simply ignored.
    let mut result = serde_json::Map::new();
    for key in keys.iter() {
        if let Ok(key) = key.extract::<String>() {
            result.insert(key, Value::Null);
        }
    }
    for field in ["boot_id", "instance_id"] {
        let value = copied.get_item(field)?;
        result.insert(
            field.into(),
            match value {
                Some(value) if value.is_truthy()? => json!(value.str()?.to_str()?),
                _ => Value::Null,
            },
        );
    }
    let capabilities = copied
        .get_item("capabilities")?
        .unwrap_or_else(|| pyo3::types::PyTuple::empty(py).into_any());
    let mut encoded = Vec::new();
    for capability in capabilities.try_iter()? {
        let capability = capability?;
        // Python tuple membership permits arbitrary SDK objects implementing
        // equality; evaluate that language operation before native validation.
        if capability.eq(crate::protocol::PROTOCOL_VERSION)? {
            encoded.push(json!(crate::protocol::PROTOCOL_VERSION));
        }
    }
    result.insert("capabilities".into(), Value::Array(encoded));
    Ok(Value::Object(result))
}
#[pymethods]
impl PythonEndpointVerification {
    #[new]
    fn new() -> Self {
        Self {
            cache: VerificationCache::default(),
            failures: Mutex::new(HashMap::new()),
        }
    }
    fn begin(
        &self,
        py: Python<'_>,
        endpoint: &Bound<'_, PyAny>,
    ) -> PyResult<(bool, Py<PyAny>, Py<PythonVerificationAttempt>)> {
        let endpoint: Endpoint = crate::python_protocol::from_python(endpoint)?;
        let (owner, ticket) = py.without_gil(|| self.cache.begin(&endpoint));
        let failure = {
            let mut failures = self.failures.lock().unwrap();
            failures.retain(|_, failure| failure.strong_count() > 0);
            if let Some(failure) = failures.get(&ticket.id).and_then(Weak::upgrade) {
                failure
            } else {
                let failure = Arc::new(Mutex::new(None));
                failures.insert(ticket.id, Arc::downgrade(&failure));
                failure
            }
        };
        let pending = ticket.wait();
        let attempt = Py::new(py, PythonVerificationAttempt { ticket, failure })?;
        let future = future_to_python(py, async move {
            Ok(match pending.await {
                Some(Ok(value)) => json!({"ok":true,"verified":value}),
                Some(Err(error)) => json!({"ok":false,"error":error.to_string()}),
                None => json!({"ok":false,"error":"endpoint verification was discarded"}),
            })
        })?;
        future
            .bind(py)
            .setattr("_verification_attempt", attempt.clone_ref(py))?;
        Ok((owner, future, attempt))
    }
    fn complete(
        &self,
        py: Python<'_>,
        attempt: PyRef<PythonVerificationAttempt>,
        verified: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let verified: (String, String) = crate::python_protocol::from_python(verified)?;
        let ticket = attempt.ticket.clone();
        py.without_gil(|| self.cache.complete(&ticket, Ok(verified)))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    fn fail(
        &self,
        py: Python<'_>,
        attempt: PyRef<PythonVerificationAttempt>,
        exception: Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let error = PyErr::from_value(exception);
        let message = error.to_string();
        let previous = attempt.failure.lock().unwrap().replace(error);
        drop(previous);
        let ticket = attempt.ticket.clone();
        py.without_gil(|| self.cache.complete(&ticket, Err(Error::Runtime(message))))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    #[pyo3(signature=(candidate,status,allow_ipc_retry=false))]
    fn inspect_objects(
        &self,
        py: Python<'_>,
        candidate: &Bound<'_, PyAny>,
        status: &Bound<'_, PyAny>,
        allow_ipc_retry: bool,
    ) -> PyResult<Py<PyAny>> {
        let candidate = crate::python_protocol::from_python(candidate)?;
        let status = status_value(py, status)?;
        let value = py
            .without_gil(|| inspect_status(&candidate, status, allow_ipc_retry))
            .map_err(|error| match error {
                Error::Protocol(message) => py
                    .import("omni_flow.control_flow.sdk.transport")
                    .and_then(|module| module.getattr("BootIdMismatch"))
                    .and_then(|class| class.call1((message.clone(),)))
                    .map(PyErr::from_value)
                    .unwrap_or_else(|_| PyRuntimeError::new_err(message)),
                Error::Runtime(message) => PyRuntimeError::new_err(message),
                error => PyRuntimeError::new_err(error.to_string()),
            })?;
        crate::python_payload::to_py(py, &value)
    }
    fn query(
        &self,
        py: Python<'_>,
        operation: &str,
        input: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let input = crate::python_protocol::wire_value(py, input)?;
        let output = py.without_gil(|| {
            let output = match operation {
                "route_query" => {
                    let node = input["node_key"].as_str()
                        .ok_or_else(|| PyValueError::new_err("missing node_key"))?;
                    let role = node.split('.').next().unwrap_or_default();
                    let mut count: crate::protocol::Index = serde_json::from_value(input["ordinal"].clone())
                        .map_err(|error| PyValueError::new_err(error.to_string()))?;
                    count.increment();
                    let info: Option<crate::graph::model::StrategyInfo> = serde_json::from_value(input["strategy"].clone())
                        .map_err(|error| PyValueError::new_err(error.to_string()))?;
                    json!({"role":role, "local":input["local_role"]==role,
                        "count":count, "strategy":crate::graph::queries::load_balance(info.as_ref())})
                }
                "select_candidate" => {
                    let role = input["role"].as_str().unwrap_or_default();
                    let node = input["node_key"].as_str().unwrap_or_default();
                    let ordinal: crate::protocol::Index = serde_json::from_value(input["ordinal"].clone())
                        .map_err(|error| PyValueError::new_err(error.to_string()))?;
                    let selected = input["routes"].get(role)
                        .and_then(|role| role.get(node))
                        .and_then(Value::as_array)
                        .and_then(|items| ordinal.as_u64()
                            .and_then(|ordinal| usize::try_from(ordinal).ok())
                            .and_then(|ordinal| items.get(ordinal)))
                        .ok_or_else(|| PyRuntimeError::new_err(format!("no route candidate for {node}#{ordinal}")))?;
                    if let Some(values) = selected.as_array() {
                        if values.len() != 4 {
                            return Err(PyValueError::new_err("legacy route candidate must contain four values"));
                        }
                        json!({"role":role, "instance_id":format!("{}:{}",values[0].as_str().unwrap_or_default(),values[1]),
                            "boot_id":"", "ip":values[0], "port":values[1], "dp_idx":values[2],
                            "ipc_path":values[3].as_str().unwrap_or_default()})
                    } else {
                        json!({"role":role, "instance_id":selected["instance_id"],
                            "boot_id":selected["boot_id"].as_str().unwrap_or_default(), "ip":selected["ip"],
                            "port":selected["port"], "dp_idx":selected["dp_idx"],
                            "ipc_path":selected["ipc_path"].as_str().unwrap_or_default()})
                    }
                }
                _ => return Err(PyValueError::new_err(format!("unknown endpoint verification query {operation}"))),
            };
            Ok(output)
        })?;
        crate::python_payload::to_py(py, &output)
    }
    fn __len__(&self) -> usize {
        self.cache.len()
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonEndpointVerification>()?;
    module.add_class::<PythonVerificationAttempt>()
}

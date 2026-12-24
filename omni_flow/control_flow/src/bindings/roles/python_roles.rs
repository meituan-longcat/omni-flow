//! Python business-object boundaries backed by native lifecycle decisions.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::protocol::events::{ResultKind, SYSTEM_FINISH};
use crate::protocol::ids::RequestKey;
use crate::python_protocol::{from_python, to_python};
use crate::roles::cancellation::{ActivationCancelCache, CancelHookLedger, HookKey};
use crate::roles::models::{ReleaseGate, ResultStreamGuard};
use crate::roles::service::RoleAdmission;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use serde::Serialize;
use serde_json::{json, Value};
use std::sync::{
    Arc, Mutex,
};
#[path = "python_business_values.rs"]
pub(crate) mod business_values;
#[path = "python_cancel_values.rs"]
pub(crate) mod cancel_values;
#[path = "python_legacy_inputs.rs"]
mod legacy_inputs;

fn encode<T: Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(|error| PyValueError::new_err(error.to_string()))
}
fn poisoned() -> PyErr {
    PyRuntimeError::new_err("native role state mutex is poisoned")
}

#[pyclass(
    name = "RequestKey",
    frozen,
    module = "omni_flow.control_flow.sdk.protocol"
)]
pub(crate) struct PythonRequestKey {
    pub(crate) request: RequestKey,
}
#[pymethods]
impl PythonRequestKey {
    #[new]
    fn new(session_id: &str, gc_id: &str) -> PyResult<Self> {
        Ok(Self {
            request: RequestKey::new(session_id, gc_id)
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        })
    }
    #[getter]
    fn session_id(&self) -> &str {
        self.request.session_id()
    }
    #[getter]
    fn gc_id(&self) -> &str {
        self.request.gc_id()
    }
    fn to_json(&self) -> PyResult<String> {
        encode(&self.request)
    }
    fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let fields = PyDict::new(py);
        fields.set_item("session_id", self.request.session_id())?;
        fields.set_item("gc_id", self.request.gc_id())?;
        Ok(fields)
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyTuple::new(py, [self.request.session_id(), self.request.gc_id()])?.hash()
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, Self>>()
            .map(|other| self.request == other.request)
            .unwrap_or(false)
    }
    fn __repr__(&self) -> String {
        format!(
            "RequestKey(session_id={:?}, gc_id={:?})",
            self.request.session_id(),
            self.request.gc_id()
        )
    }
}
#[pyfunction]
fn is_system_finish(py: Python<'_>, finish_flags: &Bound<'_, PyAny>) -> PyResult<bool> {
    let expected = PyDict::new(py);
    expected.set_item(SYSTEM_FINISH, PyList::empty(py))?;
    finish_flags.eq(expected)
}
#[pyclass(name = "ReleaseGate", module = "omni_flow.control_flow._native")]
struct PythonReleaseGate {
    gate: ReleaseGate,
}
#[pymethods]
impl PythonReleaseGate {
    #[new]
    fn new() -> Self {
        Self {
            gate: ReleaseGate::default(),
        }
    }
    fn claim(&self) -> bool {
        self.gate.claim()
    }
    #[getter]
    fn released(&self) -> bool {
        self.gate.released()
    }
}
fn result_kind(value: &Bound<'_, PyAny>) -> PyResult<ResultKind> {
    if let Ok(event) =
        value.extract::<PyRef<'_, crate::python_protocol_values::PythonResultEnvelope>>()
    {
        if let crate::protocol::Event::ResultEnvelope(result) = &event.inner.header {
            return Ok(result.kind);
        }
    }
    let raw = if value.is_instance_of::<pyo3::types::PyString>() {
        value.clone()
    } else {
        value.getattr("kind")?
    };
    let raw = match raw.getattr("value") {
        Ok(value) => value,
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(value.py()) => raw,
        Err(error) => return Err(error),
    };
    let raw = raw.str()?;
    match raw.to_str()? {
        "wait" => Ok(ResultKind::Wait),
        "finish" => Ok(ResultKind::BusinessFinish),
        "error" => Ok(ResultKind::Error),
        "system_finish" => Ok(ResultKind::SystemFinish),
        value => Err(PyValueError::new_err(format!(
            "unknown result kind {value:?}"
        ))),
    }
}
#[pyclass(
    name = "ResultStreamGuard",
    module = "omni_flow.control_flow._native"
)]
struct PythonResultStreamGuard {
    guard: Mutex<ResultStreamGuard>,
}
#[pymethods]
impl PythonResultStreamGuard {
    #[staticmethod]
    fn allow_after_cancel(kind: &Bound<'_, PyAny>, cancelled: bool) -> PyResult<bool> {
        Ok(ResultStreamGuard::allow_after_cancel(
            result_kind(kind)?,
            cancelled,
        ))
    }
    #[new]
    fn new() -> Self {
        Self {
            guard: Mutex::new(ResultStreamGuard::default()),
        }
    }
    fn observe_and_allow(
        &self,
        kind: &Bound<'_, PyAny>,
        cancel_gate: &PythonReleaseGate,
    ) -> PyResult<bool> {
        let kind = result_kind(kind)?;
        // Even filtered results must participate in terminal validation.
        self.guard
            .lock()
            .map_err(|_| poisoned())?
            .observe(kind)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(ResultStreamGuard::allow_after_cancel(
            kind,
            cancel_gate.gate.released(),
        ))
    }
    fn observe(&self, kind: &Bound<'_, PyAny>) -> PyResult<bool> {
        let kind = result_kind(kind)?;
        self.guard
            .lock()
            .map_err(|_| poisoned())?
            .observe(kind)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    fn finish(&self) -> PyResult<()> {
        self.guard
            .lock()
            .map_err(|_| poisoned())?
            .finish()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    #[getter]
    fn has_terminal(&self) -> PyResult<bool> {
        Ok(self.guard.lock().map_err(|_| poisoned())?.has_terminal())
    }
    #[staticmethod]
    fn validate_complete(kinds: &Bound<'_, PyAny>) -> PyResult<()> {
        let kinds = kinds
            .try_iter()?
            .map(|value| result_kind(&value?))
            .collect::<PyResult<Vec<_>>>()?;
        ResultStreamGuard::validate_complete(&kinds)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
}
#[pyclass(
    name = "CancelHookLedger",
    module = "omni_flow.control_flow._native"
)]
struct PythonCancelHookLedger {
    ledger: Mutex<CancelHookLedger>,
}
#[pymethods]
impl PythonCancelHookLedger {
    #[new]
    #[pyo3(signature=(ttl_s=300.0,limit=4096))]
    fn new(ttl_s: f64, limit: usize) -> Self {
        Self {
            ledger: Mutex::new(CancelHookLedger::new(ttl_s, limit)),
        }
    }
    fn begin(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        cancel_id: String,
        interface_name: String,
    ) -> PyResult<Py<PyAny>> {
        let key = HookKey {
            request: request.request.clone(),
            cancel_id,
            interface_name,
        };
        to_python(py, &self.ledger.lock().map_err(|_| poisoned())?.begin(key))
    }
    fn finish(
        &self,
        request: &PythonRequestKey,
        cancel_id: String,
        interface_name: String,
        result: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let key = HookKey {
            request: request.request.clone(),
            cancel_id,
            interface_name,
        };
        Ok(self
            .ledger
            .lock()
            .map_err(|_| poisoned())?
            .finish(&key, from_python(result)?))
    }
    fn abandon(
        &self,
        request: &PythonRequestKey,
        cancel_id: String,
        interface_name: String,
    ) -> PyResult<bool> {
        let key = HookKey {
            request: request.request.clone(),
            cancel_id,
            interface_name,
        };
        Ok(self.ledger.lock().map_err(|_| poisoned())?.abandon(&key))
    }
    fn counts(&self) -> PyResult<(usize, usize)> {
        let ledger = self.ledger.lock().map_err(|_| poisoned())?;
        Ok((ledger.running_len(), ledger.completed_len()))
    }
}
#[pyclass(
    name = "ActivationCancelCache",
    module = "omni_flow.control_flow._native"
)]
struct PythonActivationCancelCache {
    cache: Mutex<ActivationCancelCache>,
}
#[pymethods]
impl PythonActivationCancelCache {
    #[new]
    #[pyo3(signature=(active_cache_ms=20.0,cancelled_ttl_s=300.0,limit=4096))]
    fn new(active_cache_ms: f64, cancelled_ttl_s: f64, limit: usize) -> Self {
        Self {
            cache: Mutex::new(ActivationCancelCache::new(
                active_cache_ms,
                cancelled_ttl_s,
                limit,
            )),
        }
    }
    fn probe(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<Py<PyAny>> {
        let (cached, started) = self
            .cache
            .lock()
            .map_err(|_| poisoned())?
            .probe(&request.request);
        to_python(py, &json!({"cached":cached,"started":started}))
    }
    fn check(
        &self,
        request: &Bound<'_, PythonRequestKey>,
        checker: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let native = request.borrow().request.clone();
        let (cached, started) = self.cache.lock().map_err(|_| poisoned())?.probe(&native);
        if let Some(cancelled) = cached {
            return Ok(cancelled);
        }
        // SDK callbacks run on their caller's Python thread with the original
        // RequestKey object, outside the cache lock.
        let cancelled = checker.call1((request,))?.is_truthy()?;
        Ok(self
            .cache
            .lock()
            .map_err(|_| poisoned())?
            .observe_started(native, cancelled, started))
    }
    fn observe(&self, request: &PythonRequestKey, cancelled: bool, started: f64) -> PyResult<bool> {
        Ok(self.cache.lock().map_err(|_| poisoned())?.observe_started(
            request.request.clone(),
            cancelled,
            started,
        ))
    }
    fn mark_cancelled(&self, request: &PythonRequestKey) -> PyResult<()> {
        self.cache
            .lock()
            .map_err(|_| poisoned())?
            .mark_cancelled(request.request.clone());
        Ok(())
    }
    fn __len__(&self) -> PyResult<usize> {
        Ok(self.cache.lock().map_err(|_| poisoned())?.len())
    }
    fn __getitem__(&self, request: &PythonRequestKey) -> PyResult<(bool, f64)> {
        self.cache
            .lock()
            .map_err(|_| poisoned())?
            .entry(&request.request)
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(format!("{:?}", request.request)))
    }
}
#[pyfunction]
fn role_validate_bootstrap_node(role: &str, node: &str, declared: Vec<String>) -> PyResult<()> {
    crate::roles::service::validate_bootstrap_node(role, node, &declared).map_err(|error| {
        match error {
            crate::roles::service::BootstrapNodeError::Unknown(message) => {
                pyo3::exceptions::PyKeyError::new_err(message)
            }
            crate::roles::service::BootstrapNodeError::Foreign(message) => {
                PyValueError::new_err(message)
            }
        }
    })
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    legacy_inputs::register(module)?;
    business_values::register(module)?;
    cancel_values::register(module)?;
    module.add_class::<PythonRequestKey>()?;
    module.add_class::<PythonReleaseGate>()?;
    module.add_class::<PythonResultStreamGuard>()?;
    module.add_class::<PythonCancelHookLedger>()?;
    module.add_class::<PythonActivationCancelCache>()?;
    module.add_class::<PythonRoleAdmission>()?;
    module.add_class::<PythonRoleMediaScopes>()?;
    module.add_function(wrap_pyfunction!(is_system_finish, module)?)?;
    module.add_function(wrap_pyfunction!(new_gc_id, module)?)?;
    module.add_function(wrap_pyfunction!(role_forward_bindings, module)?)?;
    module.add_function(wrap_pyfunction!(role_plan_name_to_gid, module)?)?;
    module.add_function(wrap_pyfunction!(role_validate_bootstrap_node, module)?)?;
    module.add_function(wrap_pyfunction!(role_media_options, module)?)?;
    module.add_function(wrap_pyfunction!(role_batch_settings, module)?)?;
    module.add_function(wrap_pyfunction!(role_validate_admission_target, module)?)?;
    module.add_function(wrap_pyfunction!(role_config_values, module)?)?;
    module.add_function(wrap_pyfunction!(role_backpressure_values, module)?)?;
    Ok(())
}

#[pyclass(name = "RoleAdmission", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonRoleAdmission {
    pub(crate) admission: RoleAdmission,
}
struct PendingAdmission {
    admission: RoleAdmission,
    grant: Option<crate::roles::service::AdmissionGrant>,
}
impl PendingAdmission {
    fn disarm(&mut self) {
        self.grant.take();
    }
}
impl Drop for PendingAdmission {
    fn drop(&mut self) {
        if let Some(grant) = self.grant.take() {
            self.admission
                .abort_uncommitted_owned(&grant.request, Some(grant.generation));
        }
    }
}
#[pyclass(module = "omni_flow.control_flow._native")]
struct OwnedAdmission {
    admission: RoleAdmission,
    grant: Option<crate::roles::service::AdmissionGrant>,
}
impl OwnedAdmission {
    fn abort(&self) {
        if let Some(grant) = &self.grant {
            self.admission
                .abort_uncommitted_owned(&grant.request, Some(grant.generation));
        }
    }
}
impl Drop for OwnedAdmission {
    fn drop(&mut self) {
        self.abort();
    }
}
#[pymethods]
impl OwnedAdmission {
    #[getter]
    fn has_reservation(&self) -> bool {
        self.grant.is_some()
    }
    fn __call__(&self, future: &Bound<'_, PyAny>) -> PyResult<()> {
        if future.call_method0("cancelled")?.is_truthy()? {
            self.abort();
        }
        Ok(())
    }
}
fn admission_error(error: crate::Error) -> PyErr {
    if let crate::Error::Sdk { detail, .. } = &error {
        if let Some(original) = detail.downcast_ref::<PyErr>() {
            return omni_native_runtime::bindings::python::with_python(|py| original.clone_ref(py));
        }
    }
    if matches!(error, crate::Error::Settled) {
        return omni_native_runtime::bindings::python::with_python(|py| {
            py.import("asyncio")
                .and_then(|module| module.getattr("CancelledError"))
                .and_then(|class| class.call0())
                .map(PyErr::from_value)
                .unwrap_or_else(|failure| failure)
        });
    }
    match &error {
        crate::Error::Runtime(message)
            if matches!(
                message.as_str(),
                "request cancelled before admission"
                    | "request cancelled before context ownership"
                    | "role is shutting down"
            ) =>
        {
            omni_native_runtime::bindings::python::with_python(|py| {
                match py
                    .import("asyncio")
                    .and_then(|module| module.getattr("CancelledError"))
                    .and_then(|class| class.call1((message,)))
                {
                    Ok(value) => PyErr::from_value(value),
                    Err(failure) => failure,
                }
            })
        }
        _ => PyRuntimeError::new_err(error.to_string()),
    }
}
#[pymethods]
impl PythonRoleAdmission {
    #[new]
    #[pyo3(signature=(running_limit=64,session_limit=-1,test_mode=false))]
    fn new(running_limit: i64, session_limit: i64, test_mode: bool) -> Self {
        Self {
            admission: RoleAdmission::new(running_limit, session_limit, test_mode),
        }
    }
    fn open(&self) -> PyResult<()> {
        self.admission
            .open()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    fn begin_inbound_with_lease(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        graph_id: &str,
        lease: &crate::python_support::PythonRequestCountLease,
    ) -> PyResult<crate::python_admission::PythonInboundTicket> {
        let request = request.request.clone();
        let running = lease.lease.clone();
        let ticket = py
            .without_gil(|| {
                self.admission
                    .begin_inbound_with_lease(&request, graph_id, running)
            })
            .map_err(admission_error)?;
        Ok(crate::python_admission::PythonInboundTicket::new(ticket))
    }
    fn begin_inbound_after_hook(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        graph_id: &str,
    ) -> PyResult<crate::python_admission::PythonInboundTicket> {
        let request = request.request.clone();
        let ticket = py
            .without_gil(|| self.admission.begin_inbound_after_hook(&request, graph_id))
            .map_err(admission_error)?;
        Ok(crate::python_admission::PythonInboundTicket::new(ticket))
    }
    fn admit(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        graph_id: String,
    ) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let (grant, promise) = self.admission.admit_reserved(request, graph_id);
        let mut pending = PendingAdmission {
            admission: self.admission.clone(),
            grant,
        };
        crate::python_execution::future_to_python_with_error(
            py,
            async move {
                let result = promise.await.ok_or_else(|| {
                    crate::Error::Runtime("role admission owner stopped".into())
                })??;
                pending.disarm();
                serde_json::to_value(result)
                    .map_err(|error| crate::Error::Runtime(error.to_string()))
            },
            admission_error,
        )
    }
    fn admit_owned(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        graph_id: String,
    ) -> PyResult<Py<PyAny>> {
        let (grant, promise) = self
            .admission
            .admit_reserved(request.request.clone(), graph_id);
        let owner = Py::new(
            py,
            OwnedAdmission {
                admission: self.admission.clone(),
                grant,
            },
        )?;
        let physical_owner = owner.clone_ref(py);
        let target = crate::python_execution::future_to_python_with_error(
            py,
            async move {
                let _physical_owner = physical_owner;
                let grant = promise.await.ok_or_else(|| {
                    crate::Error::Runtime("role admission owner stopped".into())
                })??;
                serde_json::to_value(grant)
                    .map_err(|error| crate::Error::Runtime(error.to_string()))
            },
            admission_error,
        )?;
        target
            .bind(py)
            .setattr("_role_admission_owner", owner.clone_ref(py))?;
        target
            .bind(py)
            .call_method1("add_done_callback", (owner,))?;
        Ok(target)
    }
    #[pyo3(signature=(request,graph_id,callback,dispatcher,retry_seconds=0.005,warning_callback=None,warn_after_seconds=5.0,warn_interval_seconds=5.0))]
    fn admit_with_probe_owned(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        graph_id: String,
        callback: Py<PyAny>,
        dispatcher: &omni_native_runtime::bindings::dispatch::NativeDispatchPort,
        retry_seconds: f64,
        warning_callback: Option<Py<PyAny>>,
        warn_after_seconds: f64,
        warn_interval_seconds: f64,
    ) -> PyResult<Py<PyAny>> {
        let retry =
            crate::support::deadline::duration_from_seconds(retry_seconds).map_err(|_| {
                PyValueError::new_err("admission retry_seconds must be finite and non-negative")
            })?;
        let after =
            crate::support::deadline::duration_from_seconds(warn_after_seconds).map_err(|_| {
                PyValueError::new_err(
                    "admission warn_after_seconds must be finite and non-negative",
                )
            })?;
        let interval = crate::support::deadline::duration_from_seconds(warn_interval_seconds)
            .map_err(|_| {
                PyValueError::new_err(
                    "admission warn_interval_seconds must be finite and non-negative",
                )
            })?;
        let probe = Arc::new(crate::python_admission::PythonAdmissionProbe::new(
            py,
            callback,
            dispatcher.sender()?,
            warning_callback,
            after,
            interval,
        )?);
        let (grant, promise) = self.admission.admit_with_probe_reserved(
            request.request.clone(),
            graph_id,
            probe,
            retry,
        );
        let owner = Py::new(
            py,
            OwnedAdmission {
                admission: self.admission.clone(),
                grant,
            },
        )?;
        let physical_owner = owner.clone_ref(py);
        let target = crate::python_execution::future_to_python_with_error(
            py,
            async move {
                let _physical_owner = physical_owner;
                let grant = promise.await.ok_or_else(|| {
                    crate::Error::Runtime("role admission owner stopped".into())
                })??;
                serde_json::to_value(grant)
                    .map_err(|error| crate::Error::Runtime(error.to_string()))
            },
            admission_error,
        )?;
        target
            .bind(py)
            .setattr("_role_admission_owner", owner.clone_ref(py))?;
        target
            .bind(py)
            .call_method1("add_done_callback", (owner,))?;
        Ok(target)
    }
    fn release(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        generation: u64,
    ) -> PyResult<bool> {
        let request = request.request.clone();
        Ok(py.without_gil(|| self.admission.release(&request, generation)))
    }
    fn cancel_pending(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<bool> {
        let request = request.request.clone();
        Ok(py.without_gil(|| self.admission.cancel_pending(&request)))
    }
    fn abort_uncommitted(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<bool> {
        let request = request.request.clone();
        Ok(py.without_gil(|| self.admission.abort_uncommitted(&request)))
    }
    fn commit_context(&self, request: &PythonRequestKey, generation: u64) -> PyResult<()> {
        self.admission
            .commit_context(&request.request.clone(), generation)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    fn close_admission(&self, py: Python<'_>) {
        py.without_gil(|| self.admission.close_admission());
    }
    fn begin_draining(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| self.admission.begin_draining())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    fn mark_stopped(&self) -> PyResult<()> {
        self.admission
            .mark_stopped()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    #[getter]
    fn status(&self) -> String {
        self.admission.status()
    }
    fn role_status(&self, shutdown: &str) -> String {
        self.admission.role_status(shutdown)
    }
    fn set_role_status(&self, status: &str) -> PyResult<()> {
        self.admission
            .set_role_status(status)
            .map_err(|failure| PyValueError::new_err(failure.to_string()))
    }
    #[getter]
    fn active_request_count(&self) -> usize {
        self.admission.active_request_count()
    }
    #[getter]
    fn completed_request_count(&self) -> u64 {
        self.admission.completed_request_count()
    }
    #[getter]
    fn active_session_count(&self) -> usize {
        self.admission.active_session_count()
    }
    #[getter]
    fn pending_count(&self) -> usize {
        self.admission.pending_count()
    }
    #[getter]
    fn retained_count(&self) -> usize {
        self.admission.retained_count()
    }
    #[getter]
    fn session_limiter(&self) -> crate::python_support::PythonRequestCountLimiter {
        crate::python_support::PythonRequestCountLimiter::from_limiter(
            self.admission.session_limiter(),
            true,
        )
    }
    #[getter]
    fn running_limiter(&self) -> crate::python_support::PythonRequestCountLimiter {
        crate::python_support::PythonRequestCountLimiter::from_limiter(
            self.admission.running_limiter(),
            false,
        )
    }
    #[pyo3(signature=(session_id,gc_id=None))]
    fn request_keys(&self, session_id: &str, gc_id: Option<&str>) -> Vec<PythonRequestKey> {
        self.admission
            .request_keys(session_id, gc_id)
            .into_iter()
            .map(|request| PythonRequestKey { request })
            .collect()
    }
    fn prior_requests(&self, request: &PythonRequestKey) -> Vec<PythonRequestKey> {
        self.admission
            .prior_requests(&request.request)
            .into_iter()
            .map(|request| PythonRequestKey { request })
            .collect()
    }
    fn context_committed(&self, request: &PythonRequestKey) -> PyResult<bool> {
        Ok(self.admission.context_committed(&request.request.clone()))
    }
}
#[pyfunction]
fn new_gc_id(name: &str, session_id: &str) -> PyResult<String> {
    crate::roles::service::new_gc_id(name, session_id)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}
fn native_plans(
    plans: &Bound<'_, PyDict>,
) -> PyResult<indexmap::IndexMap<String, Arc<crate::graph::compiler::CompiledGraph>>> {
    plans
        .iter()
        .map(|(gid, plan)| {
            Ok((
                gid.extract()?,
                plan.extract::<PyRef<'_, crate::python::PythonCompiledGraph>>()?
                    .plan
                    .clone(),
            ))
        })
        .collect()
}
#[pyfunction]
fn role_forward_bindings(
    py: Python<'_>,
    role: &str,
    plans: &Bound<'_, PyDict>,
    config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let plans = native_plans(plans)?;
    let config: Value = from_python(config)?;
    to_python(
        py,
        &crate::roles::service::forward_bindings_refs(
            role,
            plans.values().map(Arc::as_ref),
            &config,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?,
    )
}
#[pyfunction]
fn role_media_options(py: Python<'_>, config: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    to_python(
        py,
        &crate::roles::service::media_options(&from_python(config)?)
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
    )
}
#[pyfunction]
fn role_batch_settings(
    py: Python<'_>,
    interface: &str,
    config: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    to_python(
        py,
        &crate::roles::service::batch_settings(interface, &from_python(config)?)
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
    )
}
#[pyfunction]
fn role_plan_name_to_gid(py: Python<'_>, plans: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
    let plans = native_plans(plans)?;
    let mut names = indexmap::IndexMap::new();
    for (gid, plan) in plans {
        for node in plan.graph_call_nodes.keys() {
            names.insert(
                node.rsplit('.').next().unwrap_or(node).to_owned(),
                gid.clone(),
            );
        }
    }
    to_python(py, &names)
}
#[pyfunction]
fn role_validate_admission_target(
    py: Python<'_>,
    role: &str,
    node: &str,
    nodes: Vec<String>,
    accepting: bool,
    cancelled: bool,
) -> PyResult<()> {
    if !nodes.iter().any(|candidate| candidate == node) || node.split('.').next() != Some(role) {
        return Err(PyValueError::new_err("invalid role admission target"));
    }
    if !accepting || cancelled {
        return Err(PyErr::from_value(
            py.import("asyncio")?
                .getattr("CancelledError")?
                .call1(("role request admission cancelled",))?,
        ));
    }
    Ok(())
}
fn config_value(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    if let Ok(values) = value.downcast::<PyDict>() {
        let result = PyDict::new(py);
        for (key, value) in values.iter() {
            result.set_item(key, config_value(py, &value)?)?;
        }
        return Ok(result.into_any().unbind());
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        let result = PyList::empty(py);
        for value in value.try_iter()? {
            result.append(config_value(py, &value?)?)?;
        }
        return Ok(result.into_any().unbind());
    }
    if value.is_instance_of::<pyo3::types::PyFloat>()
        && value
            .extract::<f64>()
            .is_ok_and(|number| !number.is_finite())
    {
        // serde_json cannot represent non-finite numbers. Keep an explicit
        // non-number so native field validation reports its actual config path.
        return Ok(value.str()?.into_any().unbind());
    }
    Ok(value.clone().unbind())
}
#[pyfunction]
fn role_config_values(py: Python<'_>, config: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    config_value(py, config)
}

#[pyfunction]
fn role_backpressure_values(
    py: Python<'_>,
    config: &Bound<'_, PyAny>,
    global_config: &Bound<'_, PyAny>,
    environment: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let values = crate::roles::service::backpressure_values(
        &from_python(config)?,
        &from_python(global_config)?,
        &from_python(environment)?,
    )
    .map_err(|failure| PyValueError::new_err(failure.to_string()))?;
    to_python(py, &values)
}

#[path="python_media_scopes.rs"]
mod media_scopes;
pub(crate) use media_scopes::{MediaScopes, PythonRoleMediaScopes};

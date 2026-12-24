//! Startup capability adaptation only; request staging and release are Rust IO.
use crate::python_roles::PythonRequestKey;
pub(crate) use crate::roles::media_scopes::MediaScopes;
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use serde_json::Value;
use std::sync::Arc;
fn capture(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    let py = value.py();
    let kind = value.get_type();
    if value.is_none() {
        return Ok(Value::Null);
    }
    if kind.is(&py.get_type::<PyBool>()) {
        return Ok(Value::Bool(value.extract()?));
    }
    if kind.is(&py.get_type::<PyString>()) {
        return Ok(Value::String(value.extract()?));
    }
    if kind.is(&py.get_type::<PyInt>()) {
        return serde_json::from_str(&value.str()?.to_str()?)
            .map_err(|e| PyTypeError::new_err(e.to_string()));
    }
    if kind.is(&py.get_type::<PyFloat>()) {
        return serde_json::Number::from_f64(value.extract()?)
            .map(Value::Number)
            .ok_or_else(|| PyTypeError::new_err("media tree requires finite JSON numbers"));
    }
    if kind.is(&py.get_type::<PyDict>()) {
        let mut output = serde_json::Map::new();
        for (key, value) in value.downcast::<PyDict>()?.iter() {
            if !key.get_type().is(&py.get_type::<PyString>()) {
                return Err(PyTypeError::new_err(
                    "media tree keys must be builtin strings",
                ));
            }
            output.insert(key.extract()?, capture(&value)?);
        }
        return Ok(Value::Object(output));
    }
    if kind.is(&py.get_type::<PyList>()) {
        return value
            .downcast::<PyList>()?
            .iter()
            .map(|v| capture(&v))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Array);
    }
    if kind.is(&py.get_type::<PyTuple>()) {
        return value
            .downcast::<PyTuple>()?
            .iter()
            .map(|v| capture(&v))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Array);
    }
    Err(PyTypeError::new_err("native media staging requires builtin JSON values; custom mapping/materializer callbacks are unsupported"))
}
#[pyclass(
    name = "RoleMediaScopes",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonRoleMediaScopes {
    pub(crate) inner: Arc<MediaScopes>,
}
#[pymethods]
impl PythonRoleMediaScopes {
    #[new]
    fn new(py: Python<'_>, store: &Bound<'_, PyAny>) -> PyResult<Self> {
        // A startup call may resolve an explicit strongly typed implementation.
        // The imported service itself proves the runtime implementation/effects.
        let factory=store.getattr("native_scope_service").map_err(|_|PyTypeError::new_err("RoleMediaScopes requires an explicit native_scope_service capability; Python media IO hooks are unsupported"))?;
        let capsule = factory.call0()?;
        let service = omni_native_runtime::bindings::service_abi::import_capsule(
            capsule.downcast::<pyo3::types::PyCapsule>()?,
        )?;
        let client = py
            .without_gil(|| {
                omni_native_runtime::task::block_on(omni_native_runtime::media_scope::Client::bind(
                    service,
                ))
            })
            .map_err(|e| PyTypeError::new_err(e.to_string()))?;
        Ok(Self {
            inner: MediaScopes::new(client),
        })
    }
    fn stage(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        inputs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let value = capture(inputs)?;
        let inner = self.inner.clone();
        let request = request.request.clone();
        let value = py
            .without_gil(|| omni_native_runtime::task::block_on(inner.stage(request, value)))
            .map_err(crate::python_graph_call::error)?;
        crate::python_payload::to_py(py, &value)
    }
    fn release(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<()> {
        let request = request.request.clone();
        py.without_gil(|| omni_native_runtime::task::block_on(self.inner.release(request)))
            .map_err(crate::python_graph_call::error)
    }
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| omni_native_runtime::task::block_on(self.inner.close()))
            .map_err(crate::python_graph_call::error)
    }
    fn stage_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        dispatcher: &omni_native_runtime::bindings::dispatch::NativeDispatchPort,
        request: &PythonRequestKey,
        inputs: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let _ = dispatcher;
        let value = capture(inputs)?;
        let inner = self.inner.clone();
        let request = request.request.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { inner.stage(request, value).await },
            |value, py| crate::python_payload::to_py(py, &value),
            crate::python_graph_call::error,
            || Ok(()),
        )
    }
    fn import_uris_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        request: &PythonRequestKey,
        uris: Vec<String>,
    ) -> PyResult<Py<PyAny>> {
        let inner = self.inner.clone();
        let request = request.request.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py, event_loop, port,
            async move { inner.import_uris(request, uris).await },
            |uris, py| Ok(uris.into_pyobject(py)?.into_any().unbind()),
            crate::python_graph_call::error, || Ok(()),
        )
    }
    fn release_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        dispatcher: &omni_native_runtime::bindings::dispatch::NativeDispatchPort,
        request: &PythonRequestKey,
    ) -> PyResult<Py<PyAny>> {
        let _ = dispatcher;
        let inner = self.inner.clone();
        let request = request.request.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { inner.release(request).await },
            |(), py| Ok(py.None()),
            crate::python_graph_call::error,
            || Ok(()),
        )
    }
    fn close_async(
        &self,
        py: Python<'_>,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        dispatcher: &omni_native_runtime::bindings::dispatch::NativeDispatchPort,
    ) -> PyResult<Py<PyAny>> {
        let _ = dispatcher;
        let inner = self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move { inner.close().await },
            |(), py| Ok(py.None()),
            crate::python_graph_call::error,
            || Ok(()),
        )
    }
    #[getter]
    fn count(&self) -> usize {
        self.inner.count()
    }
}

//! Thin Python binding. Playback policy and state belong to Compute Flow Entry.
use pyo3::prelude::*;
use std::sync::Arc;
pub(crate) use omni_flow_compute_entry::playback::Playback;
#[pyclass(name="EntryPlayback",module="omni_flow.control_flow._native")]
pub(crate) struct PythonEntryPlayback {pub(crate) inner:Arc<Playback>}
#[pymethods]
impl PythonEntryPlayback {
    #[new]
    fn new(config:&Bound<'_,PyAny>)->PyResult<Self> {
        let config = crate::python_protocol::from_python(config)?;
        let inner = Playback::new(config).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner: Arc::new(inner) })
    }

    fn prepare(&self,py:Python<'_>,name:&str,session:&str,inputs:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        let inputs=crate::python_protocol::from_python(inputs)?;
        let value=self.inner.prepare(name,session,inputs).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        crate::python_protocol::to_python(py,&value)
    }
    fn output(&self,py:Python<'_>,session:&str,generation:&str,fields:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        let fields=crate::python_protocol::from_python(fields)?;
        let value=self.inner.output(session,generation,fields).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        crate::python_protocol::to_python(py,&value)
    }
    fn record(&self,py:Python<'_>,session:&str,positions:&Bound<'_,PyAny>,generation:&str,sequence:u64)->PyResult<Py<PyAny>> {
        let value=self.inner.record(session,crate::python_protocol::from_python(positions)?,generation,sequence).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        crate::python_protocol::to_python(py,&value)
    }
    fn resolve(&self,py:Python<'_>,session:&str,step:u64)->PyResult<Py<PyAny>> {
        let value=self.inner.resolve(session,step).map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        crate::python_protocol::to_python(py,&value)
    }
    fn native_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        pyo3::types::PyCapsule::new_with_destructor(py,self.inner.native_service(),
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
    fn reset(&self,session:&str){self.inner.reset(session);}
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {module.add_class::<PythonEntryPlayback>()}

// Adapter only: the policy implementation is owned by Compute Flow.
struct PlaybackPolicy(Arc<Playback>);
impl crate::extensions::EntryPolicy for PlaybackPolicy {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {omni_native_runtime::service_abi::ExecutionContract::NATIVE}
    fn prepare(&self, graph: &str, session: &str, inputs: serde_json::Map<String, serde_json::Value>)
        -> crate::Result<serde_json::Map<String, serde_json::Value>> {
        self.0.prepare(graph, session, inputs).map_err(crate::Error::from)
    }
    fn output(&self, session: &str, generation: &str, value: serde_json::Value) -> crate::Result<serde_json::Value> {
        self.0.output(session, generation, value).map_err(crate::Error::from)
    }
}
impl PythonEntryPlayback {
    pub(crate) fn policy(&self) -> Arc<dyn crate::extensions::EntryPolicy> {
        Arc::new(PlaybackPolicy(self.inner.clone()))
    }
}

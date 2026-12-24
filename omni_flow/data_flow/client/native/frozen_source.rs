//! Thin observers of original request remote-source operations.
use pyo3::prelude::*;
use omni_native_runtime::bindings::python::PythonBoundary;
use std::sync::Arc;
#[pyfunction]
pub(crate) fn source_job_identity(py:Python<'_>,wire:String)->PyResult<String> {
    py.without_gil(||omni_flow_data_flow_v2::sdk::frozen_source::source_job_identity_wire(&wire)
        .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string())))
}
#[pyfunction]
pub(crate) fn validate_source_coverage(py:Python<'_>,wire:String)->PyResult<()> {
    py.without_gil(|| {
        if wire.len()>32*1024*1024 {return Err(pyo3::exceptions::PyValueError::new_err("source coverage wire bound"));}
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Declaration {
            fragments:Vec<omni_flow_data_flow_v2::sdk::frozen_source::SourceCoverage>,participants:Vec<u32>,
        }
        let declaration:Declaration=serde_json::from_str(&wire)
            .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        omni_flow_data_flow_v2::sdk::frozen_source::SourceCoverage::validate_collective(
            &declaration.fragments,&declaration.participants)
            .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))
    })
}
#[pyclass(name="NativeFrozenSource")]
pub struct FrozenSource {pub(crate) inner:Vec<Arc<omni_flow_data_flow_v2::sdk::frozen_source::FrozenSource>>}
impl FrozenSource {
    pub(crate) fn new(inner:Arc<omni_flow_data_flow_v2::sdk::frozen_source::FrozenSource>)->Self {Self {inner:vec![inner]}}
}
#[pymethods]
impl FrozenSource {
    fn submit_drain(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let sources=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,
            async move {
                omni_flow_data_flow_v2::sdk::frozen_source::FrozenSource::drain_all_async(&sources).await
            },|values,py|Ok(pyo3::types::PyString::new(py,&serde_json::json!({"sources":values}).to_string()).into_any().unbind()),crate::client::error)
    }
    #[getter] fn descriptor_json(&self,py:Python<'_>)->PyResult<String> {
        // Borrow native selectors; do not clone per-range layout JSON under GIL.
        py.without_gil(|| {
            #[derive(serde::Serialize)]
            struct Descriptor<'a> {sources:Vec<&'a omni_flow_data_flow_v2::service::remote::FrozenRemoteSelector>}
            serde_json::to_string(&Descriptor {sources:self.inner.iter().flat_map(|source|source.sources.iter()).collect()})
                .map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))
        })
    }
    fn submit_result(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let sources=self.inner.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,
            async move {
                omni_flow_data_flow_v2::sdk::frozen_source::FrozenSource::result_all_async(&sources).await
            },|values,py|Ok(pyo3::types::PyString::new(py,&serde_json::json!({"sources":values}).to_string()).into_any().unbind()),crate::client::error)
    }
    fn result_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let sources=self.inner.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                omni_flow_data_flow_v2::sdk::frozen_source::FrozenSource::result_all_async(&sources).await
            },|values,py|Ok(pyo3::types::PyString::new(py,&serde_json::json!({"sources":values}).to_string()).into_any().unbind()),crate::client::error,||Ok(()))
    }
}

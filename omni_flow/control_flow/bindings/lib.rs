//! Framework Python integration, independent of application implementations.
pub use omni_flow_control_core::*;
#[cfg(feature = "python")]
mod realtime_compute_bindings;

#[cfg(feature = "python")]
pub fn register_python(py: pyo3::Python<'_>, module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    static REGISTERED: std::sync::OnceLock<Result<()>> = std::sync::OnceLock::new();
    REGISTERED.get_or_init(|| {
        omni_flow_compute_entry_realtime::input_stream::register(extensions::linked_registry())?;
        omni_flow_compute_entry_graph::register(extensions::linked_registry())
    }).as_ref().map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
    omni_flow_control_core::register_python(py, module)?;
    omni_flow_compute_entry::python::register(module)?;
    realtime_compute_bindings::register(module)
}

#[cfg(feature = "extension-module")]
#[pyo3::pymodule]
fn _native(py: pyo3::Python<'_>, module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    register_python(py, module)
}

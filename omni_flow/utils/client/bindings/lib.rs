//! Thin module registration; client ownership and transport live in the shared library.
use pyo3::prelude::*;
#[pymodule]
fn omni_flow_client_native(module:&Bound<'_,PyModule>)->PyResult<()> {
    omni_native_runtime::bindings::future::register(module)?;
    omni_flow_client::live::register(module)
}

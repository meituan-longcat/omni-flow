use crate::python_protocol::from_python;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
#[pyfunction]
fn role_running_limit(
    py: Python<'_>,
    name: &str,
    config: &Bound<'_, PyAny>,
    global_config: &Bound<'_, PyAny>,
    resources: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let value = crate::roles::config::resolve_running_limit(
        name,
        &from_python(config)?,
        &from_python(global_config)?,
        &from_python(resources)?,
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(py
        .import("builtins")?
        .getattr("int")?
        .call1((value.to_string(),))?
        .unbind())
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(role_running_limit, module)?)?;
    Ok(())
}

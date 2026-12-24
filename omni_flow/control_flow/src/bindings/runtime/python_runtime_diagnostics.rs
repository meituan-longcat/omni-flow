//! Python logging/iterator SDK boundary; enabled/limit policy stays native.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{prelude::*, types::PyTuple};
#[pyfunction]
fn runtime_diagnostics_enabled() -> bool {
    crate::runtime::diagnostics::enabled()
}
#[pyfunction]
#[pyo3(signature=(values,limit=16))]
fn diagnostic_bounded(py: Python<'_>, values: Py<PyAny>, limit: isize) -> PyResult<Py<PyAny>> {
    let mut iter = values.bind(py).try_iter()?;
    let mut items = vec![];
    for _ in 0..limit.max(0) {
        match iter.next() {
            Some(item) => items.push(item?.unbind()),
            None => return Ok(PyTuple::new(py, items)?.unbind().into_any()),
        }
    }
    if let Some(next) = iter.next() {
        next?;
        items.push(
            pyo3::types::PyString::new(py, "...+more")
                .unbind()
                .into_any(),
        );
    }
    Ok(PyTuple::new(py, items)?.unbind().into_any())
}
#[pyfunction]
fn runtime_drain_diagnostics(
    py: Python<'_>,
    owner: &crate::python::PythonNodeRuntime,
) -> PyResult<Vec<String>> {
    py.without_gil(|| Ok(owner.state()?.drain_diagnostics()))
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(runtime_diagnostics_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(diagnostic_bounded, module)?)?;
    module.add_function(wrap_pyfunction!(runtime_drain_diagnostics, module)?)?;
    Ok(())
}

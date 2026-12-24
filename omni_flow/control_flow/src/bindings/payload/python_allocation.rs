//! Internal graph metadata projects to the single user AllocationInfo type.
//! Descriptions confer no MM authority; resource ownership stays with Data Flow.
use crate::python_record::RecordBinding;
use pyo3::{prelude::*, sync::GILOnceCell, types::{PyDict, PyModule}};
use serde_json::Value;

static DATA_FLOW_TYPES_MODULE: GILOnceCell<Py<PyModule>> = GILOnceCell::new();

pub(crate) fn data_flow_types_module(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    DATA_FLOW_TYPES_MODULE
        .get_or_try_init(py, || py.import("omni_flow.data_flow.client.types").map(Bound::unbind))
        .map(|module| module.bind(py))
}

pub(crate) fn validate_meta(py: Python<'_>, value: &Value) -> PyResult<()> {
    let invalid_schema = value.get("schema").is_some_and(|s| s != "data_flow_v2.tensor.v1");
    let invalid_source = value.get("source").is_some_and(|s| !s.is_null())
        && value.get("is_tensor") == Some(&Value::Bool(false));
    if !invalid_schema && !invalid_source { return Ok(()); }
    // Actual user decoders/constructors own their schema. Only validate the
    // default binding; a malformed default wire is cold, not a per-field check.
    let module = data_flow_types_module(py)?;
    let Ok(declaration) = module.getattr("_NATIVE_ALLOCATION_RECORD") else { return Ok(()); };
    let binding = RecordBinding::new(&declaration)?;
    if module.getattr("AllocationInfo")?.is(&binding.class) && binding.unchanged()? {
        return Err(pyo3::exceptions::PyValueError::new_err(if invalid_schema {
            "unsupported tensor metadata schema"
        } else { "inline controls cannot carry physical tensor authority" }));
    }
    Ok(())
}

#[pyfunction]
pub(crate) fn allocation_from_meta(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let wire: Value = crate::python_protocol::from_python(value)?;
    validate_meta(py, &wire)?;
    let data = value.downcast::<PyDict>()?.copy()?;
    if data.contains("schema")? { data.del_item("schema")?; }
    Ok(data_flow_types_module(py)?.getattr("AllocationInfo")?
        .call_method1("from_json", (data,))?.unbind())
}

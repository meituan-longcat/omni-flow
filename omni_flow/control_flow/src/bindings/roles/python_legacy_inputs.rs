//! Legacy MM value classification in Rust; tensor reconstruction is a Torch SDK call.
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList, PyTuple},
};

fn sequence(value: &Bound<'_, PyAny>) -> bool {
    value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>()
}
fn allocations<'py>(
    value: &Bound<'py, PyAny>,
    allocation: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    if value.is_instance(allocation)? {
        return Ok(Some(vec![value.clone()]));
    }
    if !sequence(value) || value.len()? == 0 {
        return Ok(None);
    }
    let items = value.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if items
        .iter()
        .all(|item| item.is_instance(allocation).unwrap_or(false))
    {
        return Ok(Some(items));
    }
    let mut flat = vec![];
    for group in items {
        if !sequence(&group) || group.len()? == 0 {
            return Ok(None);
        }
        let items = group.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        if !items
            .iter()
            .all(|item| item.is_instance(allocation).unwrap_or(false))
        {
            return Ok(None);
        }
        flat.extend(items);
    }
    Ok(Some(flat))
}
fn materialize<'py>(
    py: Python<'py>,
    value: Bound<'py, PyAny>,
    torch: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let inline = value.getattr("value")?;
    let shape = value.getattr("shape")?;
    let dtype = value.getattr("dtype")?.str()?.to_str()?.to_owned();
    if !sequence(&inline) || !shape.is_truthy()? || matches!(dtype.as_str(), "str" | "None") {
        return Ok(value);
    }
    let Ok(kind) = torch.getattr(dtype.rsplit('.').next().unwrap_or(&dtype)) else {
        return Ok(value);
    };
    let convert = || -> PyResult<Bound<'py, PyAny>> {
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", kind)?;
        let mut tensor = torch.call_method("tensor", (&inline,), Some(&kwargs))?;
        if tensor.getattr("shape")?.extract::<Vec<i64>>()? != shape.extract::<Vec<i64>>()? {
            tensor = tensor.call_method1("reshape", (&shape,))?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("value", tensor)?;
        py.import("dataclasses")?
            .call_method("replace", (&value,), Some(&kwargs))
    };
    match convert() {
        Ok(converted) => Ok(converted),
        Err(failure)
            if failure.is_instance_of::<PyTypeError>(py)
                || failure.is_instance_of::<PyValueError>(py)
                || failure.is_instance_of::<PyRuntimeError>(py) =>
        {
            Ok(value)
        }
        Err(failure) => Err(failure),
    }
}
fn wrap<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    manager: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let grouped = py
        .import("omni_flow.control_flow.sdk.payload")?
        .getattr("GroupedInputs")?;
    if values.is_instance(&grouped)? {
        let groups = PyList::empty(py);
        for value in values.try_iter()? {
            groups.append(wrap(py, &value?, manager)?)?;
        }
        let kwargs = PyDict::new(py);
        kwargs.set_item("extras", values.getattr("_extras")?)?;
        return grouped.call((groups,), Some(&kwargs));
    }
    let Ok(callback) = manager.getattr("wrap_output_for_return") else {
        return py.import("builtins")?.getattr("dict")?.call1((values,));
    };
    if !callback.is_callable() {
        return py.import("builtins")?.getattr("dict")?.call1((values,));
    }
    let allocation = crate::python_allocation::data_flow_types_module(py)?
        .getattr("AllocationInfo")?;
    let torch = py.import("torch")?.into_any();
    let result = PyDict::new(py);
    for pair in values.call_method0("items")?.try_iter()? {
        let pair = pair?;
        let key = pair.get_item(0)?;
        let value = pair.get_item(1)?;
        if let Some(infos) = allocations(&value, &allocation)? {
            let infos = infos
                .into_iter()
                .map(|item| materialize(py, item, &torch))
                .collect::<PyResult<Vec<_>>>()?;
            result.set_item(key, PyList::new(py, infos)?)?;
            continue;
        }
        let field = PyDict::new(py);
        field.set_item(&key, &value)?;
        let output = callback
            .call1((field,))
            .and_then(|wrapped| wrapped.get_item(&key));
        let output = match output {
            Ok(output) => output,
            Err(failure) if failure.is_instance_of::<pyo3::exceptions::PyException>(py) => {
                result.set_item(key, value)?;
                continue;
            }
            Err(failure) => return Err(failure),
        };
        if let Some(infos) = allocations(&output, &allocation)? {
            result.set_item(
                key,
                PyList::new(
                    py,
                    infos
                        .into_iter()
                        .map(|item| materialize(py, item, &torch))
                        .collect::<PyResult<Vec<_>>>()?,
                )?,
            )?;
        } else {
            result.set_item(key, output)?;
        }
    }
    Ok(result.into_any())
}
#[pyfunction]
fn wrap_legacy_inputs<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    memory_manager: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    wrap(py, values, memory_manager)
}
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(wrap_legacy_inputs, module)?)?;
    Ok(())
}

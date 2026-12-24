//! Lossless local SDK values, including non-finite statistics and metadata.
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use serde_json::{Map, Value};
use std::collections::HashSet;

const FLOAT: &str = "__omni_flow_timeline_float__";
const PLAIN: &str = "__omni_flow_timeline_plain_object__";

pub(crate) fn input(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    convert(value, &mut HashSet::new())
}

fn convert(value: &Bound<'_, PyAny>, active: &mut HashSet<usize>) -> PyResult<Value> {
    let py = value.py();
    if value.is_instance_of::<PyFloat>() {
        return Ok(crate::observability::float::value(value.extract()?));
    }
    if value.is_none()
        || value.is_instance_of::<PyBool>()
        || value.is_instance_of::<PyInt>()
        || value.is_instance_of::<PyString>()
    {
        return crate::python_protocol::wire_value(py, value);
    }
    let id = value.as_ptr() as usize;
    if !active.insert(id) {
        return Err(PyValueError::new_err("Circular reference detected"));
    }
    let result = (|| {
        if let Ok(items) = value.downcast::<PyDict>() {
            let escaped = items.len() == 1 && (items.contains(FLOAT)? || items.contains(PLAIN)?);
            let mut fields = Map::new();
            for (key, item) in items.iter() {
                let key = crate::python_protocol::local_mapping_key(&key)?;
                fields.insert(key, convert(&item, active)?);
            }
            return Ok(if escaped {
                serde_json::json!({PLAIN: fields.into_iter().map(|(k,v)| serde_json::json!([k,v])).collect::<Vec<_>>()})
            } else {
                Value::Object(fields)
            });
        }
        if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
            return value
                .try_iter()?
                .map(|item| convert(&item?, active))
                .collect::<PyResult<Vec<_>>>()
                .map(Value::Array);
        }
        if py
            .import("dataclasses")?
            .call_method1("is_dataclass", (value,))?
            .is_truthy()?
        {
            let fields = py.import("dataclasses")?.call_method1("fields", (value,))?;
            let mut object = Map::new();
            for field in fields.try_iter()? {
                let name: String = field?.getattr("name")?.extract()?;
                object.insert(
                    name.clone(),
                    convert(&value.getattr(name.as_str())?, active)?,
                );
            }
            return Ok(Value::Object(object));
        }
        for method in ["_asdict", "to_dict"] {
            if value.hasattr(method)? {
                return convert(&value.call_method0(method)?, active);
            }
        }
        crate::python_protocol::wire_value(py, value)
    })();
    active.remove(&id);
    result
}

pub(crate) fn output(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    if let Value::Object(fields) = value {
        if fields.len() == 1 {
            if let Some(pairs) = fields.get(PLAIN).and_then(Value::as_array).filter(|pairs| {
                pairs.iter().all(|pair| {
                    pair.as_array()
                        .is_some_and(|p| p.len() == 2 && p[0].is_string())
                })
            }) {
                let result = PyDict::new(py);
                for pair in pairs {
                    result.set_item(pair[0].as_str().unwrap(), output(py, &pair[1])?)?;
                }
                return Ok(result.into_any().unbind());
            }
            if let Some(number) =
                crate::observability::float::number(value).filter(|n| !n.is_finite())
            {
                return Ok(PyFloat::new(py, number).into_any().unbind());
            }
        }
        let result = PyDict::new(py);
        for (key, item) in fields {
            result.set_item(key, output(py, item)?)?;
        }
        return Ok(result.into_any().unbind());
    }
    if let Value::Array(items) = value {
        let result = PyList::empty(py);
        for item in items {
            result.append(output(py, item)?)?;
        }
        return Ok(result.into_any().unbind());
    }
    crate::python_payload::to_py(py, value)
}

//! Project typed wire values into compute DTOs without a local JSON round trip.
use pyo3::{prelude::*,types::{PyDict,PyList},exceptions::PyValueError};
use serde_json::{Map,Value};

pub(crate) fn object<'py>(py:Python<'py>,values:&Map<String,Value>)->PyResult<Bound<'py,PyDict>> {
    let result=PyDict::new(py);
    for (key,value) in values {result.set_item(key,project(py,value)?)?;}
    Ok(result)
}
pub(crate) fn project<'py>(py:Python<'py>,value:&Value)->PyResult<Bound<'py,PyAny>> {
    Ok(match value {
        Value::Null=>py.None().into_bound(py),
        Value::Bool(value)=>value.into_pyobject(py)?.to_owned().into_any(),
        Value::String(value)=>value.into_pyobject(py)?.into_any(),
        Value::Number(value)=>{
            if let Some(value)=value.as_i64() {value.into_pyobject(py)?.into_any()}
            else if let Some(value)=value.as_u64() {value.into_pyobject(py)?.into_any()}
            else {value.as_f64().ok_or_else(||PyValueError::new_err("unrepresentable JSON number"))?.into_pyobject(py)?.into_any()}
        },
        Value::Array(values)=>PyList::new(py,values.iter().map(|value|project(py,value)).collect::<PyResult<Vec<_>>>()?)?.into_any(),
        Value::Object(values)=>object(py,values)?.into_any(),
    })
}

/// Capture plain protocol data once. No JSON text or custom encoder callback.
/// Depth is bounded before submission, including cyclic Python containers.
pub(crate) fn capture(value:&Bound<'_,PyAny>)->PyResult<Value> {
    use pyo3::types::{PyBool,PyFloat,PyInt,PyString,PyTuple};
    fn visit(value:&Bound<'_,PyAny>,depth:usize)->PyResult<Value> {
        if depth>128 {return Err(PyValueError::new_err("native value nesting exceeds 128"));}
        Ok(if value.is_none(){Value::Null}
        else if value.is_instance_of::<PyBool>() {Value::Bool(value.extract()?)}
        else if value.is_instance_of::<PyInt>() {
            if let Ok(value)=value.extract::<i64>() {Value::from(value)}
            else {Value::from(value.extract::<u64>()?)}
        }else if value.is_instance_of::<PyFloat>() {
            Value::Number(serde_json::Number::from_f64(value.extract()?).ok_or_else(||PyValueError::new_err("nonfinite protocol number"))?)
        }else if value.is_instance_of::<PyString>() {Value::String(value.extract()?)}
        else if let Ok(values)=value.downcast::<PyDict>() {
            let mut result=Map::new();for (key,value) in values.iter(){result.insert(key.extract::<String>()?,visit(&value,depth+1)?);}
            Value::Object(result)
        }else if let Ok(values)=value.downcast::<PyList>() {
            Value::Array(values.iter().map(|value|visit(&value,depth+1)).collect::<PyResult<Vec<_>>>()?)
        }else if let Ok(values)=value.downcast::<PyTuple>() {
            Value::Array(values.iter().map(|value|visit(&value,depth+1)).collect::<PyResult<Vec<_>>>()?)
        }else {return Err(pyo3::exceptions::PyTypeError::new_err("native protocol values require plain scalar, dict, list or tuple"));})
    }
    visit(value,0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_protocol_values_roundtrip_exact_numeric_and_nested_data() {
        pyo3::prepare_freethreaded_python();
        omni_native_runtime::bindings::python::with_python(|py| {
            let value=serde_json::json!({"ids":[i64::MIN,u64::MAX],"nested":{"text":"中文\n\"","flag":true,"none":null,"fraction":0.25}});
            assert_eq!(capture(&project(py,&value).unwrap()).unwrap(),value);
        });
    }
    #[test]
    fn malformed_values_fail_before_io() {
        pyo3::prepare_freethreaded_python();
        omni_native_runtime::bindings::python::with_python(|py| {
            let cyclic=PyList::empty(py);cyclic.append(&cyclic).unwrap();
            assert!(capture(cyclic.as_any()).unwrap_err().to_string().contains("nesting"));
            cyclic.del_slice(0,cyclic.len()).unwrap();
            assert!(capture(f64::NAN.into_pyobject(py).unwrap().as_any()).is_err());
            assert!(capture((u64::MAX as u128+1).into_pyobject(py).unwrap().as_any()).is_err());
            let invalid=PyDict::new(py);invalid.set_item(1,2).unwrap();assert!(capture(invalid.as_any()).is_err());
        });
    }
}


/// Capture integer rows without the wide-integer conversion cost for ordinary
/// Python ints. Preserve the complete i128 domain and the original conversion
/// of custom __index__ objects and non-list/tuple sequence implementations.
pub(crate) use omni_flow_data_flow_v2::global_param::sequence::identity::IdentityRows;
pub(crate) struct IntegerRows(pub IdentityRows);
impl<'py> FromPyObject<'py> for IntegerRows {
    fn extract_bound(value:&Bound<'py,PyAny>)->PyResult<Self> {
        use pyo3::types::{PyInt,PyTuple};
        if let Ok(rows)=value.extract::<PyRef<'_,crate::sequence::SequenceIds>>() {
            return Ok(Self(rows.values.clone()));
        }
        fn integer(value:Bound<'_,PyAny>)->PyResult<i128> {
            if value.is_instance_of::<PyInt>() {
                if let Ok(small)=value.extract::<i64>() {return Ok(i128::from(small));}
            }
            value.extract::<i128>()
        }
        if let Ok(values)=value.downcast::<PyList>() {
            return values.iter().map(integer).collect::<PyResult<Vec<_>>>().map(|rows|Self(rows.into()));
        }
        if let Ok(values)=value.downcast::<PyTuple>() {
            return values.iter().map(integer).collect::<PyResult<Vec<_>>>().map(|rows|Self(rows.into()));
        }
        value.extract::<Vec<i128>>().map(|rows|Self(rows.into()))
    }
}

//! Native protocol semantics with Python dataclass/value boundaries.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::protocol::{self, ids::Canonical};
#[path = "python_path_token.rs"]
pub(crate) mod path_token;
use path_token::PythonPathToken;
use pyo3::{
    prelude::*,
    types::{
        PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString, PyTuple,
        PyType,
    },
};
use serde_json::{Map, Number, Value};
use std::collections::HashSet;
use std::str::FromStr;
fn invariant(error: impl std::fmt::Display) -> PyErr {
    crate::python::ProtocolInvariantError::new_err(error.to_string())
}
fn qualified(value: &Bound<'_, PyAny>) -> PyResult<String> {
    let class = value.get_type();
    let module: String = class.getattr("__module__")?.extract()?;
    let name: String = class.getattr("__qualname__")?.extract()?;
    // Module layout must not change deterministic graph configuration identities.
    if module == "omni_flow.control_flow.sdk.graph" && name == "BatchingStrategy" {
        return Ok("omni_flow.control_flow.graph.graph_define.BatchingStrategy".into());
    }
    Ok(format!(
        "{}.{}",
        module.replace(
            "omni_flow.control_flow.sdk.protocol",
            "omni_flow.control_flow.protocol"
        ),
        name
    ))
}
pub(crate) fn canonical(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Canonical> {
    canonical_inner(py, value, &mut HashSet::new())
}
pub(crate) fn canonical_inner(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    ancestors: &mut HashSet<usize>,
) -> PyResult<Canonical> {
    if value.is_none() {
        return Ok(Canonical::None);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Canonical::Bool(value.extract()?));
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(Canonical::Int(value.str()?.to_str()?.to_owned()));
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Canonical::Float(value.extract()?));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Canonical::Str(value.extract()?));
    }
    if let Ok(bytes) = value.downcast::<PyBytes>() {
        return Ok(Canonical::Bytes(bytes.as_bytes().to_vec()));
    }
    if let Ok(request) = value.extract::<PyRef<'_, crate::python_roles::PythonRequestKey>>() {
        return Ok(request.request.canonical());
    }
    if let Ok(bucket) = value.extract::<PyRef<'_, crate::python_runtime_values::PythonBucketKey>>()
    {
        return Ok(bucket.key.canonical());
    }
    if let Ok(token) = value.extract::<PyRef<'_, PythonPathToken>>() {
        return Ok(token.token.canonical());
    }
    if value.is_instance(&py.import("enum")?.getattr("Enum")?)? {
        return Ok(Canonical::Enum(
            qualified(value)?,
            value.getattr("name")?.extract()?,
        ));
    }
    let identity = value.as_ptr() as usize;
    if !ancestors.insert(identity) {
        return Err(pyo3::exceptions::PyRecursionError::new_err(
            "maximum recursion depth exceeded while canonicalizing a protocol value",
        ));
    }
    let result = canonical_unguarded(py, value, ancestors);
    ancestors.remove(&identity);
    result
}
fn canonical_unguarded(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    ancestors: &mut HashSet<usize>,
) -> PyResult<Canonical> {
    if crate::python_protocol_values::is_event(value) {
        return crate::python_protocol_values::with_value(value, |v| v.canonical(py, ancestors));
    }
    let dataclasses = py.import("dataclasses")?;
    if !value.is_instance_of::<PyType>()
        && dataclasses
            .getattr("is_dataclass")?
            .call1((value,))?
            .is_truthy()?
    {
        let mut fields = vec![];
        for field in dataclasses.getattr("fields")?.call1((value,))?.try_iter()? {
            let name: String = field?.getattr("name")?.extract()?;
            fields.push((
                name.clone(),
                canonical_inner(py, &value.getattr(name.as_str())?, ancestors)?,
            ));
        }
        return Ok(Canonical::Dataclass(qualified(value)?, fields));
    }
    if value.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
        let mut entries = vec![];
        for pair in value.call_method0("items")?.try_iter()? {
            let pair = pair?;
            entries.push((
                canonical_inner(py, &pair.get_item(0)?, ancestors)?,
                canonical_inner(py, &pair.get_item(1)?, ancestors)?,
            ));
        }
        return Ok(Canonical::Mapping(entries));
    }
    let tuple = value.is_instance_of::<PyTuple>();
    let list = value.is_instance_of::<PyList>();
    let set = value.is_instance_of::<PySet>() || value.is_instance_of::<PyFrozenSet>();
    if tuple || list || set {
        let values = value
            .try_iter()?
            .map(|value| canonical_inner(py, &value?, ancestors))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(if tuple {
            Canonical::Tuple(values)
        } else if list {
            Canonical::List(values)
        } else {
            Canonical::Set(values)
        });
    }
    Err(invariant(format!(
        "value of type {:?} has no canonical representation",
        qualified(value)?
    )))
}
#[pyfunction]
fn protocol_canonical_value(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    crate::python_payload::to_py(py, &canonical(py, value)?.value().map_err(invariant)?)
}
#[pyfunction]
fn protocol_canonical<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    Ok(PyBytes::new(
        py,
        &canonical(py, value)?.serialize().map_err(invariant)?,
    ))
}
#[pyfunction]
#[pyo3(signature=(namespace,parts,version="token-path/v1"))]
fn protocol_identity(
    py: Python<'_>,
    namespace: &str,
    parts: &Bound<'_, PyTuple>,
    version: &str,
) -> PyResult<String> {
    protocol::ids::deterministic_id_version(
        namespace,
        parts
            .iter()
            .map(|value| canonical(py, &value))
            .collect::<PyResult<Vec<_>>>()?,
        version,
    )
    .map_err(invariant)
}
pub(crate) fn wire_value(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Value> {
    wire_value_inner(py, value, &mut HashSet::new(), false)
}

/// Convert a local Python DTO directly, without a JSON text round trip.
pub fn from_python<T: serde::de::DeserializeOwned>(value: &Bound<'_, PyAny>) -> PyResult<T> {
    serde_json::from_value(wire_value_inner(
        value.py(),
        value,
        &mut HashSet::new(),
        true,
    )?)
    .map_err(invariant)
}

/// Construct Python containers for a local DTO; wire serialization stays separate.
pub(crate) fn to_python<T: serde::Serialize>(py: Python<'_>, value: &T) -> PyResult<Py<PyAny>> {
    let value = serde_json::to_value(value).map_err(invariant)?;
    crate::python_payload::to_py(py, &value)
}
/// Local DTO dictionaries previously passed through json.dumps. Keep its key
/// domain without relaxing the public protocol's string-only mapping contract.
pub(crate) fn local_mapping_key(key: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(value) = key.extract::<String>() {
        return Ok(value);
    }
    if key.is_none() {
        return Ok("null".into());
    }
    if key.is_instance_of::<PyBool>() {
        return Ok(if key.is_truthy()? { "true" } else { "false" }.into());
    }
    if key.is_instance_of::<PyInt>() {
        return key
            .py()
            .get_type::<PyInt>()
            .getattr("__repr__")?
            .call1((key,))?
            .extract();
    }
    if key.is_instance_of::<PyFloat>() {
        let number: f64 = key.extract()?;
        return Ok(if number.is_nan() {
            "NaN".into()
        } else if number == f64::INFINITY {
            "Infinity".into()
        } else if number == f64::NEG_INFINITY {
            "-Infinity".into()
        } else {
            key.py()
                .get_type::<PyFloat>()
                .getattr("__repr__")?
                .call1((key,))?
                .extract()?
        });
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "DTO mapping keys must be strings, integers, floats, booleans or None",
    ))
}
fn wire_value_inner(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    ancestors: &mut HashSet<usize>,
    local_keys: bool,
) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(value.extract()?));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Value::String(value.extract()?));
    }
    if value.is_instance_of::<PyInt>() {
        if local_keys && value.is_exact_instance_of::<PyInt>() {
            if let Ok(integer) = value.extract::<i64>() {
                return Ok(Value::Number(Number::from(integer)));
            }
            if let Ok(integer) = value.extract::<u64>() {
                return Ok(Value::Number(Number::from(integer)));
            }
        }
        // json.dumps uses int.__repr__ directly for integer subclasses. Keep
        // that local DTO behavior without changing canonical or wire values.
        if local_keys && !value.is_exact_instance_of::<PyInt>() {
            let integer = py
                .get_type::<PyInt>()
                .getattr("__repr__")?
                .call1((value,))?;
            return Number::from_str(integer.downcast::<PyString>()?.to_str()?)
                .map(Value::Number)
                .map_err(invariant);
        }
        return Number::from_str(value.str()?.to_str()?)
            .map(Value::Number)
            .map_err(invariant);
    }
    if value.is_instance_of::<PyFloat>() {
        return Number::from_f64(value.extract()?)
            .map(Value::Number)
            .ok_or_else(|| invariant("non-finite wire float"));
    }
    if let Ok(bucket) = value.extract::<PyRef<'_, crate::python_runtime_values::PythonBucketKey>>()
    {
        return serde_json::to_value(&bucket.key).map_err(invariant);
    }
    if let Ok(token) = value.extract::<PyRef<'_, PythonPathToken>>() {
        return serde_json::to_value(&token.token).map_err(invariant);
    }
    let identity = value.as_ptr() as usize;
    if !ancestors.insert(identity) {
        return Err(pyo3::exceptions::PyRecursionError::new_err(
            "maximum recursion depth exceeded while encoding a wire value",
        ));
    }
    let result = wire_value_unguarded(py, value, ancestors, local_keys);
    ancestors.remove(&identity);
    result
}
fn wire_value_unguarded(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    ancestors: &mut HashSet<usize>,
    local_keys: bool,
) -> PyResult<Value> {
    // Exact builtins do not need Mapping/RequestKey reflection. Retain fallible
    // dict/list iterators: nested SDK hooks can mutate these containers.
    if let Ok(dictionary) = value.downcast_exact::<PyDict>() {
        let mut values = Map::with_capacity(dictionary.len());
        for item in dictionary.call_method0("items")?.try_iter()? {
            let item = item?;
            let pair = item.downcast::<PyTuple>()?;
            let key = pair.get_item(0)?;
            let key = if local_keys {
                local_mapping_key(&key)?
            } else {
                key.extract::<String>()
                    .map_err(|_| invariant("wire mapping keys must be strings"))?
            };
            values.insert(
                key,
                wire_value_inner(py, &pair.get_item(1)?, ancestors, local_keys)?,
            );
        }
        return Ok(Value::Object(values));
    }
    if let Ok(values) = value.downcast_exact::<PyList>() {
        return values
            .try_iter()?
            .map(|item| wire_value_inner(py, &item?, ancestors, local_keys))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Array);
    }
    if let Ok(values) = value.downcast_exact::<PyTuple>() {
        return values
            .iter()
            .map(|item| wire_value_inner(py, &item, ancestors, local_keys))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Array);
    }
    if let Ok(request) = value.extract::<PyRef<'_, crate::python_roles::PythonRequestKey>>() {
        return serde_json::to_value(&request.request).map_err(invariant);
    }
    if value.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
        let mut values = Map::new();
        for item in value.call_method0("items")?.try_iter()? {
            let item = item?;
            let key = item.get_item(0)?;
            let key = if local_keys {
                local_mapping_key(&key)?
            } else {
                key.extract::<String>()
                    .map_err(|_| invariant("wire mapping keys must be strings"))?
            };
            values.insert(
                key,
                wire_value_inner(py, &item.get_item(1)?, ancestors, local_keys)?,
            );
        }
        return Ok(Value::Object(values));
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        return value
            .try_iter()?
            .map(|item| wire_value_inner(py, &item?, ancestors, local_keys))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Array);
    }
    Err(invariant(format!(
        "unsupported value type {}",
        value.get_type().name()?
    )))
}
fn freeze_path(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyTuple>> {
    if value.is_instance_of::<PyString>()
        || value.is_instance_of::<PyBytes>()
        || value.is_instance(&py.import("builtins")?.getattr("bytearray")?)?
    {
        return Err(invariant("token path must be a sequence of PathToken"));
    }
    let mut tokens = vec![];
    for token in value.try_iter()? {
        let token = token?;
        if !token.is_instance_of::<PythonPathToken>() {
            return Err(invariant("token path contains a non-PathToken value"));
        }
        tokens.push(token.unbind());
    }
    Ok(PyTuple::new(py, tokens)?.unbind())
}
#[pyfunction]
fn protocol_path(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyTuple>> {
    freeze_path(py, value)
}
pub(crate) fn mapping_shape(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if !value.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
        return Err(invariant("business field must be a mapping"));
    }
    let mut fields = Map::new();
    for pair in value.call_method0("items")?.try_iter()? {
        let pair = pair?;
        let name: String = pair
            .get_item(0)?
            .extract()
            .map_err(|_| invariant("mapping keys must be strings"))?;
        let item = pair.get_item(1)?;
        fields.insert(
            name,
            if item.is_instance_of::<PyList>() && item.len()? == 0 {
                Value::Array(vec![])
            } else {
                Value::Null
            },
        );
    }
    Ok(Value::Object(fields))
}
fn event_wire(py: Python<'_>, event: &Bound<'_, PyAny>, business_values: bool) -> PyResult<Value> {
    event_wire_with_overrides(py, event, business_values, &Map::new())
}
pub(crate) fn event_wire_with_overrides(
    py: Python<'_>,
    event: &Bound<'_, PyAny>,
    business_values: bool,
    overrides: &Map<String, Value>,
) -> PyResult<Value> {
    let value = crate::python_protocol_values::with_value(event, |v| {
        v.encoded(py, business_values, overrides)
    })?;
    protocol::codec::event_to_wire(&value).map_err(invariant)
}

#[pyfunction]
pub(crate) fn protocol_validate(py: Python<'_>, event: &Bound<'_, PyAny>) -> PyResult<()> {
    crate::python_protocol_values::with_value(event, |v| {
        v.encoded(py, false, &Map::new()).map(|_| ())
    })
}
#[pyfunction]
fn protocol_to_wire(py: Python<'_>, event: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    crate::python_payload::to_py(py, &event_wire(py, event, true)?)
}
#[pyfunction]
fn protocol_from_wire(py: Python<'_>, wire: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let wire = wire_value(py, wire)?;
    let event = protocol::codec::event_from_wire(&wire).map_err(invariant)?;
    crate::python_runtime_codec::decode_event(py, &event, None)
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::python_protocol_values::register(module)?;
    module.add_class::<PythonPathToken>()?;
    module.add_function(wrap_pyfunction!(protocol_reducer_event, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_canonical_value, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_occurrence_id, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_compare_paths, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_lcp, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_sort, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_canonical, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_identity, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_path, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_validate, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_to_wire, module)?)?;
    module.add_function(wrap_pyfunction!(protocol_from_wire, module)?)?;
    Ok(())
}

#[pyfunction]
fn protocol_reducer_event(py: Python<'_>, event: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let event =
        crate::python_protocol_values::with_value(event, |v| v.encoded(py, true, &Map::new()))?;
    crate::python_runtime_codec::event_carrier(py, event)
}

pub(crate) fn path_native(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
) -> PyResult<protocol::TokenPath> {
    freeze_path(py, path)?
        .bind(py)
        .iter()
        .map(|token| Ok(token.extract::<PyRef<'_, PythonPathToken>>()?.token.clone()))
        .collect()
}
#[pyfunction]
fn protocol_compare_paths(
    py: Python<'_>,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
) -> PyResult<&'static str> {
    let left = path_native(py, left)?;
    let right = path_native(py, right)?;
    use protocol::ordering::PathOrder;
    Ok(match protocol::ordering::compare_paths(&left, &right) {
        PathOrder::Before => "BEFORE",
        PathOrder::After => "AFTER",
        PathOrder::Equivalent => "EQUIVALENT",
        PathOrder::Incomparable => "INCOMPARABLE",
    })
}
#[pyfunction]
fn protocol_lcp(py: Python<'_>, paths: &Bound<'_, PyAny>) -> PyResult<Py<PyTuple>> {
    let mut paths = paths.try_iter()?;
    let Some(first) = paths.next() else {
        return Ok(PyTuple::empty(py).unbind());
    };
    let first = freeze_path(py, &first?)?;
    let mut prefix = path_native(py, first.bind(py).as_any())?;
    for path in paths {
        let path = path_native(py, &path?)?;
        prefix = protocol::ordering::longest_common_prefix([prefix.as_slice(), path.as_slice()])
            .to_vec();
        if prefix.is_empty() {
            break;
        }
    }
    Ok(first.bind(py).get_slice(0, prefix.len()).unbind())
}
#[pyfunction]
#[pyo3(signature=(items,path_of=None,arrival_index_of=None))]
fn protocol_sort(
    py: Python<'_>,
    items: &Bound<'_, PyAny>,
    path_of: Option<Py<PyAny>>,
    arrival_index_of: Option<Py<PyAny>>,
) -> PyResult<Py<PyList>> {
    let mut values = vec![];
    let mut paths = vec![];
    let mut arrivals = vec![];
    for item in items.try_iter()? {
        let item = item?;
        let path = match &path_of {
            None => item.clone().unbind(),
            Some(callback) => callback.call1(py, (&item,))?,
        };
        paths.push(path_native(py, path.bind(py))?);
        let arrival = match &arrival_index_of {
            None => item.getattr("arrival_index")?.unbind(),
            Some(callback) => callback.call1(py, (&item,))?,
        };
        if !arrival.bind(py).is_instance_of::<PyInt>()
            || arrival.bind(py).is_instance_of::<PyBool>()
        {
            return Err(invariant("arrival indexes must be non-negative integers"));
        }
        let number = arrival
            .bind(py)
            .str()?
            .to_str()?
            .parse::<num_bigint::BigUint>()
            .map_err(|_| invariant("arrival indexes must be non-negative integers"))?;
        arrivals.push(number);
        values.push(item.unbind());
    }
    let mut sorted = arrivals.clone();
    sorted.sort();
    sorted.dedup();
    let ranked = paths
        .iter()
        .zip(arrivals.iter())
        .map(|(path, arrival)| {
            (
                path.as_slice(),
                sorted.binary_search(arrival).unwrap() as u64,
            )
        })
        .collect::<Vec<_>>();
    let order = py.without_gil(|| protocol::ordering::stable_topological_order(&ranked));
    Ok(PyList::new(
        py,
        order.into_iter().map(|index| values[index].clone_ref(py)),
    )?
    .unbind())
}

#[pyfunction]
fn protocol_occurrence_id(
    py: Python<'_>,
    scope_id: &Bound<'_, PyAny>,
    occurrence_prefix: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let scope = canonical(py, scope_id)?;
    let path = freeze_path(py, occurrence_prefix)?;
    protocol::ids::deterministic_id(
        "occurrence",
        vec![scope, canonical(py, path.bind(py).as_any())?],
    )
    .map_err(invariant)
}

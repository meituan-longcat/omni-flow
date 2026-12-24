//! Typed SDK views of the actual native bucket reducers. Node views share the
//! node's lock; standalone registries retain independent native ownership.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::python_payload::{
    fields_carrier, fields_from_python, PayloadInner, PythonEncodedFields, PythonPayloadBoundary,
};
use crate::python_roles::PythonRequestKey;
use crate::python_runtime_codec::{
    action_carrier, actions_to_python, bucket_snapshot_to_python, event_from_python,
    record_to_python, records_from_python, PythonEventCarrier,
};
use crate::runtime::models::{ActivationRequest, RuntimeAction};
use crate::{
    graph::compiler::GroupPlan,
    protocol::{Event, RequestKey},
    python::PythonNodeRuntime,
    python_runtime_ledgers::PythonLeaseRegistry,
    runtime::{
        buckets::{
            ABCBucketRegistry, DeliveryView, DirectGroup, PrefixBucket, PrefixBucketRegistry,
        },
        leases::LeaseRegistry,
        models::{BucketKey, ContributionRecord, Fields},
    },
    Error,
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString, PyTuple},
};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex, Weak};
fn parse<T: DeserializeOwned>(raw: &Bound<'_, PyAny>) -> PyResult<T> {
    serde_json::from_value(model_value(raw)?)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}
/// Reflect SDK dataclasses at the language boundary. Collection normalization
/// lives here so callers need not recursively build a second Python DTO tree.
pub(crate) fn model_value(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    model_value_inner(value, &mut std::collections::HashSet::new(), false)
}
pub(crate) fn graph_value(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    model_value_inner(value, &mut std::collections::HashSet::new(), true)
}
fn graph_key(key: &Bound<'_, PyAny>) -> PyResult<String> {
    if key.is_instance_of::<PyString>() {
        return key.extract();
    }
    if key.is_none() {
        return Ok("null".into());
    }
    if key.is_instance_of::<PyBool>() {
        return Ok(if key.is_truthy()? { "true" } else { "false" }.into());
    }
    let py = key.py();
    if key.is_instance_of::<PyInt>() {
        return py
            .get_type::<PyInt>()
            .getattr("__repr__")?
            .call1((key,))?
            .extract();
    }
    if key.is_instance_of::<PyFloat>() {
        if !key.extract::<f64>()?.is_finite() {
            return Err(PyValueError::new_err(
                "Out of range float values are not JSON compliant",
            ));
        }
        return py
            .get_type::<PyFloat>()
            .getattr("__repr__")?
            .call1((key,))?
            .extract();
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "graph mapping keys must be strings, numbers, bool or None",
    ))
}
fn model_value_inner(
    value: &Bound<'_, PyAny>,
    ancestors: &mut std::collections::HashSet<usize>,
    graph_keys: bool,
) -> PyResult<Value> {
    if let Some(fields) = crate::python_graph_define::field_items(value)? {
        let identity = value.as_ptr() as usize;
        if !ancestors.insert(identity) {
            return Err(pyo3::exceptions::PyRecursionError::new_err("cyclic SDK model"));
        }
        let result = fields.into_iter().map(|(name, field)| {
            Ok((name.to_owned(), model_value_inner(field.bind(value.py()), ancestors, graph_keys)?))
        }).collect::<PyResult<serde_json::Map<_, _>>>();
        ancestors.remove(&identity);
        return result.map(Value::Object);
    }
    if let Some(value)=crate::python_graph_collection::values::native_value(value)? { return Ok(value); }
    // Internal reducer carriers never materialize an intermediate Python tree.
    if let Ok(fields) = value.extract::<PyRef<'_, PythonEncodedFields>>() {
        return Ok(Value::Object(fields.fields.clone()));
    }
    if let Ok(event) = value.extract::<PyRef<'_, PythonEventCarrier>>() {
        // Nested contribution configurations store a bare DATA model.
        return match &event.event {
            Event::DataEvent(event) => encode(event),
            event => encode(event),
        };
    }
    // Exact scalar builtins cannot expose model properties. Preserve the shared
    // scalar rules, with a native integer path before decimal fallback.
    if value.is_none()
        || value.is_exact_instance_of::<PyBool>()
        || value.is_exact_instance_of::<PyString>()
        || value.is_exact_instance_of::<PyFloat>()
        || value.is_exact_instance_of::<PyInt>()
    {
        if value.is_exact_instance_of::<PyInt>() {
            if let Ok(integer) = value.extract::<i64>() {
                return Ok(Value::Number(integer.into()));
            }
            if let Ok(integer) = value.extract::<u64>() {
                return Ok(Value::Number(integer.into()));
            }
        }
        return crate::python_protocol::wire_value(value.py(), value);
    }
    // Retain property precedence for subclasses/custom SDK objects, while an
    // ordinary container needs no missing-attribute probes before recursion.
    let builtin_container = value.is_exact_instance_of::<PyDict>()
        || value.is_exact_instance_of::<PyList>()
        || value.is_exact_instance_of::<PyTuple>()
        || value.is_exact_instance_of::<PySet>()
        || value.is_exact_instance_of::<PyFrozenSet>();
    let (structured, dataclass) = if builtin_container {
        (false, false)
    } else {
        (
            value.hasattr("structured_graph")?,
            value.hasattr("__dataclass_fields__")?,
        )
    };
    let container = builtin_container
        || structured
        || dataclass
        || value.is_instance_of::<PyDict>()
        || value.is_instance_of::<PySet>()
        || value.is_instance_of::<PyFrozenSet>()
        || value.is_instance_of::<PyList>()
        || value.is_instance_of::<PyTuple>();
    if !container {
        return crate::python_protocol::wire_value(value.py(), value);
    }
    let identity = value.as_ptr() as usize;
    if !ancestors.insert(identity) {
        return Err(pyo3::exceptions::PyRecursionError::new_err(
            "cyclic SDK model",
        ));
    }
    let result = model_container_value(value, ancestors, structured, dataclass, graph_keys);
    ancestors.remove(&identity);
    result
}
fn model_container_value(
    value: &Bound<'_, PyAny>,
    ancestors: &mut std::collections::HashSet<usize>,
    structured: bool,
    dataclass: bool,
    graph_keys: bool,
) -> PyResult<Value> {
    if structured {
        return model_value_inner(&value.getattr("structured_graph")?, ancestors, graph_keys);
    }
    if dataclass {
        let mut result = serde_json::Map::new();
        for field in value
            .py()
            .import("dataclasses")?
            .getattr("fields")?
            .call1((value,))?
            .try_iter()?
        {
            let name: String = field?.getattr("name")?.extract()?;
            result.insert(
                name.clone(),
                model_value_inner(&value.getattr(name.as_str())?, ancestors, graph_keys)?,
            );
        }
        return Ok(Value::Object(result));
    }
    if value.is_instance_of::<PyDict>() {
        let mut result = serde_json::Map::new();
        // Nested model properties can mutate this dictionary. Keep Python's
        // fallible iterator and the original SDK's items() override semantics.
        for pair in value.call_method0("items")?.try_iter()? {
            let pair = pair?;
            let key = pair.get_item(0)?;
            result.insert(
                if graph_keys {
                    graph_key(&key)?
                } else {
                    key.extract()?
                },
                model_value_inner(&pair.get_item(1)?, ancestors, graph_keys)?,
            );
        }
        return Ok(Value::Object(result));
    }
    if value.is_instance_of::<PySet>() || value.is_instance_of::<PyFrozenSet>() {
        let items = PyList::new(value.py(), value.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
        items.call_method0("sort")?;
        return Ok(Value::Array(
            items
                .iter()
                .map(|item| model_value_inner(&item, ancestors, graph_keys))
                .collect::<PyResult<_>>()?,
        ));
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        return Ok(Value::Array(
            value
                .try_iter()?
                .map(|item| model_value_inner(&item?, ancestors, graph_keys))
                .collect::<PyResult<_>>()?,
        ));
    }
    crate::python_protocol::wire_value(value.py(), value)
}

fn encode<T: Serialize>(value: &T) -> PyResult<Value> {
    serde_json::to_value(value).map_err(|error| PyValueError::new_err(error.to_string()))
}
fn err(e: Error) -> PyErr {
    crate::python::RuntimeInvariantError::new_err(e.to_string())
}
fn field<T: DeserializeOwned>(args: &Value, key: &str) -> PyResult<T> {
    serde_json::from_value(args[key].clone()).map_err(|e| PyValueError::new_err(e.to_string()))
}
fn event(event: Option<&Event>) -> PyResult<Event> {
    event
        .cloned()
        .ok_or_else(|| PyValueError::new_err("event required"))
}
fn bucket_args(raw: &Bound<'_, PyAny>) -> PyResult<(Value, Option<Event>, Option<GroupPlan>)> {
    let args = PyDict::new(raw.py());
    let mut event = None;
    let mut plan = None;
    for pair in raw.call_method0("items")?.try_iter()? {
        let pair = pair?;
        let key = pair.get_item(0)?;
        let value = pair.get_item(1)?;
        if key.extract::<String>()? == "event" {
            event = Some(event_from_python(&value)?);
        } else if key.extract::<String>()? == "plan" {
            plan = Some(crate::python_compiled_views::group_from_python(&value)?);
        } else {
            args.set_item(key, value)?;
        }
    }
    Ok((model_value(args.as_any())?, event, plan))
}
fn optional_action(py: Python<'_>, action: Option<ActivationRequest>) -> PyResult<Py<PyAny>> {
    action
        .map(|action| action_carrier(py, RuntimeAction::Activation(action)))
        .transpose()
        .map(|action| action.unwrap_or_else(|| py.None()))
}
enum BucketOutput {
    Value(Value),
    Actions(Vec<RuntimeAction>),
    Action(Option<ActivationRequest>),
    Records(Option<Vec<ContributionRecord>>),
    Fields(Option<Fields>),
}
fn bucket_output(
    py: Python<'_>,
    component: &str,
    op: &str,
    output: BucketOutput,
) -> PyResult<Py<PyAny>> {
    let value = match output {
        BucketOutput::Actions(actions) => return actions_to_python(py, actions),
        BucketOutput::Action(action) => return optional_action(py, action),
        BucketOutput::Records(records) => {
            return records
                .map(|records| {
                    Ok(PyList::new(
                        py,
                        records
                            .into_iter()
                            .map(|record| record_to_python(py, record))
                            .collect::<PyResult<Vec<_>>>()?,
                    )?
                    .into_any()
                    .unbind())
                })
                .transpose()
                .map(|records| records.unwrap_or_else(|| py.None()))
        }
        BucketOutput::Fields(fields) => {
            return fields
                .map(|fields| fields_carrier(py, fields))
                .transpose()
                .map(|fields| fields.unwrap_or_else(|| py.None()))
        }
        BucketOutput::Value(value) => value,
    };
    let value = &value;
    match (component, op) {
        ("prefix", "bucket_snapshot") => bucket_snapshot_to_python(py, value),
        ("prefix", "drain_impossible") => Ok(PyList::new(
            py,
            value
                .as_array()
                .unwrap()
                .iter()
                .map(|bucket| bucket_snapshot_to_python(py, bucket))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any()
        .unbind()),
        ("prefix", "snapshot") => {
            let output = PyDict::new(py);
            for (name, field) in value.as_object().unwrap() {
                let field = if name == "buckets" {
                    PyList::new(
                        py,
                        field
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|bucket| bucket_snapshot_to_python(py, bucket))
                            .collect::<PyResult<Vec<_>>>()?,
                    )?
                    .into_any()
                    .unbind()
                } else {
                    crate::python_payload::to_py(py, field)?
                };
                output.set_item(name, field)?;
            }
            Ok(output.into_any().unbind())
        }
        ("abc", "snapshot") => {
            let output = PyDict::new(py);
            for (name, field) in value.as_object().unwrap() {
                if name != "buckets" {
                    output.set_item(name, crate::python_payload::to_py(py, field)?)?;
                    continue;
                }
                let requests = PyList::empty(py);
                for entry in field.as_array().unwrap() {
                    let buckets = PyList::empty(py);
                    for entry in entry[1].as_array().unwrap() {
                        buckets.append(PyList::new(
                            py,
                            [
                                crate::python_payload::to_py(py, &entry[0])?,
                                bucket_snapshot_to_python(py, &entry[1])?,
                            ],
                        )?)?;
                    }
                    requests.append(PyList::new(
                        py,
                        [
                            crate::python_payload::to_py(py, &entry[0])?,
                            buckets.into_any().unbind(),
                        ],
                    )?)?;
                }
                output.set_item(name, requests)?;
            }
            Ok(output.into_any().unbind())
        }
        _ => crate::python_payload::to_py(py, value),
    }
}
#[derive(Default)]
struct PrefixPinState {
    snapshot: Mutex<Option<Value>>,
    boundary: Mutex<Option<Arc<PayloadInner>>>,
}
#[pyclass(
    name = "PrefixBucketPin",
    module = "omni_flow.control_flow._native"
)]
struct PythonPrefixPin {
    state: Arc<PrefixPinState>,
    consumer: Arc<dyn Fn(Value) + Send + Sync>,
}
impl PythonPrefixPin {
    fn new(boundary: &PythonPayloadBoundary, key: &BucketKey) -> Self {
        let state = Arc::new(PrefixPinState::default());
        let weak_state = Arc::downgrade(&state);
        let inner = Arc::downgrade(&boundary.inner);
        let request = key.request.clone();
        let consumer = Arc::new(move |snapshot: Value| {
            let Some(state) = weak_state.upgrade() else {
                return;
            };
            if let Some(inner) = Weak::upgrade(&inner) {
                let detached = omni_native_runtime::bindings::python::with_python(|py| inner.detached(py, &request, &snapshot));
                *state.boundary.lock().unwrap() = Some(detached);
            }
            *state.snapshot.lock().unwrap() = Some(snapshot);
        });
        Self { state, consumer }
    }
}
#[pymethods]
impl PythonPrefixPin {
    fn snapshot(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let snapshot = self.state.snapshot.lock().unwrap().clone();
        snapshot
            .as_ref()
            .map(|value| bucket_snapshot_to_python(py, value))
            .transpose()
    }

    fn metadata(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let snapshot = self.state.snapshot.lock().unwrap().clone();
        snapshot
            .as_ref()
            .map(|snapshot| {
                let mut metadata = snapshot
                    .as_object()
                    .into_iter()
                    .flatten()
                    .filter(|(key, _)| key.as_str() != "records")
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect::<serde_json::Map<_, _>>();
                let count = snapshot
                    .get("records")
                    .and_then(Value::as_array)
                    .map(Vec::len)
                    .unwrap_or(0);
                metadata.insert("record_count".into(), json!(count));
                crate::python_protocol::to_python(py, &metadata)
            })
            .transpose()
    }
    fn boundary(&self) -> Option<PythonPayloadBoundary> {
        self.state
            .boundary
            .lock()
            .unwrap()
            .as_ref()
            .map(|inner| PythonPayloadBoundary {
                inner: inner.clone(),
            })
    }
    fn __traverse__(
        &self,
        visit: pyo3::pyclass::PyVisit<'_>,
    ) -> std::result::Result<(), pyo3::pyclass::PyTraverseError> {
        if let Some(inner) = &*self.state.boundary.lock().unwrap() {
            inner.visit_objects(visit)?;
        }
        Ok(())
    }
    fn __clear__(&self) {
        let inner = self.state.boundary.lock().unwrap().take();
        drop(inner);
    }
}
fn prefix_metadata(bucket: &PrefixBucket) -> Value {
    json!({"key":bucket.key,"plan":bucket.plan,"occurrence_prefix":bucket.occurrence_prefix,
    "scope_id":bucket.scope_id(),"state":bucket.state,"order_lane_id":bucket.order_lane_id,"order_event_id":bucket.order_event_id,
    "predecessor_delivery_id":bucket.predecessor_delivery_id})
}
fn prefix_call(
    prefix: &mut PrefixBucketRegistry,
    op: &str,
    args: &Value,
    input_event: Option<&Event>,
    input_plan: Option<&GroupPlan>,
    leases: Option<&LeaseRegistry>,
    request: Option<&RequestKey>,
) -> PyResult<BucketOutput> {
    Ok(BucketOutput::Value(match op {
        "snapshot" => prefix.snapshot(),
        "trace" => {
            prefix.trace_enabled = args["enabled"].as_bool().unwrap_or(false);
            prefix
                .match_count
                .store(0, std::sync::atomic::Ordering::Relaxed);
            prefix.scan_trace.clear();
            json!(null)
        }
        "key_for" => {
            let plan = input_plan.ok_or_else(|| PyValueError::new_err("plan required"))?;
            let event = event(input_event)?;
            json!(prefix
                .key_for(&plan, &DeliveryView::event(&event).map_err(err)?)
                .map_err(err)?)
        }
        "accept" => {
            let plan = input_plan.ok_or_else(|| PyValueError::new_err("plan required"))?;
            let Event::DataEvent(event) = event(input_event)? else {
                return Err(PyValueError::new_err("expected DataEvent"));
            };
            let resolved = args
                .get("resolved_key")
                .filter(|v| !v.is_null())
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let key = prefix.accept(&plan, event, resolved).map_err(err)?;
            prefix_metadata(&prefix.buckets[&key])
        }
        "observe_settlement" => {
            let plan = input_plan.ok_or_else(|| PyValueError::new_err("plan required"))?;
            let key = prefix
                .observe_settlement(&plan, &event(input_event)?)
                .map_err(err)?;
            prefix_metadata(&prefix.buckets[&key])
        }
        "finalize_ready" => {
            return Ok(BucketOutput::Actions(
                prefix
                    .finalize_ready(
                        leases.ok_or_else(|| PyValueError::new_err("leases required"))?,
                        request,
                    )
                    .map_err(err)?
                    .into_iter()
                    .map(RuntimeAction::Activation)
                    .collect(),
            ));
        }
        "drain_impossible" => json!(prefix
            .drain_impossible()
            .iter()
            .map(PrefixBucket::snapshot)
            .collect::<Vec<_>>()),
        "discard_request" => {
            prefix
                .discard_request(request.ok_or_else(|| PyValueError::new_err("request required"))?);
            json!(null)
        }
        "has_request" => {
            json!(prefix
                .has_request(request.ok_or_else(|| PyValueError::new_err("request required"))?))
        }
        "state" => json!(prefix.state(&field(args, "key")?).map_err(err)?),
        "mark_running" | "mark_order_wait" | "mark_done" => {
            let key = field(args, "key")?;
            match op {
                "mark_running" => prefix.mark_running(&key),
                "mark_order_wait" => prefix.mark_order_wait(&key),
                _ => prefix.mark_done(&key),
            }
            .map_err(err)?;
            json!(null)
        }
        "bucket_snapshot" => {
            let key: BucketKey = field(args, "key")?;
            if let Some(bucket) = prefix.buckets.get(&key) {
                bucket.snapshot()
            } else {
                match prefix.state(&key) {
                    Ok(state) => json!({"key":key,"state":state}),
                    Err(_) => Value::Null,
                }
            }
        }
        "bucket_metadata" => {
            let key: BucketKey = field(args, "key")?;
            if let Some(bucket) = prefix.buckets.get(&key) {
                prefix_metadata(bucket)
            } else {
                match prefix.state(&key) {
                    Ok(state) => json!({"key":key,"state":state}),
                    Err(_) => Value::Null,
                }
            }
        }
        "bucket_records" => {
            let key: BucketKey = field(args, "key")?;
            return Ok(BucketOutput::Records(prefix.buckets.get(&key).map(
                |bucket| {
                    bucket
                        .store
                        .records(args.get("slot").and_then(Value::as_str))
                        .into_iter()
                        .cloned()
                        .collect()
                },
            )));
        }
        "bucket_record_count" => {
            let key: BucketKey = field(args, "key")?;
            json!(prefix.buckets.get(&key).map(|bucket| bucket.store.len()))
        }
        "bucket_fields" => {
            let key: BucketKey = field(args, "key")?;
            json!(prefix.buckets.get(&key).map(|bucket| bucket.store.fields()))
        }
        "bucket_configure_order" => {
            let key: BucketKey = field(args, "key")?;
            let bucket = prefix
                .buckets
                .get_mut(&key)
                .ok_or_else(|| err(Error::Runtime("unknown prefix bucket".into())))?;
            bucket.order_lane_id = field(args, "order_lane_id")?;
            bucket.order_event_id = field(args, "order_event_id")?;
            bucket.predecessor_delivery_id = field(args, "predecessor_delivery_id")?;
            json!(null)
        }
        "bucket_merged" => {
            let key: BucketKey = field(args, "key")?;
            let arrivals: Option<Vec<u64>> = args
                .get("arrivals")
                .filter(|v| !v.is_null())
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            return Ok(BucketOutput::Fields(prefix.buckets.get(&key).map(
                |bucket| {
                    crate::runtime::contributions::ContributionStore::merge_records(
                        bucket
                            .store
                            .records(None)
                            .into_iter()
                            .filter(|r| {
                                arrivals
                                    .as_ref()
                                    .is_none_or(|v| v.contains(&r.arrival_index))
                            })
                            .collect(),
                    )
                },
            )));
        }
        "bucket_append"
        | "bucket_observe_order"
        | "bucket_finalize"
        | "bucket_slots_closed"
        | "bucket_state" => {
            let key: BucketKey = field(args, "key")?;
            let bucket = prefix
                .buckets
                .get_mut(&key)
                .ok_or_else(|| err(Error::Runtime("unknown prefix bucket".into())))?;
            match op {
                "bucket_append" => {
                    let Event::DataEvent(event) = event(input_event)? else {
                        return Err(PyValueError::new_err("expected DataEvent"));
                    };
                    bucket.append(event).map_err(err)?;
                    json!(null)
                }
                "bucket_observe_order" => {
                    bucket
                        .observe_logical_order(
                            &DeliveryView::event(&event(input_event)?).map_err(err)?,
                        )
                        .map_err(err)?;
                    json!(null)
                }
                "bucket_finalize" => {
                    return Ok(BucketOutput::Action(
                        bucket
                            .finalize(
                                leases.ok_or_else(|| PyValueError::new_err("leases required"))?,
                            )
                            .map_err(err)?,
                    ))
                }
                "bucket_slots_closed" => json!(bucket.all_slots_closed(
                    leases.ok_or_else(|| PyValueError::new_err("leases required"))?
                )),
                _ => {
                    bucket.state = field(args, "state")?;
                    json!(null)
                }
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown prefix operation {op}"
            )))
        }
    }))
}
fn abc_call(
    abc: &mut ABCBucketRegistry,
    op: &str,
    args: &Value,
    input_event: Option<&Event>,
    input_plan: Option<&GroupPlan>,
    request: Option<&RequestKey>,
) -> PyResult<BucketOutput> {
    Ok(BucketOutput::Value(match op {
        "snapshot" => abc.snapshot(),
        "accept" => {
            let plan = input_plan.ok_or_else(|| PyValueError::new_err("plan required"))?;
            let Event::DataEvent(event) = event(input_event)? else {
                return Err(PyValueError::new_err("expected DataEvent"));
            };
            return Ok(BucketOutput::Action(abc.accept(&plan, event).map_err(err)?));
        }
        "fired" => json!(abc.fired(
            request.ok_or_else(|| PyValueError::new_err("request required"))?,
            args["node"]
                .as_str()
                .ok_or_else(|| PyValueError::new_err("node required"))?
        )),
        "discard_request" => {
            abc.discard_request(request.ok_or_else(|| PyValueError::new_err("request required"))?);
            json!(null)
        }
        _ => return Err(PyValueError::new_err(format!("unknown ABC operation {op}"))),
    }))
}
#[pyclass(
    name = "RuntimeBuckets",
    module = "omni_flow.control_flow._native"
)]
struct PythonBuckets {
    prefix: Mutex<PrefixBucketRegistry>,
    abc: Mutex<ABCBucketRegistry>,
}
#[pymethods]
impl PythonBuckets {
    #[new]
    fn new() -> Self {
        Self {
            prefix: Mutex::new(PrefixBucketRegistry::default()),
            abc: Mutex::new(ABCBucketRegistry::default()),
        }
    }
    #[pyo3(signature=(component,operation,args,leases=None,request=None))]
    fn call(
        &self,
        py: Python<'_>,
        component: &str,
        operation: &str,
        args: &Bound<'_, PyAny>,
        leases: Option<&PythonLeaseRegistry>,
        request: Option<&PythonRequestKey>,
    ) -> PyResult<Py<PyAny>> {
        let request = request.map(|request| request.request.clone());
        let (args, input_event, input_plan) = bucket_args(args)?;
        let value = py.without_gil(|| {
            let leases = leases.map(|owner| owner.ledger.lock().unwrap());
            let result = match component {
                "prefix" => prefix_call(
                    &mut self.prefix.lock().unwrap(),
                    operation,
                    &args,
                    input_event.as_ref(),
                    input_plan.as_ref(),
                    leases.as_deref(),
                    request.as_ref(),
                )?,
                "abc" => abc_call(
                    &mut self.abc.lock().unwrap(),
                    operation,
                    &args,
                    input_event.as_ref(),
                    input_plan.as_ref(),
                    request.as_ref(),
                )?,
                _ => return Err(PyValueError::new_err("unknown component")),
            };
            Ok::<_, PyErr>(result)
        })?;
        bucket_output(py, component, operation, value)
    }
    fn create_prefix(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        plan: &Bound<'_, PyAny>,
        path: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let key = parse(key)?;
        let plan = crate::python_compiled_views::group_from_python(plan)?;
        let path = parse(path)?;
        let value = py.without_gil(|| {
            let bucket = PrefixBucket::new(key, plan, path);
            let result = bucket.snapshot();
            // Explicit standalone PrefixBucket owns a private registry only; no node state is cloned.
            self.prefix
                .lock()
                .unwrap()
                .buckets
                .insert(bucket.key.clone(), bucket);
            Ok::<_, PyErr>(result)
        })?;
        bucket_snapshot_to_python(py, &value)
    }
    fn pin_prefix(
        &self,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
        initial: &Bound<'_, PyAny>,
        boundary: &PythonPayloadBoundary,
    ) -> PyResult<PythonPrefixPin> {
        let key: BucketKey = parse(key)?;
        let pin = PythonPrefixPin::new(boundary, &key);
        let active = py.without_gil(|| {
            self.prefix
                .lock()
                .unwrap()
                .retain_sdk_view(key, &pin.consumer)
        });
        if !active {
            (pin.consumer)(parse(initial)?);
        }
        Ok(pin)
    }
}
#[pyfunction]
fn runtime_pin_prefix(
    py: Python<'_>,
    owner: &PythonNodeRuntime,
    key: &Bound<'_, PyAny>,
    initial: &Bound<'_, PyAny>,
    boundary: &PythonPayloadBoundary,
) -> PyResult<PythonPrefixPin> {
    let key: BucketKey = parse(key)?;
    let pin = PythonPrefixPin::new(boundary, &key);
    let active = py.without_gil(|| {
        Ok::<_, PyErr>(
            owner
                .state()?
                .prefix_buckets
                .retain_sdk_view(key, &pin.consumer),
        )
    })?;
    if !active {
        (pin.consumer)(parse(initial)?);
    }
    Ok(pin)
}
#[pyfunction]
#[pyo3(signature=(owner,component,operation,args,leases=None,request=None))]
fn runtime_bucket_call(
    py: Python<'_>,
    owner: &PythonNodeRuntime,
    component: &str,
    operation: &str,
    args: &Bound<'_, PyAny>,
    leases: Option<&PythonLeaseRegistry>,
    request: Option<&PythonRequestKey>,
) -> PyResult<Py<PyAny>> {
    let request = request.map(|request| request.request.clone());
    let (args, input_event, input_plan) = bucket_args(args)?;
    let value = py.without_gil(|| {
        let mut node = owner.state()?;
        let result = match component {
            "prefix" => {
                if let Some(leases) = leases {
                    prefix_call(
                        &mut node.prefix_buckets,
                        operation,
                        &args,
                        input_event.as_ref(),
                        input_plan.as_ref(),
                        Some(&leases.ledger.lock().unwrap()),
                        request.as_ref(),
                    )?
                } else {
                    let crate::runtime::node::NodeRuntime {
                        prefix_buckets,
                        leases,
                        ..
                    } = &mut *node;
                    prefix_call(
                        prefix_buckets,
                        operation,
                        &args,
                        input_event.as_ref(),
                        input_plan.as_ref(),
                        Some(leases),
                        request.as_ref(),
                    )?
                }
            }
            "abc" => abc_call(
                &mut node.abc_buckets,
                operation,
                &args,
                input_event.as_ref(),
                input_plan.as_ref(),
                request.as_ref(),
            )?,
            _ => return Err(PyValueError::new_err("unknown component")),
        };
        Ok::<_, PyErr>(result)
    })?;
    bucket_output(py, component, operation, value)
}
#[pyfunction]
fn validate_direct_group(plan: &Bound<'_, PyAny>) -> PyResult<()> {
    let plan = crate::python_compiled_views::group_from_python(plan)?;
    DirectGroup::new(&plan).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(())
}
#[pyfunction]
fn direct_group_accept(
    py: Python<'_>,
    plan: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let plan = crate::python_compiled_views::group_from_python(plan)?;
    let Event::DataEvent(event) = event_from_python(event)? else {
        return Err(PyValueError::new_err("expected DataEvent"));
    };
    let action =
        py.without_gil(|| Ok::<_, PyErr>(DirectGroup::new(&plan).map_err(err)?.accept(&event)))?;
    action_carrier(py, action)
}
#[pyfunction]
fn decode_dynamic_threshold(py: Python<'_>, value: Py<PyAny>) -> PyResult<Py<PyAny>> {
    let raw = value.bind(py);
    if (raw.is_instance_of::<PyList>() || raw.is_instance_of::<PyTuple>()) && raw.len()? == 1 {
        let item = raw.get_item(0)?;
        if item.hasattr("dtype")? && item.hasattr("value")? {
            return Ok(item.getattr("value")?.unbind());
        }
    }
    Ok(value)
}
#[pyclass(
    name = "ContributionStore",
    module = "omni_flow.control_flow._native"
)]
struct PythonContributionStore {
    store: Mutex<crate::runtime::contributions::ContributionStore>,
}
#[pymethods]
impl PythonContributionStore {
    #[new]
    fn new() -> Self {
        Self {
            store: Mutex::new(Default::default()),
        }
    }
    fn append(
        &self,
        py: Python<'_>,
        slot: &str,
        event: &Bound<'_, PyAny>,
        fields: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let Event::DataEvent(event) = event_from_python(event)? else {
            return Err(PyValueError::new_err("expected DataEvent"));
        };
        let fields = fields_from_python(fields)?;
        let record = py.without_gil(|| self.store.lock().unwrap().append(slot, event, fields));
        record
            .map(|record| record_to_python(py, record))
            .transpose()
            .map(|record| record.unwrap_or_else(|| py.None()))
    }
    #[pyo3(signature=(slot=None))]
    fn records(&self, py: Python<'_>, slot: Option<&str>) -> PyResult<Py<PyAny>> {
        let records = py.without_gil(|| {
            self.store
                .lock()
                .unwrap()
                .records(slot)
                .into_iter()
                .cloned()
                .collect::<Vec<_>>()
        });
        Ok(PyList::new(
            py,
            records
                .into_iter()
                .map(|record| record_to_python(py, record))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any()
        .unbind())
    }
    fn fields(&self, py: Python<'_>) -> Vec<String> {
        py.without_gil(|| {
            self.store
                .lock()
                .unwrap()
                .fields()
                .into_iter()
                .map(str::to_owned)
                .collect()
        })
    }
    #[pyo3(signature=(records=None))]
    fn merged(&self, py: Python<'_>, records: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let records = records.map(records_from_python).transpose()?;
        let fields = py.without_gil(|| {
            if let Some(records) = records {
                crate::runtime::contributions::ContributionStore::merge_records(
                    records.iter().collect(),
                )
            } else {
                self.store.lock().unwrap().merged()
            }
        });
        fields_carrier(py, fields)
    }
    fn clear(&self, py: Python<'_>) {
        py.without_gil(|| self.store.lock().unwrap().clear())
    }
    fn __len__(&self, py: Python<'_>) -> usize {
        py.without_gil(|| self.store.lock().unwrap().len())
    }
}
#[pyclass(name = "ABCBucket", module = "omni_flow.control_flow._native")]
struct PythonABCBucket {
    bucket: Mutex<crate::runtime::buckets::ABCBucket>,
}
#[pymethods]
impl PythonABCBucket {
    #[new]
    fn new(
        py: Python<'_>,
        request: &PythonRequestKey,
        plan: &Bound<'_, PyAny>,
        config: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let request = request.request.clone();
        let plan = crate::python_compiled_views::group_from_python(plan)?;
        let config: Value = parse(config)?;
        py.without_gil(|| {
            let mut bucket = crate::runtime::buckets::ABCBucket::new(request, plan);
            for (name, raw) in config["thresholds"].as_object().into_iter().flatten() {
                bucket.thresholds.insert(
                    name.clone(),
                    if raw.is_null() {
                        None
                    } else {
                        Some(crate::runtime::buckets::CountAmount(raw.to_string()))
                    },
                );
            }
            for (name, raw) in config["static_counts"].as_object().into_iter().flatten() {
                bucket.static_counts.insert(
                    name.clone(),
                    crate::runtime::buckets::CountAmount(raw.to_string()),
                );
            }
            if let Some(raw) = config.get("dynamic_sources") {
                bucket.dynamic_sources = serde_json::from_value(raw.clone())
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            }
            for (name, raw) in config["dynamic_values"].as_object().into_iter().flatten() {
                bucket.dynamic_values.insert(
                    name.clone(),
                    crate::runtime::buckets::CountAmount(raw.to_string()),
                );
            }
            for name in [
                "entries",
                "selected",
                "selected_event_ids",
                "selection_cursors",
                "frozen_fields",
            ] {
                if config.get(name).is_some_and(|v| !v.is_null()) {
                    match name {
                        "entries" => bucket.entries = field(&config, name)?,
                        "selected" => bucket.selected = field(&config, name)?,
                        "selected_event_ids" => bucket.selected_event_ids = field(&config, name)?,
                        "selection_cursors" => bucket.selection_cursors = field(&config, name)?,
                        _ => bucket.frozen_fields = field(&config, name)?,
                    }
                }
            }
            bucket.fired = config["fired"].as_bool().unwrap_or(false);
            Ok(Self {
                bucket: Mutex::new(bucket),
            })
        })
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = py.without_gil(|| {
            let bucket = self.bucket.lock().unwrap();
            let count = |value: &crate::runtime::buckets::CountAmount| {
                serde_json::from_str::<Value>(&value.0)
                    .unwrap_or_else(|_| Value::String(value.0.clone()))
            };
            let entry = |entry: &crate::runtime::buckets::ABCEntry| {
                json!({
                    "event": entry.event,
                    "facet_id": entry.facet_id,
                    "fields": entry.fields,
                    "arrival_index": entry.arrival_index,
                })
            };
            let thresholds = bucket
                .thresholds
                .iter()
                .map(|(key, value)| {
                    (
                        key.clone(),
                        value.as_ref().map(&count).unwrap_or(Value::Null),
                    )
                })
                .collect::<serde_json::Map<_, _>>();
            let static_counts = bucket
                .static_counts
                .iter()
                .map(|(key, value)| (key.clone(), count(value)))
                .collect::<serde_json::Map<_, _>>();
            let dynamic_values = bucket
                .dynamic_values
                .iter()
                .map(|(key, value)| (key.clone(), count(value)))
                .collect::<serde_json::Map<_, _>>();
            let selected = bucket
                .selected
                .iter()
                .map(|(key, indices)| {
                    (
                        key.clone(),
                        json!(indices
                            .iter()
                            .map(|index| { entry(&bucket.entries[*index]) })
                            .collect::<Vec<_>>()),
                    )
                })
                .collect::<serde_json::Map<_, _>>();
            encode(&json!({
                "request": bucket.request,
                "plan": bucket.plan,
                "thresholds": thresholds,
                "dynamic_sources": bucket.dynamic_sources,
                "static_counts": static_counts,
                "dynamic_values": dynamic_values,
                "entries": bucket.entries.iter().map(&entry).collect::<Vec<_>>(),
                "selected": selected,
                "selected_event_ids": bucket.selected_event_ids,
                "selection_cursors": bucket.selection_cursors,
                "frozen_fields": bucket.frozen_fields,
                "fired": bucket.fired,
            }))
        })?;
        bucket_snapshot_to_python(py, &value)
    }

    fn accept(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        arrival: u64,
    ) -> PyResult<Py<PyAny>> {
        let Event::DataEvent(event) = event_from_python(event)? else {
            return Err(PyValueError::new_err("expected DataEvent"));
        };
        let action = py.without_gil(|| {
            self.bucket
                .lock()
                .unwrap()
                .accept(event, arrival)
                .map_err(err)
        })?;
        optional_action(py, action)
    }
    fn try_fire(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let action = py.without_gil(|| self.bucket.lock().unwrap().try_fire().map_err(err))?;
        optional_action(py, action)
    }
    fn learn_dynamic(&self, py: Python<'_>, fields: &Bound<'_, PyAny>) -> PyResult<()> {
        let fields = fields_from_python(fields)?;
        py.without_gil(|| {
            self.bucket
                .lock()
                .unwrap()
                .learn_dynamic(&fields)
                .map_err(err)
        })
    }
    fn refresh_selected(&self, py: Python<'_>) {
        py.without_gil(|| self.bucket.lock().unwrap().refresh_selected())
    }
}
#[pyfunction]
fn merge_contribution_records(py: Python<'_>, records: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let records = records_from_python(records)?;
    let fields = py.without_gil(|| {
        crate::runtime::contributions::ContributionStore::merge_records(records.iter().collect())
    });
    fields_carrier(py, fields)
}
#[pyfunction]
fn prefix_key_for_sdk(
    py: Python<'_>,
    plan: Py<PyAny>,
    event: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let event = event_from_python(event)?;
    let view = DeliveryView::event(&event).map_err(err)?;
    let plan = crate::python_compiled_views::group_from_python(plan.bind(py))?;
    let scope = plan
        .join_scope
        .as_ref()
        .filter(|_| plan.kind == crate::graph::compiler::GroupKind::PrefixJoin)
        .ok_or_else(|| PyValueError::new_err("prefix bucket requires a PREFIX_JOIN plan"))?;
    let matcher = scope
        .matcher_for(view.slot_id)
        .map_err(|e| pyo3::exceptions::PyKeyError::new_err(e.to_string()))?;
    let scope_id = scope.sink_port.key();
    let owner_node = plan.port.node_key.clone();
    let group_id = plan.port.group_id.clone();
    let prefix = match matcher.occurrence_prefix(view.path, Some(view.source_node)) {
        Ok(prefix) => prefix,
        Err(_)
            if !view.is_data
                && matcher.anchor_node == matcher.provider_node
                && view.source_node == matcher.provider_node =>
        {
            view.path.clone()
        }
        Err(error) => return Err(PyValueError::new_err(error.to_string())),
    };
    let key = BucketKey {
        request: view.request.clone(),
        owner_node,
        group_id,
        occurrence_key: crate::protocol::ids::occurrence_id(&scope_id, &prefix),
    };
    crate::python_protocol::to_python(py, &(key, prefix))
}
/// GroupedInputs is a Python business-value view, so flatten its references
/// directly instead of inventing a request and interning every value in an arena.
#[pyfunction]
fn grouped_python_flat(
    py: Python<'_>,
    groups: &Bound<'_, PyList>,
    extras: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let collected = PyDict::new(py);
    // PyList iteration mirrors list.__iter__(self): custom SDK __iter__ methods
    // do not alter which facets belong to the grouped input.
    for group in groups.iter() {
        for pair in group.call_method0("items")?.try_iter()? {
            let pair = pair?;
            let key = pair.get_item(0)?;
            let raw = pair.get_item(1)?;
            let values = match collected.get_item(&key)? {
                Some(values) => values,
                None => {
                    let values = PyList::empty(py);
                    collected.set_item(&key, &values)?;
                    values.into_any()
                }
            };
            if raw.is_instance_of::<PyList>() {
                // Invoke extend so a list subclass keeps Python's existing
                // iterable protocol; values are retained by identity.
                values.call_method1("extend", (&raw,))?;
            } else {
                values.call_method1("append", (&raw,))?;
            }
        }
    }
    let flattened = PyDict::new(py);
    for (key, values) in collected.iter() {
        flattened.set_item(
            key,
            if values.len()? == 1 {
                values.get_item(0)?
            } else {
                values
            },
        )?;
    }
    flattened.call_method1("update", (extras,))?;
    Ok(flattened.into_any().unbind())
}
#[pyfunction]
fn grouped_python_extras(
    py: Python<'_>,
    extras: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let merged = py.import("builtins")?.getattr("dict")?.call1((extras,))?;
    for pair in values.call_method0("items")?.try_iter()? {
        let pair = pair?;
        merged.call_method1("setdefault", (pair.get_item(0)?, pair.get_item(1)?))?;
    }
    Ok(merged.unbind())
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonBuckets>()?;
    module.add_class::<PythonPrefixPin>()?;
    module.add_class::<PythonContributionStore>()?;
    module.add_class::<PythonABCBucket>()?;
    module.add_function(wrap_pyfunction!(runtime_bucket_call, module)?)?;
    module.add_function(wrap_pyfunction!(runtime_pin_prefix, module)?)?;
    module.add_function(wrap_pyfunction!(direct_group_accept, module)?)?;
    module.add_function(wrap_pyfunction!(validate_direct_group, module)?)?;
    module.add_function(wrap_pyfunction!(decode_dynamic_threshold, module)?)?;
    module.add_function(wrap_pyfunction!(merge_contribution_records, module)?)?;
    module.add_function(wrap_pyfunction!(prefix_key_for_sdk, module)?)?;
    module.add_function(wrap_pyfunction!(grouped_python_flat, module)?)?;
    module.add_function(wrap_pyfunction!(grouped_python_extras, module)?)?;
    Ok(())
}

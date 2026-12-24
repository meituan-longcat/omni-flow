//! Same-process SDK carriers. Wire codecs remain explicit protocol operations;
//! reducers exchange these validated native values without a Python raw tree.
use crate::{
    protocol::{Event, RequestKey, TokenPath},
    python_payload::{fields_carrier, PythonPayloadBoundary},
    python_roles::PythonRequestKey,
    runtime::models::{ActivationPayload, ActivationRequest, ContributionRecord, RuntimeAction},
};
use pyo3::{
    exceptions::PyTypeError,
    prelude::*,
    types::{PyDict, PyList, PyTuple},
};
use serde_json::{Map, Value};
use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

static REMEMBER_METADATA: OnceLock<Mutex<Option<Py<PyAny>>>> = OnceLock::new();
static RESTORE_METADATA: OnceLock<Mutex<Option<Py<PyAny>>>> = OnceLock::new();
pub(crate) fn path_to_python(py: Python<'_>, path: &TokenPath) -> PyResult<Py<PyAny>> {
    crate::python_protocol::path_token::path_to_python(py, path)
}
pub(crate) fn request_to_python(py: Python<'_>, request: &RequestKey) -> PyResult<Py<PyAny>> {
    Ok(Py::new(
        py,
        PythonRequestKey {
            request: request.clone(),
        },
    )?
    .into_any())
}
fn event_fields<'a>(event: &'a Event, name: &str) -> Option<&'a crate::runtime::models::Fields> {
    match (event, name) {
        (Event::DataEvent(v), "payload") => Some(&v.payload),
        (Event::DataEvent(v), "user_meta") => Some(&v.user_meta),
        (Event::DataEvent(v), "framework_meta") => Some(&v.framework_meta),
        (Event::ResultEnvelope(v), "data") => Some(&v.data),
        _ => None,
    }
}
fn data_event_framework_meta(
    data: &crate::protocol::events::DataEvent,
) -> PyResult<Cow<'_, crate::runtime::models::Fields>> {
    if data.inline_settlements.is_empty()
        && data.inline_lease_seals.is_empty()
        && data.inline_lease_memberships.is_empty()
        && data.inline_order_memberships.is_empty()
        && data.inline_work_batch.is_none()
    {
        return Ok(Cow::Borrowed(&data.framework_meta));
    }
    let mut merged = data.framework_meta.clone();
    if !data.inline_settlements.is_empty() {
        merged.insert(
            "inline_settlements".into(),
            serde_json::to_value(&data.inline_settlements)
                .map_err(|e| crate::python::ProtocolInvariantError::new_err(e.to_string()))?,
        );
    }
    if !data.inline_lease_seals.is_empty() {
        merged.insert(
            "inline_lease_seals".into(),
            serde_json::to_value(&data.inline_lease_seals)
                .map_err(|e| crate::python::ProtocolInvariantError::new_err(e.to_string()))?,
        );
    }
    if !data.inline_lease_memberships.is_empty() {
        merged.insert(
            "lease_memberships".into(),
            serde_json::to_value(&data.inline_lease_memberships)
                .map_err(|e| crate::python::ProtocolInvariantError::new_err(e.to_string()))?,
        );
    }
    if !data.inline_order_memberships.is_empty() {
        merged.insert(
            "order_memberships".into(),
            serde_json::to_value(&data.inline_order_memberships)
                .map_err(|e| crate::python::ProtocolInvariantError::new_err(e.to_string()))?,
        );
    }
    if let Some(work) = &data.inline_work_batch {
        merged.insert(
            "inline_work_batch".into(),
            serde_json::to_value(work)
                .map_err(|e| crate::python::ProtocolInvariantError::new_err(e.to_string()))?,
        );
    }
    Ok(Cow::Owned(merged))
}
#[pyclass(
    name = "NativeReducerEvent",
    frozen,
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonEventCarrier {
    pub(crate) event: Event,
}
pub(crate) fn event_from_python(value: &Bound<'_, PyAny>) -> PyResult<Event> {
    if let Ok(event) = value.extract::<PyRef<'_, PythonEventCarrier>>() {
        return Ok(event.event.clone());
    }
    if let Ok(event) =
        value.extract::<PyRef<'_, crate::python_payload::PythonResultEnvelopeCarrier>>()
    {
        return Ok(Event::ResultEnvelope(event.event.clone()));
    }
    Err(PyTypeError::new_err("expected a native reducer event"))
}
pub(crate) fn event_carrier(py: Python<'_>, event: Event) -> PyResult<Py<PyAny>> {
    event
        .validate()
        .map_err(|e| crate::python::ProtocolInvariantError::new_err(e.to_string()))?;
    match event {
        Event::ResultEnvelope(event) => crate::python_payload::result_carrier(py, event),
        event => Ok(Py::new(py, PythonEventCarrier { event })?.into_any()),
    }
}
#[pymethods]
impl PythonEventCarrier {
    #[getter]
    fn slot_id(&self) -> Option<&str> {
        match &self.event {
            Event::DataEvent(v) => Some(&v.slot_id),
            Event::DeliverySettlement(v) => Some(&v.slot_id),
            Event::ActivationTerminalSettlement(v) => Some(&v.slot_id),
            _ => None,
        }
    }
    #[getter]
    fn request(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        request_to_python(py, self.event.request())
    }
    fn remember_metadata(
        &self,
        py: Python<'_>,
        arena: &Bound<'_, PyAny>,
        source: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let Event::DataEvent(event) = &self.event else {
            return Ok(());
        };
        if event.framework_meta.is_empty() {
            return Ok(());
        }
        let original = REMEMBER_METADATA
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap()
            .as_ref()
            .map(|value| value.clone_ref(py));
        let unchanged = original.is_some_and(|original| {
            arena
                .get_type()
                .getattr("remember_event_metadata")
                .is_ok_and(|method| method.is(original.bind(py)))
        });
        if unchanged {
            if let Ok(arena) = arena.extract::<PyRef<'_, PythonPayloadBoundary>>() {
                return arena.inner.remember_metadata(
                    py,
                    &event.request,
                    &event.delivery_id,
                    &event.framework_meta,
                    source.getattr("framework_meta")?.unbind(),
                );
            }
        }
        arena.call_method1(
            "remember_event_metadata",
            (
                source.getattr("request")?,
                &event.delivery_id,
                crate::python_protocol::to_python(py, &event.framework_meta)?,
                source.getattr("framework_meta")?,
            ),
        )?;
        Ok(())
    }
    fn encoded(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let wire = crate::protocol::codec::event_to_wire(&self.event)
            .map_err(|e| crate::python::ProtocolInvariantError::new_err(e.to_string()))?;
        crate::python_payload::to_py(py, &wire)
    }
    #[pyo3(signature=(boundary=None))]
    fn decode(&self, py: Python<'_>, boundary: Option<&Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        decode_event(py, &self.event, boundary)
    }
    fn decode_materialized(
        &self,
        py: Python<'_>,
        boundary: &Bound<'_, PyAny>,
        request: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        request.extract::<PyRef<'_, PythonRequestKey>>()?;
        decode_event_impl(py, &self.event, Some(boundary), Some(request))
    }
}
fn native_decoder(boundary: &Bound<'_, PyAny>) -> PyResult<bool> {
    boundary
        .py()
        .import("omni_flow.control_flow.sdk.execution")?
        .getattr("_uses_native_decoder")?
        .call1((boundary,))?
        .extract()
}
pub(crate) fn decode_fields(
    py: Python<'_>,
    request: &RequestKey,
    fields: &Map<String, Value>,
    boundary: &Bound<'_, PyAny>,
    sdk_request: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if native_decoder(boundary)? {
        let arena = boundary.getattr("_arena")?;
        let arena = arena.extract::<PyRef<'_, PythonPayloadBoundary>>()?;
        return arena.inner.decode_fields(py, request, fields);
    }
    boundary
        .call_method1(
            "decode",
            (sdk_request, crate::python_protocol::to_python(py, fields)?),
        )
        .map(Bound::unbind)
}
fn restore_metadata(
    py: Python<'_>,
    boundary: &Bound<'_, PyAny>,
    event: &Event,
    values: &Map<String, Value>,
    sdk_request: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let arena = boundary.getattr("_arena")?;
    let original = RESTORE_METADATA
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap()
        .as_ref()
        .map(|value| value.clone_ref(py));
    let unchanged = original.is_some_and(|original| {
        arena
            .get_type()
            .getattr("restore_event_metadata")
            .is_ok_and(|method| method.is(original.bind(py)))
    });
    let delivery = match event {
        Event::DataEvent(event) => event.delivery_id.as_str(),
        _ => "",
    };
    if unchanged {
        if let Ok(arena) = arena.extract::<PyRef<'_, PythonPayloadBoundary>>() {
            return arena
                .inner
                .restore_metadata(py, event.request(), delivery, values);
        }
    }
    Ok(arena
        .call_method1(
            "restore_event_metadata",
            (
                sdk_request,
                delivery,
                crate::python_protocol::to_python(py, values)?,
            ),
        )?
        .unbind())
}
pub(crate) fn decode_event(
    py: Python<'_>,
    event: &Event,
    boundary: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    decode_event_impl(py, event, boundary, None)
}
fn decode_event_impl(
    py: Python<'_>,
    event: &Event,
    boundary: Option<&Bound<'_, PyAny>>,
    materialization_request: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    crate::python_protocol_values::allocate(
        py,
        decode_event_fields(py, event, boundary, materialization_request)?,
    )
}
pub(crate) fn decode_event_value(
    py: Python<'_>,
    event: &Event,
) -> PyResult<crate::python_protocol_values::EventValue> {
    decode_event_fields(py, event, None, None)
}
fn decode_event_fields(
    py: Python<'_>,
    event: &Event,
    boundary: Option<&Bound<'_, PyAny>>,
    materialization_request: Option<&Bound<'_, PyAny>>,
) -> PyResult<crate::python_protocol_values::EventValue> {
    use crate::python_protocol_values::{header_only, EventValue};
    let request = request_to_python(py, event.request())?;
    let mut objects = HashMap::new();
    objects.insert("request", request.clone_ref(py));
    for name in ["payload", "data", "user_meta", "framework_meta", "detail"] {
        let encoded: Option<Cow<'_, crate::runtime::models::Fields>> = match (event, name) {
            (Event::DeliverySettlement(v), "detail") => Some(Cow::Borrowed(&v.detail)),
            (Event::ActivationTerminalSettlement(v), "detail") => Some(Cow::Borrowed(&v.detail)),
            (Event::DataEvent(v), "framework_meta") => Some(data_event_framework_meta(v)?),
            _ => event_fields(event, name).map(Cow::Borrowed),
        };
        let Some(encoded) = encoded else { continue };
        let encoded = encoded.as_ref();
        let decoded =
            if name == "detail" || (materialization_request.is_some() && name != "payload") {
                crate::python_protocol::to_python(py, encoded)?
            } else if let Some(boundary) = boundary {
                decode_fields(
                    py,
                    event.request(),
                    encoded,
                    boundary,
                    materialization_request.unwrap_or(request.bind(py)),
                )?
            } else {
                crate::python_protocol::to_python(py, encoded)?
            };
        let decoded =
            if name == "framework_meta" && !encoded.is_empty() && materialization_request.is_none()
            {
                if let Some(boundary) = boundary {
                    restore_metadata(py, boundary, event, encoded, request.bind(py))?
                } else {
                    decoded
                }
            } else {
                decoded
            };
        objects.insert(name, decoded);
    }
    if let Event::LeaseSealBatch(v) = event {
        objects.insert(
            "seals",
            PyTuple::new(
                py,
                v.seals
                    .iter()
                    .map(|v| decode_event(py, &Event::LeaseSeal(v.clone()), None))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any()
            .unbind(),
        );
    }
    Ok(EventValue {
        header: header_only(event),
        objects,
    })
}

#[pyclass(
    name = "NativeReducerAction",
    frozen,
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonActionCarrier {
    pub(crate) action: RuntimeAction,
}
pub(crate) fn action_from_python(value: &Bound<'_, PyAny>) -> PyResult<ActivationRequest> {
    let action = value.extract::<PyRef<'_, PythonActionCarrier>>()?;
    match &action.action {
        RuntimeAction::Activation(v) => Ok(v.clone()),
        _ => Err(PyTypeError::new_err("expected an activation action")),
    }
}
pub(crate) fn action_carrier(py: Python<'_>, action: RuntimeAction) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PythonActionCarrier { action })?.into_any())
}
pub(crate) fn actions_to_python(
    py: Python<'_>,
    actions: Vec<RuntimeAction>,
) -> PyResult<Py<PyAny>> {
    Ok(PyList::new(
        py,
        actions
            .into_iter()
            .map(|v| action_carrier(py, v))
            .collect::<PyResult<Vec<_>>>()?,
    )?
    .into_any()
    .unbind())
}
#[pymethods]
impl PythonActionCarrier {
    fn decode(&self, py: Python<'_>, boundary: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let models = py.import("omni_flow.control_flow.sdk.payload")?;
        use crate::python_runtime_values::{PythonActivationRequest, PythonGroupSkipped};
        let request = match &self.action {
            RuntimeAction::Activation(v) => &v.request,
            RuntimeAction::Skipped(v) => &v.request,
        };
        let request_object = request_to_python(py, request)?;
        match &self.action {
            RuntimeAction::Activation(v) => {
                let payload = match &v.payload {
                    ActivationPayload::Mapping(payload) => {
                        decode_fields(py, request, payload, boundary, request_object.bind(py))?
                    }
                    ActivationPayload::SharedMapping(payload) => {
                        decode_fields(py, request, &payload.materialize(), boundary, request_object.bind(py))?
                    }
                    ActivationPayload::Grouped(groups) if native_decoder(boundary)? => {
                        let arena = boundary.getattr("_arena")?;
                        let arena = arena.extract::<PyRef<'_, PythonPayloadBoundary>>()?;
                        let inner = arena.inner.clone();
                        drop(arena);
                        let decoded = groups
                            .groups
                            .iter()
                            .map(|v| inner.decode_fields(py, request, v))
                            .collect::<PyResult<Vec<_>>>()?;
                        let extras = inner.decode_fields(py, request, &groups.extras)?;
                        let kwargs = PyDict::new(py);
                        kwargs.set_item("extras", extras)?;
                        models
                            .getattr("GroupedInputs")?
                            .call((PyList::new(py, decoded)?,), Some(&kwargs))?
                            .unbind()
                    }
                    ActivationPayload::Grouped(groups) => {
                        let kwargs = PyDict::new(py);
                        kwargs.set_item("grouped", true)?;
                        let decoded = boundary.call_method(
                            "decode",
                            (
                                request_object.bind(py),
                                crate::python_protocol::to_python(py, groups)?,
                            ),
                            Some(&kwargs),
                        )?;
                        let kwargs = PyDict::new(py);
                        kwargs.set_item("extras", decoded.get_item("extras")?)?;
                        models
                            .getattr("GroupedInputs")?
                            .call((decoded.get_item("groups")?,), Some(&kwargs))?
                            .unbind()
                    }
                };
                let contributing_events = PyTuple::new(
                    py,
                    v.contributing_events
                        .iter()
                        .map(|event| {
                            decode_event(py, &Event::DataEvent(event.clone()), Some(boundary))
                        })
                        .collect::<PyResult<Vec<_>>>()?,
                )?
                .into_any()
                .unbind();
                let metadata =
                    decode_fields(py, request, &v.metadata, boundary, request_object.bind(py))?;
                let header = ActivationRequest {
                    request: v.request.clone(),
                    activation_id: v.activation_id.clone(),
                    node_key: v.node_key.clone(),
                    group_id: v.group_id.clone(),
                    kind: v.kind,
                    payload: ActivationPayload::Mapping(Default::default()),
                    base_path: v.base_path.clone(),
                    contributing_events: Default::default(),
                    order_lane_id: v.order_lane_id.clone(),
                    order_event_id: v.order_event_id.clone(),
                    predecessor_delivery_id: v.predecessor_delivery_id.clone(),
                    bucket_key: v.bucket_key.clone(),
                    metadata: Default::default(),
                };
                Ok(Py::new(
                    py,
                    PythonActivationRequest {
                        request_object,
                        header,
                        payload,
                        contributing_events,
                        metadata,
                    },
                )?
                .into_any())
            }
            RuntimeAction::Skipped(v) => {
                let source_event = v
                    .source_event
                    .as_ref()
                    .map(|event| decode_event(py, &Event::DataEvent(event.clone()), Some(boundary)))
                    .transpose()?
                    .unwrap_or_else(|| py.None());
                let mut source_events = PyTuple::new(
                    py,
                    v.source_events
                        .iter()
                        .map(|event| decode_event(py, event, Some(boundary)))
                        .collect::<PyResult<Vec<_>>>()?,
                )?
                .into_any()
                .unbind();
                if !source_event.is_none(py) && source_events.bind(py).len()? == 0 {
                    source_events = PyTuple::new(py, [&source_event])?.into_any().unbind();
                }
                let header = crate::runtime::models::GroupSkipped {
                    request: v.request.clone(),
                    node_key: v.node_key.clone(),
                    group_id: v.group_id.clone(),
                    delivery_id: v.delivery_id.clone(),
                    reason: v.reason.clone(),
                    source_event: None,
                    source_events: vec![],
                    bucket_id: v.bucket_id.clone(),
                    lease_ids: v.lease_ids.clone(),
                };
                Ok(Py::new(
                    py,
                    PythonGroupSkipped {
                        header,
                        source_event,
                        source_events,
                    },
                )?
                .into_any())
            }
        }
    }
}
pub(crate) fn record_to_python(py: Python<'_>, record: ContributionRecord) -> PyResult<Py<PyAny>> {
    let result = PyDict::new(py);
    result.set_item("event", event_carrier(py, Event::DataEvent(record.event))?)?;
    result.set_item("fields", fields_carrier(py, record.fields)?)?;
    result.set_item("arrival_index", record.arrival_index)?;
    Ok(result.into_any().unbind())
}
pub(crate) fn record_value_to_python(py: Python<'_>, record: &Value) -> PyResult<Py<PyAny>> {
    let event: crate::protocol::DataEvent = serde_json::from_value(record["event"].clone())
        .map_err(|e| PyTypeError::new_err(e.to_string()))?;
    let fields: crate::runtime::models::Fields =
        serde_json::from_value(record["fields"].clone())
            .map_err(|e| PyTypeError::new_err(e.to_string()))?;
    let output = PyDict::new(py);
    for (name, value) in record
        .as_object()
        .ok_or_else(|| PyTypeError::new_err("expected native contribution record"))?
    {
        let value = match name.as_str() {
            "event" => event_carrier(py, Event::DataEvent(event.clone()))?,
            "fields" => fields_carrier(py, fields.clone())?,
            _ => crate::python_payload::to_py(py, value)?,
        };
        output.set_item(name, value)?;
    }
    Ok(output.into_any().unbind())
}
pub(crate) fn records_value_to_python(py: Python<'_>, records: &Value) -> PyResult<Py<PyAny>> {
    if records.is_null() {
        return Ok(py.None());
    }
    Ok(PyList::new(
        py,
        records
            .as_array()
            .ok_or_else(|| PyTypeError::new_err("expected native records"))?
            .iter()
            .map(|v| record_value_to_python(py, v))
            .collect::<PyResult<Vec<_>>>()?,
    )?
    .into_any()
    .unbind())
}
pub(crate) fn bucket_snapshot_to_python(py: Python<'_>, snapshot: &Value) -> PyResult<Py<PyAny>> {
    if snapshot.is_null() {
        return Ok(py.None());
    }
    let result = PyDict::new(py);
    for (name, value) in snapshot
        .as_object()
        .ok_or_else(|| PyTypeError::new_err("expected bucket snapshot"))?
    {
        let value = match name.as_str() {
            "records" | "entries" => records_value_to_python(py, value)?,
            "selected" => {
                let selected = PyDict::new(py);
                for (name, values) in value.as_object().unwrap() {
                    selected.set_item(name, records_value_to_python(py, values)?)?;
                }
                selected.into_any().unbind()
            }
            _ => crate::python_payload::to_py(py, value)?,
        };
        result.set_item(name, value)?;
    }
    Ok(result.into_any().unbind())
}
pub(crate) fn node_diagnostics_to_python(py: Python<'_>, snapshot: &Value) -> PyResult<Py<PyAny>> {
    let result = PyDict::new(py);
    for (name, value) in snapshot.as_object().unwrap() {
        let value = match name.as_str() {
            "running" => {
                let actions = PyDict::new(py);
                for (key, value) in value.as_object().unwrap() {
                    let action: ActivationRequest = serde_json::from_value(value.clone())
                        .map_err(|e| PyTypeError::new_err(e.to_string()))?;
                    actions
                        .set_item(key, action_carrier(py, RuntimeAction::Activation(action))?)?;
                }
                actions.into_any().unbind()
            }
            "leases" => {
                let state = PyDict::new(py);
                for (key, items) in value.as_object().unwrap() {
                    if key != "records" {
                        state.set_item(key, crate::python_payload::to_py(py, items)?)?;
                        continue;
                    }
                    let records = PyDict::new(py);
                    for (identity, record) in items.as_object().unwrap() {
                        let fields = PyDict::new(py);
                        for (name, value) in record.as_object().unwrap() {
                            let value = if name == "seal" && !value.is_null() {
                                let seal: crate::protocol::LeaseSeal =
                                    serde_json::from_value(value.clone())
                                        .map_err(|e| PyTypeError::new_err(e.to_string()))?;
                                event_carrier(py, Event::LeaseSeal(seal))?
                            } else {
                                crate::python_payload::to_py(py, value)?
                            };
                            fields.set_item(name, value)?;
                        }
                        records.set_item(identity, fields)?;
                    }
                    state.set_item(key, records)?;
                }
                state.into_any().unbind()
            }
            "predecessors" | "activation_gates" => {
                let state = PyDict::new(py);
                for (key, items) in value.as_object().unwrap() {
                    if key != "pending" {
                        state.set_item(key, crate::python_payload::to_py(py, items)?)?;
                        continue;
                    }
                    let pending = PyList::empty(py);
                    for entry in items.as_array().unwrap() {
                        let item = PyDict::new(py);
                        for (key, value) in entry.as_object().unwrap() {
                            let v = if key == "value" {
                                if name == "predecessors" {
                                    let event: Event = serde_json::from_value(value.clone())
                                        .map_err(|e| PyTypeError::new_err(e.to_string()))?;
                                    event_carrier(py, event)?
                                } else {
                                    let action: ActivationRequest =
                                        serde_json::from_value(value.clone())
                                            .map_err(|e| PyTypeError::new_err(e.to_string()))?;
                                    action_carrier(py, RuntimeAction::Activation(action))?
                                }
                            } else {
                                crate::python_payload::to_py(py, value)?
                            };
                            item.set_item(key, v)?;
                        }
                        pending.append(item)?;
                    }
                    state.set_item(key, pending)?;
                }
                state.into_any().unbind()
            }
            _ => crate::python_payload::to_py(py, value)?,
        };
        result.set_item(name, value)?;
    }
    Ok(result.into_any().unbind())
}
pub(crate) fn records_from_python(value: &Bound<'_, PyAny>) -> PyResult<Vec<ContributionRecord>> {
    value
        .try_iter()?
        .map(|record| {
            let record = record?;
            let Event::DataEvent(event) = event_from_python(&record.get_item("event")?)? else {
                return Err(PyTypeError::new_err("expected DataEvent"));
            };
            Ok(ContributionRecord {
                event,
                fields: crate::python_payload::fields_from_python(&record.get_item("fields")?)?,
                arrival_index: record.get_item("arrival_index")?.extract()?,
            })
        })
        .collect()
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::python_runtime_values::register(module)?;
    module.add_class::<PythonEventCarrier>()?;
    module.add_class::<PythonActionCarrier>()?;
    let py = module.py();
    *REMEMBER_METADATA
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap() = Some(
        py.get_type::<PythonPayloadBoundary>()
            .getattr("remember_event_metadata")?
            .unbind(),
    );
    *RESTORE_METADATA
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap() = Some(
        py.get_type::<PythonPayloadBoundary>()
            .getattr("restore_event_metadata")?
            .unbind(),
    );
    Ok(())
}

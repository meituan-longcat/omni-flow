//! Native action headers with opaque Python business values at the SDK boundary.
use crate::{
    python_roles::PythonRequestKey,
    runtime::models::{ActivationPayload, ActivationRequest, BucketKey, Fields, GroupSkipped},
};
use pyo3::{
    prelude::*,
    types::{PyDict, PyTuple},
    PyTraverseError, PyVisit,
};
use std::hash::{Hash, Hasher};
pyo3::create_exception!(
    _native,
    GraphAlreadySettledError,
    pyo3::exceptions::PyRuntimeError
);
pyo3::create_exception!(
    _native,
    DynamicCountConflictError,
    crate::python::RuntimeInvariantError
);

#[pyclass(
    name = "BucketKey",
    frozen,
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonBucketKey {
    pub(crate) key: BucketKey,
}
#[pymethods]
impl PythonBucketKey {
    #[new]
    fn new(
        request: &PythonRequestKey,
        owner_node: String,
        group_id: String,
        occurrence_key: String,
    ) -> Self {
        Self {
            key: BucketKey {
                request: request.request.clone(),
                owner_node,
                group_id,
                occurrence_key,
            },
        }
    }
    #[getter]
    fn request(&self) -> PythonRequestKey {
        PythonRequestKey {
            request: self.key.request.clone(),
        }
    }
    #[getter]
    fn owner_node(&self) -> &str {
        &self.key.owner_node
    }
    #[getter]
    fn group_id(&self) -> &str {
        &self.key.group_id
    }
    #[getter]
    fn occurrence_key(&self) -> &str {
        &self.key.occurrence_key
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, Self>>()
            .is_ok_and(|v| self.key == v.key)
    }
    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.key.hash(&mut h);
        h.finish()
    }
}

// Read-only fields, but GC-aware: business mappings can refer back to their action.
#[pyclass(
    name = "ActivationRequest",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonActivationRequest {
    pub(crate) request_object: Py<PyAny>,
    pub(crate) header: ActivationRequest,
    pub(crate) payload: Py<PyAny>,
    pub(crate) contributing_events: Py<PyAny>,
    pub(crate) metadata: Py<PyAny>,
}
#[pymethods]
impl PythonActivationRequest {
    #[new]
    #[pyo3(signature=(request, activation_id, node_key, group_id, kind, payload, base_path, contributing_events, order_lane_id=None, order_event_id=None, predecessor_delivery_id=None, bucket_key=None, metadata=omni_native_runtime::bindings::python::with_python(|py| PyDict::new(py).into_any().unbind())))]
    fn new(
        request: &Bound<'_, PyAny>,
        activation_id: String,
        node_key: String,
        group_id: String,
        kind: &Bound<'_, PyAny>,
        payload: Py<PyAny>,
        base_path: &Bound<'_, PyAny>,
        contributing_events: Py<PyAny>,
        order_lane_id: Option<String>,
        order_event_id: Option<String>,
        predecessor_delivery_id: Option<String>,
        bucket_key: Option<&PythonBucketKey>,
        metadata: Py<PyAny>,
    ) -> PyResult<Self> {
        let request_value = request
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone();
        Ok(Self {
            request_object: request.clone().unbind(),
            header: ActivationRequest {
                request: request_value,
                activation_id,
                node_key,
                group_id,
                kind: crate::python_protocol::from_python(kind)?,
                payload: ActivationPayload::Mapping(Fields::new()),
                base_path: crate::python_protocol::from_python(base_path)?,
                contributing_events: Default::default(),
                order_lane_id,
                order_event_id,
                predecessor_delivery_id,
                bucket_key: bucket_key.map(|v| v.key.clone()),
                metadata: Fields::new(),
            },
            payload,
            contributing_events,
            metadata,
        })
    }
    #[getter]
    fn request(&self, py: Python<'_>) -> Py<PyAny> {
        self.request_object.clone_ref(py)
    }
    #[getter]
    fn activation_id(&self) -> &str {
        &self.header.activation_id
    }
    #[getter]
    fn node_key(&self) -> &str {
        &self.header.node_key
    }
    #[getter]
    fn group_id(&self) -> &str {
        &self.header.group_id
    }
    #[getter]
    fn kind(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(py
            .import("omni_flow.control_flow.sdk.graph")?
            .getattr("GroupKind")?
            .call1((crate::python_protocol::to_python(py, &self.header.kind)?,))?
            .unbind())
    }
    #[getter]
    fn payload(&self, py: Python<'_>) -> Py<PyAny> {
        self.payload.clone_ref(py)
    }
    #[getter]
    fn base_path(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::python_runtime_codec::path_to_python(py, &self.header.base_path)
    }
    #[getter]
    fn contributing_events(&self, py: Python<'_>) -> Py<PyAny> {
        self.contributing_events.clone_ref(py)
    }
    #[getter]
    fn order_lane_id(&self) -> Option<&str> {
        self.header.order_lane_id.as_deref()
    }
    #[getter]
    fn order_event_id(&self) -> Option<&str> {
        self.header.order_event_id.as_deref()
    }
    #[getter]
    fn predecessor_delivery_id(&self) -> Option<&str> {
        self.header.predecessor_delivery_id.as_deref()
    }
    #[getter]
    fn bucket_key(&self) -> Option<PythonBucketKey> {
        self.header
            .bucket_key
            .clone()
            .map(|key| PythonBucketKey { key })
    }
    #[getter]
    fn metadata(&self, py: Python<'_>) -> Py<PyAny> {
        self.metadata.clone_ref(py)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.request_object)?;
        visit.call(&self.payload)?;
        visit.call(&self.contributing_events)?;
        visit.call(&self.metadata)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.payload = py.None();
        self.contributing_events = py.None();
        self.metadata = py.None();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(v) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        Ok(self.header == v.header
            && self.payload.bind(py).eq(v.payload.bind(py))?
            && self
                .contributing_events
                .bind(py)
                .eq(v.contributing_events.bind(py))?
            && self.metadata.bind(py).eq(v.metadata.bind(py))?)
    }
}

#[pyclass(name = "GroupSkipped", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonGroupSkipped {
    pub(crate) header: GroupSkipped,
    pub(crate) source_event: Py<PyAny>,
    pub(crate) source_events: Py<PyAny>,
}
#[pymethods]
impl PythonGroupSkipped {
    #[new]
    #[pyo3(signature=(request, node_key, group_id, delivery_id, reason, source_event=None, source_events=omni_native_runtime::bindings::python::with_python(|py| PyTuple::empty(py).into_any().unbind()), bucket_id=None, lease_ids=None))]
    fn new(
        py: Python<'_>,
        request: &PythonRequestKey,
        node_key: String,
        group_id: String,
        delivery_id: String,
        reason: String,
        source_event: Option<Py<PyAny>>,
        source_events: Py<PyAny>,
        bucket_id: Option<String>,
        lease_ids: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let source_event = source_event.unwrap_or_else(|| py.None());
        let mut source_events = source_events;
        if !source_event.is_none(py) && !source_events.bind(py).is_truthy()? {
            source_events = PyTuple::new(py, [&source_event])?.into_any().unbind();
        }
        Ok(Self {
            header: GroupSkipped {
                request: request.request.clone(),
                node_key,
                group_id,
                delivery_id,
                reason,
                source_event: None,
                source_events: vec![],
                bucket_id,
                lease_ids: lease_ids.unwrap_or_default(),
            },
            source_event,
            source_events,
        })
    }
    #[getter]
    fn request(&self) -> PythonRequestKey {
        PythonRequestKey {
            request: self.header.request.clone(),
        }
    }
    #[getter]
    fn node_key(&self) -> &str {
        &self.header.node_key
    }
    #[getter]
    fn group_id(&self) -> &str {
        &self.header.group_id
    }
    #[getter]
    fn delivery_id(&self) -> &str {
        &self.header.delivery_id
    }
    #[getter]
    fn reason(&self) -> &str {
        &self.header.reason
    }
    #[getter]
    fn source_event(&self, py: Python<'_>) -> Py<PyAny> {
        self.source_event.clone_ref(py)
    }
    #[getter]
    fn source_events(&self, py: Python<'_>) -> Py<PyAny> {
        self.source_events.clone_ref(py)
    }
    #[getter]
    fn bucket_id(&self) -> Option<&str> {
        self.header.bucket_id.as_deref()
    }
    #[getter]
    fn lease_ids(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(PyTuple::new(py, &self.header.lease_ids)?
            .into_any()
            .unbind())
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.source_event)?;
        visit.call(&self.source_events)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.source_event = py.None();
        self.source_events = py.None();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(v) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        Ok(self.header == v.header
            && self.source_event.bind(py).eq(v.source_event.bind(py))?
            && self.source_events.bind(py).eq(v.source_events.bind(py))?)
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add(
        "GraphAlreadySettledError",
        module.py().get_type::<GraphAlreadySettledError>(),
    )?;
    module.add(
        "DynamicCountConflictError",
        module.py().get_type::<DynamicCountConflictError>(),
    )?;
    module.add_class::<PythonBucketKey>()?;
    module.add_class::<PythonActivationRequest>()?;
    module.add_class::<PythonGroupSkipped>()
}

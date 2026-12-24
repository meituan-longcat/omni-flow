//! Validated native event headers with opaque business objects at the Python boundary.
use crate::{
    protocol::{self, events::*, ids::Canonical},
    python_roles::PythonRequestKey,
};
use pyo3::{
    exceptions::{PyAttributeError, PyTypeError},
    prelude::*,
    types::{PyBool, PyDict, PyInt, PyTuple},
    PyTraverseError, PyVisit,
};
use serde_json::{Map, Value};
use std::collections::HashMap;
pyo3::create_exception!(_native, ProtocolCodecError, pyo3::exceptions::PyValueError);
fn invariant(value: impl std::fmt::Display) -> PyErr {
    crate::python::ProtocolInvariantError::new_err(value.to_string())
}

pub(crate) struct EventValue {
    pub(crate) header: Event,
    // Only opaque business objects and RequestKey identity need Python ownership.
    pub(crate) objects: HashMap<&'static str, Py<PyAny>>,
}
fn enum_object(py: Python<'_>, class: &str, value: &impl serde::Serialize) -> PyResult<Py<PyAny>> {
    let raw = crate::python_protocol::to_python(py, value)?;
    if raw.is_none(py) {
        return Ok(raw);
    }
    Ok(py
        .import("omni_flow.control_flow.sdk.protocol")?
        .getattr(class)?
        .call1((raw,))?
        .unbind())
}
fn index(value: &Bound<'_, PyAny>, field: &str) -> PyResult<protocol::Index> {
    if !value.is_instance_of::<PyInt>() || value.is_instance_of::<PyBool>() {
        return Err(invariant(format!("{field} must be a non-negative integer")));
    }
    value
        .str()?
        .to_str()?
        .parse()
        .map_err(|_| invariant(format!("{field} must be a non-negative integer")))
}
fn enum_value<T: serde::de::DeserializeOwned>(
    value: &Bound<'_, PyAny>,
    class: &str,
    optional: bool,
) -> PyResult<T> {
    if !(optional && value.is_none())
        && !value.is_instance(
            &value
                .py()
                .import("omni_flow.control_flow.sdk.protocol")?
                .getattr(class)?,
        )?
    {
        return Err(invariant(format!("expected {class}")));
    }
    crate::python_protocol::from_python(value)
}
fn require_tuple(value: &Bound<'_, PyAny>) -> PyResult<()> {
    if !value.is_instance_of::<PyTuple>() {
        return Err(invariant("field must be a tuple"));
    }
    Ok(())
}
fn arguments(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
    names: &[&str],
    required: usize,
    defaults: &[&str],
) -> PyResult<Vec<Py<PyAny>>> {
    if args.len() > names.len() {
        return Err(PyTypeError::new_err("too many positional arguments"));
    }
    let mut values: Vec<Option<Py<PyAny>>> = (0..names.len()).map(|_| None).collect();
    for (i, v) in args.iter().enumerate() {
        values[i] = Some(v.unbind());
    }
    if let Some(kwargs) = kwargs {
        for (key, v) in kwargs.iter() {
            let key: String = key.extract()?;
            let i = names
                .iter()
                .position(|name| *name == key)
                .ok_or_else(|| PyTypeError::new_err(format!("unexpected argument {key:?}")))?;
            if values[i].is_some() {
                return Err(PyTypeError::new_err(format!("multiple values for {key:?}")));
            }
            values[i] = Some(v.unbind());
        }
    }
    values
        .into_iter()
        .enumerate()
        .map(|(i, v)| match v {
            Some(v) => Ok(v),
            None if i < required => Err(PyTypeError::new_err(format!(
                "missing required argument {:?}",
                names[i]
            ))),
            None => Ok(match defaults[i - required] {
                "dict" => PyDict::new(py).into_any().unbind(),
                "tuple" => PyTuple::empty(py).into_any().unbind(),
                "zero" => 0_i64.into_pyobject(py)?.into_any().unbind(),
                "empty" => "".into_pyobject(py)?.into_any().unbind(),
                _ => py.None(),
            }),
        })
        .collect()
}
const DATAEVENT_FIELDS: &[&str] = &[
    "request",
    "event_id",
    "delivery_id",
    "activation_id",
    "source_node",
    "target_node",
    "route_id",
    "group_id",
    "slot_id",
    "path",
    "payload",
    "order_lane_id",
    "predecessor_delivery_id",
    "order_event_id",
    "broadcast_ordinal",
    "lease_id",
    "user_meta",
    "framework_meta",
];
fn construct_data_event(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<EventValue> {
    let values = arguments(
        py,
        args,
        kwargs,
        DATAEVENT_FIELDS,
        14,
        &["zero", "none", "dict", "dict"],
    )?;
    let mut objects = HashMap::new();
    objects.insert("request", values[0].clone_ref(py));
    objects.insert("payload", values[10].clone_ref(py));
    objects.insert("user_meta", values[16].clone_ref(py));
    objects.insert("framework_meta", values[17].clone_ref(py));
    let mut header = Event::DataEvent(DataEvent {
        request: values[0]
            .bind(py)
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone(),
        event_id: values[1].bind(py).extract()?,
        delivery_id: values[2].bind(py).extract()?,
        activation_id: values[3].bind(py).extract()?,
        source_node: values[4].bind(py).extract()?,
        target_node: values[5].bind(py).extract()?,
        route_id: values[6].bind(py).extract()?,
        group_id: values[7].bind(py).extract()?,
        slot_id: values[8].bind(py).extract()?,
        path: crate::python_protocol::path_native(py, values[9].bind(py))?,
        payload: (crate::python_protocol::mapping_shape(py, values[10].bind(py))?
            .as_object()
            .unwrap()
            .clone()).into(),
        order_lane_id: values[11].bind(py).extract()?,
        predecessor_delivery_id: values[12].bind(py).extract()?,
        order_event_id: values[13].bind(py).extract()?,
        broadcast_ordinal: index(values[14].bind(py), "broadcast_ordinal")?,
        lease_id: values[15].bind(py).extract()?,
        user_meta: (crate::python_protocol::mapping_shape(py, values[16].bind(py))?
            .as_object()
            .unwrap()
            .clone()).into(),
        framework_meta: crate::python_protocol::mapping_shape(py, values[17].bind(py))?
            .as_object()
            .unwrap()
            .clone(),
        inline_settlements: Vec::new(),
        inline_lease_seals: Vec::new(),
        inline_lease_memberships: Vec::new(),
        inline_order_memberships: Vec::new(),
        inline_work_batch: None,
    });
    header.validate().map_err(invariant)?;
    clear_business(&mut header);
    Ok(EventValue { header, objects })
}
#[pyclass(name = "DataEvent", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonDataEvent {
    pub(crate) inner: EventValue,
}
#[pymethods]
impl PythonDataEvent {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: construct_data_event(py, args, kwargs)?,
        })
    }
    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.inner.get(py, name)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in self.inner.objects.values() {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.inner.objects.clear();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        self.inner.equal(py, &other.inner)
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in DATAEVENT_FIELDS {
            kwargs.set_item(*name, self.inner.get(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (k, v) in changes.iter() {
                kwargs.set_item(k, v)?;
            }
        }
        Ok(Self {
            inner: construct_data_event(py, &PyTuple::empty(py), Some(&kwargs))?,
        })
    }
}
const DELIVERYSETTLEMENT_FIELDS: &[&str] = &[
    "request",
    "event_id",
    "delivery_id",
    "activation_id",
    "source_node",
    "target_node",
    "route_id",
    "group_id",
    "slot_id",
    "path",
    "outcome",
    "order_lane_id",
    "predecessor_delivery_id",
    "order_event_id",
    "broadcast_ordinal",
    "lease_id",
    "reason",
    "detail",
];
fn construct_delivery_settlement(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<EventValue> {
    let values = arguments(
        py,
        args,
        kwargs,
        DELIVERYSETTLEMENT_FIELDS,
        14,
        &["zero", "none", "none", "dict"],
    )?;
    let mut objects = HashMap::new();
    objects.insert("outcome", values[10].clone_ref(py));
    objects.insert("request", values[0].clone_ref(py));
    objects.insert("detail", values[17].clone_ref(py));
    let mut header = Event::DeliverySettlement(DeliverySettlement {
        request: values[0]
            .bind(py)
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone(),
        event_id: values[1].bind(py).extract()?,
        delivery_id: values[2].bind(py).extract()?,
        activation_id: values[3].bind(py).extract()?,
        source_node: values[4].bind(py).extract()?,
        target_node: values[5].bind(py).extract()?,
        route_id: values[6].bind(py).extract()?,
        group_id: values[7].bind(py).extract()?,
        slot_id: values[8].bind(py).extract()?,
        path: crate::python_protocol::path_native(py, values[9].bind(py))?,
        outcome: enum_value(values[10].bind(py), "DeliveryOutcome", false)?,
        order_lane_id: values[11].bind(py).extract()?,
        predecessor_delivery_id: values[12].bind(py).extract()?,
        order_event_id: values[13].bind(py).extract()?,
        broadcast_ordinal: index(values[14].bind(py), "broadcast_ordinal")?,
        lease_id: values[15].bind(py).extract()?,
        reason: values[16].bind(py).extract()?,
        detail: crate::python_protocol::mapping_shape(py, values[17].bind(py))?
            .as_object()
            .unwrap()
            .clone(),
    });
    header.validate().map_err(invariant)?;
    clear_business(&mut header);
    Ok(EventValue { header, objects })
}
#[pyclass(
    name = "DeliverySettlement",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonDeliverySettlement {
    pub(crate) inner: EventValue,
}
#[pymethods]
impl PythonDeliverySettlement {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: construct_delivery_settlement(py, args, kwargs)?,
        })
    }
    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.inner.get(py, name)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in self.inner.objects.values() {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.inner.objects.clear();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        self.inner.equal(py, &other.inner)
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in DELIVERYSETTLEMENT_FIELDS {
            kwargs.set_item(*name, self.inner.get(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (k, v) in changes.iter() {
                kwargs.set_item(k, v)?;
            }
        }
        Ok(Self {
            inner: construct_delivery_settlement(py, &PyTuple::empty(py), Some(&kwargs))?,
        })
    }
}
const ACTIVATIONTERMINALSETTLEMENT_FIELDS: &[&str] = &[
    "request",
    "event_id",
    "delivery_id",
    "activation_id",
    "source_node",
    "target_node",
    "route_id",
    "group_id",
    "slot_id",
    "path",
    "outcome",
    "order_lane_id",
    "predecessor_delivery_id",
    "order_event_id",
    "broadcast_ordinal",
    "lease_id",
    "reason",
    "detail",
];
fn construct_activation_terminal_settlement(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<EventValue> {
    let values = arguments(
        py,
        args,
        kwargs,
        ACTIVATIONTERMINALSETTLEMENT_FIELDS,
        14,
        &["zero", "none", "none", "dict"],
    )?;
    let mut objects = HashMap::new();
    objects.insert("outcome", values[10].clone_ref(py));
    objects.insert("request", values[0].clone_ref(py));
    objects.insert("detail", values[17].clone_ref(py));
    let mut header = Event::ActivationTerminalSettlement(ActivationTerminalSettlement {
        request: values[0]
            .bind(py)
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone(),
        event_id: values[1].bind(py).extract()?,
        delivery_id: values[2].bind(py).extract()?,
        activation_id: values[3].bind(py).extract()?,
        source_node: values[4].bind(py).extract()?,
        target_node: values[5].bind(py).extract()?,
        route_id: values[6].bind(py).extract()?,
        group_id: values[7].bind(py).extract()?,
        slot_id: values[8].bind(py).extract()?,
        path: crate::python_protocol::path_native(py, values[9].bind(py))?,
        outcome: enum_value(values[10].bind(py), "TerminalOutcome", false)?,
        order_lane_id: values[11].bind(py).extract()?,
        predecessor_delivery_id: values[12].bind(py).extract()?,
        order_event_id: values[13].bind(py).extract()?,
        broadcast_ordinal: index(values[14].bind(py), "broadcast_ordinal")?,
        lease_id: values[15].bind(py).extract()?,
        reason: values[16].bind(py).extract()?,
        detail: crate::python_protocol::mapping_shape(py, values[17].bind(py))?
            .as_object()
            .unwrap()
            .clone(),
    });
    header.validate().map_err(invariant)?;
    clear_business(&mut header);
    Ok(EventValue { header, objects })
}
#[pyclass(
    name = "ActivationTerminalSettlement",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonActivationTerminalSettlement {
    pub(crate) inner: EventValue,
}
#[pymethods]
impl PythonActivationTerminalSettlement {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: construct_activation_terminal_settlement(py, args, kwargs)?,
        })
    }
    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.inner.get(py, name)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in self.inner.objects.values() {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.inner.objects.clear();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        self.inner.equal(py, &other.inner)
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in ACTIVATIONTERMINALSETTLEMENT_FIELDS {
            kwargs.set_item(*name, self.inner.get(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (k, v) in changes.iter() {
                kwargs.set_item(k, v)?;
            }
        }
        Ok(Self {
            inner: construct_activation_terminal_settlement(
                py,
                &PyTuple::empty(py),
                Some(&kwargs),
            )?,
        })
    }
}
const ACTIVATIONSETTLEMENT_FIELDS: &[&str] = &[
    "request",
    "settlement_id",
    "node_key",
    "order_lane_id",
    "order_event_id",
    "outcome",
    "activation_ids",
    "reason",
];
fn construct_activation_settlement(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<EventValue> {
    let values = arguments(
        py,
        args,
        kwargs,
        ACTIVATIONSETTLEMENT_FIELDS,
        6,
        &["tuple", "none"],
    )?;
    let mut objects = HashMap::new();
    objects.insert("outcome", values[5].clone_ref(py));
    objects.insert("request", values[0].clone_ref(py));
    let mut header = Event::ActivationSettlement(ActivationSettlement {
        request: values[0]
            .bind(py)
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone(),
        settlement_id: values[1].bind(py).extract()?,
        node_key: values[2].bind(py).extract()?,
        order_lane_id: values[3].bind(py).extract()?,
        order_event_id: values[4].bind(py).extract()?,
        outcome: enum_value(values[5].bind(py), "ActivationOutcome", false)?,
        activation_ids: values[6].bind(py).extract()?,
        reason: values[7].bind(py).extract()?,
    });
    header.validate().map_err(invariant)?;
    clear_business(&mut header);
    Ok(EventValue { header, objects })
}
#[pyclass(
    name = "ActivationSettlement",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonActivationSettlement {
    pub(crate) inner: EventValue,
}
#[pymethods]
impl PythonActivationSettlement {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: construct_activation_settlement(py, args, kwargs)?,
        })
    }
    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.inner.get(py, name)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in self.inner.objects.values() {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.inner.objects.clear();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        self.inner.equal(py, &other.inner)
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in ACTIVATIONSETTLEMENT_FIELDS {
            kwargs.set_item(*name, self.inner.get(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (k, v) in changes.iter() {
                kwargs.set_item(k, v)?;
            }
        }
        Ok(Self {
            inner: construct_activation_settlement(py, &PyTuple::empty(py), Some(&kwargs))?,
        })
    }
}
const LEASESEAL_FIELDS: &[&str] = &[
    "request",
    "seal_id",
    "scope_id",
    "occurrence_key",
    "slot_id",
    "lease_id",
    "child_ids",
    "outcome",
    "reason",
];
fn construct_lease_seal(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<EventValue> {
    let values = arguments(py, args, kwargs, LEASESEAL_FIELDS, 8, &["none"])?;
    let mut objects = HashMap::new();
    objects.insert("outcome", values[7].clone_ref(py));
    objects.insert("request", values[0].clone_ref(py));
    require_tuple(values[6].bind(py))?;
    let mut header = Event::LeaseSeal(LeaseSeal {
        request: values[0]
            .bind(py)
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone(),
        seal_id: values[1].bind(py).extract()?,
        scope_id: values[2].bind(py).extract()?,
        occurrence_key: values[3].bind(py).extract()?,
        slot_id: values[4].bind(py).extract()?,
        lease_id: values[5].bind(py).extract()?,
        child_ids: values[6].bind(py).extract()?,
        outcome: enum_value(values[7].bind(py), "LeaseOutcome", false)?,
        reason: values[8].bind(py).extract()?,
    });
    header.validate().map_err(invariant)?;
    clear_business(&mut header);
    Ok(EventValue { header, objects })
}
#[pyclass(name = "LeaseSeal", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonLeaseSeal {
    pub(crate) inner: EventValue,
}
#[pymethods]
impl PythonLeaseSeal {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: construct_lease_seal(py, args, kwargs)?,
        })
    }
    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.inner.get(py, name)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in self.inner.objects.values() {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.inner.objects.clear();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        self.inner.equal(py, &other.inner)
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in LEASESEAL_FIELDS {
            kwargs.set_item(*name, self.inner.get(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (k, v) in changes.iter() {
                kwargs.set_item(k, v)?;
            }
        }
        Ok(Self {
            inner: construct_lease_seal(py, &PyTuple::empty(py), Some(&kwargs))?,
        })
    }
}
const LEASESEALBATCH_FIELDS: &[&str] = &["request", "batch_id", "seals"];
fn construct_lease_seal_batch(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<EventValue> {
    let values = arguments(py, args, kwargs, LEASESEALBATCH_FIELDS, 3, &[])?;
    let mut objects = HashMap::new();
    objects.insert("request", values[0].clone_ref(py));
    require_tuple(values[2].bind(py))?;
    objects.insert("seals", values[2].clone_ref(py));
    let mut header = Event::LeaseSealBatch(LeaseSealBatch {
        request: values[0]
            .bind(py)
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone(),
        batch_id: values[1].bind(py).extract()?,
        seals: values[2]
            .bind(py)
            .try_iter()?
            .map(|v| {
                Ok(v?
                    .extract::<PyRef<'_, PythonLeaseSeal>>()?
                    .inner
                    .header
                    .clone())
            })
            .map(|v: PyResult<Event>| match v? {
                Event::LeaseSeal(v) => Ok(v),
                _ => unreachable!(),
            })
            .collect::<PyResult<Vec<_>>>()?,
    });
    header.validate().map_err(invariant)?;
    clear_business(&mut header);
    Ok(EventValue { header, objects })
}
#[pyclass(
    name = "LeaseSealBatch",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonLeaseSealBatch {
    pub(crate) inner: EventValue,
}
#[pymethods]
impl PythonLeaseSealBatch {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: construct_lease_seal_batch(py, args, kwargs)?,
        })
    }
    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.inner.get(py, name)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in self.inner.objects.values() {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.inner.objects.clear();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        self.inner.equal(py, &other.inner)
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in LEASESEALBATCH_FIELDS {
            kwargs.set_item(*name, self.inner.get(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (k, v) in changes.iter() {
                kwargs.set_item(k, v)?;
            }
        }
        Ok(Self {
            inner: construct_lease_seal_batch(py, &PyTuple::empty(py), Some(&kwargs))?,
        })
    }
}
const WORKBATCH_FIELDS: &[&str] = &[
    "request",
    "message_id",
    "opened",
    "closed",
    "terminal_status",
    "reason",
];
fn construct_work_batch(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<EventValue> {
    let values = arguments(
        py,
        args,
        kwargs,
        WORKBATCH_FIELDS,
        2,
        &["tuple", "tuple", "none", "empty"],
    )?;
    let mut objects = HashMap::new();
    objects.insert("terminal_status", values[4].clone_ref(py));
    objects.insert("request", values[0].clone_ref(py));
    require_tuple(values[2].bind(py))?;
    require_tuple(values[3].bind(py))?;
    let mut header = Event::WorkBatch(WorkBatch {
        request: values[0]
            .bind(py)
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone(),
        message_id: values[1].bind(py).extract()?,
        opened: values[2].bind(py).extract()?,
        closed: values[3].bind(py).extract()?,
        terminal_status: enum_value(values[4].bind(py), "TerminalStatus", true)?,
        reason: values[5].bind(py).extract()?,
    });
    header.validate().map_err(invariant)?;
    clear_business(&mut header);
    Ok(EventValue { header, objects })
}
#[pyclass(name = "WorkBatch", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonWorkBatch {
    pub(crate) inner: EventValue,
}
#[pymethods]
impl PythonWorkBatch {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: construct_work_batch(py, args, kwargs)?,
        })
    }
    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.inner.get(py, name)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in self.inner.objects.values() {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.inner.objects.clear();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        self.inner.equal(py, &other.inner)
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in WORKBATCH_FIELDS {
            kwargs.set_item(*name, self.inner.get(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (k, v) in changes.iter() {
                kwargs.set_item(k, v)?;
            }
        }
        Ok(Self {
            inner: construct_work_batch(py, &PyTuple::empty(py), Some(&kwargs))?,
        })
    }
}
const RESULTENVELOPE_FIELDS: &[&str] = &[
    "request",
    "result_id",
    "sequence",
    "kind",
    "data",
    "success",
    "terminal_status",
    "error",
];
fn construct_result_envelope(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<EventValue> {
    let values = arguments(
        py,
        args,
        kwargs,
        RESULTENVELOPE_FIELDS,
        4,
        &["dict", "none", "none", "none"],
    )?;
    let mut objects = HashMap::new();
    objects.insert("kind", values[3].clone_ref(py));
    objects.insert("terminal_status", values[6].clone_ref(py));
    objects.insert("request", values[0].clone_ref(py));
    objects.insert("data", values[4].clone_ref(py));
    let mut header = Event::ResultEnvelope(ResultEnvelope {
        request: values[0]
            .bind(py)
            .extract::<PyRef<'_, PythonRequestKey>>()?
            .request
            .clone(),
        result_id: values[1].bind(py).extract()?,
        sequence: index(values[2].bind(py), "sequence")?,
        kind: enum_value(values[3].bind(py), "ResultKind", false)?,
        data: crate::python_protocol::mapping_shape(py, values[4].bind(py))?
            .as_object()
            .unwrap()
            .clone().into(),
        success: values[5].bind(py).extract()?,
        terminal_status: enum_value(values[6].bind(py), "TerminalStatus", true)?,
        error: values[7].bind(py).extract()?,
    });
    header.validate().map_err(invariant)?;
    clear_business(&mut header);
    Ok(EventValue { header, objects })
}
#[pyclass(
    name = "ResultEnvelope",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonResultEnvelope {
    pub(crate) inner: EventValue,
}
#[pymethods]
impl PythonResultEnvelope {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: construct_result_envelope(py, args, kwargs)?,
        })
    }
    fn __getattr__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.inner.get(py, name)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in self.inner.objects.values() {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.inner.objects.clear();
    }
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        self.inner.equal(py, &other.inner)
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in RESULTENVELOPE_FIELDS {
            kwargs.set_item(*name, self.inner.get(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (k, v) in changes.iter() {
                kwargs.set_item(k, v)?;
            }
        }
        Ok(Self {
            inner: construct_result_envelope(py, &PyTuple::empty(py), Some(&kwargs))?,
        })
    }
}
fn clear_business(header: &mut Event) {
    match header {
        Event::DataEvent(v) => {
            v.payload.clear();
            v.user_meta.clear();
            v.framework_meta.clear();
        }
        Event::DeliverySettlement(v) => {
            v.detail.clear();
        }
        Event::ActivationTerminalSettlement(v) => {
            v.detail.clear();
        }
        Event::ResultEnvelope(v) => {
            v.data = Default::default();
        }
        _ => {}
    }
}
impl EventValue {
    pub(crate) fn names(&self) -> &'static [&'static str] {
        match &self.header {
            Event::DataEvent(_) => DATAEVENT_FIELDS,
            Event::DataEventBatch(_) => &["request", "batch_id", "events"],
            Event::DeliverySettlement(_) => DELIVERYSETTLEMENT_FIELDS,
            Event::ActivationTerminalSettlement(_) => ACTIVATIONTERMINALSETTLEMENT_FIELDS,
            Event::ActivationSettlement(_) => ACTIVATIONSETTLEMENT_FIELDS,
            Event::LeaseSeal(_) => LEASESEAL_FIELDS,
            Event::LeaseSealBatch(_) => LEASESEALBATCH_FIELDS,
            Event::WorkBatch(_) => WORKBATCH_FIELDS,
            Event::ResultEnvelope(_) => RESULTENVELOPE_FIELDS,
        }
    }
    pub(crate) fn get(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.objects.get(name) {
            return Ok(value.clone_ref(py));
        }
        if name == "message_id" {
            return Ok(self
                .header
                .message_id()
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }
        if name == "delivery_key" {
            return Ok(self
                .header
                .delivery_key()
                .into_pyobject(py)?
                .into_any()
                .unbind());
        }
        match &self.header {
            Event::DataEvent(v) => match name {
                "event_id" => Ok(v.event_id.clone().into_pyobject(py)?.into_any().unbind()),
                "delivery_id" => Ok(v.delivery_id.clone().into_pyobject(py)?.into_any().unbind()),
                "activation_id" => Ok(v
                    .activation_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "source_node" => Ok(v.source_node.clone().into_pyobject(py)?.into_any().unbind()),
                "target_node" => Ok(v.target_node.clone().into_pyobject(py)?.into_any().unbind()),
                "route_id" => Ok(v.route_id.clone().into_pyobject(py)?.into_any().unbind()),
                "group_id" => Ok(v.group_id.clone().into_pyobject(py)?.into_any().unbind()),
                "slot_id" => Ok(v.slot_id.clone().into_pyobject(py)?.into_any().unbind()),
                "path" => crate::python_runtime_codec::path_to_python(py, &v.path),
                "order_lane_id" => Ok(v
                    .order_lane_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "predecessor_delivery_id" => Ok(v
                    .predecessor_delivery_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "order_event_id" => Ok(v
                    .order_event_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "broadcast_ordinal" => Ok(py
                    .get_type::<PyInt>()
                    .call1((v.broadcast_ordinal.to_string(),))?
                    .unbind()),
                "lease_id" => Ok(v.lease_id.clone().into_pyobject(py)?.into_any().unbind()),
                _ => Err(PyAttributeError::new_err(name.to_owned())),
            },
            Event::DataEventBatch(v) => match name {
                "batch_id" => Ok(v.batch_id.clone().into_pyobject(py)?.into_any().unbind()),
                "events" => Err(PyTypeError::new_err(
                    "DataEventBatch is a native-only transport batch envelope",
                )),
                _ => Err(PyAttributeError::new_err(name.to_owned())),
            },
            Event::DeliverySettlement(v) => match name {
                "event_id" => Ok(v.event_id.clone().into_pyobject(py)?.into_any().unbind()),
                "delivery_id" => Ok(v.delivery_id.clone().into_pyobject(py)?.into_any().unbind()),
                "activation_id" => Ok(v
                    .activation_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "source_node" => Ok(v.source_node.clone().into_pyobject(py)?.into_any().unbind()),
                "target_node" => Ok(v.target_node.clone().into_pyobject(py)?.into_any().unbind()),
                "route_id" => Ok(v.route_id.clone().into_pyobject(py)?.into_any().unbind()),
                "group_id" => Ok(v.group_id.clone().into_pyobject(py)?.into_any().unbind()),
                "slot_id" => Ok(v.slot_id.clone().into_pyobject(py)?.into_any().unbind()),
                "path" => crate::python_runtime_codec::path_to_python(py, &v.path),
                "outcome" => enum_object(py, "DeliveryOutcome", &v.outcome),
                "order_lane_id" => Ok(v
                    .order_lane_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "predecessor_delivery_id" => Ok(v
                    .predecessor_delivery_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "order_event_id" => Ok(v
                    .order_event_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "broadcast_ordinal" => Ok(py
                    .get_type::<PyInt>()
                    .call1((v.broadcast_ordinal.to_string(),))?
                    .unbind()),
                "lease_id" => Ok(v.lease_id.clone().into_pyobject(py)?.into_any().unbind()),
                "reason" => Ok(v.reason.clone().into_pyobject(py)?.into_any().unbind()),
                _ => Err(PyAttributeError::new_err(name.to_owned())),
            },
            Event::ActivationTerminalSettlement(v) => match name {
                "event_id" => Ok(v.event_id.clone().into_pyobject(py)?.into_any().unbind()),
                "delivery_id" => Ok(v.delivery_id.clone().into_pyobject(py)?.into_any().unbind()),
                "activation_id" => Ok(v
                    .activation_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "source_node" => Ok(v.source_node.clone().into_pyobject(py)?.into_any().unbind()),
                "target_node" => Ok(v.target_node.clone().into_pyobject(py)?.into_any().unbind()),
                "route_id" => Ok(v.route_id.clone().into_pyobject(py)?.into_any().unbind()),
                "group_id" => Ok(v.group_id.clone().into_pyobject(py)?.into_any().unbind()),
                "slot_id" => Ok(v.slot_id.clone().into_pyobject(py)?.into_any().unbind()),
                "path" => crate::python_runtime_codec::path_to_python(py, &v.path),
                "outcome" => enum_object(py, "TerminalOutcome", &v.outcome),
                "order_lane_id" => Ok(v
                    .order_lane_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "predecessor_delivery_id" => Ok(v
                    .predecessor_delivery_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "order_event_id" => Ok(v
                    .order_event_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "broadcast_ordinal" => Ok(py
                    .get_type::<PyInt>()
                    .call1((v.broadcast_ordinal.to_string(),))?
                    .unbind()),
                "lease_id" => Ok(v.lease_id.clone().into_pyobject(py)?.into_any().unbind()),
                "reason" => Ok(v.reason.clone().into_pyobject(py)?.into_any().unbind()),
                _ => Err(PyAttributeError::new_err(name.to_owned())),
            },
            Event::ActivationSettlement(v) => match name {
                "settlement_id" => Ok(v
                    .settlement_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "node_key" => Ok(v.node_key.clone().into_pyobject(py)?.into_any().unbind()),
                "order_lane_id" => Ok(v
                    .order_lane_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "order_event_id" => Ok(v
                    .order_event_id
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "outcome" => enum_object(py, "ActivationOutcome", &v.outcome),
                "activation_ids" => Ok(PyTuple::new(py, &v.activation_ids)?.into_any().unbind()),
                "reason" => Ok(v.reason.clone().into_pyobject(py)?.into_any().unbind()),
                _ => Err(PyAttributeError::new_err(name.to_owned())),
            },
            Event::LeaseSeal(v) => match name {
                "seal_id" => Ok(v.seal_id.clone().into_pyobject(py)?.into_any().unbind()),
                "scope_id" => Ok(v.scope_id.clone().into_pyobject(py)?.into_any().unbind()),
                "occurrence_key" => Ok(v
                    .occurrence_key
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()),
                "slot_id" => Ok(v.slot_id.clone().into_pyobject(py)?.into_any().unbind()),
                "lease_id" => Ok(v.lease_id.clone().into_pyobject(py)?.into_any().unbind()),
                "child_ids" => Ok(PyTuple::new(py, &v.child_ids)?.into_any().unbind()),
                "outcome" => enum_object(py, "LeaseOutcome", &v.outcome),
                "reason" => Ok(v.reason.clone().into_pyobject(py)?.into_any().unbind()),
                _ => Err(PyAttributeError::new_err(name.to_owned())),
            },
            Event::LeaseSealBatch(v) => match name {
                "batch_id" => Ok(v.batch_id.clone().into_pyobject(py)?.into_any().unbind()),
                _ => Err(PyAttributeError::new_err(name.to_owned())),
            },
            Event::WorkBatch(v) => match name {
                "message_id" => Ok(v.message_id.clone().into_pyobject(py)?.into_any().unbind()),
                "opened" => Ok(PyTuple::new(py, &v.opened)?.into_any().unbind()),
                "closed" => Ok(PyTuple::new(py, &v.closed)?.into_any().unbind()),
                "terminal_status" => enum_object(py, "TerminalStatus", &v.terminal_status),
                "reason" => Ok(v.reason.clone().into_pyobject(py)?.into_any().unbind()),
                _ => Err(PyAttributeError::new_err(name.to_owned())),
            },
            Event::ResultEnvelope(v) => match name {
                "result_id" => Ok(v.result_id.clone().into_pyobject(py)?.into_any().unbind()),
                "sequence" => Ok(py
                    .get_type::<PyInt>()
                    .call1((v.sequence.to_string(),))?
                    .unbind()),
                "kind" => enum_object(py, "ResultKind", &v.kind),
                "success" => Ok(v.success.clone().into_pyobject(py)?.into_any().unbind()),
                "terminal_status" => enum_object(py, "TerminalStatus", &v.terminal_status),
                "error" => Ok(v.error.clone().into_pyobject(py)?.into_any().unbind()),
                _ => Err(PyAttributeError::new_err(name.to_owned())),
            },
        }
    }
    fn equal(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        if self.header != other.header {
            return Ok(false);
        }
        for name in self.names() {
            if !self
                .get(py, name)?
                .bind(py)
                .eq(other.get(py, name)?.bind(py))?
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
    pub(crate) fn canonical(
        &self,
        py: Python<'_>,
        ancestors: &mut std::collections::HashSet<usize>,
    ) -> PyResult<Canonical> {
        let mut fields = vec![];
        for name in self.names() {
            fields.push((
                (*name).to_owned(),
                crate::python_protocol::canonical_inner(
                    py,
                    self.get(py, name)?.bind(py),
                    ancestors,
                )?,
            ));
        }
        Ok(Canonical::Dataclass(
            format!(
                "omni_flow.control_flow.protocol.events.{}",
                self.class_name()
            ),
            fields,
        ))
    }
    fn class_name(&self) -> &'static str {
        match &self.header {
            Event::DataEvent(_) => "DataEvent",
            Event::DataEventBatch(_) => "DataEventBatch",
            Event::DeliverySettlement(_) => "DeliverySettlement",
            Event::ActivationTerminalSettlement(_) => "ActivationTerminalSettlement",
            Event::ActivationSettlement(_) => "ActivationSettlement",
            Event::LeaseSeal(_) => "LeaseSeal",
            Event::LeaseSealBatch(_) => "LeaseSealBatch",
            Event::WorkBatch(_) => "WorkBatch",
            Event::ResultEnvelope(_) => "ResultEnvelope",
        }
    }
}
pub(crate) fn with_value<T>(
    value: &Bound<'_, PyAny>,
    f: impl FnOnce(&EventValue) -> PyResult<T>,
) -> PyResult<T> {
    if let Ok(v) = value.extract::<PyRef<'_, PythonDataEvent>>() {
        return f(&v.inner);
    }
    if let Ok(v) = value.extract::<PyRef<'_, PythonDeliverySettlement>>() {
        return f(&v.inner);
    }
    if let Ok(v) = value.extract::<PyRef<'_, PythonActivationTerminalSettlement>>() {
        return f(&v.inner);
    }
    if let Ok(v) = value.extract::<PyRef<'_, PythonActivationSettlement>>() {
        return f(&v.inner);
    }
    if let Ok(v) = value.extract::<PyRef<'_, PythonLeaseSeal>>() {
        return f(&v.inner);
    }
    if let Ok(v) = value.extract::<PyRef<'_, PythonLeaseSealBatch>>() {
        return f(&v.inner);
    }
    if let Ok(v) = value.extract::<PyRef<'_, PythonWorkBatch>>() {
        return f(&v.inner);
    }
    if let Ok(v) = value.extract::<PyRef<'_, PythonResultEnvelope>>() {
        return f(&v.inner);
    }
    Err(PyTypeError::new_err("expected native protocol event"))
}
pub(crate) fn allocate(py: Python<'_>, mut inner: EventValue) -> PyResult<Py<PyAny>> {
    cache_enums(py, &mut inner)?;
    match &inner.header {
        Event::DataEvent(_) => Ok(Py::new(py, PythonDataEvent { inner })?.into_any()),
        Event::DataEventBatch(_) => Err(PyTypeError::new_err(
            "DataEventBatch is a native-only transport batch envelope",
        )),
        Event::DeliverySettlement(_) => {
            Ok(Py::new(py, PythonDeliverySettlement { inner })?.into_any())
        }
        Event::ActivationTerminalSettlement(_) => {
            Ok(Py::new(py, PythonActivationTerminalSettlement { inner })?.into_any())
        }
        Event::ActivationSettlement(_) => {
            Ok(Py::new(py, PythonActivationSettlement { inner })?.into_any())
        }
        Event::LeaseSeal(_) => Ok(Py::new(py, PythonLeaseSeal { inner })?.into_any()),
        Event::LeaseSealBatch(_) => Ok(Py::new(py, PythonLeaseSealBatch { inner })?.into_any()),
        Event::WorkBatch(_) => Ok(Py::new(py, PythonWorkBatch { inner })?.into_any()),
        Event::ResultEnvelope(_) => Ok(Py::new(py, PythonResultEnvelope { inner })?.into_any()),
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add(
        "ProtocolCodecError",
        module.py().get_type::<ProtocolCodecError>(),
    )?;
    module.add_function(wrap_pyfunction!(py_make_result, module)?)?;
    module.add_function(wrap_pyfunction!(py_make_system_finish, module)?)?;
    module.add_function(wrap_pyfunction!(py_make_activation_settlement, module)?)?;
    module.add_function(wrap_pyfunction!(py_make_lease_seal, module)?)?;
    module.add_function(wrap_pyfunction!(py_make_lease_seal_batch, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_make_activation_terminal_settlement,
        module
    )?)?;

    module.add_class::<PythonDataEvent>()?;
    module.add_class::<PythonDeliverySettlement>()?;
    module.add_class::<PythonActivationTerminalSettlement>()?;
    module.add_class::<PythonActivationSettlement>()?;
    module.add_class::<PythonLeaseSeal>()?;
    module.add_class::<PythonLeaseSealBatch>()?;
    module.add_class::<PythonWorkBatch>()?;
    module.add_class::<PythonResultEnvelope>()?;
    Ok(())
}
pub(crate) fn is_event(value: &Bound<'_, PyAny>) -> bool {
    value.is_instance_of::<PythonDataEvent>()
        || value.is_instance_of::<PythonDeliverySettlement>()
        || value.is_instance_of::<PythonActivationTerminalSettlement>()
        || value.is_instance_of::<PythonActivationSettlement>()
        || value.is_instance_of::<PythonLeaseSeal>()
        || value.is_instance_of::<PythonLeaseSealBatch>()
        || value.is_instance_of::<PythonWorkBatch>()
        || value.is_instance_of::<PythonResultEnvelope>()
}
pub(crate) fn header_only(event: &Event) -> Event {
    match event {
        Event::DataEvent(v) => Event::DataEvent(DataEvent {
            request: v.request.clone(),
            event_id: v.event_id.clone(),
            delivery_id: v.delivery_id.clone(),
            activation_id: v.activation_id.clone(),
            source_node: v.source_node.clone(),
            target_node: v.target_node.clone(),
            route_id: v.route_id.clone(),
            group_id: v.group_id.clone(),
            slot_id: v.slot_id.clone(),
            path: v.path.clone(),
            payload: Default::default(),
            order_lane_id: v.order_lane_id.clone(),
            predecessor_delivery_id: v.predecessor_delivery_id.clone(),
            order_event_id: v.order_event_id.clone(),
            broadcast_ordinal: v.broadcast_ordinal.clone(),
            lease_id: v.lease_id.clone(),
            user_meta: Default::default(),
            framework_meta: Default::default(),
            inline_settlements: Vec::new(),
            inline_lease_seals: Vec::new(),
            inline_lease_memberships: Vec::new(),
            inline_order_memberships: Vec::new(),
            inline_work_batch: None,
        }),
        Event::DataEventBatch(v) => Event::DataEventBatch(DataEventBatch {
            request: v.request.clone(),
            batch_id: v.batch_id.clone(),
            events: v
                .events
                .iter()
                .map(|item| match header_only(&Event::DataEvent(item.clone())) {
                    Event::DataEvent(d) => d,
                    _ => unreachable!(),
                })
                .collect(),
        }),
        Event::DeliverySettlement(v) => Event::DeliverySettlement(DeliverySettlement {
            request: v.request.clone(),
            event_id: v.event_id.clone(),
            delivery_id: v.delivery_id.clone(),
            activation_id: v.activation_id.clone(),
            source_node: v.source_node.clone(),
            target_node: v.target_node.clone(),
            route_id: v.route_id.clone(),
            group_id: v.group_id.clone(),
            slot_id: v.slot_id.clone(),
            path: v.path.clone(),
            outcome: v.outcome.clone(),
            order_lane_id: v.order_lane_id.clone(),
            predecessor_delivery_id: v.predecessor_delivery_id.clone(),
            order_event_id: v.order_event_id.clone(),
            broadcast_ordinal: v.broadcast_ordinal.clone(),
            lease_id: v.lease_id.clone(),
            reason: v.reason.clone(),
            detail: Default::default(),
        }),
        Event::ActivationTerminalSettlement(v) => {
            Event::ActivationTerminalSettlement(ActivationTerminalSettlement {
                request: v.request.clone(),
                event_id: v.event_id.clone(),
                delivery_id: v.delivery_id.clone(),
                activation_id: v.activation_id.clone(),
                source_node: v.source_node.clone(),
                target_node: v.target_node.clone(),
                route_id: v.route_id.clone(),
                group_id: v.group_id.clone(),
                slot_id: v.slot_id.clone(),
                path: v.path.clone(),
                outcome: v.outcome.clone(),
                order_lane_id: v.order_lane_id.clone(),
                predecessor_delivery_id: v.predecessor_delivery_id.clone(),
                order_event_id: v.order_event_id.clone(),
                broadcast_ordinal: v.broadcast_ordinal.clone(),
                lease_id: v.lease_id.clone(),
                reason: v.reason.clone(),
                detail: Default::default(),
            })
        }
        Event::ActivationSettlement(v) => Event::ActivationSettlement(ActivationSettlement {
            request: v.request.clone(),
            settlement_id: v.settlement_id.clone(),
            node_key: v.node_key.clone(),
            order_lane_id: v.order_lane_id.clone(),
            order_event_id: v.order_event_id.clone(),
            outcome: v.outcome.clone(),
            activation_ids: v.activation_ids.clone(),
            reason: v.reason.clone(),
        }),
        Event::LeaseSeal(v) => Event::LeaseSeal(LeaseSeal {
            request: v.request.clone(),
            seal_id: v.seal_id.clone(),
            scope_id: v.scope_id.clone(),
            occurrence_key: v.occurrence_key.clone(),
            slot_id: v.slot_id.clone(),
            lease_id: v.lease_id.clone(),
            child_ids: v.child_ids.clone(),
            outcome: v.outcome.clone(),
            reason: v.reason.clone(),
        }),
        Event::LeaseSealBatch(v) => Event::LeaseSealBatch(LeaseSealBatch {
            request: v.request.clone(),
            batch_id: v.batch_id.clone(),
            seals: v.seals.clone(),
        }),
        Event::WorkBatch(v) => Event::WorkBatch(WorkBatch {
            request: v.request.clone(),
            message_id: v.message_id.clone(),
            opened: v.opened.clone(),
            closed: v.closed.clone(),
            terminal_status: v.terminal_status.clone(),
            reason: v.reason.clone(),
        }),
        Event::ResultEnvelope(v) => Event::ResultEnvelope(ResultEnvelope {
            request: v.request.clone(),
            result_id: v.result_id.clone(),
            sequence: v.sequence.clone(),
            kind: v.kind.clone(),
            data: Default::default(),
            success: v.success.clone(),
            terminal_status: v.terminal_status.clone(),
            error: v.error.clone(),
        }),
    }
}
impl EventValue {
    pub(crate) fn encoded(
        &self,
        py: Python<'_>,
        business_values: bool,
        overrides: &Map<String, Value>,
    ) -> PyResult<Event> {
        let mut event = self.header.clone();
        match &mut event {
            Event::DataEvent(v) => {
                v.payload = (if let Some(value) = overrides.get("payload") {
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("payload must be a mapping"))?
                } else {
                    let value = self.get(py, "payload")?;
                    let value = if business_values {
                        crate::python_protocol::wire_value(py, value.bind(py))?
                    } else {
                        crate::python_protocol::mapping_shape(py, value.bind(py))?
                    };
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("payload must be a mapping"))?
                }).into();
                v.user_meta = (if let Some(value) = overrides.get("user_meta") {
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("user_meta must be a mapping"))?
                } else {
                    let value = self.get(py, "user_meta")?;
                    let value = if business_values {
                        crate::python_protocol::wire_value(py, value.bind(py))?
                    } else {
                        crate::python_protocol::mapping_shape(py, value.bind(py))?
                    };
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("user_meta must be a mapping"))?
                }).into();
                v.framework_meta = if let Some(value) = overrides.get("framework_meta") {
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("framework_meta must be a mapping"))?
                } else {
                    let value = self.get(py, "framework_meta")?;
                    let value = if business_values {
                        crate::python_protocol::wire_value(py, value.bind(py))?
                    } else {
                        crate::python_protocol::mapping_shape(py, value.bind(py))?
                    };
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("framework_meta must be a mapping"))?
                };
            }
            Event::DeliverySettlement(v) => {
                v.detail = if let Some(value) = overrides.get("detail") {
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("detail must be a mapping"))?
                } else {
                    let value = self.get(py, "detail")?;
                    let value = if business_values {
                        crate::python_protocol::wire_value(py, value.bind(py))?
                    } else {
                        crate::python_protocol::mapping_shape(py, value.bind(py))?
                    };
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("detail must be a mapping"))?
                };
            }
            Event::ActivationTerminalSettlement(v) => {
                v.detail = if let Some(value) = overrides.get("detail") {
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("detail must be a mapping"))?
                } else {
                    let value = self.get(py, "detail")?;
                    let value = if business_values {
                        crate::python_protocol::wire_value(py, value.bind(py))?
                    } else {
                        crate::python_protocol::mapping_shape(py, value.bind(py))?
                    };
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("detail must be a mapping"))?
                };
            }
            Event::ResultEnvelope(v) => {
                v.data = if let Some(value) = overrides.get("data") {
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("data must be a mapping"))?.into()
                } else {
                    let value = self.get(py, "data")?;
                    let value = if business_values {
                        crate::python_protocol::wire_value(py, value.bind(py))?
                    } else {
                        crate::python_protocol::mapping_shape(py, value.bind(py))?
                    };
                    value
                        .as_object()
                        .cloned()
                        .ok_or_else(|| invariant("data must be a mapping"))?.into()
                };
            }
            _ => {}
        }
        event.validate().map_err(invariant)?;
        Ok(event)
    }
}

fn factory_value(
    py: Python<'_>,
    event: Event,
    request: &Bound<'_, PyAny>,
    mut objects: HashMap<&'static str, Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    objects.insert("request", request.clone().unbind());
    allocate(
        py,
        EventValue {
            header: header_only(&event),
            objects,
        },
    )
}
fn request_value(request: &Bound<'_, PyAny>) -> PyResult<protocol::RequestKey> {
    Ok(request
        .extract::<PyRef<'_, PythonRequestKey>>()?
        .request
        .clone())
}
#[pyfunction(name = "make_result")]
#[pyo3(signature=(*,request,sequence,kind,data,error=None))]
fn py_make_result(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    sequence: &Bound<'_, PyAny>,
    kind: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
    error: Option<String>,
) -> PyResult<Py<PyAny>> {
    let shape = crate::python_protocol::mapping_shape(py, data)?
        .as_object()
        .unwrap()
        .clone();
    let event = make_result(
        request_value(request)?,
        index(sequence, "sequence")?,
        enum_value(kind, "ResultKind", false)?,
        shape,
        error,
    )
    .map_err(invariant)?;
    factory_value(
        py,
        Event::ResultEnvelope(event),
        request,
        HashMap::from([("data", data.clone().unbind())]),
    )
}
#[pyfunction(name = "make_system_finish")]
#[pyo3(signature=(*,request,sequence,terminal_status,error=None))]
fn py_make_system_finish(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    sequence: &Bound<'_, PyAny>,
    terminal_status: &Bound<'_, PyAny>,
    error: Option<String>,
) -> PyResult<Py<PyAny>> {
    let event = make_system_finish(
        request_value(request)?,
        index(sequence, "sequence")?,
        enum_value(terminal_status, "TerminalStatus", false)?,
        error,
    )
    .map_err(invariant)?;
    let data = crate::python_protocol::to_python(py, &event.data)?;
    factory_value(
        py,
        Event::ResultEnvelope(event),
        request,
        HashMap::from([("data", data)]),
    )
}
#[pyfunction(name = "make_activation_settlement")]
#[pyo3(signature=(*,request,node_key,order_lane_id,order_event_id,outcome,activation_ids=Vec::new(),reason=None))]
fn py_make_activation_settlement(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    node_key: String,
    order_lane_id: String,
    order_event_id: String,
    outcome: &Bound<'_, PyAny>,
    activation_ids: Vec<String>,
    reason: Option<String>,
) -> PyResult<Py<PyAny>> {
    let event = make_activation_settlement(
        request_value(request)?,
        node_key,
        order_lane_id,
        order_event_id,
        enum_value(outcome, "ActivationOutcome", false)?,
        activation_ids,
        reason,
    )
    .map_err(invariant)?;
    factory_value(
        py,
        Event::ActivationSettlement(event),
        request,
        HashMap::new(),
    )
}
#[pyfunction(name = "make_lease_seal")]
#[pyo3(signature=(*,request,scope_id,occurrence_key,slot_id,lease_id,child_ids,outcome,reason=None))]
fn py_make_lease_seal(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    scope_id: String,
    occurrence_key: String,
    slot_id: String,
    lease_id: String,
    child_ids: Vec<String>,
    outcome: &Bound<'_, PyAny>,
    reason: Option<String>,
) -> PyResult<Py<PyAny>> {
    let event = make_lease_seal(
        request_value(request)?,
        scope_id,
        occurrence_key,
        slot_id,
        lease_id,
        child_ids,
        enum_value(outcome, "LeaseOutcome", false)?,
        reason,
    )
    .map_err(invariant)?;
    factory_value(py, Event::LeaseSeal(event), request, HashMap::new())
}
#[pyfunction(name = "make_lease_seal_batch")]
#[pyo3(signature=(*,request,seals))]
fn py_make_lease_seal_batch(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    seals: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    require_tuple(seals)?;
    let values = seals
        .try_iter()?
        .map(|v| {
            let v = v?;
            let v = v.extract::<PyRef<'_, PythonLeaseSeal>>()?;
            let Event::LeaseSeal(value) = &v.inner.header else {
                unreachable!()
            };
            Ok(value.clone())
        })
        .collect::<PyResult<Vec<_>>>()?;
    let request_value = request_value(request)?;
    let batch_id = protocol::ids::deterministic_id(
        "lease-seal-batch",
        vec![
            request_value.canonical(),
            Canonical::Tuple(values.iter().map(|v| v.seal_id.as_str().into()).collect()),
        ],
    )
    .map_err(invariant)?;
    let event = Event::LeaseSealBatch(LeaseSealBatch {
        request: request_value,
        batch_id,
        seals: values,
    });
    event.validate().map_err(invariant)?;
    factory_value(
        py,
        event,
        request,
        HashMap::from([("seals", seals.clone().unbind())]),
    )
}
#[pyfunction(name = "make_activation_terminal_settlement")]
#[pyo3(signature=(*,request,activation_id,source_node,target_node,route_id,group_id,slot_id,path,outcome,order_lane_id,predecessor_delivery_id,order_event_id,broadcast_ordinal=omni_native_runtime::bindings::python::with_python(|py|0_i64.into_pyobject(py).unwrap().into_any().unbind()),lease_id=None,reason=None,detail=None))]
fn py_make_activation_terminal_settlement(
    py: Python<'_>,
    request: &Bound<'_, PyAny>,
    activation_id: String,
    source_node: String,
    target_node: String,
    route_id: String,
    group_id: String,
    slot_id: String,
    path: &Bound<'_, PyAny>,
    outcome: &Bound<'_, PyAny>,
    order_lane_id: String,
    predecessor_delivery_id: Option<String>,
    order_event_id: Option<String>,
    broadcast_ordinal: Py<PyAny>,
    lease_id: Option<String>,
    reason: Option<String>,
    detail: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let ordinal = index(broadcast_ordinal.bind(py), "broadcast_ordinal")?;
    let event_id = protocol::ids::terminal_event_id(&activation_id, &source_node);
    let delivery_id = protocol::ids::terminal_delivery_id(
        &event_id,
        &route_id,
        &target_node,
        &group_id,
        &slot_id,
        &ordinal,
    );
    let detail = detail.unwrap_or_else(|| PyDict::new(py).into_any().unbind());
    let shape = crate::python_protocol::mapping_shape(py, detail.bind(py))?
        .as_object()
        .unwrap()
        .clone();
    let event = Event::ActivationTerminalSettlement(ActivationTerminalSettlement {
        request: request_value(request)?,
        event_id,
        delivery_id,
        activation_id,
        source_node,
        target_node,
        route_id,
        group_id,
        slot_id,
        path: crate::python_protocol::path_native(py, path)?,
        outcome: enum_value(outcome, "TerminalOutcome", false)?,
        order_lane_id,
        predecessor_delivery_id,
        order_event_id,
        broadcast_ordinal: ordinal,
        lease_id,
        reason,
        detail: shape,
    });
    event.validate().map_err(invariant)?;
    factory_value(py, event, request, HashMap::from([("detail", detail)]))
}

fn cache_enums(py: Python<'_>, value: &mut EventValue) -> PyResult<()> {
    let names: &[&str] = match &value.header {
        Event::DeliverySettlement(_)
        | Event::ActivationTerminalSettlement(_)
        | Event::ActivationSettlement(_)
        | Event::LeaseSeal(_) => &["outcome"],
        Event::ResultEnvelope(_) => &["kind", "terminal_status"],
        Event::WorkBatch(_) => &["terminal_status"],
        _ => &[],
    };
    for name in names {
        if !value.objects.contains_key(name) {
            let object = value.get(py, name)?;
            value.objects.insert(name, object);
        }
    }
    Ok(())
}

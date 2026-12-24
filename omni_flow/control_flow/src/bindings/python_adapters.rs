//! Explicit Python SDK adapter calls, with recursive wire conversion in Rust.
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
    PyTraverseError, PyVisit,
};
const MARKER: &str = crate::protocol::constants::TRANSPORT_ADAPTER_TAG;
#[pyclass(name = "WireAdapters", module = "omni_flow.control_flow._native")]
pub(crate) struct WireAdapters {
    adapters: Vec<Py<PyAny>>,
    by_tag: Py<PyDict>,
}
impl WireAdapters {
    fn encode_value(
        &self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if value.is_none()
            || value.is_instance_of::<PyBool>()
            || value.is_instance_of::<PyInt>()
            || value.is_instance_of::<PyFloat>()
            || value.is_instance_of::<PyString>()
        {
            return Ok(value.clone().unbind());
        }
        for adapter in &self.adapters {
            if adapter
                .call_method1(py, "can_encode", (value,))?
                .is_truthy(py)?
            {
                let encoded = adapter.call_method1(py, "encode", (value,))?;
                let output = PyDict::new(py);
                output.set_item(MARKER, adapter.getattr(py, "tag")?)?;
                output.set_item(
                    "value",
                    self.encode_value(py, encoded.bind(py))?,
                )?;
                return Ok(output.into_any().unbind());
            }
        }
        if value.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
            if value.contains(MARKER)? {
                return Err(PyValueError::new_err(format!(
                    "business mapping uses reserved key '{MARKER}'"
                )));
            }
            let output = PyDict::new(py);
            for pair in value.call_method0("items")?.try_iter()? {
                let pair = pair?;
                let key = pair.get_item(0)?;
                if !key.is_instance_of::<PyString>() {
                    return Err(PyTypeError::new_err("wire mappings require string keys"));
                }
                output.set_item(key, self.encode_value(py, &pair.get_item(1)?)?)?;
            }
            return Ok(output.into_any().unbind());
        }
        if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
            let values = value
                .try_iter()?
                .map(|item| self.encode_value(py, &item?))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(PyList::new(py, values)?.into_any().unbind());
        }
        Err(PyTypeError::new_err(format!(
            "no explicit wire adapter registered for {}",
            value.get_type().name()?
        )))
    }
    fn decode_value(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if value.is_instance_of::<PyList>() {
            let values = value
                .try_iter()?
                .map(|item| self.decode_value(py, &item?))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(PyList::new(py, values)?.into_any().unbind());
        }
        if !value.is_instance(&py.import("collections.abc")?.getattr("Mapping")?)? {
            return Ok(value.clone().unbind());
        }
        if value.contains(MARKER)? {
            if value.len()? != 2 || !value.contains("value")? {
                return Err(PyValueError::new_err("malformed transport adapter wrapper"));
            }
            let tag = value.get_item(MARKER)?;
            let adapter = self.by_tag.bind(py).get_item(&tag)?.ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unknown transport adapter tag {}",
                    tag.repr().map(|v| v.to_string()).unwrap_or_default()
                ))
            })?;
            return Ok(adapter
                .call_method1(
                    "decode",
                    (self.decode_value(py, &value.get_item("value")?)?,),
                )?
                .unbind());
        }
        let output = PyDict::new(py);
        for pair in value.call_method0("items")?.try_iter()? {
            let pair = pair?;
            output.set_item(
                pair.get_item(0)?,
                self.decode_value(py, &pair.get_item(1)?)?,
            )?;
        }
        Ok(output.into_any().unbind())
    }
}
#[pymethods]
impl WireAdapters {
    #[new]
    #[pyo3(signature=(adapters=None))]
    fn new(py: Python<'_>, adapters: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let adapters = match adapters {
            Some(values) => values
                .try_iter()?
                .map(|value| value.map(Bound::unbind))
                .collect::<PyResult<Vec<_>>>()?,
            None => vec![],
        };
        let by_tag = PyDict::new(py);
        for adapter in &adapters {
            let tag = adapter.getattr(py, "tag")?;
            if by_tag.contains(tag.bind(py))? {
                return Err(PyValueError::new_err("wire adapter tags must be unique"));
            }
            if !tag.is_truthy(py)? {
                return Err(PyValueError::new_err("wire adapter tags must not be empty"));
            }
            by_tag.set_item(tag, adapter)?;
        }
        Ok(Self {
            adapters,
            by_tag: by_tag.unbind(),
        })
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in &self.adapters {
            visit.call(value)?;
        }
        visit.call(&self.by_tag)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.adapters.clear();
        self.by_tag = PyDict::new(py).unbind();
    }
    fn __bool__(&self) -> bool {
        !self.adapters.is_empty()
    }
    fn encode(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.encode_value(py, value)
    }
    fn decode(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.decode_value(py, value)
    }
}

fn codec_error(py: Python<'_>, error: crate::Error) -> PyErr {
    let message = error.to_string();
    let name = if message.contains("unsupported transport version")
        || message.contains("unsupported protocol version")
        || message.contains("peer does not advertise")
    {
        "CapabilityMismatch"
    } else if message.contains("another boot incarnation") {
        "BootIdMismatch"
    } else {
        return PyValueError::new_err(message);
    };
    match py
        .import("omni_flow.control_flow.sdk.transport")
        .and_then(|module| module.getattr(name))
        .and_then(|class| class.call1((message.clone(),)))
    {
        Ok(exception) => PyErr::from_value(exception),
        Err(_) => PyValueError::new_err(message),
    }
}
#[pyfunction]
pub(crate) fn transport_validate_route(
    node_key: &Bound<'_, PyAny>,
    ordinal: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if !node_key.is_truthy()? {
        return Err(PyValueError::new_err("node_key must not be empty"));
    }
    if ordinal.lt(0)? {
        return Err(PyValueError::new_err("route ordinal must be non-negative"));
    }
    Ok(())
}
#[pyfunction]
pub(crate) fn transport_validate_capabilities(
    boot_id: &Bound<'_, PyAny>,
    versions: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if !boot_id.is_truthy()? {
        return Err(PyValueError::new_err("boot_id must not be empty"));
    }
    if !versions.is_truthy()? {
        return Err(PyValueError::new_err(
            "at least one non-empty capability is required",
        ));
    }
    for version in versions.try_iter()? {
        if !version?.is_truthy()? {
            return Err(PyValueError::new_err(
                "at least one non-empty capability is required",
            ));
        }
    }
    Ok(())
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(transport_validate_route, module)?)?;
    module.add_function(wrap_pyfunction!(transport_validate_capabilities, module)?)?;
    module.add_class::<WireAdapters>()?;
    module.add_class::<TransportWireCodec>()?;
    module.add_class::<DecodedEnvelope>()?;
    Ok(())
}

#[pyclass(
    name = "DecodedEnvelope",
    module = "omni_flow.control_flow._native"
)]
struct DecodedEnvelope {
    values: Vec<Py<PyAny>>,
}
#[pymethods]
impl DecodedEnvelope {
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            values: crate::python_roles::business_values::arguments(
                py,
                args,
                kwargs,
                &[
                    "family",
                    "graph_id",
                    "target_node",
                    "sender_boot_id",
                    "origin",
                    "message",
                    "work_id",
                ],
                6,
                |i| {
                    let _ = i;
                    Ok(py.None())
                },
            )?,
        })
    }
    #[getter]
    fn family(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn graph_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn target_node(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[getter]
    fn sender_boot_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[getter]
    fn origin(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[4].clone_ref(py)
    }
    #[getter]
    fn message(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[5].clone_ref(py)
    }
    #[getter]
    fn work_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[6].clone_ref(py)
    }

    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) =
            crate::python_roles::business_values::ReprGuard::enter(slf.as_ptr() as usize)
        else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = [
            "family",
            "graph_id",
            "target_node",
            "sender_boot_id",
            "origin",
            "message",
            "work_id",
        ]
        .iter()
        .zip(values)
        .map(|(k, v)| Ok(format!("{k}={}", v.bind(py).repr()?)))
        .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("DecodedEnvelope({})", fields.join(", ")))
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in &self.values {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for v in &mut self.values {
            *v = py.None();
        }
    }
    fn __eq__(slf: Py<Self>, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        Ok(
            crate::python_roles::business_values::equal(py, &left, &right)?
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind(),
        )
    }
    fn __hash__(slf: Py<Self>, py: Python<'_>) -> PyResult<isize> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        PyTuple::new(py, values)?.hash()
    }
}

#[pyclass(module = "omni_flow.control_flow._native")]
struct TransportWireCodec {
    #[pyo3(get, set)]
    adapters: Py<WireAdapters>,
    #[pyo3(get, set)]
    capabilities: Py<PyAny>,
}
#[pymethods]
impl TransportWireCodec {
    #[new]
    #[pyo3(signature=(**kwargs))]
    fn new(py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let values = crate::python_roles::business_values::arguments(
            py,
            &PyTuple::empty(py),
            kwargs,
            &["adapters", "capabilities"],
            0,
            |i| {
                if i == 0 {
                    Ok(PyTuple::empty(py).into_any().unbind())
                } else {
                    Ok(PyTuple::new(py, [crate::protocol::PROTOCOL_VERSION])?
                        .into_any()
                        .unbind())
                }
            },
        )?;
        let adapters = Py::new(py, WireAdapters::new(py, if values[0].is_none(py) { None } else { Some(values[0].bind(py)) })?)?;
        let capabilities = PyTuple::new(
            py,
            values[1]
                .bind(py)
                .try_iter()?
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any()
        .unbind();
        Ok(Self {
            adapters,
            capabilities,
        })
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.adapters)?;
        visit.call(&self.capabilities)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        // Keep a valid empty adapter registry after cyclic collection.
        self.adapters = Py::new(
            py,
            WireAdapters {
                adapters: vec![],
                by_tag: PyDict::new(py).unbind(),
            },
        )
        .unwrap();
        self.capabilities = PyTuple::empty(py).into_any().unbind();
    }
    #[pyo3(signature=(message, *, family, graph_id, target_node, sender_boot_id, target_boot_id, origin=None, work_id=None))]
    fn encode(
        slf: Py<Self>,
        py: Python<'_>,
        message: &Bound<'_, PyAny>,
        family: &Bound<'_, PyAny>,
        graph_id: &str,
        target_node: &str,
        sender_boot_id: &str,
        target_boot_id: &str,
        origin: Option<&Bound<'_, PyAny>>,
        work_id: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        use crate::python_protocol_values::with_value;
        let (adapters, capabilities) = {
            let owner = slf.borrow(py);
            (
                owner.adapters.clone_ref(py),
                owner.capabilities.clone_ref(py),
            )
        };
        let inner = with_value(message, |value| {
            Ok(crate::python_protocol_values::EventValue {
                header: value.header.clone(),
                objects: value
                    .objects
                    .iter()
                    .map(|(k, v)| (*k, v.clone_ref(py)))
                    .collect(),
            })
        })?;
        let mut overrides = serde_json::Map::new();
        let field = match &inner.header {
            crate::protocol::Event::DataEvent(_) => Some("payload"),
            crate::protocol::Event::ResultEnvelope(_) => Some("data"),
            _ => None,
        };
        if let Some(field) = field {
            let value =
                adapters
                    .borrow(py)
                    .encode_value(py, inner.get(py, field)?.bind(py))?;
            overrides.insert(
                field.into(),
                crate::python_protocol::wire_value(py, value.bind(py))?,
            );
        }
        let event = inner.encoded(py, true, &overrides).map_err(|e| {
            crate::python_protocol_values::ProtocolCodecError::new_err(e.to_string())
        })?;
        event.validate().map_err(|e| {
            crate::python_protocol_values::ProtocolCodecError::new_err(e.to_string())
        })?;
        let family = crate::python_protocol::from_python(&family.getattr("value")?)?;
        let origin = match origin {
            None => None,
            Some(value) => {
                let endpoint = value
                    .extract::<PyRef<'_, crate::python_transport::values::PythonEndpoint>>()?;
                Some(
                    serde_json::from_value(endpoint.native_wire(py)?)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                )
            }
        };
        let wire = crate::transport::codec::TransportWireCodec {
            capabilities: capabilities.extract(py)?,
        }
        .encode(
            &event,
            family,
            graph_id,
            target_node,
            sender_boot_id,
            target_boot_id,
            origin,
            work_id,
        )
        .map_err(|e| codec_error(py, e))?;
        crate::python_payload::to_py(py, &wire)
    }
    #[pyo3(signature=(wire, *, local_boot_id, expected_family=None))]
    fn decode(
        slf: Py<Self>,
        py: Python<'_>,
        wire: &Bound<'_, PyAny>,
        local_boot_id: &str,
        expected_family: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<DecodedEnvelope> {
        let adapters = slf.borrow(py).adapters.clone_ref(py);
        let family = expected_family
            .map(|v| crate::python_protocol::from_python(&v.getattr("value")?))
            .transpose()?;
        let decoded = crate::transport::codec::TransportWireCodec::default()
            .decode(
                &crate::python_protocol::wire_value(py, wire)?,
                local_boot_id,
                family,
            )
            .map_err(|e| codec_error(py, e))?;
        let mut inner = crate::python_runtime_codec::decode_event_value(py, &decoded.message)?;
        let field = match &decoded.message {
            crate::protocol::Event::DataEvent(_) => Some("payload"),
            crate::protocol::Event::ResultEnvelope(_) => Some("data"),
            _ => None,
        };
        if let Some(field) = field {
            let value = adapters
                .borrow(py)
                .decode_value(py, inner.get(py, field)?.bind(py))?;
            inner.objects.insert(field, value);
        }
        let message = crate::python_protocol_values::allocate(py, inner)?;
        let models = py.import("omni_flow.control_flow.sdk.transport")?;
        let family = models
            .getattr("MessageFamily")?
            .call1((crate::python_protocol::to_python(py, &decoded.family)?,))?
            .unbind();
        let origin = match decoded.origin {
            None => py.None(),
            Some(v) => py
                .get_type::<crate::python_transport::values::PythonEndpoint>()
                .call1((
                    v.role,
                    v.instance_id,
                    v.boot_id,
                    v.ip,
                    crate::python_protocol::to_python(py, &v.port)?,
                    v.ipc_path,
                    crate::python_protocol::to_python(py, &v.dp_idx)?,
                ))?
                .unbind(),
        };
        Ok(DecodedEnvelope {
            values: vec![
                family,
                decoded.graph_id.into_pyobject(py)?.into_any().unbind(),
                decoded.target_node.into_pyobject(py)?.into_any().unbind(),
                decoded
                    .sender_boot_id
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                origin,
                message,
                decoded.work_id.into_pyobject(py)?.into_any().unbind(),
            ],
        })
    }
}

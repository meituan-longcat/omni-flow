//! Native timeline identities and mutable SDK event views.
//! Python lists/dicts remain user-visible business values; all interpretation,
//! intervals, validation and recording state belong to the shared Rust types.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use super::{encode, parse, values};
use crate::observability::{Event, Span, SpanKey};
use crate::python_roles::PythonRequestKey;
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyDict, PyList, PyTuple},
    PyTraverseError, PyVisit,
};

#[pyclass(
    name = "NativeSpanKey",
    frozen,
    module = "omni_flow.control_flow._native"
)]
#[derive(Clone)]
pub(super) struct NativeSpanKey {
    pub(super) key: SpanKey,
}
#[pymethods]
impl NativeSpanKey {
    #[new]
    #[pyo3(signature=(gc_id,role,node,activation_id,or_group="",session_id=""))]
    fn new(
        gc_id: &str,
        role: &str,
        node: &str,
        activation_id: &str,
        or_group: &str,
        session_id: &str,
    ) -> Self {
        Self {
            key: SpanKey {
                gc_id: gc_id.into(),
                role: role.into(),
                node: node.into(),
                activation_id: activation_id.into(),
                or_group: or_group.into(),
                session_id: session_id.into(),
            },
        }
    }
    #[staticmethod]
    #[pyo3(signature=(request_key,role,node,activation_id,or_group=""))]
    fn for_request(
        request_key: &PythonRequestKey,
        role: &str,
        node: &str,
        activation_id: &str,
        or_group: &str,
    ) -> Self {
        Self {
            key: SpanKey::for_request(&request_key.request, role, node, activation_id, or_group),
        }
    }
    #[getter]
    fn gc_id(&self) -> &str {
        &self.key.gc_id
    }
    #[getter]
    fn role(&self) -> &str {
        &self.key.role
    }
    #[getter]
    fn node(&self) -> &str {
        &self.key.node
    }
    #[getter]
    fn activation_id(&self) -> &str {
        &self.key.activation_id
    }
    #[getter]
    fn or_group(&self) -> &str {
        &self.key.or_group
    }
    #[getter]
    fn session_id(&self) -> &str {
        &self.key.session_id
    }
    #[getter]
    fn request_key(&self) -> Option<PythonRequestKey> {
        self.key
            .request_key()
            .map(|request| PythonRequestKey { request })
    }
    fn _asdict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        values::output(py, &encode(&self.key)?)
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyTuple::new(
            py,
            [
                &self.key.gc_id,
                &self.key.role,
                &self.key.node,
                &self.key.activation_id,
                &self.key.or_group,
                &self.key.session_id,
            ],
        )?
        .hash()
    }
    fn __richcmp__(&self, other: &Self, op: CompareOp) -> bool {
        match op {
            CompareOp::Eq => self.key == other.key,
            CompareOp::Ne => self.key != other.key,
            _ => false,
        }
    }
}

#[pyclass(
    name = "NativeTimelineEvent",
    weakref,
    module = "omni_flow.control_flow._native"
)]
pub(super) struct NativeTimelineEvent {
    #[pyo3(get)]
    tag: String,
    #[pyo3(get)]
    ts: f64,
    #[pyo3(get)]
    seq: u64,
    #[pyo3(get)]
    attrs: Option<Py<PyDict>>,
}
impl NativeTimelineEvent {
    fn event(&self, py: Python<'_>) -> PyResult<Event> {
        Ok(Event {
            tag: self.tag.clone(),
            ts: self.ts,
            seq: self.seq,
            attrs: self
                .attrs
                .as_ref()
                .map(|attrs| parse(values::input(attrs.bind(py).as_any())?))
                .transpose()?,
        })
    }
    fn from_event(py: Python<'_>, event: Event) -> PyResult<Self> {
        Ok(Self {
            tag: event.tag,
            ts: event.ts,
            seq: event.seq,
            attrs: event
                .attrs
                .map(|attrs| values::output(py, &encode(attrs)?)?.extract::<Py<PyDict>>(py))
                .transpose()?,
        })
    }
}
#[pymethods]
impl NativeTimelineEvent {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(attrs) = &self.attrs {
            visit.call(attrs)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.attrs = None;
    }
    #[new]
    #[pyo3(signature=(tag,ts,seq,attrs=None))]
    fn new(tag: String, ts: f64, seq: u64, attrs: Option<Py<PyDict>>) -> Self {
        Self {
            tag,
            ts,
            seq,
            attrs,
        }
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        values::output(py, &encode(self.event(py)?)?)
    }
}

#[pyclass(
    name = "NativeSpan",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(super) struct NativeSpan {
    #[pyo3(get, set)]
    span_key: Py<NativeSpanKey>,
    #[pyo3(get, set)]
    events: Py<PyList>,
    #[pyo3(get, set)]
    remote_send_wall: Option<f64>,
    #[pyo3(get, set)]
    arrive_wall: Option<f64>,
    #[pyo3(get, set)]
    values: Py<PyList>,
    #[pyo3(get, set)]
    closed: bool,
}
impl NativeSpan {
    pub(super) fn span(&self, py: Python<'_>) -> PyResult<Span> {
        let events = self
            .events
            .bind(py)
            .iter()
            .map(|event| event.extract::<PyRef<'_, NativeTimelineEvent>>()?.event(py))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Span {
            span_key: self.span_key.borrow(py).key.clone(),
            events,
            remote_send_wall: self.remote_send_wall,
            arrive_wall: self.arrive_wall,
            values: self.values.bind(py).extract()?,
            closed: self.closed,
        })
    }
    pub(super) fn from_span(py: Python<'_>, span: Span) -> PyResult<Self> {
        let events = PyList::empty(py);
        for event in span.events {
            events.append(Py::new(py, NativeTimelineEvent::from_event(py, event)?)?)?;
        }
        Ok(Self {
            span_key: Py::new(py, NativeSpanKey { key: span.span_key })?,
            events: events.unbind(),
            remote_send_wall: span.remote_send_wall,
            arrive_wall: span.arrive_wall,
            values: PyList::new(py, span.values)?.unbind(),
            closed: span.closed,
        })
    }
}
#[pymethods]
impl NativeSpan {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.span_key)?;
        visit.call(&self.events)?;
        visit.call(&self.values)?;
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        // Keep valid typed slots if a business payload finalizer resurrects us.
        self.events = PyList::empty(py).unbind();
        self.values = PyList::empty(py).unbind();
    }
    #[new]
    #[pyo3(signature=(span_key,events=None,remote_send_wall=None,arrive_wall=None,values=None,closed=false))]
    fn new(
        py: Python<'_>,
        span_key: Py<NativeSpanKey>,
        events: Option<Py<PyList>>,
        remote_send_wall: Option<f64>,
        arrive_wall: Option<f64>,
        values: Option<Py<PyList>>,
        closed: bool,
    ) -> Self {
        Self {
            span_key,
            events: events.unwrap_or_else(|| PyList::empty(py).unbind()),
            remote_send_wall,
            arrive_wall,
            values: values.unwrap_or_else(|| PyList::empty(py).unbind()),
            closed,
        }
    }
    #[staticmethod]
    fn from_dict(raw: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_span(raw.py(), parse(values::input(raw)?)?)
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        values::output(py, &encode(self.span(py)?)?)
    }
    fn intervals(&self, py: Python<'_>) -> PyResult<Vec<(String, String, f64)>> {
        let span = self.span(py)?;
        Ok(py.without_gil(|| span.intervals()))
    }
    fn metric_intervals(&self, py: Python<'_>) -> PyResult<Vec<(String, f64)>> {
        let span = self.span(py)?;
        Ok(py.without_gil(|| span.metric_intervals()))
    }
    fn total_dt(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        let span = self.span(py)?;
        Ok(py.without_gil(|| span.total_dt()))
    }
    fn cross_role_dt(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        let span = self.span(py)?;
        Ok(py.without_gil(|| span.cross_role_dt()))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeSpanKey>()?;
    module.add_class::<NativeTimelineEvent>()?;
    module.add_class::<NativeSpan>()?;
    Ok(())
}

// Request traces are explicit Python dictionary exports; preserve SDK tuple
// values without a Python postprocessing loop or re-parsing native statistics.
pub(super) fn trace_output(
    py: Python<'_>,
    trace: Option<crate::observability::trace::RequestTrace>,
) -> PyResult<Py<PyAny>> {
    let Some(trace) = trace else {
        return Ok(py.None());
    };
    let result = values::output(py, &encode(&trace)?)?;
    let mapping = result.bind(py).downcast::<PyDict>()?;
    let spans = mapping.get_item("spans")?.unwrap();
    for (output, span) in spans.try_iter()?.zip(trace.spans) {
        output?
            .downcast::<PyDict>()?
            .set_item("values", PyList::new(py, span.values)?)?;
    }
    Ok(result)
}

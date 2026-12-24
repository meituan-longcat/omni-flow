//! Native ownership of opaque Python business metadata. No serialization is used.
use super::PythonRequestKey;
use crate::protocol::RequestKey;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyString, PyTuple, PyType},
    PyTraverseError, PyVisit,
};

thread_local! { static REPR_ACTIVE: std::cell::RefCell<std::collections::HashSet<usize>> = std::cell::RefCell::new(std::collections::HashSet::new()); }
pub(crate) struct ReprGuard(usize);
impl ReprGuard {
    pub(crate) fn enter(identity: usize) -> Option<Self> {
        REPR_ACTIVE
            .with(|active| active.borrow_mut().insert(identity))
            .then_some(Self(identity))
    }
}
impl Drop for ReprGuard {
    fn drop(&mut self) {
        REPR_ACTIVE.with(|active| {
            active.borrow_mut().remove(&self.0);
        });
    }
}

pub(crate) fn arguments(
    _py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
    names: &[&str],
    required: usize,
    default: impl Fn(usize) -> PyResult<Py<PyAny>>,
) -> PyResult<Vec<Py<PyAny>>> {
    if args.len() > names.len() {
        return Err(PyTypeError::new_err("too many positional arguments"));
    }
    let mut values: Vec<Option<Py<PyAny>>> = (0..names.len()).map(|_| None).collect();
    for (i, value) in args.iter().enumerate() {
        values[i] = Some(value.unbind());
    }
    if let Some(kwargs) = kwargs {
        for (key, value) in kwargs.iter() {
            let key: String = key.extract()?;
            let i = names
                .iter()
                .position(|name| *name == key)
                .ok_or_else(|| PyTypeError::new_err(format!("unexpected argument {key:?}")))?;
            if values[i].is_some() {
                return Err(PyTypeError::new_err(format!("multiple values for {key:?}")));
            }
            values[i] = Some(value.unbind());
        }
    }
    values
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            v.map(Ok).unwrap_or_else(|| {
                if i < required {
                    Err(PyTypeError::new_err(format!(
                        "missing required argument {:?}",
                        names[i]
                    )))
                } else {
                    default(i)
                }
            })
        })
        .collect()
}
pub(crate) fn mapping(py: Python<'_>, names: &[&str], values: &[Py<PyAny>]) -> PyResult<Py<PyAny>> {
    let result = PyDict::new(py);
    for (name, value) in names.iter().zip(values) {
        result.set_item(*name, value)?;
    }
    Ok(result.into_any().unbind())
}
pub(crate) fn equal(py: Python<'_>, left: &[Py<PyAny>], right: &[Py<PyAny>]) -> PyResult<bool> {
    PyTuple::new(py, left)?.eq(PyTuple::new(py, right)?)
}

const REQUESTMETA_FIELDS: &[&str] = &[
    "session_id",
    "dp_room",
    "meta",
    "user_meta",
    "gc_id",
    "config_from_graph",
];
#[pyclass(
    name = "RequestMeta",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonRequestMeta {
    pub(crate) values: Vec<Py<PyAny>>,
}
#[pymethods]
impl PythonRequestMeta {
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            values: arguments(py, args, kwargs, REQUESTMETA_FIELDS, 0, |i| match i {
                0 => Ok(PyString::new(py, "").into_any().unbind()),
                1 => Ok(0i64.into_pyobject(py)?.into_any().unbind()),
                2 | 3 | 5 => Ok(PyDict::new(py).into_any().unbind()),
                _ => Ok(py.None()),
            })?,
        })
    }
    fn __reduce__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = slf.borrow(py).values.iter().map(|value| value.clone_ref(py)).collect::<Vec<_>>();
        // Restore state after memoizing the new instance. Constructor arguments
        // cannot preserve a metadata container referencing this RequestMeta.
        Ok((slf.bind(py).get_type(), PyTuple::empty(py), PyTuple::new(py, values)?)
            .into_pyobject(py)?.into_any().unbind())
    }
    fn __setstate__(&mut self, state: &Bound<'_, PyTuple>) -> PyResult<()> {
        if state.len() != REQUESTMETA_FIELDS.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("invalid RequestMeta pickle state"));
        }
        self.values = state.iter().map(Bound::unbind).collect();
        Ok(())
    }
    #[getter]
    fn session_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[setter]
    fn set_session_id(&mut self, value: Py<PyAny>) {
        self.values[0] = value;
    }
    #[getter]
    fn dp_room(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[setter]
    fn set_dp_room(&mut self, value: Py<PyAny>) {
        self.values[1] = value;
    }
    #[getter]
    fn meta(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[setter]
    fn set_meta(&mut self, value: Py<PyAny>) {
        self.values[2] = value;
    }
    #[getter]
    fn user_meta(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[setter]
    fn set_user_meta(&mut self, value: Py<PyAny>) {
        self.values[3] = value;
    }
    #[getter]
    fn gc_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[4].clone_ref(py)
    }
    #[setter]
    fn set_gc_id(&mut self, value: Py<PyAny>) {
        self.values[4] = value;
    }
    #[getter]
    fn config_from_graph(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[5].clone_ref(py)
    }
    #[setter]
    fn set_config_from_graph(&mut self, value: Py<PyAny>) {
        self.values[5] = value;
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in &self.values {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn __eq__(slf: Py<Self>, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        let right = other
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        equal(py, &left, &right)
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = REQUESTMETA_FIELDS
            .iter()
            .zip(values)
            .map(|(k, v)| Ok(format!("{k}={}", v.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("RequestMeta({})", fields.join(", ")))
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, REQUESTMETA_FIELDS, &self.values)
    }
    #[getter]
    fn request_key(&self, py: Python<'_>) -> PyResult<Option<PythonRequestKey>> {
        if !self.values[0].bind(py).is_truthy()? || !self.values[4].bind(py).is_truthy()? {
            return Ok(None);
        }
        let session: String = self.values[0].extract(py)?;
        let gc: Option<String> = self.values[4].extract(py)?;
        match gc.filter(|v| !v.is_empty()) {
            Some(gc) if !session.is_empty() => Ok(Some(PythonRequestKey {
                request: RequestKey::new(session, gc)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            })),
            _ => Ok(None),
        }
    }
}

const FORWARDINVOCATION_FIELDS: &[&str] = &[
    "request",
    "node_key",
    "activation_id",
    "group_id",
    "user_meta",
    "config",
    "base_path",
    "cancellation",
    "timeline",
];
#[pyclass(
    name = "ForwardInvocation",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonForwardInvocation {
    pub(crate) values: Vec<Py<PyAny>>,
}
#[pymethods]
impl PythonForwardInvocation {
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            values: arguments(py, args, kwargs, FORWARDINVOCATION_FIELDS, 7, |_i| {
                Ok(py.None())
            })?,
        })
    }
    #[getter]
    fn request(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn node_key(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn activation_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[getter]
    fn group_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[getter]
    fn user_meta(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[4].clone_ref(py)
    }
    #[getter]
    fn config(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[5].clone_ref(py)
    }
    #[getter]
    fn base_path(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[6].clone_ref(py)
    }
    #[getter]
    fn cancellation(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[7].clone_ref(py)
    }
    #[getter]
    fn timeline(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[8].clone_ref(py)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in &self.values {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn __eq__(slf: Py<Self>, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        let right = other
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        equal(py, &left, &right)
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = FORWARDINVOCATION_FIELDS
            .iter()
            .zip(values)
            .map(|(k, v)| Ok(format!("{k}={}", v.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("ForwardInvocation({})", fields.join(", ")))
    }
    fn request_meta(&self, py: Python<'_>) -> PyResult<PythonRequestMeta> {
        let request = self.values[0].bind(py);
        let user = self.values[4].bind(py);
        let builtins = py.import("builtins")?;
        let room = builtins
            .getattr("int")?
            .call1((user.call_method1("get", ("dp_room", 0))?,))?;
        let meta = builtins
            .getattr("dict")?
            .call1((user.call_method1("get", ("_request_meta", PyDict::new(py)))?,))?;
        let filtered = PyDict::new(py);
        for pair in user.call_method0("items")?.try_iter()? {
            let pair = pair?;
            let key = pair.get_item(0)?;
            if !key.eq("_request_meta")? && !key.eq("dp_room")? {
                filtered.set_item(key, pair.get_item(1)?)?;
            }
        }
        let config = builtins
            .getattr("dict")?
            .call1((self.values[5].bind(py),))?;
        Ok(PythonRequestMeta {
            values: vec![
                request.getattr("session_id")?.unbind(),
                room.unbind(),
                meta.unbind(),
                filtered.into_any().unbind(),
                request.getattr("gc_id")?.unbind(),
                config.unbind(),
            ],
        })
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyTuple::new(py, &self.values)?.hash()
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonRequestMeta>()?;
    module.add_class::<PythonForwardInvocation>()?;
    module.add_class::<PythonGraphCallResult>()?;
    Ok(())
}

const RESULT_FIELDS: &[&str] = &[
    "success",
    "session_id",
    "gc_id",
    "wait_outputs_or",
    "finish_flags_or",
    "error",
    "resource_free_fn",
];
#[pyclass(
    name = "GraphCallResultData",
    module = "omni_flow.control_flow._native",
    subclass,
    weakref
)]
struct PythonGraphCallResult {
    values: Vec<Py<PyAny>>,
    // The native envelope kind is preserved independently of mutable business
    // dictionaries. Explicit internal construction may supply the same kind.
    kind: crate::protocol::ResultKind,
    gate: crate::roles::models::ReleaseGate,
}
#[pymethods]
impl PythonGraphCallResult {
    #[new]
    #[pyo3(signature=(*args, kind=None, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kind: Option<&str>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, RESULT_FIELDS, 3, |i| {
            Ok(if i == 3 || i == 4 {
                PyDict::new(py).into_any().unbind()
            } else { py.None() })
        })?;
        use crate::protocol::ResultKind;
        let kind = match kind {
            Some("wait") => ResultKind::Wait,
            Some("finish") => ResultKind::BusinessFinish,
            Some("error") => ResultKind::Error,
            Some("system_finish") => ResultKind::SystemFinish,
            Some(kind) => return Err(PyValueError::new_err(format!("unknown result kind {kind:?}"))),
            None if !values[0].bind(py).is_truthy()? => ResultKind::Error,
            None if values[4].bind(py).is_truthy()? => ResultKind::BusinessFinish,
            None => ResultKind::Wait,
        };
        Ok(Self { values, kind, gate: crate::roles::models::ReleaseGate::default() })
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in &self.values {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let result = mapping(py, &RESULT_FIELDS[..6], &self.values[..6])?;
        result.bind(py).set_item("kind", self.kind.as_str())?;
        Ok(result)
    }
    #[getter]
    fn is_system_finish(&self) -> bool {
        self.kind == crate::protocol::ResultKind::SystemFinish
    }
    #[getter]
    fn kind(&self) -> &'static str { self.kind.as_str() }
    #[getter]
    fn _released(&self) -> bool {
        self.gate.released()
    }
    fn release(slf: Py<Self>, py: Python<'_>) -> PyResult<()> {
        let callback = {
            let mut owner = slf.borrow_mut(py);
            if !owner.gate.claim() {
                return Ok(());
            }
            std::mem::replace(&mut owner.values[6], py.None())
        };
        if !callback.is_none(py) {
            callback.call1(py, (slf,))?;
        }
        Ok(())
    }
    fn __eq__(slf: Py<Self>, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let released = slf.borrow(py).gate.released();
        let kind = slf.borrow(py).kind;
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(false);
        };
        if released != other.gate.released() || kind != other.kind {
            return Ok(false);
        }
        let right = other
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        equal(py, &left, &right)
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf.borrow(py).values[..6]
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let mut fields = RESULT_FIELDS
            .iter()
            .zip(values)
            .map(|(k, v)| Ok(format!("{k}={}", v.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        fields.push(format!("kind={:?}", slf.borrow(py).kind.as_str()));
        Ok(format!("GraphCallResult({})", fields.join(", ")))
    }
    #[classmethod]
    #[pyo3(signature=(envelope, *, resource_free_fn=None))]
    fn from_envelope(
        cls: &Bound<'_, PyType>,
        py: Python<'_>,
        envelope: &Bound<'_, PyAny>,
        resource_free_fn: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if let Ok(event) =
            envelope.extract::<PyRef<'_, crate::python_protocol_values::PythonResultEnvelope>>()
        {
            if let crate::protocol::Event::ResultEnvelope(result) = &event.inner.header {
                let kind = result.kind;
                let session = result.request.session_id().to_owned();
                let gc = result.request.gc_id().to_owned();
                let success = result.success.unwrap_or(false);
                let error = result.error.clone();
                let data = event.inner.get(py, "data")?;
                drop(event);
                let empty = || PyDict::new(py).into_any();
                use crate::protocol::events::ResultKind;
                let (success, wait, finish, error) = match kind {
                    ResultKind::Wait => (
                        true,
                        py.get_type::<PyDict>().call1((data,))?,
                        empty(),
                        py.None().into_bound(py),
                    ),
                    ResultKind::BusinessFinish => (
                        true,
                        empty(),
                        py.get_type::<PyDict>().call1((data,))?,
                        py.None().into_bound(py),
                    ),
                    ResultKind::Error => {
                        let error = if let Some(error) = error.filter(|e| !e.is_empty()) {
                            PyString::new(py, &error).into_any()
                        } else {
                            data.bind(py)
                                .call_method1("get", ("error_msg", "unknown"))?
                                .str()?
                                .into_any()
                        };
                        (false, empty(), empty(), error)
                    }
                    ResultKind::SystemFinish => {
                        let tail=data.bind(py).call_method1("get", ("_omni_result_tail",PyDict::new(py)))?;
                        let finish = PyDict::new(py);
                        finish.set_item(
                            crate::protocol::events::SYSTEM_FINISH,
                            pyo3::types::PyList::empty(py),
                        )?;
                        (
                            success,
                            tail,
                            finish.into_any(),
                            error.into_pyobject(py)?.into_any(),
                        )
                    }
                };
                let kwargs = PyDict::new(py);
                kwargs.set_item("kind", kind.as_str())?;
                return Ok(cls
                    .call((success, session, gc, wait, finish, error, resource_free_fn), Some(&kwargs))?
                    .unbind());
            }
        }
        let raw_kind = envelope.getattr("kind")?;
        let kind = get_or(&raw_kind, "value", &raw_kind)?
            .str()?
            .to_str()?
            .to_owned();
        let request = envelope.getattr("request")?;
        let session = request.getattr("session_id")?;
        let gc = request.getattr("gc_id")?;
        let empty = || PyDict::new(py).into_any();
        let copy_data = || py.get_type::<PyDict>().call1((envelope.getattr("data")?,));
        let (success, wait, finish, error) = match kind.as_str() {
            "wait" => (true, copy_data()?, empty(), py.None().into_bound(py)),
            "finish" => (true, empty(), copy_data()?, py.None().into_bound(py)),
            "error" => {
                let error = envelope.getattr("error")?;
                let error = if error.is_truthy()? {
                    error
                } else {
                    envelope
                        .getattr("data")?
                        .call_method1("get", ("error_msg", "unknown"))?
                        .str()?
                        .into_any()
                };
                (false, empty(), empty(), error)
            }
            "system_finish" => {
                let success = envelope.getattr("success")?.is_truthy()?;
                let error = envelope.getattr("error")?;
                let finish = PyDict::new(py);
                finish.set_item(
                    crate::protocol::events::SYSTEM_FINISH,
                    pyo3::types::PyList::empty(py),
                )?;
                (success, empty(), finish.into_any(), error)
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown result kind {kind:?}"
                )))
            }
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("kind", kind)?;
        Ok(cls
            .call((success, session, gc, wait, finish, error, resource_free_fn), Some(&kwargs))?
            .into_any()
            .unbind())
    }
    #[getter]
    fn success(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[setter]
    fn set_success(&mut self, value: Py<PyAny>) {
        self.values[0] = value;
    }
    #[getter]
    fn session_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[setter]
    fn set_session_id(&mut self, value: Py<PyAny>) {
        self.values[1] = value;
    }
    #[getter]
    fn gc_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[setter]
    fn set_gc_id(&mut self, value: Py<PyAny>) {
        self.values[2] = value;
    }
    #[getter]
    fn wait_outputs_or(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[setter]
    fn set_wait_outputs_or(&mut self, value: Py<PyAny>) {
        self.values[3] = value;
    }
    #[getter]
    fn finish_flags_or(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[4].clone_ref(py)
    }
    #[setter]
    fn set_finish_flags_or(&mut self, value: Py<PyAny>) {
        self.values[4] = value;
    }
    #[getter]
    fn error(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[5].clone_ref(py)
    }
    #[setter]
    fn set_error(&mut self, value: Py<PyAny>) {
        self.values[5] = value;
    }
    #[getter]
    fn resource_free_fn(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[6].clone_ref(py)
    }
    #[setter]
    fn set_resource_free_fn(&mut self, value: Py<PyAny>) {
        self.values[6] = value;
    }
}
fn get_or<'py>(
    object: &Bound<'py, PyAny>,
    name: &str,
    default: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    match object.getattr(name) {
        Ok(value) => Ok(value),
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyAttributeError>(object.py()) => {
            Ok(default.clone())
        }
        Err(e) => Err(e),
    }
}

use super::business_values::{arguments, equal};
use crate::roles::cancellation::{HookOutcome, HookResult};
use pyo3::{
    prelude::*,
    types::{PyDict, PyString, PyTuple},
    PyTraverseError, PyVisit,
};

#[pyclass(
    name = "CancelReceipt",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonCancelReceipt {
    values: Vec<Py<PyAny>>,
}
#[pymethods]
impl PythonCancelReceipt {
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            values: arguments(
                py,
                args,
                kwargs,
                &[
                    "cancel_id",
                    "state",
                    "target_gc_ids",
                    "expected_instances",
                    "acked_instances",
                    "failures",
                ],
                2,
                |_i| {
                    let i = _i;
                    if i == 5 {
                        Ok(PyDict::new(py).into_any().unbind())
                    } else {
                        Ok(PyTuple::empty(py).into_any().unbind())
                    }
                },
            )?,
        })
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
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyTuple::new(py, &self.values)?.hash()
    }
    #[getter]
    fn cancel_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn state(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn target_gc_ids(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[getter]
    fn expected_instances(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[getter]
    fn acked_instances(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[4].clone_ref(py)
    }
    #[getter]
    fn failures(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[5].clone_ref(py)
    }
}

#[pyclass(
    name = "InterfaceCancelContext",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonInterfaceCancelContext {
    values: Vec<Py<PyAny>>,
    pub(crate) continuation:Option<std::sync::Weak<crate::python_cancel::HookContinuation>>,
}
impl PythonInterfaceCancelContext {
    pub(crate) fn from_native(py: Python<'_>, context: crate::roles::cancellation::InterfaceCancelContext) -> PyResult<Self> {
        Ok(Self { continuation:None,values: vec![
            Py::new(py, crate::python_roles::PythonRequestKey {request: context.request})?.into_any(),
            context.cancel_id.into_pyobject(py)?.into_any().unbind(),
            context.reason.into_pyobject(py)?.into_any().unbind(),
            context.role.into_pyobject(py)?.into_any().unbind(),
            context.interface_name.into_pyobject(py)?.into_any().unbind(),
            PyTuple::new(py, context.node_keys)?.into_any().unbind(),
            PyTuple::new(py, context.activation_ids)?.into_any().unbind(),
            PyTuple::new(py, context.dp_indices)?.into_any().unbind(),
            context.release_session.into_pyobject(py)?.to_owned().into_any().unbind(),
        ] })
    }
    pub(crate) fn native(&self, py: Python<'_>) -> PyResult<crate::roles::cancellation::InterfaceCancelContext> {
        Ok(crate::roles::cancellation::InterfaceCancelContext {release_session:self.values[8].extract(py)?,
            request:self.values[0].extract::<PyRef<crate::python_roles::PythonRequestKey>>(py)?.request.clone(),
            cancel_id:self.values[1].extract(py)?,reason:self.values[2].extract(py)?,
            role:self.values[3].extract(py)?,interface_name:self.values[4].extract(py)?,
            node_keys:self.values[5].extract(py)?,activation_ids:self.values[6].extract(py)?,dp_indices:self.values[7].extract(py)?,
        })
    }
}
#[pymethods]
impl PythonInterfaceCancelContext {
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            continuation:None,
            values: arguments(
                py,
                args,
                kwargs,
                &[
                    "request",
                    "cancel_id",
                    "reason",
                    "role",
                    "interface_name",
                    "node_keys",
                    "activation_ids",
                    "dp_indices",
                    "release_session",
                ],
                5,
                |i| if i==8 {Ok(false.into_pyobject(py)?.to_owned().into_any().unbind())} else {Ok(PyTuple::empty(py).into_any().unbind())},
            )?,
        })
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
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyTuple::new(py, &self.values)?.hash()
    }
    #[getter]
    fn request(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn cancel_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn reason(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[getter]
    fn role(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[getter]
    fn interface_name(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[4].clone_ref(py)
    }
    #[getter]
    fn node_keys(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[5].clone_ref(py)
    }
    #[getter]
    fn activation_ids(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[6].clone_ref(py)
    }
    #[getter]
    fn release_session(&self, py: Python<'_>) -> Py<PyAny> {self.values[8].clone_ref(py)}
    #[getter]
    fn dp_indices(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[7].clone_ref(py)
    }
}

#[pyclass(
    name = "CancelHook",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonCancelHook {
    values: Vec<Py<PyAny>>,
}
#[pymethods]
impl PythonCancelHook {
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            values: arguments(
                py,
                args,
                kwargs,
                &["interface_name", "function", "style"],
                3,
                |_i| Ok(py.None()),
            )?,
        })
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
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyTuple::new(py, &self.values)?.hash()
    }
    #[getter]
    fn interface_name(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn function(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn style(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
}

#[pyclass(
    name = "HookResult",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonHookResult {
    values: Vec<Py<PyAny>>,
}
#[pymethods]
impl PythonHookResult {
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            values: arguments(py, args, kwargs, &["outcome", "detail"], 1, |_i| {
                Ok(PyString::new(py, "").into_any().unbind())
            })?,
        })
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
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyTuple::new(py, &self.values)?.hash()
    }
    #[getter]
    fn outcome(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn detail(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn ok(&self, py: Python<'_>) -> PyResult<bool> {
        let outcome: String = self.values[0].bind(py).getattr("value")?.extract()?;
        let outcome: HookOutcome = serde_json::from_value(serde_json::Value::String(outcome))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(HookResult {
            outcome,
            detail: String::new(),
        }
        .ok())
    }
}
impl PythonHookResult {
    pub(crate) fn native(&self, py: Python<'_>) -> PyResult<HookResult> {
        let outcome: String = self.values[0].bind(py).getattr("value")?.extract()?;
        Ok(HookResult {
            outcome: serde_json::from_value(serde_json::Value::String(outcome))
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
            detail: self.values[1].extract(py)?,
        })
    }
    pub(crate) fn from_native(py: Python<'_>, result: HookResult) -> PyResult<Self> {
        let outcome = match result.outcome {
            HookOutcome::NotConfigured => "not_configured",
            HookOutcome::Succeeded => "succeeded",
            HookOutcome::Failed => "failed",
            HookOutcome::TimedOut => "timed_out",
        };
        Ok(Self {
            values: vec![
                py.import("omni_flow.control_flow.sdk.role_lifecycle")?
                    .getattr("HookOutcome")?
                    .call1((outcome,))?
                    .unbind(),
                PyString::new(py, &result.detail).into_any().unbind(),
            ],
        })
    }
}
pyo3::create_exception!(
    omni_flow.control_flow._native,
    HookSignatureError,
    pyo3::exceptions::PyTypeError
);
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonActivationCancelProbe>()?;
    module.add_class::<PythonCancelReceipt>()?;
    module.add_class::<PythonInterfaceCancelContext>()?;
    module.add_class::<PythonCancelHook>()?;
    module.add_class::<PythonHookResult>()?;
    module.add(
        "HookSignatureError",
        module.py().get_type::<HookSignatureError>(),
    )?;
    Ok(())
}

#[pyclass(
    name = "ActivationCancelProbe",
    module = "omni_flow.control_flow._native"
)]
struct PythonActivationCancelProbe {
    cache: super::PythonActivationCancelCache,
    checker: Option<Py<PyAny>>,
}
#[pymethods]
impl PythonActivationCancelProbe {
    #[new]
    #[pyo3(signature=(checker, *, active_cache_ms=omni_native_runtime::bindings::python::with_python(|py|20.0_f64.into_pyobject(py).unwrap().into_any().unbind()), cancelled_ttl_s=omni_native_runtime::bindings::python::with_python(|py|300.0_f64.into_pyobject(py).unwrap().into_any().unbind()), limit=omni_native_runtime::bindings::python::with_python(|py|4096_i64.into_pyobject(py).unwrap().into_any().unbind())))]
    fn new(
        py: Python<'_>,
        checker: Py<PyAny>,
        active_cache_ms: Py<PyAny>,
        cancelled_ttl_s: Py<PyAny>,
        limit: Py<PyAny>,
    ) -> PyResult<Self> {
        let builtins = py.import("builtins")?;
        let active_cache_ms = builtins
            .getattr("float")?
            .call1((active_cache_ms,))?
            .extract()?;
        let cancelled_ttl_s = builtins
            .getattr("float")?
            .call1((cancelled_ttl_s,))?
            .extract()?;
        let limit = builtins
            .getattr("max")?
            .call1((1, builtins.getattr("int")?.call1((limit,))?))?
            .extract()?;
        Ok(Self {
            cache: super::PythonActivationCancelCache::new(active_cache_ms, cancelled_ttl_s, limit),
            checker: Some(checker),
        })
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(checker) = &self.checker {
            visit.call(checker)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.checker = None;
    }
    fn __call__(&self, request: &Bound<'_, super::PythonRequestKey>) -> PyResult<bool> {
        let checker = self.checker.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("cancel checker has been released")
        })?;
        self.cache.check(request, checker.bind(request.py()))
    }
    fn mark_cancelled(&self, request: &super::PythonRequestKey) -> PyResult<()> {
        self.cache.mark_cancelled(request)
    }
    fn __len__(&self) -> PyResult<usize> {
        self.cache.__len__()
    }
    fn cached_entry(&self, request: &super::PythonRequestKey) -> PyResult<(bool, f64)> {
        self.cache.__getitem__(request)
    }
}

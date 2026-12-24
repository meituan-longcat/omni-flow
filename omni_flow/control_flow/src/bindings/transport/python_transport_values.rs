//! Python business transport values owned directly by native classes.
//! Preserve Python identity, numeric equality/hash, and mutable callback fields.
use crate::python_roles::business_values::{arguments, equal, mapping, ReprGuard};
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyDict, PyString, PyTuple},
    PyTraverseError, PyVisit,
};

const HANDLERSET_FIELDS: &[&str] = &[
    "on_data",
    "on_settlement",
    "on_lease",
    "on_result",
    "on_work",
    "on_delivery_begin",
    "on_delivery_end",
    "on_resource_activity",
    "owner_context",
];
#[pyclass(
    name = "HandlerSet",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonHandlerSet {
    values: Vec<Py<PyAny>>,
}
impl PythonHandlerSet {
    fn validate(py: Python<'_>, values: &[Py<PyAny>]) -> PyResult<()> {
        let _ = (py, values);
        Ok(())
    }
}
#[pymethods]
impl PythonHandlerSet {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, HANDLERSET_FIELDS, 0, |index| {
            Ok(match index {
                _ => py.None(),
            })
        })?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    #[getter]
    fn on_data(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[setter]
    fn set_on_data(&mut self, value: Py<PyAny>) {
        self.values[0] = value;
    }
    #[getter]
    fn on_settlement(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[setter]
    fn set_on_settlement(&mut self, value: Py<PyAny>) {
        self.values[1] = value;
    }
    #[getter]
    fn on_lease(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[setter]
    fn set_on_lease(&mut self, value: Py<PyAny>) {
        self.values[2] = value;
    }
    #[getter]
    fn on_result(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[setter]
    fn set_on_result(&mut self, value: Py<PyAny>) {
        self.values[3] = value;
    }
    #[getter]
    fn on_work(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[4].clone_ref(py)
    }
    #[setter]
    fn set_on_work(&mut self, value: Py<PyAny>) {
        self.values[4] = value;
    }
    #[getter]
    fn on_delivery_begin(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[5].clone_ref(py)
    }
    #[setter]
    fn set_on_delivery_begin(&mut self, value: Py<PyAny>) {
        self.values[5] = value;
    }
    #[getter]
    fn on_delivery_end(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[6].clone_ref(py)
    }
    #[setter]
    fn set_on_delivery_end(&mut self, value: Py<PyAny>) {
        self.values[6] = value;
    }
    #[getter]
    fn on_resource_activity(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[7].clone_ref(py)
    }
    #[setter]
    fn set_on_resource_activity(&mut self, value: Py<PyAny>) {
        self.values[7] = value;
    }
    #[getter]
    fn owner_context(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[8].clone_ref(py)
    }
    #[setter]
    fn set_owner_context(&mut self, value: Py<PyAny>) {
        self.values[8] = value;
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in &self.values {
            visit.call(value)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn __richcmp__(
        slf: Py<Self>,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        let result = match op {
            CompareOp::Eq => equal(py, &left, &right)?,
            CompareOp::Ne => !equal(py, &left, &right)?,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, HANDLERSET_FIELDS, &self.values)
    }
    #[pyo3(signature=(**changes))]
    fn replace(
        slf: Py<Self>,
        py: Python<'_>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let values = arguments(
            py,
            &PyTuple::empty(py),
            changes,
            HANDLERSET_FIELDS,
            0,
            |i| Ok(values[i].clone_ref(py)),
        )?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = HANDLERSET_FIELDS
            .iter()
            .zip(values)
            .map(|(key, value)| Ok(format!("{key}={}", value.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("HandlerSet({})", fields.join(", ")))
    }
    fn __reduce__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        Ok((slf.bind(py).get_type(), PyTuple::new(py, values)?)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
}

const RETIREMENTLEASE_FIELDS: &[&str] = &["request", "generation", "lease_id"];
#[pyclass(
    name = "RetirementLease",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonRetirementLease {
    values: Vec<Py<PyAny>>,
}
impl PythonRetirementLease {
    fn validate(py: Python<'_>, values: &[Py<PyAny>]) -> PyResult<()> {
        let _ = (py, values);
        Ok(())
    }
}
#[pymethods]
impl PythonRetirementLease {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, RETIREMENTLEASE_FIELDS, 3, |index| {
            Ok(match index {
                _ => py.None(),
            })
        })?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    #[getter]
    fn request(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn generation(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn lease_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in &self.values {
            visit.call(value)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn __richcmp__(
        slf: Py<Self>,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        let result = match op {
            CompareOp::Eq => equal(py, &left, &right)?,
            CompareOp::Ne => !equal(py, &left, &right)?,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn __hash__(slf: Py<Self>, py: Python<'_>) -> PyResult<isize> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        PyTuple::new(py, values)?.hash()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, RETIREMENTLEASE_FIELDS, &self.values)
    }
    #[pyo3(signature=(**changes))]
    fn replace(
        slf: Py<Self>,
        py: Python<'_>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let values = arguments(
            py,
            &PyTuple::empty(py),
            changes,
            RETIREMENTLEASE_FIELDS,
            0,
            |i| Ok(values[i].clone_ref(py)),
        )?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = RETIREMENTLEASE_FIELDS
            .iter()
            .zip(values)
            .map(|(key, value)| Ok(format!("{key}={}", value.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("RetirementLease({})", fields.join(", ")))
    }
    fn __reduce__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        Ok((slf.bind(py).get_type(), PyTuple::new(py, values)?)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
}

const RETIREMENTRESULT_FIELDS: &[&str] = &["accepted", "generation", "handlers_removed"];
#[pyclass(
    name = "RetirementResult",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonRetirementResult {
    values: Vec<Py<PyAny>>,
}
impl PythonRetirementResult {
    fn validate(py: Python<'_>, values: &[Py<PyAny>]) -> PyResult<()> {
        let _ = (py, values);
        Ok(())
    }
}
#[pymethods]
impl PythonRetirementResult {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, RETIREMENTRESULT_FIELDS, 2, |index| {
            Ok(match index {
                2 => 0i64.into_pyobject(py)?.into_any().unbind(),
                _ => py.None(),
            })
        })?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    #[getter]
    fn accepted(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn generation(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn handlers_removed(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in &self.values {
            visit.call(value)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn __richcmp__(
        slf: Py<Self>,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        let result = match op {
            CompareOp::Eq => equal(py, &left, &right)?,
            CompareOp::Ne => !equal(py, &left, &right)?,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn __hash__(slf: Py<Self>, py: Python<'_>) -> PyResult<isize> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        PyTuple::new(py, values)?.hash()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, RETIREMENTRESULT_FIELDS, &self.values)
    }
    #[pyo3(signature=(**changes))]
    fn replace(
        slf: Py<Self>,
        py: Python<'_>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let values = arguments(
            py,
            &PyTuple::empty(py),
            changes,
            RETIREMENTRESULT_FIELDS,
            0,
            |i| Ok(values[i].clone_ref(py)),
        )?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = RETIREMENTRESULT_FIELDS
            .iter()
            .zip(values)
            .map(|(key, value)| Ok(format!("{key}={}", value.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("RetirementResult({})", fields.join(", ")))
    }
    fn __reduce__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        Ok((slf.bind(py).get_type(), PyTuple::new(py, values)?)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
}

const TERMINALTOMBSTONE_FIELDS: &[&str] = &["graph_id", "terminal_status", "marked_at"];
#[pyclass(
    name = "TerminalTombstone",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonTerminalTombstone {
    values: Vec<Py<PyAny>>,
}
impl PythonTerminalTombstone {
    fn validate(py: Python<'_>, values: &[Py<PyAny>]) -> PyResult<()> {
        let _ = (py, values);
        Ok(())
    }
}
#[pymethods]
impl PythonTerminalTombstone {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, TERMINALTOMBSTONE_FIELDS, 0, |index| {
            Ok(match index {
                2 => 0.0f64.into_pyobject(py)?.into_any().unbind(),
                _ => py.None(),
            })
        })?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    #[getter]
    fn graph_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn terminal_status(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn marked_at(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in &self.values {
            visit.call(value)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn __richcmp__(
        slf: Py<Self>,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        let result = match op {
            CompareOp::Eq => equal(py, &left, &right)?,
            CompareOp::Ne => !equal(py, &left, &right)?,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn __hash__(slf: Py<Self>, py: Python<'_>) -> PyResult<isize> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        PyTuple::new(py, values)?.hash()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, TERMINALTOMBSTONE_FIELDS, &self.values)
    }
    #[pyo3(signature=(**changes))]
    fn replace(
        slf: Py<Self>,
        py: Python<'_>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let values = arguments(
            py,
            &PyTuple::empty(py),
            changes,
            TERMINALTOMBSTONE_FIELDS,
            0,
            |i| Ok(values[i].clone_ref(py)),
        )?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = TERMINALTOMBSTONE_FIELDS
            .iter()
            .zip(values)
            .map(|(key, value)| Ok(format!("{key}={}", value.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("TerminalTombstone({})", fields.join(", ")))
    }
    fn __reduce__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        Ok((slf.bind(py).get_type(), PyTuple::new(py, values)?)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
}

const FAULTPLAN_FIELDS: &[&str] = &[
    "drop_attempts",
    "duplicate_deliveries",
    "delay_seconds",
];
#[pyclass(
    name = "FaultPlan",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonFaultPlan {
    values: Vec<Py<PyAny>>,
}
#[pymethods]
impl PythonFaultPlan {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, FAULTPLAN_FIELDS, 0, |index| {
            Ok(match index {
                0 => PyDict::new(py).into_any().unbind(),
                1 => PyDict::new(py).into_any().unbind(),
                2 => PyDict::new(py).into_any().unbind(),
                _ => py.None(),
            })
        })?;
        Ok(Self { values })
    }
    #[getter]
    fn drop_attempts(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn duplicate_deliveries(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn delay_seconds(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in &self.values {
            visit.call(value)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn __richcmp__(
        slf: Py<Self>,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        let result = match op {
            CompareOp::Eq => equal(py, &left, &right)?,
            CompareOp::Ne => !equal(py, &left, &right)?,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn __hash__(slf: Py<Self>, py: Python<'_>) -> PyResult<isize> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        PyTuple::new(py, values)?.hash()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, FAULTPLAN_FIELDS, &self.values)
    }
    #[pyo3(signature=(**changes))]
    fn replace(
        slf: Py<Self>,
        py: Python<'_>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let values = arguments(py, &PyTuple::empty(py), changes, FAULTPLAN_FIELDS, 0, |i| {
            Ok(values[i].clone_ref(py))
        })?;
        Ok(Self { values })
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = FAULTPLAN_FIELDS
            .iter()
            .zip(values)
            .map(|(key, value)| Ok(format!("{key}={}", value.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("FaultPlan({})", fields.join(", ")))
    }
    fn __reduce__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        Ok((slf.bind(py).get_type(), PyTuple::new(py, values)?)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
}

const ENDPOINT_FIELDS: &[&str] = &[
    "role",
    "instance_id",
    "boot_id",
    "ip",
    "port",
    "ipc_path",
    "dp_idx",
];
#[pyclass(
    name = "Endpoint",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonEndpoint {
    values: Vec<Py<PyAny>>,
    address_json: Option<Py<PyAny>>,
}
impl PythonEndpoint {
    pub(crate) fn native_wire(&self, py: Python<'_>) -> PyResult<serde_json::Value> {
        let mut value = serde_json::Map::new();
        for (name, item) in ENDPOINT_FIELDS.iter().zip(&self.values) {
            value.insert(
                (*name).into(),
                crate::python_protocol::wire_value(py, item.bind(py))?,
            );
        }
        Ok(serde_json::Value::Object(value))
    }
    fn validate(py: Python<'_>, values: &[Py<PyAny>]) -> PyResult<()> {
        let _ = (py, values);
        Ok(())
    }
}
#[pymethods]
impl PythonEndpoint {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, ENDPOINT_FIELDS, 3, |index| {
            Ok(match index {
                3 => PyString::new(py, "").into_any().unbind(),
                4 => 0i64.into_pyobject(py)?.into_any().unbind(),
                5 => PyString::new(py, "").into_any().unbind(),
                _ => py.None(),
            })
        })?;
        Self::validate(py, &values)?;
        Ok(Self {
            values,
            address_json: None,
        })
    }
    #[getter]
    fn role(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn instance_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn boot_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[getter]
    fn ip(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[getter]
    fn port(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[4].clone_ref(py)
    }
    #[getter]
    fn ipc_path(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[5].clone_ref(py)
    }
    #[getter]
    fn dp_idx(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[6].clone_ref(py)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in &self.values {
            visit.call(value)?;
        }
        if let Some(value) = &self.address_json {
            visit.call(value)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
        self.address_json = None;
    }
    fn __richcmp__(
        slf: Py<Self>,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        let result = match op {
            CompareOp::Eq => equal(py, &left, &right)?,
            CompareOp::Ne => !equal(py, &left, &right)?,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn __hash__(slf: Py<Self>, py: Python<'_>) -> PyResult<isize> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        PyTuple::new(py, values)?.hash()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, ENDPOINT_FIELDS, &self.values)
    }
    #[pyo3(signature=(**changes))]
    fn replace(
        slf: Py<Self>,
        py: Python<'_>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let values = arguments(py, &PyTuple::empty(py), changes, ENDPOINT_FIELDS, 0, |i| {
            Ok(values[i].clone_ref(py))
        })?;
        Self::validate(py, &values)?;
        Ok(Self {
            values,
            address_json: None,
        })
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = ENDPOINT_FIELDS
            .iter()
            .zip(values)
            .map(|(key, value)| Ok(format!("{key}={}", value.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("Endpoint({})", fields.join(", ")))
    }
    fn __reduce__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        Ok((slf.bind(py).get_type(), PyTuple::new(py, values)?)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
    #[getter]
    fn address_json(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = {
            let owner = slf.borrow(py);
            if let Some(value) = &owner.address_json {
                return Ok(value.clone_ref(py));
            }
            owner
                .values
                .iter()
                .map(|value| value.clone_ref(py))
                .collect::<Vec<_>>()
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("sort_keys", true)?;
        let value = py
            .import("json")?
            .call_method(
                "dumps",
                (mapping(py, ENDPOINT_FIELDS, &values)?,),
                Some(&kwargs),
            )?
            .unbind();
        slf.borrow_mut(py).address_json = Some(value.clone_ref(py));
        Ok(value)
    }
    #[getter]
    fn process_key(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let (instance, boot) = {
            let owner = slf.borrow(py);
            (owner.values[1].clone_ref(py), owner.values[2].clone_ref(py))
        };
        Ok(format!(
            "{}/{}",
            instance.bind(py).str()?,
            boot.bind(py).str()?
        ))
    }
}

const ROUTEKEY_FIELDS: &[&str] = &["node_key", "ordinal"];
#[pyclass(
    name = "RouteKey",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonRouteKey {
    values: Vec<Py<PyAny>>,
}
impl PythonRouteKey {
    fn validate(py: Python<'_>, values: &[Py<PyAny>]) -> PyResult<()> {
        crate::python_adapters::transport_validate_route(values[0].bind(py), values[1].bind(py))
    }
}
#[pymethods]
impl PythonRouteKey {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, ROUTEKEY_FIELDS, 1, |index| {
            Ok(match index {
                1 => 0i64.into_pyobject(py)?.into_any().unbind(),
                _ => py.None(),
            })
        })?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    #[getter]
    fn node_key(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn ordinal(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in &self.values {
            visit.call(value)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn __richcmp__(
        slf: Py<Self>,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        let result = match op {
            CompareOp::Eq => equal(py, &left, &right)?,
            CompareOp::Ne => !equal(py, &left, &right)?,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn __hash__(slf: Py<Self>, py: Python<'_>) -> PyResult<isize> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        PyTuple::new(py, values)?.hash()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, ROUTEKEY_FIELDS, &self.values)
    }
    #[pyo3(signature=(**changes))]
    fn replace(
        slf: Py<Self>,
        py: Python<'_>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let values = arguments(py, &PyTuple::empty(py), changes, ROUTEKEY_FIELDS, 0, |i| {
            Ok(values[i].clone_ref(py))
        })?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = ROUTEKEY_FIELDS
            .iter()
            .zip(values)
            .map(|(key, value)| Ok(format!("{key}={}", value.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("RouteKey({})", fields.join(", ")))
    }
    fn __reduce__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        Ok((slf.bind(py).get_type(), PyTuple::new(py, values)?)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
    #[getter]
    fn storage_key(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let (node, ordinal) = {
            let owner = slf.borrow(py);
            (owner.values[0].clone_ref(py), owner.values[1].clone_ref(py))
        };
        Ok(format!(
            "{}#{}",
            node.bind(py).str()?,
            ordinal.bind(py).str()?
        ))
    }
}

const TRANSPORTCAPABILITIES_FIELDS: &[&str] = &["boot_id", "versions"];
#[pyclass(
    name = "TransportCapabilities",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonTransportCapabilities {
    values: Vec<Py<PyAny>>,
}
impl PythonTransportCapabilities {
    fn validate(py: Python<'_>, values: &[Py<PyAny>]) -> PyResult<()> {
        crate::python_adapters::transport_validate_capabilities(
            values[0].bind(py),
            values[1].bind(py),
        )
    }
}
#[pymethods]
impl PythonTransportCapabilities {
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, TRANSPORTCAPABILITIES_FIELDS, 1, |index| {
            Ok(match index {
                1 => PyTuple::new(py, [crate::protocol::ids::PROTOCOL_VERSION])?
                    .into_any()
                    .unbind(),
                _ => py.None(),
            })
        })?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    #[getter]
    fn boot_id(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn versions(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in &self.values {
            visit.call(value)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
    }
    fn __richcmp__(
        slf: Py<Self>,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        let result = match op {
            CompareOp::Eq => equal(py, &left, &right)?,
            CompareOp::Ne => !equal(py, &left, &right)?,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(result.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn __hash__(slf: Py<Self>, py: Python<'_>) -> PyResult<isize> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        PyTuple::new(py, values)?.hash()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, TRANSPORTCAPABILITIES_FIELDS, &self.values)
    }
    #[pyo3(signature=(**changes))]
    fn replace(
        slf: Py<Self>,
        py: Python<'_>,
        changes: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let values = arguments(
            py,
            &PyTuple::empty(py),
            changes,
            TRANSPORTCAPABILITIES_FIELDS,
            0,
            |i| Ok(values[i].clone_ref(py)),
        )?;
        Self::validate(py, &values)?;
        Ok(Self { values })
    }
    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) = ReprGuard::enter(slf.as_ptr() as usize) else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = TRANSPORTCAPABILITIES_FIELDS
            .iter()
            .zip(values)
            .map(|(key, value)| Ok(format!("{key}={}", value.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("TransportCapabilities({})", fields.join(", ")))
    }
    fn __reduce__(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|value| value.clone_ref(py))
            .collect::<Vec<_>>();
        Ok((slf.bind(py).get_type(), PyTuple::new(py, values)?)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
}
pyo3::create_exception!(
    omni_flow.control_flow._native,
    TransportError,
    pyo3::exceptions::PyRuntimeError
);
pyo3::create_exception!(
    omni_flow.control_flow._native,
    CapabilityMismatch,
    TransportError
);
pyo3::create_exception!(
    omni_flow.control_flow._native,
    BootIdMismatch,
    TransportError
);
pyo3::create_exception!(
    omni_flow.control_flow._native,
    HandlerNotFound,
    TransportError
);
pyo3::create_exception!(
    omni_flow.control_flow._native,
    LateBusinessMessage,
    TransportError
);
pyo3::create_exception!(
    omni_flow.control_flow._native,
    DeliveryFailed,
    TransportError
);
pyo3::create_exception!(
    omni_flow.control_flow._native,
    RouteResolutionError,
    TransportError
);

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("TransportError", module.py().get_type::<TransportError>())?;
    module.add(
        "CapabilityMismatch",
        module.py().get_type::<CapabilityMismatch>(),
    )?;
    module.add("BootIdMismatch", module.py().get_type::<BootIdMismatch>())?;
    module.add("HandlerNotFound", module.py().get_type::<HandlerNotFound>())?;
    module.add(
        "LateBusinessMessage",
        module.py().get_type::<LateBusinessMessage>(),
    )?;
    module.add("DeliveryFailed", module.py().get_type::<DeliveryFailed>())?;
    module.add(
        "RouteResolutionError",
        module.py().get_type::<RouteResolutionError>(),
    )?;
    module.add_class::<PythonHandlerSet>()?;
    module.add_class::<PythonRetirementLease>()?;
    module.add_class::<PythonRetirementResult>()?;
    module.add_class::<PythonTerminalTombstone>()?;
    module.add_class::<PythonFaultPlan>()?;
    module.add_class::<PythonEndpoint>()?;
    module.add_class::<PythonRouteKey>()?;
    module.add_class::<PythonTransportCapabilities>()?;
    Ok(())
}

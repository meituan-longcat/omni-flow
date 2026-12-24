//! Native graph declaration carriers; Python only captures caller syntax.
use crate::python_roles::business_values::{arguments, mapping};
use pyo3::{
    basic::CompareOp,
    exceptions::{PyAttributeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyInt, PyList, PyTuple},
    PyTraverseError, PyVisit,
};

const PLACEHOLDER_FIELDS: &[&str] = &[];
#[pyclass(
    name = "Placeholder",
    module = "omni_flow.control_flow._native",
    subclass,
    dict,
    weakref
)]
pub(crate) struct NativePlaceholder {
    pub(crate) values: Vec<Py<PyAny>>,
}
#[pymethods]
impl NativePlaceholder {
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, PLACEHOLDER_FIELDS, 0, |i| {
            Ok(match i {
                _ => py.None(),
            })
        })?;
        Ok(Self { values })
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, PLACEHOLDER_FIELDS, &self.values)
    }
    #[pyo3(signature=(device))]
    fn attr(slf: PyRef<'_, Self>, device: Py<PyAny>) -> NativeInputAttribute {
        let py = slf.py();
        NativeInputAttribute {
            values: vec![slf.into_pyobject(py).unwrap().into_any().unbind(), device],
        }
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
}
const INPUTATTRIBUTE_FIELDS: &[&str] = &["value", "device"];
#[pyclass(
    name = "InputAttribute",
    module = "omni_flow.control_flow._native",
    subclass,
    dict,
    weakref
)]
pub(crate) struct NativeInputAttribute {
    pub(crate) values: Vec<Py<PyAny>>,
}
#[pymethods]
impl NativeInputAttribute {
    fn __setattr__(slf: Py<Self>, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            Some(value),
            &["value", "device"],
        )
    }
    fn __delattr__(slf: Py<Self>, py: Python<'_>, name: &str) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            None,
            &["value", "device"],
        )
    }
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, INPUTATTRIBUTE_FIELDS, 2, |i| {
            Ok(match i {
                _ => py.None(),
            })
        })?;
        Ok(Self { values })
    }
    #[getter]
    fn value(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn device(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, INPUTATTRIBUTE_FIELDS, &self.values)
    }
    fn __richcmp__(
        slf: PyRef<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) || !mine.get_type().is(&other.get_type()) {
            return Ok(py.NotImplemented());
        }
        let left = mine
            .borrow()
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let right = other
            .extract::<PyRef<'_, Self>>()?
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let same = crate::python_roles::business_values::equal(py, &left, &right)?;
        match op {
            CompareOp::Eq => Ok(same.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!same).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
    fn __hash__(slf: PyRef<'_, Self>) -> PyResult<isize> {
        let py = slf.py();
        let values = slf
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        drop(slf);
        PyTuple::new(py, values)?.hash()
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
}
const GLOBALPARAMETERS_FIELDS: &[&str] = &["name", "equivalent", "subscribers", "topology"];
#[pyclass(
    name = "GlobalParameters",
    module = "omni_flow.control_flow._native",
    subclass,
    dict,
    weakref
)]
pub(crate) struct NativeGlobalParameters {
    pub(crate) values: Vec<Py<PyAny>>,
}
#[pymethods]
impl NativeGlobalParameters {
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, GLOBALPARAMETERS_FIELDS, 0, |i| {
            Ok(match i {
                0 => py.None(),
                1 => py.None(),
                _ => py.None(),
            })
        })?;
        Ok(Self { values })
    }
    #[getter]
    fn name(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[setter]
    fn set_name(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[0], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn equivalent(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[setter]
    fn set_equivalent(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[1], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn subscribers(&self,py:Python<'_>)->Py<PyAny> {self.values[2].clone_ref(py)}
    #[setter]
    fn set_subscribers(mut slf:PyRefMut<'_,Self>,value:Py<PyAny>) {
        let old=std::mem::replace(&mut slf.values[2],value);drop(slf);drop(old);
    }
    #[getter]
    fn topology(&self,py:Python<'_>)->Py<PyAny> {self.values[3].clone_ref(py)}
    #[setter]
    fn set_topology(mut slf:PyRefMut<'_,Self>,value:Py<PyAny>) {
        let old=std::mem::replace(&mut slf.values[3],value);drop(slf);drop(old);
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut keys = Vec::with_capacity(4);
        let mut vals = Vec::with_capacity(4);
        keys.push(GLOBALPARAMETERS_FIELDS[0]);
        vals.push(self.values[0].clone_ref(py));
        keys.push(GLOBALPARAMETERS_FIELDS[1]);
        vals.push(self.values[1].clone_ref(py));
        if !self.values[2].is_none(py) {
            keys.push(GLOBALPARAMETERS_FIELDS[2]);
            vals.push(self.values[2].clone_ref(py));
        }
        if !self.values[3].is_none(py) {
            keys.push(GLOBALPARAMETERS_FIELDS[3]);
            vals.push(self.values[3].clone_ref(py));
        }
        mapping(py, &keys, &vals)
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
}
const LOADBALANCE_FIELDS: &[&str] = &[];
#[pyclass(
    name = "LoadBalance",
    module = "omni_flow.control_flow._native",
    subclass,
    dict,
    weakref
)]
pub(crate) struct NativeLoadBalance {
    pub(crate) values: Vec<Py<PyAny>>,
}
#[pymethods]
impl NativeLoadBalance {
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, LOADBALANCE_FIELDS, 0, |i| {
            Ok(match i {
                _ => py.None(),
            })
        })?;
        Ok(Self { values })
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, LOADBALANCE_FIELDS, &self.values)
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
}
const OUTPUTPROXY_FIELDS: &[&str] = &[
    "producer_role",
    "producer_method",
    "output_index",
    "call_index",
    "operations",
];
#[pyclass(
    name = "OutputProxy",
    module = "omni_flow.control_flow._native",
    subclass,
    dict,
    weakref
)]
pub(crate) struct NativeOutputProxy {
    pub(crate) values: Vec<Py<PyAny>>,
}
#[pymethods]
impl NativeOutputProxy {
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, OUTPUTPROXY_FIELDS, 4, |i| {
            Ok(match i {
                4 => PyTuple::empty(py).into_any().unbind(),
                _ => py.None(),
            })
        })?;
        Ok(Self { values })
    }
    #[getter]
    fn producer_role(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[setter]
    fn set_producer_role(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[0], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn producer_method(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[setter]
    fn set_producer_method(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[1], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn output_index(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[setter]
    fn set_output_index(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[2], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn call_index(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[setter]
    fn set_call_index(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[3], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn operations(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[4].clone_ref(py)
    }
    #[setter]
    fn set_operations(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[4], value);
        drop(slf);
        drop(old);
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, OUTPUTPROXY_FIELDS, &self.values)
    }
    #[pyo3(signature=(device))]
    fn attr(slf: PyRef<'_, Self>, device: Py<PyAny>) -> NativeInputAttribute {
        let py = slf.py();
        NativeInputAttribute {
            values: vec![slf.into_pyobject(py).unwrap().into_any().unbind(), device],
        }
    }
    #[pyo3(signature=(*_args, **_kwargs))]
    fn wait(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut values = slf
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        drop(slf);
        values[4] = values[4]
            .bind(py)
            .call_method1("__add__", (PyTuple::new(py, ["wait"])?,))?
            .unbind();
        Ok(Self { values })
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
}
const ROLE_FIELDS: &[&str] = &["launch_order", "needs_kv_pool_barrier", "name", "is_ref"];
#[pyclass(
    name = "Role",
    module = "omni_flow.control_flow._native",
    subclass,
    dict,
    weakref
)]
pub(crate) struct NativeRole {
    pub(crate) values: Vec<Py<PyAny>>,
    calls: Py<PyAny>,
}
#[pymethods]
impl NativeRole {
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, ROLE_FIELDS, 0, |i| {
            Ok(match i {
                0 => 0_i64.into_pyobject(py)?.into_any().unbind(),
                1 => false.into_pyobject(py)?.to_owned().into_any().unbind(),
                2 => "".into_pyobject(py)?.into_any().unbind(),
                3 => false.into_pyobject(py)?.to_owned().into_any().unbind(),
                _ => py.None(),
            })
        })?;
        Ok(Self {
            values,
            calls: PyList::empty(py).into_any().unbind(),
        })
    }
    #[getter]
    fn launch_order(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[setter]
    fn set_launch_order(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[0], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn needs_kv_pool_barrier(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[setter]
    fn set_needs_kv_pool_barrier(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[1], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn name(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }
    #[setter]
    fn set_name(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[2], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn is_ref(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[3].clone_ref(py)
    }
    #[setter]
    fn set_is_ref(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[3], value);
        drop(slf);
        drop(old);
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, ROLE_FIELDS, &self.values)
    }
    #[getter]
    fn _calls(&self, py: Python<'_>) -> Py<PyAny> {
        self.calls.clone_ref(py)
    }
    #[setter(_calls)]
    fn set_calls(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.calls, value);
        drop(slf);
        drop(old);
    }
    fn __getattr__(slf: PyRef<'_, Self>, method: &str) -> PyResult<Py<PyAny>> {
        if method.starts_with("__") {
            return Err(PyAttributeError::new_err(method.to_owned()));
        }
        let py = slf.py();
        Ok(py
            .import("omni_flow.control_flow.sdk.graph")?
            .getattr("_record_method")?
            .call1((slf.into_pyobject(py)?, method))?
            .unbind())
    }
    fn _record(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        method: Py<PyAny>,
        args: Py<PyAny>,
        kwargs: &Bound<'_, PyDict>,
        output_names: &Bound<'_, PyAny>,
        arg_names: Py<PyAny>,
        location: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let calls = slf.calls.clone_ref(py);
        let role = slf.into_pyobject(py)?.into_any();
        let count = kwargs.call_method1("pop", ("output_num", output_names.len()?))?;
        if !count.is_instance_of::<PyInt>() || count.is_instance_of::<PyBool>() || count.lt(1)? {
            return Err(PyValueError::new_err(
                "output_num must be a positive integer",
            ));
        }
        let names = if count.eq(output_names.len()?)? {
            output_names.clone()
        } else {
            PyList::new(py, [py.None()])?.call_method1("__mul__", (&count,))?
        };
        let index = calls.bind(py).len()?;
        let record = PyDict::new(py);
        for (key, value) in [
            ("method", method.bind(py)),
            ("args", args.bind(py)),
            ("kwargs", kwargs.as_any()),
            ("output_count", &count),
            ("output_names", &names),
            ("arg_names", arg_names.bind(py)),
            ("location", location.bind(py)),
        ] {
            record.set_item(key, value)?;
        }
        calls.bind(py).call_method1("append", (record,))?;
        let mut outputs = Vec::new();
        for i in py
            .import("builtins")?
            .getattr("range")?
            .call1((&count,))?
            .try_iter()?
        {
            outputs.push(Py::new(
                py,
                NativeOutputProxy {
                    values: vec![
                        role.clone().unbind(),
                        method.clone_ref(py),
                        i?.unbind(),
                        index.into_pyobject(py)?.into_any().unbind(),
                        PyTuple::empty(py).into_any().unbind(),
                    ],
                },
            )?);
        }
        if count.eq(1)? {
            Ok(outputs.remove(0).into_any())
        } else {
            Ok(PyTuple::new(py, outputs)?.into_any().unbind())
        }
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in &self.values {
            visit.call(v)?;
        }
        visit.call(&self.calls)?;
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for value in &mut self.values {
            *value = py.None();
        }
        omni_native_runtime::bindings::python::with_python(|py| self.calls = py.None());
    }
}
const GRAPH_FIELDS: &[&str] = &["roles", "global_parameters"];
#[pyclass(
    name = "Graph",
    module = "omni_flow.control_flow._native",
    subclass,
    dict,
    weakref
)]
pub(crate) struct NativeGraph {
    pub(crate) values: Vec<Py<PyAny>>,
}
#[pymethods]
impl NativeGraph {
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, GRAPH_FIELDS, 2, |i| {
            Ok(match i {
                _ => py.None(),
            })
        })?;
        Ok(Self { values })
    }
    #[getter]
    fn roles(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[setter]
    fn set_roles(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[0], value);
        drop(slf);
        drop(old);
    }
    #[getter]
    fn global_parameters(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[setter]
    fn set_global_parameters(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.values[1], value);
        drop(slf);
        drop(old);
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        mapping(py, GRAPH_FIELDS, &self.values)
    }
    fn __richcmp__(
        slf: PyRef<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) || !mine.get_type().is(&other.get_type()) {
            return Ok(py.NotImplemented());
        }
        let left = mine
            .borrow()
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let right = other
            .extract::<PyRef<'_, Self>>()?
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let same = crate::python_roles::business_values::equal(py, &left, &right)?;
        match op {
            CompareOp::Eq => Ok(same.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!same).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
    #[classattr]
    const __hash__: Option<Py<PyAny>> = None;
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
}
#[pyclass(name="GlobalParametersRef",module="omni_flow.control_flow._native",extends=NativeGlobalParameters,subclass)]
pub(crate) struct NativeGlobalParametersRef {
    is_ref: Py<PyAny>,
}
#[pymethods]
impl NativeGlobalParametersRef {
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<(Self, NativeGlobalParameters)> {
        let mut values = arguments(
            py,
            args,
            kwargs,
            &["name", "equivalent", "is_ref", "subscribers", "topology"],
            0,
            |i| {
                Ok(match i {
                    0 => py.None(),
                    1 => py.None(),
                    2 => true.into_pyobject(py)?.to_owned().into_any().unbind(),
                    3 => py.None(),
                    4 => py.None(),
                    _ => unreachable!(),
                })
            },
        )?;
        let is_ref = values.remove(2);
        Ok((Self { is_ref }, NativeGlobalParameters { values }))
    }
    #[getter]
    fn is_ref(&self, py: Python<'_>) -> Py<PyAny> {
        self.is_ref.clone_ref(py)
    }
    #[setter]
    fn set_is_ref(mut slf: PyRefMut<'_, Self>, value: Py<PyAny>) {
        let old = std::mem::replace(&mut slf.is_ref, value);
        drop(slf);
        drop(old);
    }
    fn to_dict(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = slf.is_ref.clone_ref(py);
        let base = slf.into_super();
        let result = base.to_dict(py)?;
        result.bind(py).set_item("is_ref", value)?;
        Ok(result)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.is_ref)
    }
    fn __clear__(&mut self) {
        omni_native_runtime::bindings::python::with_python(|py| self.is_ref = py.None());
    }
}
#[pyclass(name="RoleRef",module="omni_flow.control_flow._native",extends=NativeRole,subclass)]
pub(crate) struct NativeRoleRef;
#[pymethods]
impl NativeRoleRef {
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<(Self, NativeRole)> {
        let values = arguments(
            py,
            args,
            kwargs,
            &["launch_order", "needs_kv_pool_barrier", "name", "is_ref"],
            0,
            |i| {
                Ok(match i {
                    0 => 0_i64.into_pyobject(py)?.into_any().unbind(),
                    1 => false.into_pyobject(py)?.to_owned().into_any().unbind(),
                    2 => "".into_pyobject(py)?.into_any().unbind(),
                    3 => true.into_pyobject(py)?.to_owned().into_any().unbind(),
                    _ => unreachable!(),
                })
            },
        )?;
        Ok((
            Self,
            NativeRole {
                values,
                calls: PyList::empty(py).into_any().unbind(),
            },
        ))
    }
}
#[pyclass(name="RoundRobinLoadBalance",module="omni_flow.control_flow._native",extends=NativeLoadBalance,subclass)]
pub(crate) struct NativeRoundRobinLoadBalance;
#[pymethods]
impl NativeRoundRobinLoadBalance {
    fn __setattr__(slf: Py<Self>, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            Some(value),
            &[],
        )
    }
    fn __delattr__(slf: Py<Self>, py: Python<'_>, name: &str) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            None,
            &[],
        )
    }
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let values = arguments(py, args, kwargs, &[], 0, |i| {
            Ok(match i {
                _ => py.None(),
            })
        })?;
        let _ = values;
        Ok(PyClassInitializer::from(NativeLoadBalance { values: vec![] }).add_subclass(Self))
    }
    fn __richcmp__(
        slf: PyRef<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) || !mine.get_type().is(&other.get_type()) {
            return Ok(py.NotImplemented());
        }
        let left = declaration_values(mine.as_any())?;
        let right = declaration_values(other)?;
        let same = crate::python_roles::business_values::equal(py, &left, &right)?;
        match op {
            CompareOp::Eq => Ok(same.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!same).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
    fn __hash__(slf: PyRef<'_, Self>) -> PyResult<isize> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        PyTuple::new(py, declaration_values(mine.as_any())?)?.hash()
    }
}
#[pyclass(name="BroadcastLoadBalance",module="omni_flow.control_flow._native",extends=NativeLoadBalance,subclass)]
pub(crate) struct NativeBroadcastLoadBalance;
#[pymethods]
impl NativeBroadcastLoadBalance {
    fn __setattr__(slf: Py<Self>, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            Some(value),
            &[],
        )
    }
    fn __delattr__(slf: Py<Self>, py: Python<'_>, name: &str) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            None,
            &[],
        )
    }
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let values = arguments(py, args, kwargs, &[], 0, |i| {
            Ok(match i {
                _ => py.None(),
            })
        })?;
        let _ = values;
        Ok(PyClassInitializer::from(NativeLoadBalance { values: vec![] }).add_subclass(Self))
    }
    fn __richcmp__(
        slf: PyRef<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) || !mine.get_type().is(&other.get_type()) {
            return Ok(py.NotImplemented());
        }
        let left = declaration_values(mine.as_any())?;
        let right = declaration_values(other)?;
        let same = crate::python_roles::business_values::equal(py, &left, &right)?;
        match op {
            CompareOp::Eq => Ok(same.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!same).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
    fn __hash__(slf: PyRef<'_, Self>) -> PyResult<isize> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        PyTuple::new(py, declaration_values(mine.as_any())?)?.hash()
    }
}
#[pyclass(name="KeyedLoadBalance",module="omni_flow.control_flow._native",extends=NativeLoadBalance,subclass)]
pub(crate) struct NativeKeyedLoadBalance {
    values: Vec<Py<PyAny>>,
}
#[pymethods]
impl NativeKeyedLoadBalance {
    fn __setattr__(slf: Py<Self>, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            Some(value),
            &["route_key", "keep_sequential_order", "input_key_name", "session_ttl_seconds"],
        )
    }
    fn __delattr__(slf: Py<Self>, py: Python<'_>, name: &str) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            None,
            &["route_key", "keep_sequential_order", "input_key_name", "session_ttl_seconds"],
        )
    }
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let values = arguments(
            py,
            args,
            kwargs,
            &["route_key", "keep_sequential_order", "input_key_name", "session_ttl_seconds"],
            0,
            |i| {
                Ok(match i {
                    0 => "req.session_id".into_pyobject(py)?.into_any().unbind(),
                    1 => false.into_pyobject(py)?.to_owned().into_any().unbind(),
                    _ => py.None(),
                })
            },
        )?;
        Ok(
            PyClassInitializer::from(NativeLoadBalance { values: vec![] })
                .add_subclass(Self { values }),
        )
    }
    #[getter]
    fn input_key_name(&self, py: Python<'_>) -> Py<PyAny> {
        self.values.get(2).map(|v| v.clone_ref(py)).unwrap_or_else(|| py.None())
    }
    #[getter]
    fn session_ttl_seconds(&self, py: Python<'_>) -> Py<PyAny> {
        self.values.get(3).map(|v| v.clone_ref(py)).unwrap_or_else(|| py.None())
    }
    #[getter]
    fn route_key(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn keep_sequential_order(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut names = vec!["route_key", "keep_sequential_order"];
        let mut vals = vec![self.values[0].clone_ref(py), self.values[1].clone_ref(py)];
        if self.values.get(2).is_some_and(|v| !v.is_none(py)) {
            names.push("input_key_name");
            vals.push(self.values[2].clone_ref(py));
        }
        if self.values.get(3).is_some_and(|v| !v.is_none(py)) {
            names.push("session_ttl_seconds");
            vals.push(self.values[3].clone_ref(py));
        }
        mapping(py, &names, &vals)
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
    fn __richcmp__(
        slf: PyRef<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) || !mine.get_type().is(&other.get_type()) {
            return Ok(py.NotImplemented());
        }
        let left = declaration_values(mine.as_any())?;
        let right = declaration_values(other)?;
        let same = crate::python_roles::business_values::equal(py, &left, &right)?;
        match op {
            CompareOp::Eq => Ok(same.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!same).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
    fn __hash__(slf: PyRef<'_, Self>) -> PyResult<isize> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        PyTuple::new(py, declaration_values(mine.as_any())?)?.hash()
    }
}
#[pyclass(name="SessionLoadBalance",module="omni_flow.control_flow._native",extends=NativeKeyedLoadBalance,subclass)]
pub(crate) struct NativeSessionLoadBalance;
#[pymethods]
impl NativeSessionLoadBalance {
    fn __setattr__(slf: Py<Self>, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            Some(value),
            &["route_key", "keep_sequential_order", "session_ttl_seconds"],
        )
    }
    fn __delattr__(slf: Py<Self>, py: Python<'_>, name: &str) -> PyResult<()> {
        frozen_attribute(
            slf.bind(py).as_any(),
            py.get_type::<Self>().as_any(),
            name,
            None,
            &["route_key", "keep_sequential_order", "session_ttl_seconds"],
        )
    }
    fn __repr__(slf: PyRef<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let object = slf.into_pyobject(py)?.into_any();
        declaration_repr(&object)
    }
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let values = arguments(
            py,
            args,
            kwargs,
            &["route_key", "keep_sequential_order", "session_ttl_seconds"],
            0,
            |i| {
                Ok(match i {
                    0 => "req.session_id".into_pyobject(py)?.into_any().unbind(),
                    1 => true.into_pyobject(py)?.to_owned().into_any().unbind(),
                    _ => py.None(),
                })
            },
        )?;
        let padded = vec![
            values[0].clone_ref(py),
            values[1].clone_ref(py),
            py.None(),
            values[2].clone_ref(py),
        ];
        Ok(
            PyClassInitializer::from(NativeLoadBalance { values: vec![] })
                .add_subclass(NativeKeyedLoadBalance { values: padded })
                .add_subclass(Self),
        )
    }
    fn __richcmp__(
        slf: PyRef<'_, Self>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) || !mine.get_type().is(&other.get_type()) {
            return Ok(py.NotImplemented());
        }
        let left = declaration_values(mine.as_any())?;
        let right = declaration_values(other)?;
        let same = crate::python_roles::business_values::equal(py, &left, &right)?;
        match op {
            CompareOp::Eq => Ok(same.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!same).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
    fn __hash__(slf: PyRef<'_, Self>) -> PyResult<isize> {
        let py = slf.py();
        let mine = slf.into_pyobject(py)?;
        PyTuple::new(py, declaration_values(mine.as_any())?)?.hash()
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativePlaceholder>()?;
    module.add_class::<NativeInputAttribute>()?;
    module.add_class::<NativeGlobalParameters>()?;
    module.add_class::<NativeLoadBalance>()?;
    module.add_class::<NativeOutputProxy>()?;
    module.add_class::<NativeRole>()?;
    module.add("DeclarativeGraph", module.py().get_type::<NativeGraph>())?;
    module.add_class::<NativeGlobalParametersRef>()?;
    module.add_class::<NativeRoleRef>()?;
    module.add_class::<NativeRoundRobinLoadBalance>()?;
    module.add_class::<NativeBroadcastLoadBalance>()?;
    module.add_class::<NativeKeyedLoadBalance>()?;
    module.add_class::<NativeSessionLoadBalance>()?;
    Ok(())
}
/// Borrow declaration fields directly, without constructing a Python dict.
pub(crate) fn field_items(
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<(&'static str, Py<PyAny>)>>> {
    let py = value.py();
    let fields: &[&str] = if value.is_instance_of::<NativeGlobalParametersRef>() {
        let has_sub = !value.getattr("subscribers")?.is_none();
        let has_topo = !value.getattr("topology")?.is_none();
        match (has_sub, has_topo) {
            (false, false) => &["name", "equivalent", "is_ref"],
            (true, false) => &["name", "equivalent", "is_ref", "subscribers"],
            (false, true) => &["name", "equivalent", "is_ref", "topology"],
            (true, true) => &["name", "equivalent", "is_ref", "subscribers", "topology"],
        }
    } else if value.is_instance_of::<NativeGlobalParameters>() {
        let has_sub = !value.getattr("subscribers")?.is_none();
        let has_topo = !value.getattr("topology")?.is_none();
        match (has_sub, has_topo) {
            (false, false) => &["name", "equivalent"],
            (true, false) => &["name", "equivalent", "subscribers"],
            (false, true) => &["name", "equivalent", "topology"],
            (true, true) => GLOBALPARAMETERS_FIELDS,
        }
    } else if value.is_instance_of::<NativeInputAttribute>() {
        INPUTATTRIBUTE_FIELDS
    } else if value.is_instance_of::<NativeOutputProxy>() {
        OUTPUTPROXY_FIELDS
    } else if value.is_instance_of::<NativeRole>() {
        &[
            "launch_order",
            "needs_kv_pool_barrier",
            "name",
            "is_ref",
            "_calls",
        ]
    } else if value.is_instance_of::<NativeGraph>() {
        GRAPH_FIELDS
    } else if value.is_instance_of::<NativeKeyedLoadBalance>() {
        if value.getattr("input_key_name")?.is_none() {
            &["route_key", "keep_sequential_order"]
        } else {
            &["route_key", "keep_sequential_order", "input_key_name"]
        }
    } else if value.is_instance_of::<NativeLoadBalance>()
        || value.is_instance_of::<NativePlaceholder>()
    {
        &[]
    } else {
        return Ok(None);
    };
    // getattr respects a genuine Python subclass override, like dataclass fields did.
    let _ = py;
    Ok(Some(
        fields
            .iter()
            .map(|name| Ok((*name, value.getattr(*name)?.unbind())))
            .collect::<PyResult<_>>()?,
    ))
}

fn declaration_repr(value: &Bound<'_, PyAny>) -> PyResult<String> {
    let name: String = value.get_type().getattr("__qualname__")?.extract()?;
    let Some(_guard) =
        crate::python_roles::business_values::ReprGuard::enter(value.as_ptr() as usize)
    else {
        return Ok("...".into());
    };
    let fields = field_items(value)?.unwrap_or_default();
    let parts = fields
        .into_iter()
        .filter(|(name, _)| *name != "_calls")
        .map(|(name, item)| {
            Ok(format!(
                "{name}={}",
                item.bind(value.py()).repr()?.to_str()?
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(format!("{name}({})", parts.join(", ")))
}

/// Match frozen declaration semantics, including ordinary Python subclasses:
/// declared fields stay frozen, while subclasses may own additional state.
fn frozen_attribute(
    value: &Bound<'_, PyAny>,
    class: &Bound<'_, PyAny>,
    name: &str,
    assigned: Option<Py<PyAny>>,
    fields: &[&str],
) -> PyResult<()> {
    let py = value.py();
    if value.get_type().as_any().is(class) || fields.contains(&name) {
        let action = if assigned.is_some() {
            "assign to"
        } else {
            "delete"
        };
        return Err(PyErr::from_value(
            py.import("dataclasses")?
                .getattr("FrozenInstanceError")?
                .call1((format!(
                    "cannot {action} field {}",
                    name.into_pyobject(py)?.repr()?.to_str()?
                ),))?,
        ));
    }
    let name = name.into_pyobject(py)?;
    // CPython rejects object.__setattr__'s slot-wrapper hackcheck for an
    // extension type with a custom tp_setattro. Delegate to the actual generic
    // attribute operation instead. All pointers remain owned under the GIL;
    // a null value is CPython's documented attribute-deletion convention.
    let status = unsafe {
        pyo3::ffi::PyObject_GenericSetAttr(
            value.as_ptr(),
            name.as_ptr(),
            assigned
                .as_ref()
                .map_or(std::ptr::null_mut(), |item| item.as_ptr()),
        )
    };
    if status < 0 {
        return Err(PyErr::fetch(py));
    }

    Ok(())
}

fn declaration_values(value: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
    Ok(field_items(value)?
        .unwrap_or_default()
        .into_iter()
        .map(|(_, value)| value)
        .collect())
}

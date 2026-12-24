//! Mutable typed graph views over native structured graph data.
//! Unexposed fields remain Rust data. Only explicitly exposed Python containers
//! are read back when a new native snapshot is requested.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::graph::model::{Dependency, Node, StrategyInfo, StructuredGraph};
use crate::python_roles::business_values::{arguments, equal};
use indexmap::IndexMap;
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyDict, PyList, PySet, PyTuple},
    PyTraverseError, PyVisit,
};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{json, Value};
use std::sync::Arc;

fn err(error: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(error.to_string())
}
fn encode<T: Serialize>(value: &T) -> PyResult<Value> {
    serde_json::to_value(value).map_err(err)
}
fn output(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    crate::python_payload::to_py(py, value)
}
fn input<T: DeserializeOwned>(value: &Bound<'_, PyAny>) -> PyResult<T> {
    serde_json::from_value(crate::python_runtime_buckets::graph_value(value)?).map_err(err)
}
fn make_parameter(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    let is_ref = value.get("is_ref").and_then(Value::as_bool) == Some(true);
    let kwargs = PyDict::new(py);
    for name in ["name", "equivalent"] {
        if let Some(value) = value.get(name) {
            kwargs.set_item(name, output(py, value)?)?;
        }
    }
    let class = if is_ref {
        kwargs.set_item("is_ref", true)?;
        py.get_type::<crate::python_graph_define::NativeGlobalParametersRef>()
    } else {
        py.get_type::<crate::python_graph_define::NativeGlobalParameters>()
    };
    class.call((), Some(&kwargs)).map(Bound::unbind)
}
fn dependency_groups(py: Python<'_>, groups: &[Vec<Dependency>]) -> PyResult<Py<PyAny>> {
    let result = PyList::empty(py);
    for group in groups {
        result.append(PyList::new(
            py,
            group
                .iter()
                .cloned()
                .map(|base| Py::new(py, PythonDependency::from_core(py, base)))
                .collect::<PyResult<Vec<_>>>()?,
        )?)?;
    }
    Ok(result.into_any().unbind())
}
fn read_dependency_groups(value: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Dependency>>> {
    value
        .try_iter()?
        .map(|group| {
            group?
                .try_iter()?
                .map(|item| {
                    item?
                        .extract::<PyRef<PythonDependency>>()?
                        .snapshot(value.py())
                })
                .collect()
        })
        .collect()
}
fn node_map(py: Python<'_>, nodes: &IndexMap<String, Node>, calls: bool) -> PyResult<Py<PyAny>> {
    let result = PyDict::new(py);
    for (name, node) in nodes {
        result.set_item(
            name,
            if calls {
                Py::new(py, PythonGraphCallNode::from_core(py, node.clone()))?.into_any()
            } else {
                Py::new(py, PythonInterfaceNode::from_core(py, node.clone()))?.into_any()
            },
        )?;
    }
    Ok(result.into_any().unbind())
}
fn read_node(value: &Bound<'_, PyAny>) -> PyResult<Node> {
    if let Ok(node) = value.extract::<PyRef<PythonInterfaceNode>>() {
        node.snapshot(value.py())
    } else if let Ok(node) = value.extract::<PyRef<PythonGraphCallNode>>() {
        node.snapshot(value.py())
    } else {
        input(value)
    }
}
fn read_node_map(value: &Bound<'_, PyAny>) -> PyResult<IndexMap<String, Node>> {
    value
        .call_method0("items")?
        .try_iter()?
        .map(|pair| {
            let pair = pair?;
            Ok((pair.get_item(0)?.extract()?, read_node(&pair.get_item(1)?)?))
        })
        .collect()
}
fn parameters(py: Python<'_>, values: &[Value]) -> PyResult<Py<PyAny>> {
    PyList::new(
        py,
        values
            .iter()
            .cloned()
            .map(|base| Py::new(py, PythonGlobalParameterInfo::from_core(py, base)))
            .collect::<PyResult<Vec<_>>>()?,
    )
    .map(|v| v.into_any().unbind())
}

const DEPENDENCY_FIELDS: &[&str] = &["source", "source_output", "local_name", "device"];
#[pyclass(
    name = "Dependency",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonDependency {
    base: Dependency,
    cache: Py<PyDict>,
}
impl PythonDependency {
    pub(crate) fn from_core(py: Python<'_>, base: Dependency) -> Self {
        Self {
            base: base,
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<Dependency> {
        let mut result = self.base.clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "source" => result.source = input(&value)?,
                "source_output" => result.source_output = input(&value)?,
                "local_name" => result.local_name = input(&value)?,
                "device" => result.device = input(&value)?,
                _ => unreachable!(),
            }
        }
        Ok(result)
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        let value = match name {
            "source" => output(py, &encode(&self.base.source)?)?,
            "source_output" => output(py, &encode(&self.base.source_output)?)?,
            "local_name" => output(py, &encode(&self.base.local_name)?)?,
            "device" => output(py, &encode(&self.base.device)?)?,
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
}
#[pymethods]
impl PythonDependency {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = DEPENDENCY_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = DEPENDENCY_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in DEPENDENCY_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, DEPENDENCY_FIELDS, 1, |index| {
            Ok(match index {
                1 => output(py, &json!(null))?,
                2 => output(py, &json!(null))?,
                3 => output(py, &json!("auto"))?,
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(
            py,
            Dependency {
                source: String::new(),
                source_output: None,
                local_name: None,
                device: "auto".into(),
            },
        );
        for (name, value) in DEPENDENCY_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn source(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "source")
    }
    #[setter]
    fn set_source(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("source", value)
    }
    #[getter]
    fn source_output(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "source_output")
    }
    #[setter]
    fn set_source_output(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("source_output", value)
    }
    #[getter]
    fn local_name(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "local_name")
    }
    #[setter]
    fn set_local_name(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("local_name", value)
    }
    #[getter]
    fn device(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "device")
    }
    #[setter]
    fn set_device(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("device", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, &encode(&self.snapshot(py)?)?)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !DEPENDENCY_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        DEPENDENCY_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if DEPENDENCY_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        DEPENDENCY_FIELDS.len()
    }
}

const GLOBALPARAMETERINFO_FIELDS: &[&str] = &["name", "params"];
#[pyclass(
    name = "GlobalParameterInfo",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonGlobalParameterInfo {
    base: Value,
    cache: Py<PyDict>,
}
impl PythonGlobalParameterInfo {
    pub(crate) fn from_core(py: Python<'_>, base: Value) -> Self {
        let mut normalized = json!({"name": null, "params": null});
        if let Some(values) = base.as_object() {
            for (name, value) in values {
                if normalized.get(name).is_some() {
                    normalized[name] = value.clone();
                }
            }
        }
        let base = normalized;
        Self {
            base: base,
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<Value> {
        let mut result = self.base.clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "name" => result["name"] = crate::python_runtime_buckets::graph_value(&value)?,
                "params" => result["params"] = crate::python_runtime_buckets::graph_value(&value)?,
                _ => unreachable!(),
            }
        }
        Ok(result)
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        let value = match name {
            "name" => output(py, self.base.get("name").unwrap_or(&json!(null)))?,
            "params" => make_parameter(py, self.base.get("params").unwrap_or(&json!({})))?,
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
}
#[pymethods]
impl PythonGlobalParameterInfo {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = GLOBALPARAMETERINFO_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = GLOBALPARAMETERINFO_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in GLOBALPARAMETERINFO_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, GLOBALPARAMETERINFO_FIELDS, 2, |index| {
            Ok(match index {
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(py, json!({}));
        for (name, value) in GLOBALPARAMETERINFO_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn name(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "name")
    }
    #[setter]
    fn set_name(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("name", value)
    }
    #[getter]
    fn params(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "params")
    }
    #[setter]
    fn set_params(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("params", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, &encode(&self.snapshot(py)?)?)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !GLOBALPARAMETERINFO_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        GLOBALPARAMETERINFO_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if GLOBALPARAMETERINFO_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        GLOBALPARAMETERINFO_FIELDS.len()
    }
}

const BATCHINGSTRATEGYINFO_FIELDS: &[&str] = &["name", "details"];
#[pyclass(
    name = "BatchingStrategyInfo",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonBatchingStrategyInfo {
    base: StrategyInfo,
    cache: Py<PyDict>,
}
impl PythonBatchingStrategyInfo {
    pub(crate) fn from_core(py: Python<'_>, base: StrategyInfo) -> Self {
        Self {
            base: base,
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<StrategyInfo> {
        let mut result = self.base.clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "name" => result.name = input(&value)?,
                "details" => result.details = input(&value)?,
                _ => unreachable!(),
            }
        }
        Ok(result)
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        let value = match name {
            "name" => output(py, &encode(&self.base.name)?)?,
            "details" => output(py, &encode(&self.base.details)?)?,
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
}
#[pymethods]
impl PythonBatchingStrategyInfo {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = BATCHINGSTRATEGYINFO_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = BATCHINGSTRATEGYINFO_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in BATCHINGSTRATEGYINFO_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, BATCHINGSTRATEGYINFO_FIELDS, 1, |index| {
            Ok(match index {
                1 => output(py, &json!({}))?,
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(py, StrategyInfo::default());
        for (name, value) in BATCHINGSTRATEGYINFO_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn name(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "name")
    }
    #[setter]
    fn set_name(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("name", value)
    }
    #[getter]
    fn details(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "details")
    }
    #[setter]
    fn set_details(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("details", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, &encode(&self.snapshot(py)?)?)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !BATCHINGSTRATEGYINFO_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        BATCHINGSTRATEGYINFO_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if BATCHINGSTRATEGYINFO_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        BATCHINGSTRATEGYINFO_FIELDS.len()
    }
}

const LOADBALANCEINFO_FIELDS: &[&str] = &["name", "details"];
#[pyclass(
    name = "LoadBalanceInfo",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonLoadBalanceInfo {
    base: StrategyInfo,
    cache: Py<PyDict>,
}
impl PythonLoadBalanceInfo {
    pub(crate) fn from_core(py: Python<'_>, base: StrategyInfo) -> Self {
        Self {
            base: base,
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<StrategyInfo> {
        let mut result = self.base.clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "name" => result.name = input(&value)?,
                "details" => result.details = input(&value)?,
                _ => unreachable!(),
            }
        }
        Ok(result)
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        let value = match name {
            "name" => output(py, &encode(&self.base.name)?)?,
            "details" => output(py, &encode(&self.base.details)?)?,
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
}
#[pymethods]
impl PythonLoadBalanceInfo {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = LOADBALANCEINFO_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = LOADBALANCEINFO_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in LOADBALANCEINFO_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, LOADBALANCEINFO_FIELDS, 1, |index| {
            Ok(match index {
                1 => output(py, &json!({}))?,
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(py, StrategyInfo::default());
        for (name, value) in LOADBALANCEINFO_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn name(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "name")
    }
    #[setter]
    fn set_name(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("name", value)
    }
    #[getter]
    fn details(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "details")
    }
    #[setter]
    fn set_details(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("details", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, &encode(&self.snapshot(py)?)?)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !LOADBALANCEINFO_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        LOADBALANCEINFO_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if LOADBALANCEINFO_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        LOADBALANCEINFO_FIELDS.len()
    }
}

const DEPENDENCYTARGETINFO_FIELDS: &[&str] = &[
    "role",
    "interface",
    "is_graph_call",
    "ip",
    "port",
    "dp_idx",
    "ipc_path",
    "root_path",
    "parent_path",
    "expend_path_list",
    "path_owner",
    "expected_ctrl_count",
];
#[pyclass(
    name = "DependencyTargetInfo",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonDependencyTargetInfo {
    base: Value,
    cache: Py<PyDict>,
}
impl PythonDependencyTargetInfo {
    pub(crate) fn from_core(py: Python<'_>, base: Value) -> Self {
        let mut normalized = json!({"role": null, "interface": null, "is_graph_call": false, "ip": null, "port": null, "dp_idx": null, "ipc_path": null, "root_path": null, "parent_path": null, "expend_path_list": [], "path_owner": null, "expected_ctrl_count": 0});
        if let Some(values) = base.as_object() {
            for (name, value) in values {
                if normalized.get(name).is_some() {
                    normalized[name] = value.clone();
                }
            }
        }
        let base = normalized;
        Self {
            base: base,
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<Value> {
        let mut result = self.base.clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "role" => result["role"] = crate::python_runtime_buckets::graph_value(&value)?,
                "interface" => {
                    result["interface"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "is_graph_call" => {
                    result["is_graph_call"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "ip" => result["ip"] = crate::python_runtime_buckets::graph_value(&value)?,
                "port" => result["port"] = crate::python_runtime_buckets::graph_value(&value)?,
                "dp_idx" => result["dp_idx"] = crate::python_runtime_buckets::graph_value(&value)?,
                "ipc_path" => {
                    result["ipc_path"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "root_path" => {
                    result["root_path"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "parent_path" => {
                    result["parent_path"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "expend_path_list" => {
                    result["expend_path_list"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "path_owner" => {
                    result["path_owner"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "expected_ctrl_count" => {
                    result["expected_ctrl_count"] =
                        crate::python_runtime_buckets::graph_value(&value)?
                }
                _ => unreachable!(),
            }
        }
        Ok(result)
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        let value = match name {
            "role" => output(py, self.base.get("role").unwrap_or(&json!(null)))?,
            "interface" => output(py, self.base.get("interface").unwrap_or(&json!(null)))?,
            "is_graph_call" => output(py, self.base.get("is_graph_call").unwrap_or(&json!(false)))?,
            "ip" => output(py, self.base.get("ip").unwrap_or(&json!(null)))?,
            "port" => output(py, self.base.get("port").unwrap_or(&json!(null)))?,
            "dp_idx" => output(py, self.base.get("dp_idx").unwrap_or(&json!(null)))?,
            "ipc_path" => output(py, self.base.get("ipc_path").unwrap_or(&json!(null)))?,
            "root_path" => output(py, self.base.get("root_path").unwrap_or(&json!(null)))?,
            "parent_path" => output(py, self.base.get("parent_path").unwrap_or(&json!(null)))?,
            "expend_path_list" => {
                output(py, self.base.get("expend_path_list").unwrap_or(&json!([])))?
            }
            "path_owner" => output(py, self.base.get("path_owner").unwrap_or(&json!(null)))?,
            "expected_ctrl_count" => output(
                py,
                self.base.get("expected_ctrl_count").unwrap_or(&json!(0)),
            )?,
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
}
#[pymethods]
impl PythonDependencyTargetInfo {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = DEPENDENCYTARGETINFO_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = DEPENDENCYTARGETINFO_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in DEPENDENCYTARGETINFO_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, DEPENDENCYTARGETINFO_FIELDS, 2, |index| {
            Ok(match index {
                2 => output(py, &json!(false))?,
                3 => output(py, &json!(null))?,
                4 => output(py, &json!(null))?,
                5 => output(py, &json!(null))?,
                6 => output(py, &json!(null))?,
                7 => output(py, &json!(null))?,
                8 => output(py, &json!(null))?,
                9 => output(py, &json!([]))?,
                10 => output(py, &json!(null))?,
                11 => output(py, &json!(0))?,
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(py, json!({}));
        for (name, value) in DEPENDENCYTARGETINFO_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn role(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "role")
    }
    #[setter]
    fn set_role(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("role", value)
    }
    #[getter]
    fn interface(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "interface")
    }
    #[setter]
    fn set_interface(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("interface", value)
    }
    #[getter]
    fn is_graph_call(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "is_graph_call")
    }
    #[setter]
    fn set_is_graph_call(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("is_graph_call", value)
    }
    #[getter]
    fn ip(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "ip")
    }
    #[setter]
    fn set_ip(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("ip", value)
    }
    #[getter]
    fn port(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "port")
    }
    #[setter]
    fn set_port(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("port", value)
    }
    #[getter]
    fn dp_idx(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "dp_idx")
    }
    #[setter]
    fn set_dp_idx(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("dp_idx", value)
    }
    #[getter]
    fn ipc_path(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "ipc_path")
    }
    #[setter]
    fn set_ipc_path(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("ipc_path", value)
    }
    #[getter]
    fn root_path(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "root_path")
    }
    #[setter]
    fn set_root_path(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("root_path", value)
    }
    #[getter]
    fn parent_path(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "parent_path")
    }
    #[setter]
    fn set_parent_path(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("parent_path", value)
    }
    #[getter]
    fn expend_path_list(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "expend_path_list")
    }
    #[setter]
    fn set_expend_path_list(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("expend_path_list", value)
    }
    #[getter]
    fn path_owner(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "path_owner")
    }
    #[setter]
    fn set_path_owner(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("path_owner", value)
    }
    #[getter]
    fn expected_ctrl_count(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "expected_ctrl_count")
    }
    #[setter]
    fn set_expected_ctrl_count(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("expected_ctrl_count", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, &encode(&self.snapshot(py)?)?)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !DEPENDENCYTARGETINFO_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        DEPENDENCYTARGETINFO_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if DEPENDENCYTARGETINFO_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        DEPENDENCYTARGETINFO_FIELDS.len()
    }
    fn gen_key(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "{}.{}",
            self.field(py, "role")?.bind(py).str()?,
            self.field(py, "interface")?.bind(py).str()?
        ))
    }
}

const DOWNSTREAMTARGET_FIELDS: &[&str] = &[
    "role",
    "interface",
    "is_graph_call",
    "ip",
    "port",
    "dp_idx",
    "ipc_path",
    "input_keys",
    "diamond_partial_match",
    "or_group",
];
#[pyclass(
    name = "DownstreamTarget",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonDownstreamTarget {
    base: Value,
    cache: Py<PyDict>,
}
impl PythonDownstreamTarget {
    pub(crate) fn from_core(py: Python<'_>, base: Value) -> Self {
        let mut normalized = json!({"role": null, "interface": null, "is_graph_call": false, "ip": null, "port": null, "dp_idx": null, "ipc_path": null, "input_keys": [], "diamond_partial_match": false, "or_group": ""});
        if let Some(values) = base.as_object() {
            for (name, value) in values {
                if normalized.get(name).is_some() {
                    normalized[name] = value.clone();
                }
            }
        }
        let base = normalized;
        Self {
            base: base,
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<Value> {
        let mut result = self.base.clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "role" => result["role"] = crate::python_runtime_buckets::graph_value(&value)?,
                "interface" => {
                    result["interface"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "is_graph_call" => {
                    result["is_graph_call"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "ip" => result["ip"] = crate::python_runtime_buckets::graph_value(&value)?,
                "port" => result["port"] = crate::python_runtime_buckets::graph_value(&value)?,
                "dp_idx" => result["dp_idx"] = crate::python_runtime_buckets::graph_value(&value)?,
                "ipc_path" => {
                    result["ipc_path"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "input_keys" => {
                    result["input_keys"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "diamond_partial_match" => {
                    result["diamond_partial_match"] =
                        crate::python_runtime_buckets::graph_value(&value)?
                }
                "or_group" => {
                    result["or_group"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                _ => unreachable!(),
            }
        }
        Ok(result)
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        let value = match name {
            "role" => output(py, self.base.get("role").unwrap_or(&json!(null)))?,
            "interface" => output(py, self.base.get("interface").unwrap_or(&json!(null)))?,
            "is_graph_call" => output(py, self.base.get("is_graph_call").unwrap_or(&json!(false)))?,
            "ip" => output(py, self.base.get("ip").unwrap_or(&json!(null)))?,
            "port" => output(py, self.base.get("port").unwrap_or(&json!(null)))?,
            "dp_idx" => output(py, self.base.get("dp_idx").unwrap_or(&json!(null)))?,
            "ipc_path" => output(py, self.base.get("ipc_path").unwrap_or(&json!(null)))?,
            "input_keys" => output(py, self.base.get("input_keys").unwrap_or(&json!([])))?,
            "diamond_partial_match" => output(
                py,
                self.base
                    .get("diamond_partial_match")
                    .unwrap_or(&json!(false)),
            )?,
            "or_group" => output(py, self.base.get("or_group").unwrap_or(&json!("")))?,
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
}
#[pymethods]
impl PythonDownstreamTarget {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = DOWNSTREAMTARGET_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = DOWNSTREAMTARGET_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in DOWNSTREAMTARGET_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, DOWNSTREAMTARGET_FIELDS, 2, |index| {
            Ok(match index {
                2 => output(py, &json!(false))?,
                3 => output(py, &json!(null))?,
                4 => output(py, &json!(null))?,
                5 => output(py, &json!(null))?,
                6 => output(py, &json!(null))?,
                7 => output(py, &json!([]))?,
                8 => output(py, &json!(false))?,
                9 => output(py, &json!(""))?,
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(py, json!({}));
        for (name, value) in DOWNSTREAMTARGET_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn role(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "role")
    }
    #[setter]
    fn set_role(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("role", value)
    }
    #[getter]
    fn interface(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "interface")
    }
    #[setter]
    fn set_interface(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("interface", value)
    }
    #[getter]
    fn is_graph_call(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "is_graph_call")
    }
    #[setter]
    fn set_is_graph_call(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("is_graph_call", value)
    }
    #[getter]
    fn ip(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "ip")
    }
    #[setter]
    fn set_ip(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("ip", value)
    }
    #[getter]
    fn port(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "port")
    }
    #[setter]
    fn set_port(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("port", value)
    }
    #[getter]
    fn dp_idx(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "dp_idx")
    }
    #[setter]
    fn set_dp_idx(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("dp_idx", value)
    }
    #[getter]
    fn ipc_path(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "ipc_path")
    }
    #[setter]
    fn set_ipc_path(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("ipc_path", value)
    }
    #[getter]
    fn input_keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "input_keys")
    }
    #[setter]
    fn set_input_keys(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("input_keys", value)
    }
    #[getter]
    fn diamond_partial_match(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "diamond_partial_match")
    }
    #[setter]
    fn set_diamond_partial_match(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("diamond_partial_match", value)
    }
    #[getter]
    fn or_group(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "or_group")
    }
    #[setter]
    fn set_or_group(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("or_group", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, &encode(&self.snapshot(py)?)?)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !DOWNSTREAMTARGET_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        DOWNSTREAMTARGET_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if DOWNSTREAMTARGET_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        DOWNSTREAMTARGET_FIELDS.len()
    }
    fn gen_key(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "{}.{}",
            self.field(py, "role")?.bind(py).str()?,
            self.field(py, "interface")?.bind(py).str()?
        ))
    }
}

const DOWNSTREAMPLAN_FIELDS: &[&str] = &["target", "diamond_reaches", "inheritance_reaches"];
#[pyclass(
    name = "DownstreamPlan",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonDownstreamPlan {
    base: Value,
    cache: Py<PyDict>,
}
impl PythonDownstreamPlan {
    pub(crate) fn from_core(py: Python<'_>, base: Value) -> Self {
        let mut normalized =
            json!({"target": null, "diamond_reaches": [], "inheritance_reaches": []});
        if let Some(values) = base.as_object() {
            for (name, value) in values {
                if normalized.get(name).is_some() {
                    normalized[name] = value.clone();
                }
            }
        }
        let base = normalized;
        Self {
            base: base,
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<Value> {
        let mut result = self.base.clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "target" => result["target"] = crate::python_runtime_buckets::graph_value(&value)?,
                "diamond_reaches" => {
                    result["diamond_reaches"] = crate::python_runtime_buckets::graph_value(&value)?
                }
                "inheritance_reaches" => {
                    result["inheritance_reaches"] =
                        crate::python_runtime_buckets::graph_value(&value)?
                }
                _ => unreachable!(),
            }
        }
        Ok(result)
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        let value = match name {
            "target" => output(py, self.base.get("target").unwrap_or(&json!(null)))?,
            "diamond_reaches" => {
                output(py, self.base.get("diamond_reaches").unwrap_or(&json!([])))?
            }
            "inheritance_reaches" => output(
                py,
                self.base.get("inheritance_reaches").unwrap_or(&json!([])),
            )?,
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
}
#[pymethods]
impl PythonDownstreamPlan {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = DOWNSTREAMPLAN_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = DOWNSTREAMPLAN_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in DOWNSTREAMPLAN_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, DOWNSTREAMPLAN_FIELDS, 1, |index| {
            Ok(match index {
                1 => output(py, &json!([]))?,
                2 => output(py, &json!([]))?,
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(py, json!({}));
        for (name, value) in DOWNSTREAMPLAN_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn target(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "target")
    }
    #[setter]
    fn set_target(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("target", value)
    }
    #[getter]
    fn diamond_reaches(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "diamond_reaches")
    }
    #[setter]
    fn set_diamond_reaches(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("diamond_reaches", value)
    }
    #[getter]
    fn inheritance_reaches(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "inheritance_reaches")
    }
    #[setter]
    fn set_inheritance_reaches(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("inheritance_reaches", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, &encode(&self.snapshot(py)?)?)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !DOWNSTREAMPLAN_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        DOWNSTREAMPLAN_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if DOWNSTREAMPLAN_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        DOWNSTREAMPLAN_FIELDS.len()
    }
}

const INTERFACENODE_FIELDS: &[&str] = &[
    "role",
    "interface_name",
    "inputs_or",
    "outputs",
    "global_parameters",
    "batching_strategy",
    "load_balance",
    "diamond_sources",
    "input_name_map",
    "output_name_map",
    "name_map_pairs",
    "activate_by_count",
    "passthrough_keys",
    "config",
];
#[pyclass(
    name = "InterfaceNode",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonInterfaceNode {
    base: Node,
    cache: Py<PyDict>,
}
impl PythonInterfaceNode {
    pub(crate) fn from_core(py: Python<'_>, base: Node) -> Self {
        Self {
            base: base,
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<Node> {
        let mut result = self.base.clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "role" => result.role = input(&value)?,
                "interface_name" => result.interface_name = input(&value)?,
                "inputs_or" => result.inputs_or = read_dependency_groups(&value)?,
                "outputs" => result.outputs = input(&value)?,
                "global_parameters" => result.global_parameters = input(&value)?,
                "batching_strategy" => {
                    result.batching_strategy = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .extract::<PyRef<PythonBatchingStrategyInfo>>()?
                                .snapshot(py)?,
                        )
                    }
                }
                "load_balance" => {
                    result.load_balance = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .extract::<PyRef<PythonLoadBalanceInfo>>()?
                                .snapshot(py)?,
                        )
                    }
                }
                "diamond_sources" => result.diamond_sources = input(&value)?,
                "input_name_map" => result.input_name_map = input(&value)?,
                "output_name_map" => result.output_name_map = input(&value)?,
                "name_map_pairs" => result.name_map_pairs = input(&value)?,
                "activate_by_count" => result.activate_by_count = input(&value)?,
                "passthrough_keys" => result.passthrough_keys = input(&value)?,
                "config" => result.config = input(&value)?,
                _ => unreachable!(),
            }
        }
        Ok(result)
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        let value = match name {
            "role" => output(py, &encode(&self.base.role)?)?,
            "interface_name" => output(py, &encode(&self.base.interface_name)?)?,
            "inputs_or" => dependency_groups(py, &self.base.inputs_or)?,
            "outputs" => node_outputs(py, &self.base.outputs)?,
            "global_parameters" => parameters(py, &self.base.global_parameters)?,
            "batching_strategy" => match &self.base.batching_strategy {
                Some(base) => {
                    Py::new(py, PythonBatchingStrategyInfo::from_core(py, base.clone()))?.into_any()
                }
                None => py.None(),
            },
            "load_balance" => match &self.base.load_balance {
                Some(base) => {
                    Py::new(py, PythonLoadBalanceInfo::from_core(py, base.clone()))?.into_any()
                }
                None => py.None(),
            },
            "diamond_sources" => output(py, &encode(&self.base.diamond_sources)?)?,
            "input_name_map" => output(py, &encode(&self.base.input_name_map)?)?,
            "output_name_map" => output(py, &encode(&self.base.output_name_map)?)?,
            "name_map_pairs" => output(py, &encode(&self.base.name_map_pairs)?)?,
            "activate_by_count" => output(py, &encode(&self.base.activate_by_count)?)?,
            "passthrough_keys" => output(py, &encode(&self.base.passthrough_keys)?)?,
            "config" => output(py, &encode(&self.base.config)?)?,
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
}
#[pymethods]
impl PythonInterfaceNode {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = INTERFACENODE_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = INTERFACENODE_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in INTERFACENODE_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, INTERFACENODE_FIELDS, 2, |index| {
            Ok(match index {
                2 => output(py, &json!([]))?,
                3 => output(py, &json!({}))?,
                4 => output(py, &json!([]))?,
                5 => output(py, &json!(null))?,
                6 => output(py, &json!(null))?,
                7 => output(py, &json!([]))?,
                8 => output(py, &json!({}))?,
                9 => output(py, &json!({}))?,
                10 => output(py, &json!([]))?,
                11 => output(py, &json!({}))?,
                12 => output(py, &json!({}))?,
                13 => output(py, &json!({}))?,
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(py, Node::default());
        for (name, value) in INTERFACENODE_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn role(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "role")
    }
    #[setter]
    fn set_role(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("role", value)
    }
    #[getter]
    fn interface_name(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "interface_name")
    }
    #[setter]
    fn set_interface_name(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("interface_name", value)
    }
    #[getter]
    fn inputs_or(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "inputs_or")
    }
    #[setter]
    fn set_inputs_or(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("inputs_or", value)
    }
    #[getter]
    fn outputs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "outputs")
    }
    #[setter]
    fn set_outputs(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("outputs", value)
    }
    #[getter]
    fn global_parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "global_parameters")
    }
    #[setter]
    fn set_global_parameters(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("global_parameters", value)
    }
    #[getter]
    fn batching_strategy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "batching_strategy")
    }
    #[setter]
    fn set_batching_strategy(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("batching_strategy", value)
    }
    #[getter]
    fn load_balance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "load_balance")
    }
    #[setter]
    fn set_load_balance(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("load_balance", value)
    }
    #[getter]
    fn diamond_sources(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "diamond_sources")
    }
    #[setter]
    fn set_diamond_sources(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("diamond_sources", value)
    }
    #[getter]
    fn input_name_map(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "input_name_map")
    }
    #[setter]
    fn set_input_name_map(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("input_name_map", value)
    }
    #[getter]
    fn output_name_map(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "output_name_map")
    }
    #[setter]
    fn set_output_name_map(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("output_name_map", value)
    }
    #[getter]
    fn name_map_pairs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "name_map_pairs")
    }
    #[setter]
    fn set_name_map_pairs(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("name_map_pairs", value)
    }
    #[getter]
    fn activate_by_count(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "activate_by_count")
    }
    #[setter]
    fn set_activate_by_count(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("activate_by_count", value)
    }
    #[getter]
    fn passthrough_keys(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "passthrough_keys")
    }
    #[setter]
    fn set_passthrough_keys(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("passthrough_keys", value)
    }
    #[getter]
    fn config(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "config")
    }
    #[setter]
    fn set_config(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("config", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut value = encode(&self.snapshot(py)?)?;
        if let Some(fields) = value.as_object_mut() {
            fields.retain(|name, _| INTERFACENODE_FIELDS.contains(&name.as_str()));
        }
        output(py, &value)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !INTERFACENODE_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        INTERFACENODE_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if INTERFACENODE_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        INTERFACENODE_FIELDS.len()
    }
    #[getter]
    fn full_name(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.snapshot(py)?.full_name())
    }
    #[staticmethod]
    fn gen_full_name(role: &str, interface_name: &str) -> String {
        format!("{role}.interface.{interface_name}")
    }
}

const GRAPHCALLNODE_FIELDS: &[&str] = &[
    "role",
    "call_name",
    "inputs_or",
    "wait_outputs_or",
    "finish_flags_or",
    "outputs",
    "diamond_sources",
    "input_name_map",
    "wait_output_name_map",
    "finish_flag_name_map",
    "activate_by_count",
];
#[pyclass(
    name = "GraphCallNode",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonGraphCallNode {
    base: Node,
    cache: Py<PyDict>,
}
impl PythonGraphCallNode {
    pub(crate) fn from_core(py: Python<'_>, base: Node) -> Self {
        Self {
            base: base,
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<Node> {
        let mut result = self.base.clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "role" => result.role = input(&value)?,
                "call_name" => result.call_name = input(&value)?,
                "inputs_or" => result.inputs_or = read_dependency_groups(&value)?,
                "wait_outputs_or" => result.wait_outputs_or = read_dependency_groups(&value)?,
                "finish_flags_or" => result.finish_flags_or = read_dependency_groups(&value)?,
                "outputs" => result.outputs = input(&value)?,
                "diamond_sources" => result.diamond_sources = input(&value)?,
                "input_name_map" => result.input_name_map = input(&value)?,
                "wait_output_name_map" => result.wait_output_name_map = input(&value)?,
                "finish_flag_name_map" => result.finish_flag_name_map = input(&value)?,
                "activate_by_count" => result.activate_by_count = input(&value)?,
                _ => unreachable!(),
            }
        }
        Ok(result)
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        let value = match name {
            "role" => output(py, &encode(&self.base.role)?)?,
            "call_name" => output(py, &encode(&self.base.call_name)?)?,
            "inputs_or" => dependency_groups(py, &self.base.inputs_or)?,
            "wait_outputs_or" => dependency_groups(py, &self.base.wait_outputs_or)?,
            "finish_flags_or" => dependency_groups(py, &self.base.finish_flags_or)?,
            "outputs" => node_outputs(py, &self.base.outputs)?,
            "diamond_sources" => output(py, &encode(&self.base.diamond_sources)?)?,
            "input_name_map" => output(py, &encode(&self.base.input_name_map)?)?,
            "wait_output_name_map" => output(py, &encode(&self.base.wait_output_name_map)?)?,
            "finish_flag_name_map" => output(py, &encode(&self.base.finish_flag_name_map)?)?,
            "activate_by_count" => output(py, &encode(&self.base.activate_by_count)?)?,
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
}
#[pymethods]
impl PythonGraphCallNode {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = GRAPHCALLNODE_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = GRAPHCALLNODE_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in GRAPHCALLNODE_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let values = arguments(py, args, kwargs, GRAPHCALLNODE_FIELDS, 2, |index| {
            Ok(match index {
                2 => output(py, &json!([]))?,
                3 => output(py, &json!([]))?,
                4 => output(py, &json!([]))?,
                5 => output(py, &json!({}))?,
                6 => output(py, &json!([]))?,
                7 => output(py, &json!({}))?,
                8 => output(py, &json!({}))?,
                9 => output(py, &json!({}))?,
                10 => output(py, &json!({}))?,
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(py, Node::default());
        for (name, value) in GRAPHCALLNODE_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn role(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "role")
    }
    #[setter]
    fn set_role(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("role", value)
    }
    #[getter]
    fn call_name(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "call_name")
    }
    #[setter]
    fn set_call_name(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("call_name", value)
    }
    #[getter]
    fn inputs_or(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "inputs_or")
    }
    #[setter]
    fn set_inputs_or(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("inputs_or", value)
    }
    #[getter]
    fn wait_outputs_or(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "wait_outputs_or")
    }
    #[setter]
    fn set_wait_outputs_or(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("wait_outputs_or", value)
    }
    #[getter]
    fn finish_flags_or(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "finish_flags_or")
    }
    #[setter]
    fn set_finish_flags_or(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("finish_flags_or", value)
    }
    #[getter]
    fn outputs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "outputs")
    }
    #[setter]
    fn set_outputs(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("outputs", value)
    }
    #[getter]
    fn diamond_sources(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "diamond_sources")
    }
    #[setter]
    fn set_diamond_sources(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("diamond_sources", value)
    }
    #[getter]
    fn input_name_map(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "input_name_map")
    }
    #[setter]
    fn set_input_name_map(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("input_name_map", value)
    }
    #[getter]
    fn wait_output_name_map(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "wait_output_name_map")
    }
    #[setter]
    fn set_wait_output_name_map(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("wait_output_name_map", value)
    }
    #[getter]
    fn finish_flag_name_map(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "finish_flag_name_map")
    }
    #[setter]
    fn set_finish_flag_name_map(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("finish_flag_name_map", value)
    }
    #[getter]
    fn activate_by_count(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "activate_by_count")
    }
    #[setter]
    fn set_activate_by_count(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("activate_by_count", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut value = encode(&self.snapshot(py)?)?;
        if let Some(fields) = value.as_object_mut() {
            fields.retain(|name, _| GRAPHCALLNODE_FIELDS.contains(&name.as_str()));
        }
        output(py, &value)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !GRAPHCALLNODE_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        GRAPHCALLNODE_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if GRAPHCALLNODE_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        GRAPHCALLNODE_FIELDS.len()
    }
    #[getter]
    fn full_name(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.snapshot(py)?.full_name())
    }
}

const GRAPH_FIELDS: &[&str] = &[
    "roles",
    "interface_nodes",
    "graph_call_nodes",
    "all_nodes",
    "global_parameters",
    "role_launch_orders",
    "role_needs_kv_pool_barrier",
    "ref_role_names",
    "ref_global_parameter_names",
];
#[pyclass(
    name = "Graph",
    module = "omni_flow.control_flow._native",
    weakref
)]
pub(crate) struct PythonGraph {
    base: Arc<StructuredGraph>,
    cache: Py<PyDict>,
}
impl PythonGraph {
    pub(crate) fn from_core(py: Python<'_>, base: StructuredGraph) -> Self {
        Self {
            base: Arc::new(base),
            cache: PyDict::new(py).unbind(),
        }
    }
    pub(crate) fn snapshot(&self, py: Python<'_>) -> PyResult<Arc<StructuredGraph>> {
        if self.cache.bind(py).is_empty() {
            return Ok(self.base.clone());
        }
        let mut result = (*self.base).clone();
        for (name, value) in self.cache.bind(py).iter() {
            match name.extract::<String>()?.as_str() {
                "roles" => result.roles = input(&value)?,
                "interface_nodes" => result.interface_nodes = read_node_map(&value)?,
                "graph_call_nodes" => result.graph_call_nodes = read_node_map(&value)?,
                "all_nodes" => {
                    result.all_nodes = value
                        .try_iter()?
                        .map(|item| read_node(&item?))
                        .collect::<PyResult<Vec<_>>>()?
                }
                "global_parameters" => result.global_parameters = input(&value)?,
                "role_launch_orders" => result.role_launch_orders = input(&value)?,
                "role_needs_kv_pool_barrier" => result.role_needs_kv_pool_barrier = input(&value)?,
                "ref_role_names" => result.ref_role_names = input(&value)?,
                "ref_global_parameter_names" => result.ref_global_parameter_names = input(&value)?,
                _ => unreachable!(),
            }
        }
        Ok(Arc::new(result))
    }
    fn field(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.cache.bind(py).get_item(name)? {
            return Ok(value.unbind());
        }
        if matches!(name, "interface_nodes" | "graph_call_nodes" | "all_nodes") {
            let interfaces = node_map(py, &self.base.interface_nodes, false)?;
            let calls = node_map(py, &self.base.graph_call_nodes, true)?;
            let nodes = PyList::empty(py);
            for node in &self.base.all_nodes {
                let inventory = if node.interface_name.is_empty() {
                    &calls
                } else {
                    &interfaces
                };
                nodes.append(inventory.bind(py).get_item(node.full_name())?)?;
            }
            self.cache
                .bind(py)
                .set_item("interface_nodes", interfaces)?;
            self.cache.bind(py).set_item("graph_call_nodes", calls)?;
            self.cache.bind(py).set_item("all_nodes", nodes)?;
            return Ok(self.cache.bind(py).get_item(name)?.unwrap().unbind());
        }
        let value = match name {
            "roles" => output(py, &encode(&self.base.roles)?)?,
            "interface_nodes" => node_map(py, &self.base.interface_nodes, false)?,
            "graph_call_nodes" => node_map(py, &self.base.graph_call_nodes, true)?,
            "all_nodes" => self.all_node_views(py)?,
            "global_parameters" => parameters(py, &self.base.global_parameters)?,
            "role_launch_orders" => output(py, &encode(&self.base.role_launch_orders)?)?,
            "role_needs_kv_pool_barrier" => {
                output(py, &encode(&self.base.role_needs_kv_pool_barrier)?)?
            }
            "ref_role_names" => PySet::new(py, &self.base.ref_role_names)?
                .into_any()
                .unbind(),
            "ref_global_parameter_names" => PySet::new(py, &self.base.ref_global_parameter_names)?
                .into_any()
                .unbind(),
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned())),
        };
        self.cache.bind(py).set_item(name, &value)?;
        Ok(value)
    }
    fn all_node_views(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let interfaces = self.field(py, "interface_nodes")?;
        let calls = self.field(py, "graph_call_nodes")?;
        let list = PyList::empty(py);
        for node in &self.base.all_nodes {
            let mapping = if node.interface_name.is_empty() {
                &calls
            } else {
                &interfaces
            };
            let value = mapping.bind(py).get_item(node.full_name())?;
            list.append(value)?;
        }
        Ok(list.into_any().unbind())
    }
}
#[pymethods]
impl PythonGraph {
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<Self>>() else {
            return Ok(py.NotImplemented());
        };
        if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
            return Ok(py.NotImplemented());
        }
        let left = GRAPH_FIELDS
            .iter()
            .map(|name| self.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let right = GRAPH_FIELDS
            .iter()
            .map(|name| other.field(py, name))
            .collect::<PyResult<Vec<_>>>()?;
        let same = equal(py, &left, &right)?;
        Ok((if matches!(op, CompareOp::Eq) {
            same
        } else {
            !same
        })
        .into_pyobject(py)?
        .to_owned()
        .into_any()
        .unbind())
    }
    #[pyo3(signature=(**changes))]
    fn replace(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let kwargs = PyDict::new(py);
        for name in GRAPH_FIELDS {
            kwargs.set_item(*name, self.field(py, name)?)?;
        }
        if let Some(changes) = changes {
            for (name, value) in changes {
                kwargs.set_item(name, value)?;
            }
        }
        Self::new(py, &PyTuple::empty(py), Some(&kwargs))
    }

    #[pyo3(signature=(operation,role,interface,**args))]
    fn query(
        &self,
        py: Python<'_>,
        operation: &str,
        role: &str,
        interface: &str,
        args: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let args = args.cloned().unwrap_or_else(|| PyDict::new(py));
        query_object(py, self.snapshot(py)?, operation, role, interface, &args)
    }
    fn reachable_global_param_groups(
        &self,
        py: Python<'_>,
        role: &str,
        interface: &str,
    ) -> PyResult<Vec<(Vec<String>, Vec<String>)>> {
        let graph = self.snapshot(py)?;
        Ok(py.without_gil(|| {
            crate::graph::collection::reachable_global_param_groups(&graph, role, interface)
        }))
    }
    fn reachable_nodes_for_graph_call(
        &self,
        py: Python<'_>,
        role: &str,
        interface: &str,
    ) -> PyResult<Py<PyAny>> {
        let graph = self.snapshot(py)?;
        output(
            py,
            &encode(&py.without_gil(|| {
                crate::graph::collection::reachable_nodes_for_graph_call(&graph, role, interface)
            }))?,
        )
    }
    #[new]
    #[pyo3(signature=(*args,**kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        if args.len() == 1 && kwargs.is_none() {
            let value = args.get_item(0)?;
            if let Ok(owner) = value.extract::<PyRef<Self>>() {
                return Ok(Self::from_core(py, (*owner.snapshot(py)?).clone()));
            }
            if value.is_instance_of::<PyDict>() {
                return Ok(Self::from_core(py, input(&value)?));
            }
        }
        let values = arguments(py, args, kwargs, GRAPH_FIELDS, 1, |index| {
            Ok(match index {
                1 => output(py, &json!({}))?,
                2 => output(py, &json!({}))?,
                3 => output(py, &json!([]))?,
                4 => output(py, &json!([]))?,
                5 => output(py, &json!({}))?,
                6 => output(py, &json!({}))?,
                7 => PySet::empty(py)?.into_any().unbind(),
                8 => PySet::empty(py)?.into_any().unbind(),
                _ => py.None(),
            })
        })?;
        let owner = Self::from_core(py, StructuredGraph::default());
        for (name, value) in GRAPH_FIELDS.iter().zip(values) {
            owner.cache.bind(py).set_item(*name, value)?;
        }
        Ok(owner)
    }
    #[getter]
    fn roles(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "roles")
    }
    #[setter]
    fn set_roles(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("roles", value)
    }
    #[getter]
    fn interface_nodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "interface_nodes")
    }
    #[setter]
    fn set_interface_nodes(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("interface_nodes", value)
    }
    #[getter]
    fn graph_call_nodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "graph_call_nodes")
    }
    #[setter]
    fn set_graph_call_nodes(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("graph_call_nodes", value)
    }
    #[getter]
    fn all_nodes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "all_nodes")
    }
    #[setter]
    fn set_all_nodes(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("all_nodes", value)
    }
    #[getter]
    fn global_parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "global_parameters")
    }
    #[setter]
    fn set_global_parameters(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("global_parameters", value)
    }
    #[getter]
    fn role_launch_orders(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "role_launch_orders")
    }
    #[setter]
    fn set_role_launch_orders(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("role_launch_orders", value)
    }
    #[getter]
    fn role_needs_kv_pool_barrier(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "role_needs_kv_pool_barrier")
    }
    #[setter]
    fn set_role_needs_kv_pool_barrier(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache
            .bind(py)
            .set_item("role_needs_kv_pool_barrier", value)
    }
    #[getter]
    fn ref_role_names(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "ref_role_names")
    }
    #[setter]
    fn set_ref_role_names(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache.bind(py).set_item("ref_role_names", value)
    }
    #[getter]
    fn ref_global_parameter_names(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.field(py, "ref_global_parameter_names")
    }
    #[setter]
    fn set_ref_global_parameter_names(&self, py: Python<'_>, value: Py<PyAny>) -> PyResult<()> {
        self.cache
            .bind(py)
            .set_item("ref_global_parameter_names", value)
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.cache)
    }
    fn __clear__(&mut self, py: Python<'_>) {
        self.cache = PyDict::new(py).unbind();
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        output(py, &encode(&*self.snapshot(py)?)?)
    }
    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.field(py, name)
    }
    fn __setitem__(&self, py: Python<'_>, name: &str, value: Py<PyAny>) -> PyResult<()> {
        if !GRAPH_FIELDS.contains(&name) {
            return Err(pyo3::exceptions::PyKeyError::new_err(name.to_owned()));
        }
        self.cache.bind(py).set_item(name, value)
    }
    fn keys(&self) -> Vec<&'static str> {
        GRAPH_FIELDS.to_vec()
    }
    #[pyo3(signature=(name,default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        if GRAPH_FIELDS.contains(&name) {
            self.field(py, name)
        } else {
            Ok(default.unwrap_or_else(|| py.None()))
        }
    }
    fn __len__(&self) -> usize {
        GRAPH_FIELDS.len()
    }
    #[getter]
    fn structured_graph(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.to_dict(py)
    }
}

fn node_outputs(
    py: Python<'_>,
    outputs: &IndexMap<usize, (String, Vec<String>)>,
) -> PyResult<Py<PyAny>> {
    let result = PyDict::new(py);
    for (key, (name, values)) in outputs {
        result.set_item(key, (name, PyList::new(py, values)?))?;
    }
    Ok(result.into_any().unbind())
}
thread_local! { static ACTIVE_VALUES: std::cell::RefCell<std::collections::HashSet<usize>> = std::cell::RefCell::new(std::collections::HashSet::new()); }
struct ValueGuard(usize);
impl ValueGuard {
    fn enter(identity: usize) -> PyResult<Self> {
        if !ACTIVE_VALUES.with(|values| values.borrow_mut().insert(identity)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "cyclic graph value",
            ));
        }
        Ok(Self(identity))
    }
}
impl Drop for ValueGuard {
    fn drop(&mut self) {
        ACTIVE_VALUES.with(|values| {
            values.borrow_mut().remove(&self.0);
        });
    }
}
pub(crate) fn native_value(value: &Bound<'_, PyAny>) -> PyResult<Option<Value>> {
    if let Ok(value) = value.extract::<PyRef<PythonDependency>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&value.snapshot(value.py())?)?));
    }
    if let Ok(value) = value.extract::<PyRef<PythonGlobalParameterInfo>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&value.snapshot(value.py())?)?));
    }
    if let Ok(value) = value.extract::<PyRef<PythonBatchingStrategyInfo>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&value.snapshot(value.py())?)?));
    }
    if let Ok(value) = value.extract::<PyRef<PythonLoadBalanceInfo>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&value.snapshot(value.py())?)?));
    }
    if let Ok(value) = value.extract::<PyRef<PythonDependencyTargetInfo>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&value.snapshot(value.py())?)?));
    }
    if let Ok(value) = value.extract::<PyRef<PythonDownstreamTarget>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&value.snapshot(value.py())?)?));
    }
    if let Ok(value) = value.extract::<PyRef<PythonDownstreamPlan>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&value.snapshot(value.py())?)?));
    }
    if let Ok(value) = value.extract::<PyRef<PythonInterfaceNode>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&value.snapshot(value.py())?)?));
    }
    if let Ok(value) = value.extract::<PyRef<PythonGraphCallNode>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&value.snapshot(value.py())?)?));
    }
    if let Ok(value) = value.extract::<PyRef<PythonGraph>>() {
        let _guard = ValueGuard::enter(value.as_ptr() as usize)?;
        return Ok(Some(encode(&*value.snapshot(value.py())?)?));
    }
    Ok(None)
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonDependency>()?;
    module.add_class::<PythonGlobalParameterInfo>()?;
    module.add_class::<PythonBatchingStrategyInfo>()?;
    module.add_class::<PythonLoadBalanceInfo>()?;
    module.add_class::<PythonDependencyTargetInfo>()?;
    module.add_class::<PythonDownstreamTarget>()?;
    module.add_class::<PythonDownstreamPlan>()?;
    module.add_class::<PythonInterfaceNode>()?;
    module.add_class::<PythonGraphCallNode>()?;
    module.add_class::<PythonGraph>()?;
    module.add("StructuredGraphView", module.py().get_type::<PythonGraph>())?;
    Ok(())
}

pub(crate) fn query_object(
    py: Python<'_>,
    graph: Arc<StructuredGraph>,
    operation: &str,
    role: &str,
    interface: &str,
    args: &Bound<'_, PyDict>,
) -> PyResult<Py<PyAny>> {
    let arguments = crate::python_runtime_buckets::graph_value(args.as_any())?;
    let result = py
        .without_gil(|| {
            crate::graph::queries::parser_query(&graph, operation, role, interface, &arguments)
        })
        .map_err(err)?;
    if operation == "check_sequence_depency" {
        return PyList::new(
            py,
            result
                .as_array()
                .ok_or_else(|| err("expected dependency targets"))?
                .iter()
                .cloned()
                .map(|base| Py::new(py, PythonDependencyTargetInfo::from_core(py, base)))
                .collect::<PyResult<Vec<_>>>()?,
        )
        .map(|list| list.into_any().unbind());
    }
    if operation == "analyze_downstream" {
        let diamonds = result["diamonds"]
            .as_array()
            .ok_or_else(|| err("missing diamonds"))?
            .iter()
            .cloned()
            .map(|base| Py::new(py, PythonDependencyTargetInfo::from_core(py, base)))
            .collect::<PyResult<Vec<_>>>()?;
        let parents = args
            .get_item("parent_dependence_targets")?
            .unwrap_or_else(|| PyList::empty(py).into_any());
        let plans = PyList::empty(py);
        for plan in result["plans"]
            .as_array()
            .ok_or_else(|| err("missing plans"))?
        {
            let owner = PythonDownstreamPlan::from_core(py, plan.clone());
            owner.cache.bind(py).set_item(
                "target",
                Py::new(
                    py,
                    PythonDownstreamTarget::from_core(py, plan["target"].clone()),
                )?,
            )?;
            let reached = PyList::empty(py);
            for index in plan["diamond_indices"]
                .as_array()
                .ok_or_else(|| err("missing diamond indices"))?
            {
                reached.append(
                    &diamonds[index.as_u64().ok_or_else(|| err("invalid diamond index"))? as usize],
                )?;
            }
            let inherited = PyList::empty(py);
            for index in plan["inheritance_indices"]
                .as_array()
                .ok_or_else(|| err("missing inheritance indices"))?
            {
                inherited.append(parents.get_item(
                    index.as_u64().ok_or_else(|| err("invalid parent index"))? as usize,
                )?)?;
            }
            owner.cache.bind(py).set_item("diamond_reaches", reached)?;
            owner
                .cache
                .bind(py)
                .set_item("inheritance_reaches", inherited)?;
            plans.append(Py::new(py, owner)?)?;
        }
        return Ok((plans, PyList::new(py, diamonds)?)
            .into_pyobject(py)?
            .into_any()
            .unbind());
    }
    output(py, &result)
}
pub(crate) fn graph_snapshot(value: &Bound<'_, PyAny>) -> PyResult<Arc<StructuredGraph>> {
    if let Ok(owner) = value.extract::<PyRef<PythonGraph>>() {
        owner.snapshot(value.py())
    } else {
        input(value).map(Arc::new)
    }
}

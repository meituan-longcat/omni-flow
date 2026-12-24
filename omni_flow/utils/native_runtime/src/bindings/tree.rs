//! Capture Python containers once, run native work, then reconstruct once.
//! Python mapping/dataclass protocols remain interpreter boundaries; no IO or
//! asynchronous control flow is executed while visiting or rebuilding a tree.
use pyo3::{prelude::*, types::{PyDict, PyList, PyTuple, PyType, PyString, PyBytes, PyInt, PyFloat}, exceptions::PyValueError};

pub enum Tree {
    Atom(Py<PyAny>),
    Slot(usize),
    List(Vec<Tree>),
    Tuple(Vec<Tree>),
    Mapping(Vec<(Py<PyAny>, Tree)>),
    Dataclass(Py<PyAny>, Vec<(String, Tree)>),
}

pub struct TreeCodec<'py> {
    mapping: Bound<'py, PyAny>,
    dataclasses: Bound<'py, PyModule>,
}
impl<'py> TreeCodec<'py> {
    pub fn new(py: Python<'py>) -> PyResult<Self> {
        Ok(Self { mapping: py.import("collections.abc")?.getattr("Mapping")?,
            dataclasses: py.import("dataclasses")? })
    }
    pub fn contains_string_prefix(&self, value: &Bound<'py, PyAny>, prefix: &str) -> PyResult<bool> {
        // Reuse the same supported-container contract as capture/rebuild.
        let mut found = false;
        self.capture(value, &mut |value| {
            if let Ok(text) = value.downcast::<PyString>() {
                found |= text.to_str()?.starts_with(prefix);
            }
            Ok(None)
        })?;
        Ok(found)
    }
    pub fn capture(&self, value: &Bound<'py, PyAny>, leaf: &mut impl FnMut(&Bound<'py, PyAny>) -> PyResult<Option<usize>>) -> PyResult<Tree> {
        self.visit(value, leaf, &mut Vec::new())
    }
    fn visit(&self, value: &Bound<'py, PyAny>, leaf: &mut impl FnMut(&Bound<'py, PyAny>) -> PyResult<Option<usize>>, ancestors: &mut Vec<usize>) -> PyResult<Tree> {
        if let Some(slot) = leaf(value)? { return Ok(Tree::Slot(slot)); }
        if value.is_none() || value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() || value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>() {
            return Ok(Tree::Atom(value.clone().unbind()));
        }
        if ancestors.len() >= 256 || ancestors.contains(&(value.as_ptr() as usize)) {
            return Err(PyValueError::new_err("cyclic or excessively nested input tree"));
        }
        ancestors.push(value.as_ptr() as usize);
        let result = if let Ok(values) = value.downcast::<PyList>() {
            Tree::List(values.iter().map(|v| self.visit(&v, leaf, ancestors)).collect::<PyResult<_>>()?)
        } else if let Ok(values) = value.downcast::<PyTuple>() {
            Tree::Tuple(values.iter().map(|v| self.visit(&v, leaf, ancestors)).collect::<PyResult<_>>()?)
        } else if value.is_instance(&self.mapping)? {
            let mut result = Vec::new();
            for pair in value.call_method0("items")?.try_iter()? {
                let pair = pair?;
                result.push((pair.get_item(0)?.unbind(), self.visit(&pair.get_item(1)?, leaf, ancestors)?));
            }
            Tree::Mapping(result)
        } else if !value.is_instance_of::<PyType>() && self.dataclasses.getattr("is_dataclass")?.call1((value,))?.is_truthy()? {
            let mut result = Vec::new();
            for field in self.dataclasses.getattr("fields")?.call1((value,))?.try_iter()? {
                let field = field?;
                if field.getattr("init")?.is_truthy()? {
                    let name: String = field.getattr("name")?.extract()?;
                    result.push((name.clone(), self.visit(&value.getattr(name.as_str())?, leaf, ancestors)?));
                }
            }
            Tree::Dataclass(value.clone().unbind(), result)
        } else { Tree::Atom(value.clone().unbind()) };
        ancestors.pop();
        Ok(result)
    }
}
impl Tree {
    /// JSON staging historically normalizes tuples to lists.
    pub fn lists(self) -> Self {
        match self {
            Self::Tuple(v) | Self::List(v) => Self::List(v.into_iter().map(Self::lists).collect()),
            Self::Mapping(v) => Self::Mapping(v.into_iter().map(|(k,v)| (k,v.lists())).collect()),
            Self::Dataclass(o,v) => Self::Dataclass(o,v.into_iter().map(|(k,v)| (k,v.lists())).collect()),
            value => value,
        }
    }
    pub fn rebuild(&self, py: Python<'_>, slots: &[Py<PyAny>]) -> PyResult<Py<PyAny>> {
        Ok(match self {
            Self::Atom(value) => value.clone_ref(py),
            Self::Slot(index) => slots[*index].clone_ref(py),
            Self::List(values) => PyList::new(py, values.iter().map(|v| v.rebuild(py, slots)).collect::<PyResult<Vec<_>>>()?)?.unbind().into_any(),
            Self::Tuple(values) => PyTuple::new(py, values.iter().map(|v| v.rebuild(py, slots)).collect::<PyResult<Vec<_>>>()?)?.unbind().into_any(),
            Self::Mapping(values) => {
                let result = PyDict::new(py);
                for (key, value) in values { result.set_item(key, value.rebuild(py, slots)?)?; }
                result.unbind().into_any()
            }
            Self::Dataclass(original, values) => {
                let changes = PyDict::new(py);
                for (name, value) in values { changes.set_item(name, value.rebuild(py, slots)?)?; }
                py.import("dataclasses")?.getattr("replace")?.call((original,), Some(&changes))?.unbind()
            }
        })
    }
}

//! Immutable native path identity. Canonical encoding is the protocol's exact
//! historical tagged dataclass representation, independent of Python class shape.
use super::{invariant, to_python};
use crate::protocol::{Index, PathToken};
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyBool, PyInt, PyTuple},
};

#[pyclass(
    name = "PathToken",
    frozen,
    module = "omni_flow.control_flow.sdk.protocol"
)]
#[derive(Clone)]
pub(crate) struct PythonPathToken {
    pub(crate) token: PathToken,
}
#[pymethods]
impl PythonPathToken {
    #[new]
    fn new(
        node_key: &str,
        activation_id: &str,
        yield_ordinal: &Bound<'_, PyAny>,
        event_id: &str,
    ) -> PyResult<Self> {
        if !yield_ordinal.is_instance_of::<PyInt>() || yield_ordinal.is_instance_of::<PyBool>() {
            return Err(invariant("yield_ordinal must be an integer"));
        }
        let ordinal = yield_ordinal
            .str()?
            .to_str()?
            .parse::<Index>()
            .map_err(|_| invariant("yield_ordinal must be non-negative"))?;
        Ok(Self {
            token: PathToken::new(node_key, activation_id, ordinal, event_id).map_err(invariant)?,
        })
    }
    #[getter]
    fn node_key(&self) -> &str {
        self.token.node_key()
    }
    #[getter]
    fn activation_id(&self) -> &str {
        self.token.activation_id()
    }
    #[getter]
    fn yield_ordinal(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, self.token.yield_ordinal())
    }
    #[getter]
    fn event_id(&self) -> &str {
        self.token.event_id()
    }
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        to_python(py, &self.token)
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        (
            self.token.node_key(),
            self.token.activation_id(),
            self.yield_ordinal(py)?,
            self.token.event_id(),
        )
            .into_pyobject(py)?
            .hash()
    }
    fn __richcmp__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let value = match op {
            CompareOp::Eq => self.token == other.token,
            CompareOp::Ne => self.token != other.token,
            _ => return Ok(py.NotImplemented()),
        };
        Ok(value.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn __repr__(&self) -> String {
        format!(
            "PathToken(node_key={:?}, activation_id={:?}, yield_ordinal={}, event_id={:?})",
            self.token.node_key(),
            self.token.activation_id(),
            self.token.yield_ordinal(),
            self.token.event_id()
        )
    }
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let args = (
            self.token.node_key(),
            self.token.activation_id(),
            self.yield_ordinal(py)?,
            self.token.event_id(),
        )
            .into_pyobject(py)?;
        Ok((py.get_type::<Self>(), args)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
}

pub(crate) fn path_to_python(py: Python<'_>, path: &[PathToken]) -> PyResult<Py<PyAny>> {
    let values = path
        .iter()
        .cloned()
        .map(|token| Py::new(py, PythonPathToken { token }))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, values)?.into_any().unbind())
}

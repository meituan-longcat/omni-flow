//! Opaque Python forward values; registrations notify actual engine bindings.
use indexmap::IndexMap;
use pyo3::{
    exceptions::{PyKeyError, PyTypeError, PyValueError},
    prelude::*,
};
use pyo3::{PyTraverseError, PyVisit};
use std::sync::Mutex;

#[pyclass(
    name = "ForwardFunctions",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonForwardFunctions {
    forwards: Mutex<IndexMap<String, Py<PyAny>>>,
    listeners: Mutex<Vec<Py<PyAny>>>,
}
#[pymethods]
impl PythonForwardFunctions {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for value in self.forwards.lock().unwrap().values() {
            visit.call(value)?;
        }
        for value in self.listeners.lock().unwrap().iter() {
            visit.call(value)?;
        }
        Ok(())
    }
    fn __clear__(&self) {
        let forwards = std::mem::take(&mut *self.forwards.lock().unwrap());
        let listeners = std::mem::take(&mut *self.listeners.lock().unwrap());
        drop(forwards);
        drop(listeners);
    }
    #[new]
    #[pyo3(signature=(forwards=None))]
    fn new(forwards: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut values = IndexMap::new();
        if let Some(forwards) = forwards {
            for pair in forwards.call_method0("items")?.try_iter()? {
                let pair = pair?;
                values.insert(pair.get_item(0)?.extract()?, pair.get_item(1)?.unbind());
            }
        }
        Ok(Self {
            forwards: Mutex::new(values),
            listeners: Mutex::new(vec![]),
        })
    }
    fn register(&self, py: Python<'_>, node: &str, forward: Py<PyAny>) -> PyResult<Py<PyAny>> {
        if node.is_empty() {
            return Err(PyValueError::new_err("node_key must not be empty"));
        }
        if !forward.bind(py).is_callable() && !forward.extract::<PyRef<crate::python_extensions::PythonImplementation>>(py).is_ok_and(|value|value.implementation.kind()=="forward") {
            return Err(PyTypeError::new_err("forward must be callable"));
        }
        let previous = self
            .forwards
            .lock()
            .unwrap()
            .insert(node.to_owned(), forward.clone_ref(py));
        drop(previous);
        let listeners = self
            .listeners
            .lock()
            .unwrap()
            .iter()
            .map(|listener| listener.clone_ref(py))
            .collect::<Vec<_>>();
        for listener in listeners {
            listener.call1(py, (node, forward.clone_ref(py)))?;
        }
        Ok(forward)
    }
    fn forward(&self, py: Python<'_>, node: &str) -> PyResult<Py<PyAny>> {
        self.forwards
            .lock()
            .unwrap()
            .get(node)
            .map(|forward| forward.clone_ref(py))
            .ok_or_else(|| {
                PyKeyError::new_err(format!(
                    "no forward registered for {}",
                    pyo3::types::PyString::new(py, node)
                        .repr()
                        .map(|value| value.to_string())
                        .unwrap_or_else(|_| format!("{node:?}"))
                ))
            })
    }
    fn __contains__(&self, node: &str) -> bool {
        self.forwards.lock().unwrap().contains_key(node)
    }
    fn items(&self, py: Python<'_>) -> Vec<(String, Py<PyAny>)> {
        self.forwards
            .lock()
            .unwrap()
            .iter()
            .map(|(node, forward)| (node.clone(), forward.clone_ref(py)))
            .collect()
    }
    fn attach(&self, py: Python<'_>, listener: Py<PyAny>) -> PyResult<()> {
        self.listeners.lock().unwrap().push(listener.clone_ref(py));
        for (node, forward) in self.items(py) {
            listener.call1(py, (node, forward))?;
        }
        Ok(())
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonForwardFunctions>()?;
    Ok(())
}

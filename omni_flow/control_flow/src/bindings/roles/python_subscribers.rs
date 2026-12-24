//! Startup discovery diagnostic lock only. Request preload IO is owned by the
//! original native Data Flow request, not a Python subscriber callback backend.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::roles::subscribers::{PreloadSubscribers, SubscriberLock};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::Mutex;

#[pyclass(
    name = "PreloadSubscribersLock",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonSubscriberLock {
    owner: PreloadSubscribers,
    held: Mutex<Vec<SubscriberLock>>,
}
impl PythonSubscriberLock {
    pub(crate) fn new(owner: PreloadSubscribers) -> Self {
        Self {
            owner,
            held: Mutex::new(vec![]),
        }
    }
}
#[pymethods]
impl PythonSubscriberLock {
    #[pyo3(signature=(blocking=true))]
    fn acquire(&self, py: Python<'_>, blocking: bool) -> bool {
        py.without_gil(|| {
            let Some(lock) = self.owner.lock(blocking) else {
                return false;
            };
            self.held.lock().unwrap().push(lock);
            true
        })
    }
    fn release(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| {
            let mut held = self.held.lock().unwrap();
            if !held.last().is_some_and(SubscriberLock::can_release) {
                return Err(PyRuntimeError::new_err("cannot release un-acquired lock"));
            }
            held.pop();
            Ok(())
        })
    }
    fn __enter__(&self, py: Python<'_>) -> bool {
        self.acquire(py, true)
    }
    fn __exit__(
        &self,
        py: Python<'_>,
        _a: &Bound<'_, PyAny>,
        _b: &Bound<'_, PyAny>,
        _c: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.release(py)
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonSubscriberLock>()
}

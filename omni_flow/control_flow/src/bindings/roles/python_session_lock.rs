//! Python user-data factories over native persistent cells and recursive locks.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::protocol::RequestKey;
use crate::python_roles::PythonRequestKey;
use crate::support::session_lock::{SessionJobLock, SessionLockKey, SessionLockManager};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Data = Mutex<Option<Py<PyAny>>>;
struct Blocking(bool);
impl FromPyObject<'_> for Blocking {
    fn extract_bound(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(value.is_truthy()?))
    }
}
#[pyclass(
    name = "SessionJobLock",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonSessionJobLock {
    lock: Arc<SessionJobLock<Data>>,
}
#[pymethods]
impl PythonSessionJobLock {
    #[getter]
    fn lock(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __enter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        py.without_gil(|| self.lock.acquire());
        Ok(self
            .lock
            .instance
            .lock()
            .unwrap()
            .as_ref()
            .expect("Python data initialized before handle publication")
            .clone_ref(py))
    }
    fn __exit__(
        &self,
        _ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        self.lock
            .release_checked()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(false)
    }
    #[pyo3(signature = (blocking=Blocking(true)), text_signature = "($self, blocking=True)")]
    fn acquire(&self, py: Python<'_>, blocking: Blocking) -> bool {
        if blocking.0 {
            py.without_gil(|| self.lock.acquire());
            true
        } else {
            self.lock.try_acquire()
        }
    }
    fn release(&self) -> PyResult<()> {
        self.lock
            .release_checked()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    #[getter]
    fn instance(&self, py: Python<'_>) -> Py<PyAny> {
        self.lock
            .instance
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .clone_ref(py)
    }
    #[getter]
    fn session_job_key(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let parts: Vec<String> = match &self.lock.key {
            SessionLockKey::Session { session, job } => {
                vec!["session".into(), session.clone(), job.clone()]
            }
            SessionLockKey::Request { request, job } => vec![
                "request".into(),
                request.session_id().into(),
                request.gc_id().into(),
                job.clone(),
            ],
        };
        Ok(PyTuple::new(py, parts)?.into_any().unbind())
    }
}
#[pyclass(
    name = "SessionLockManager",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonSessionLockManager {
    manager: SessionLockManager<Data>,
}
impl PythonSessionLockManager {
    pub(crate) fn close_action(&self)->omni_native_runtime::close_service::Close {
        let manager=self.manager.clone();
        Arc::new(move || {let manager=manager.clone();Box::pin(async move {
            omni_native_runtime::task::submit_cpu(move ||manager.stop_cleaner()).map_err(str::to_owned)?
                .await.ok_or_else(||"session cleaner close worker stopped".into())
        })})
    }

    fn get(
        &self,
        py: Python<'_>,
        key: SessionLockKey,
        cls: Option<Py<PyAny>>,
    ) -> PyResult<PythonSessionJobLock> {
        let handle = Arc::new(
            self.manager
                .get_lock(key, cls.as_ref().map(|_| || Mutex::new(None))),
        );
        // Serialize factory calls on this session's recursive lock. The
        // metadata and data-cell mutexes never protect a Python callback.
        py.without_gil(|| handle.acquire());
        let old = handle
            .instance
            .lock()
            .unwrap()
            .as_ref()
            .map(|value| value.clone_ref(py));
        let initialized = if old.is_some() {
            Ok(())
        } else {
            let value = match cls {
                Some(cls) => cls.bind(py).call0().map(Bound::unbind),
                None => py
                    .import("builtins")
                    .and_then(|module| module.getattr("object"))
                    .and_then(|object| object.call0())
                    .map(Bound::unbind),
            };
            value.map(|value| {
                let old = handle.instance.lock().unwrap().replace(value);
                drop(old);
            })
        };
        let released = handle
            .release_checked()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()));
        initialized?;
        released?;
        Ok(PythonSessionJobLock { lock: handle })
    }
}
#[pymethods]
impl PythonSessionLockManager {
    #[new]
    fn new() -> Self {
        Self {
            manager: SessionLockManager::new(),
        }
    }
    #[pyo3(signature=(session_id, job_name="", cls=None, *, gc_id=None))]
    fn get_session_lock(
        &self,
        py: Python<'_>,
        session_id: &str,
        job_name: &str,
        cls: Option<Py<PyAny>>,
        gc_id: Option<&str>,
    ) -> PyResult<PythonSessionJobLock> {
        let key = match gc_id {
            Some(gc) => SessionLockKey::Request {
                request: RequestKey::new(session_id, gc)
                    .map_err(|error| PyValueError::new_err(error.to_string()))?,
                job: job_name.into(),
            },
            None => SessionLockKey::Session {
                session: session_id.into(),
                job: job_name.into(),
            },
        };
        self.get(py, key, cls)
    }
    #[pyo3(signature=(request_key, job_name="", cls=None))]
    fn get_request_lock(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        job_name: &str,
        cls: Option<Py<PyAny>>,
    ) -> PyResult<PythonSessionJobLock> {
        self.get(
            py,
            SessionLockKey::Request {
                request: request_key.request.clone(),
                job: job_name.into(),
            },
            cls,
        )
    }
    fn cleanup_idle(&self, py: Python<'_>, period: f64) -> PyResult<usize> {
        let period = period_duration(period)?;
        Ok(py.without_gil(|| self.manager.cleanup_idle(period)))
    }
    fn start_cleaner(&self, period: f64, hook: Py<PyAny>) -> PyResult<()> {
        self.manager.start_cleaner(
            period_duration(period)?,
            Arc::new(move || {
                omni_native_runtime::bindings::python::with_python(|py| {
                    if let Err(error) = hook.bind(py).call0() {
                        error.write_unraisable(py, None);
                    }
                })
            }),
        );
        Ok(())
    }
    fn stop_cleaner(&self, py: Python<'_>) {
        py.without_gil(|| self.manager.stop_cleaner());
    }
    #[getter]
    fn lock_count(&self) -> usize {
        self.manager.len()
    }
}
fn period_duration(period: f64) -> PyResult<Duration> {
    if !period.is_finite() || period < 0.0 {
        return Err(PyValueError::new_err(
            "cleanup period must be finite and nonnegative",
        ));
    }
    crate::support::deadline::duration_from_seconds(period)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonSessionLockManager>()?;
    module.add_class::<PythonSessionJobLock>()?;
    Ok(())
}

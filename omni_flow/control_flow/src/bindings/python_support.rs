//! Small object-identity wrappers around native admission leases.
use crate::protocol::RequestKey;
use crate::python_roles::PythonRequestKey;
use crate::support::request_limit::{RequestCountLease, RequestCountLimiter};
use pyo3::prelude::*;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, Weak},
};
type LeaseCache = Mutex<HashMap<RequestKey, Py<PythonRequestCountLease>>>;
#[pyclass(
    name = "RequestCountLimiter",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonRequestCountLimiter {
    pub(crate) limiter: RequestCountLimiter,
    cache: Arc<LeaseCache>,
    #[pyo3(get)]
    count_sessions: bool,
}
impl PythonRequestCountLimiter {
    pub(crate) fn from_limiter(limiter: RequestCountLimiter, count_sessions: bool) -> Self {
        Self {
            limiter,
            cache: Arc::new(Mutex::new(HashMap::new())),
            count_sessions,
        }
    }
}
#[pyclass(
    name = "RequestCountLease",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonRequestCountLease {
    pub(crate) lease: Arc<RequestCountLease>,
    cache: Weak<LeaseCache>,
}
impl PythonRequestCountLease {
    fn forget(&self, py: Python<'_>) {
        if let Some(cache) = self.cache.upgrade() {
            let removed = {
                let mut cache = cache.lock().unwrap();
                let matches = cache
                    .get(&self.lease.request_key)
                    .is_some_and(|value| Arc::ptr_eq(&value.borrow(py).lease, &self.lease));
                if matches {
                    cache.remove(&self.lease.request_key)
                } else {
                    None
                }
            };
            drop(removed);
        }
    }
}
#[pymethods]
impl PythonRequestCountLease {
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn release(&self, py: Python<'_>) {
        self.lease.release();
        self.forget(py);
    }
    fn __exit__(
        &self,
        py: Python<'_>,
        _ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> bool {
        self.release(py);
        false
    }
    #[getter]
    fn request_key(&self) -> PythonRequestKey {
        PythonRequestKey {
            request: self.lease.request_key.clone(),
        }
    }
    #[getter]
    fn _released(&self) -> bool {
        self.lease.is_released()
    }
}
#[pymethods]
impl PythonRequestCountLimiter {
    #[new]
    #[pyo3(signature=(limit=-1,*,count_sessions=true))]
    fn new(limit: i64, count_sessions: bool) -> Self {
        Self::from_limiter(
            RequestCountLimiter::new(limit, count_sessions),
            count_sessions,
        )
    }
    #[getter]
    fn limit(&self) -> i64 {
        self.limiter.limit()
    }
    #[setter]
    fn set_limit(&self, limit: i64) {
        self.limiter.set_limit(limit);
    }
    fn try_acquire(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
    ) -> PyResult<Option<Py<PythonRequestCountLease>>> {
        let Some(lease) = self.limiter.try_acquire(&request_key.request) else {
            return Ok(None);
        };
        let mut cache = self.cache.lock().unwrap();
        if let Some(existing) = cache.get(&request_key.request) {
            if Arc::ptr_eq(&existing.borrow(py).lease, &lease) {
                return Ok(Some(existing.clone_ref(py)));
            }
        }
        let value = Py::new(
            py,
            PythonRequestCountLease {
                lease: lease.clone(),
                cache: Arc::downgrade(&self.cache),
            },
        )?;
        let pointer = value.as_ptr() as usize;
        let key = request_key.request.clone();
        let weak = Arc::downgrade(&self.cache);
        let old = cache.insert(key.clone(), value.clone_ref(py));
        drop(cache);
        drop(old);
        lease.on_release(move || {
            let removed = weak.upgrade().and_then(|cache| {
                let mut cache = cache.lock().unwrap();
                if cache
                    .get(&key)
                    .is_some_and(|value| value.as_ptr() as usize == pointer)
                {
                    cache.remove(&key)
                } else {
                    None
                }
            });
            // The caller may still hold the outer RoleAdmission lock and the GIL.
            // Defer Py ownership destruction to the native executor, where no GIL is
            // held; Python destructors can never reenter that outer lock here.
            if let Some(removed) = removed {
                crate::support::task::Task::spawn_background(async move {
                    drop(removed);
                });
            }
        });
        Ok(Some(value))
    }
    #[pyo3(signature=(request_key,lease=None))]
    fn release(
        &self,
        py: Python<'_>,
        request_key: &PythonRequestKey,
        lease: Option<&PythonRequestCountLease>,
    ) -> bool {
        if let Some(lease) = lease {
            if lease.lease.request_key != request_key.request {
                return false;
            }
            let owned = self
                .cache
                .lock()
                .unwrap()
                .get(&request_key.request)
                .is_some_and(|value| Arc::ptr_eq(&value.borrow(py).lease, &lease.lease));
            if !owned {
                return false;
            }
            let released = lease.lease.release();
            lease.forget(py);
            released
        } else {
            let released = self.limiter.release(&request_key.request);
            let removed = self.cache.lock().unwrap().remove(&request_key.request);
            drop(removed);
            released
        }
    }
    fn contains(&self, request_key: &PythonRequestKey) -> bool {
        self.limiter.contains(&request_key.request)
    }
    #[getter]
    fn active_session_count(&self) -> usize {
        self.limiter.active_session_count()
    }
    #[getter]
    fn active_request_count(&self) -> usize {
        self.limiter.active_request_count()
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonRequestCountLimiter>()?;
    module.add_class::<PythonRequestCountLease>()?;
    Ok(())
}

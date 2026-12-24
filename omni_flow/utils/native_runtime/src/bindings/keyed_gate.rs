//! Python conversion over the shared native keyed ownership gate.
use crate::bindings::python::PythonBoundary as _;
pub use crate::keyed_gate::Guard;
use parking_lot::Mutex;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::sync::Arc;
#[pyclass(name = "NativeGateLease")]
struct GateLease {
    pid: u32,
    guard: Arc<Mutex<Option<Guard>>>,
}
impl GateLease {
    fn from_guard(guard: Guard) -> Self {
        Self {
            pid: guard.gate.pid,
            guard: Arc::new(Mutex::new(Some(guard))),
        }
    }
}
impl Drop for GateLease {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            std::mem::forget(self.guard.clone());
        }
    }
}
#[pymethods]
impl GateLease {
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err(
                "native gate lease inherited across fork",
            ));
        }
        py.without_gil(|| {
            let guard = self.guard.lock().take();
            drop(guard);
        });
        Ok(())
    }
}
#[pyclass(name = "NativeKeyedGate")]
#[derive(Clone, Default)]
pub struct KeyedGate {
    native: crate::keyed_gate::KeyedGate,
}
impl std::ops::Deref for KeyedGate {
    type Target = crate::keyed_gate::KeyedGate;
    fn deref(&self) -> &Self::Target {
        &self.native
    }
}
#[pymethods]
impl KeyedGate {
    #[new]
    fn new() -> Self {
        Self::default()
    }
    fn new_owner(&self) -> PyResult<u64> {
        self.new_owner_native().map_err(PyRuntimeError::new_err)
    }
    #[pyo3(signature=(key,owner,blocking=true))]
    fn acquire(
        &self,
        py: Python<'_>,
        key: String,
        owner: u64,
        blocking: bool,
    ) -> PyResult<GateLease> {
        py.without_gil(|| {
            self.inner.acquire(key, owner, blocking).and_then(|waiter| {
                waiter
                    .blocking_wait()
                    .ok_or("native gate owner stopped".into())
            })
        })
        .map(|guard| GateLease::from_guard(guard))
        .map_err(PyRuntimeError::new_err)
    }
    fn try_acquire(&self, key: String, owner: u64) -> PyResult<Option<GateLease>> {
        // Pure bounded bookkeeping: try_lock never waits and the fresh
        // promise has no observers to notify. Keep the caller's GIL rather
        // than hand it to an unrelated business thread for this tiny step.
        self.inner
            .request(key, owner, false)
            .map(|result| {
                result
                    .and_then(|ready| ready.blocking_wait())
                    .map(GateLease::from_guard)
            })
            .map_err(PyRuntimeError::new_err)
    }
    fn acquire_async(
        &self,
        py: Python<'_>,
        key: String,
        owner: u64,
        event_loop: Py<PyAny>,
        port: &crate::bindings::future::NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        self.inner.check().map_err(PyRuntimeError::new_err)?;
        let gate = self.inner.clone();
        crate::bindings::future::bound_owned_future_to_python(
            py,
            event_loop,
            port,
            async move {
                gate.acquire(key, owner, true)?
                    .await
                    .ok_or_else(|| "native gate owner stopped".to_owned())
            },
            |guard, py| Ok(Py::new(py, GateLease::from_guard(guard))?.into_any()),
            PyRuntimeError::new_err,
            || Ok(()),
        )
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<KeyedGate>()?;
    module.add_class::<GateLease>()
}

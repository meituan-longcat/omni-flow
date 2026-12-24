//! Readiness observation for externally owned notification descriptors.
//! The descriptor is duplicated for registration, never read or written here.
use std::{os::fd::{AsRawFd, FromRawFd, OwnedFd}, sync::Arc};
use pyo3::{prelude::*, exceptions::PyOSError};
use crate::bindings::python::PythonBoundary as _;

#[pyclass]
pub struct NativeFdReadiness {
    descriptor: Arc<tokio::io::unix::AsyncFd<OwnedFd>>,
    pid: u32,
}
impl Drop for NativeFdReadiness {
    fn drop(&mut self) {
        // A forked child must not touch an inherited Tokio reactor on teardown.
        if self.pid != std::process::id() {
            std::mem::forget(self.descriptor.clone());
        }
    }
}
#[pymethods]
impl NativeFdReadiness {
    #[new]
    fn new(py: Python<'_>, fd: i32) -> PyResult<Self> {
        let descriptor = py.without_gil(|| {
            let duplicate = unsafe {libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0)};
            if duplicate < 0 {return Err(std::io::Error::last_os_error());}
            let owned = unsafe {OwnedFd::from_raw_fd(duplicate)};
            crate::io::register_fd(owned)
        }).map_err(|error|PyOSError::new_err(error.to_string()))?;
        Ok(Self {descriptor:Arc::new(descriptor), pid:std::process::id()})
    }
    fn readable_async(&self, py:Python<'_>, event_loop:Py<PyAny>,
        port:&crate::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        if self.pid != std::process::id() {
            return Err(PyOSError::new_err("descriptor readiness inherited across fork"));
        }
        let descriptor = self.descriptor.clone();
        crate::bindings::future::bound_future_to_python(py,event_loop,port, async move {
            crate::io::observe(async move {
                let mut ready = descriptor.readable().await?;
                ready.clear_ready();
                Ok::<(),std::io::Error>(())
            },None).await?.ok_or_else(||std::io::Error::other("readiness observation stopped"))?
        }, |(),py|Ok(py.None()), |error:std::io::Error|PyOSError::new_err(error.to_string()), ||Ok(()))
    }
    fn fileno(&self)->i32 {self.descriptor.get_ref().as_raw_fd()}
}

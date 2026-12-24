//! Thin process-handle bindings; callers own and close returned descriptors.
use pyo3::prelude::*;
use crate::bindings::python::PythonBoundary as _;
use std::os::fd::{BorrowedFd, IntoRawFd};

#[pyfunction]
fn native_process_open_pidfd(pid: i32) -> PyResult<i32> {
    Ok(crate::process::open_pidfd(pid)?.into_raw_fd())
}

#[pyfunction]
fn native_process_send_signal(fd: i32, signal: i32) -> PyResult<()> {
    if fd < 0 { return Err(std::io::Error::from_raw_os_error(libc::EBADF).into()); }
    // The Python caller retains the descriptor throughout this nonblocking call.
    crate::process::signal_pidfd(unsafe { BorrowedFd::borrow_raw(fd) }, signal)?;
    Ok(())
}

/// Deployment-only synchronous host boundary; the GIL is released while the
/// shared Rust future observes physical process exit. No Python polling owner.
#[pyfunction]
fn native_process_drain_owned(py:Python<'_>,tokens:Vec<String>,timeout:f64)->PyResult<()> {
    if !timeout.is_finite() || timeout<=0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err("process drain timeout must be positive and finite"));
    }
    let timeout=std::time::Duration::try_from_secs_f64(timeout)
        .map_err(|_|pyo3::exceptions::PyValueError::new_err("process drain timeout out of range"))?;
    py.without_gil(||crate::task::block_on(crate::process::drain::drain_owned(tokens,timeout)))?;
    Ok(())
}

#[pyclass]
struct NativeProcessFence {inner:std::sync::Mutex<crate::process::drain::Fence>}
#[pymethods]
impl NativeProcessFence {
    #[new]
    fn new(py:Python<'_>,tokens:Vec<String>)->PyResult<Self> {
        let inner=py.without_gil(||crate::process::drain::Fence::capture(tokens))?;
        Ok(Self {inner:std::sync::Mutex::new(inner)})
    }
    fn drain(&self,py:Python<'_>,timeout:f64)->PyResult<()> {
        if !timeout.is_finite() || timeout<=0.0 {return Err(pyo3::exceptions::PyValueError::new_err("process drain timeout must be positive and finite"));}
        let timeout=std::time::Duration::try_from_secs_f64(timeout)
            .map_err(|_|pyo3::exceptions::PyValueError::new_err("process drain timeout out of range"))?;
        py.without_gil(||crate::task::block_on(self.inner.lock().unwrap().drain(timeout)))?;
        Ok(())
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeProcessFence>()?;
    module.add_function(wrap_pyfunction!(native_process_drain_owned, module)?)?;
    module.add_function(wrap_pyfunction!(native_process_open_pidfd, module)?)?;
    module.add_function(wrap_pyfunction!(native_process_send_signal, module)?)?;
    Ok(())
}

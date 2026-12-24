//! Observe a caller-scheduled Python future through one typed native receipt.
//! This adapter is only for external thread-safe Future protocols. Framework
//! coroutines with a known owner loop must use DispatchSender instead.
use crate::{promise::{promise, Promise}, bindings::python::PythonBoundary as _};
use pyo3::prelude::*;
use std::{future::Future, pin::Pin, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}, task::{Context, Poll}};

type Complete = Box<dyn for<'py> FnOnce(Python<'py>, PyResult<Py<PyAny>>) + Send>;
#[pyclass(frozen)]
struct Completion {
    pid: u32,
    complete: Mutex<Option<Complete>>,
}
#[pymethods]
impl Completion {
    fn __call__(&self, py: Python<'_>, future: &Bound<'_, PyAny>) {
        if self.pid != std::process::id() { return; }
        let complete = self.complete.lock().unwrap().take();
        if let Some(complete) = complete {
            complete(py, future.call_method0("result").map(Bound::unbind));
        }
    }
}
impl Drop for Completion {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            if let Some(complete) = self.complete.get_mut().unwrap().take() { std::mem::forget(complete); }
        }
    }
}

pub struct ExternalFuture<T> {
    pid: u32,
    receipt: Option<Promise<T>>,
    completed: Arc<AtomicBool>,
    scheduled: Arc<Py<PyAny>>,
}
impl<T> Future for ExternalFuture<T> {
    type Output = Option<T>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.pid != std::process::id() { return Poll::Ready(None); }
        Pin::new(this.receipt.as_mut().expect("live external receipt")).poll(cx)
    }
}
impl<T> Drop for ExternalFuture<T> {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            std::mem::forget(self.scheduled.clone());
            if let Some(receipt) = self.receipt.take() { std::mem::forget(receipt); }
            return;
        }
        if !self.completed.load(Ordering::Acquire) {
            // This is an actual user Future.cancel callback, not an IO wait.
            // Its caller-owned protocol has no framework dispatch port. Keep
            // the original synchronous, thread-safe cancellation contract.
            crate::bindings::python::with_python(|py| { let _ = self.scheduled.call_method0(py, "cancel"); });
        }
    }
}

/// Conversion runs exactly once on the Python completion thread. Notification
/// and native promise publication run without the GIL and outside bridge locks.
pub fn observe<T, C, N>(py: Python<'_>, scheduled: Py<PyAny>, convert: C, notify: N) -> PyResult<ExternalFuture<T>>
where T: Send + 'static,
      C: for<'py> FnOnce(Python<'py>, PyResult<Py<PyAny>>) -> T + Send + 'static,
      N: FnOnce(&T) + Send + 'static {
    let (ready, receipt) = promise();
    let completed = Arc::new(AtomicBool::new(false));
    let terminal = completed.clone();
    let owner = ExternalFuture { pid: std::process::id(), receipt: Some(receipt), completed, scheduled: Arc::new(scheduled) };
    let complete = Box::new(move |py: Python<'_>, value| {
        let result = convert(py, value);
        terminal.store(true, Ordering::Release);
        py.without_gil(move || { notify(&result); ready.resolve(result); });
    });
    let callback = Py::new(py, Completion { pid: std::process::id(), complete: Mutex::new(Some(complete)) })?;
    owner.scheduled.call_method1(py, "add_done_callback", (callback,))?;
    Ok(owner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    #[test]
    fn typed_result_notifies_without_gil_and_duplicate_callbacks_do_not_reconvert() {
        pyo3::prepare_freethreaded_python();
        crate::bindings::python::with_python(|py| {
            let module = PyModule::from_code(py, c"
class Future:
    def add_done_callback(self, callback): self.callback = callback
    def result(self): return 23
    def cancel(self): raise AssertionError('completed observer cancelled')
", c"external_test.py", c"external_test").unwrap();
            let future = module.getattr("Future").unwrap().call0().unwrap();
            let converted = Arc::new(AtomicUsize::new(0));
            let conversion = converted.clone();
            let notified = Arc::new(AtomicUsize::new(0));
            let notification = notified.clone();
            let observer = observe(py, future.clone().unbind(), move |py, value| {
                conversion.fetch_add(1, Ordering::SeqCst);
                value.unwrap().extract::<usize>(py).unwrap()
            }, move |value| {
                assert_eq!(*value, 23);
                assert_eq!(unsafe { pyo3::ffi::PyGILState_Check() }, 0);
                notification.fetch_add(1, Ordering::SeqCst);
            }).unwrap();
            future.getattr("callback").unwrap().call1((&future,)).unwrap();
            future.getattr("callback").unwrap().call1((&future,)).unwrap();
            assert_eq!(py.without_gil(|| crate::task::block_on(observer)), Some(23));
            assert_eq!(converted.load(Ordering::SeqCst), 1);
            assert_eq!(notified.load(Ordering::SeqCst), 1);
        });
    }
    #[test]
    fn external_failure_preserves_python_exception_identity() {
        pyo3::prepare_freethreaded_python();
        crate::bindings::python::with_python(|py| {
            let future = py.import("concurrent.futures").unwrap().getattr("Future").unwrap().call0().unwrap();
            let failure = pyo3::exceptions::PyValueError::new_err("original callback failure");
            let observer = observe(py, future.clone().unbind(), |_, value| value, |_| {}).unwrap();
            future.call_method1("set_exception", (failure.value(py),)).unwrap();
            let error = py.without_gil(|| crate::task::block_on(observer)).unwrap().unwrap_err();
            assert!(error.value(py).is(failure.value(py)));
        });
    }
    #[test]
    fn dropping_pending_external_observer_requests_user_future_cancellation() {
        pyo3::prepare_freethreaded_python();
        crate::bindings::python::with_python(|py| {
            let future = py.import("concurrent.futures").unwrap().getattr("Future").unwrap().call0().unwrap();
            let observer = observe(py, future.clone().unbind(), |_, value| value, |_| {}).unwrap();
            py.without_gil(|| drop(observer));
            assert!(future.call_method0("cancelled").unwrap().is_truthy().unwrap());
        });
    }
}

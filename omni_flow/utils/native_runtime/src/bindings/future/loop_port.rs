//! Explicit owner-loop binding; scope registration lives in the thin loop adapter.
use super::{await_adapter::NativeResultWait, PythonCompletion};
use crate::completion_port::{CompletionPort, Ticket};
use pyo3::prelude::*;
use pyo3::exceptions::PyRuntimeError;
use std::{collections::HashMap, os::fd::AsRawFd, sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}}};

#[pyclass(frozen, module="omni_flow.utils.native_runtime")]
pub struct NativeCompletionPort {
    pid: u32,
    owner_thread: std::thread::ThreadId,
    loop_identity: AtomicUsize,
    port: Mutex<Option<CompletionPort<PythonCompletion>>>,
    observers: Arc<Mutex<HashMap<usize, Py<PyAny>>>>,
}
impl NativeCompletionPort {
    fn check_pid(&self) -> PyResult<()> {
        if self.pid != std::process::id() { return Err(PyRuntimeError::new_err("completion port inherited across fork")); }
        if self.owner_thread != std::thread::current().id() {
            return Err(PyRuntimeError::new_err("completion port belongs to another loop thread"));
        }
        Ok(())
    }
    pub(super) fn bind_loop(&self, py: Python<'_>, event_loop: &Py<PyAny>) -> PyResult<()> {
        self.check_pid()?;
        if event_loop.is_none(py) { return Err(PyRuntimeError::new_err("an event loop is required")); }
        let identity=event_loop.as_ptr() as usize;
        match self.loop_identity.compare_exchange(0,identity,Ordering::AcqRel,Ordering::Acquire) {
            Ok(_) => Ok(()),
            Err(owner) if owner==identity => Ok(()),
            Err(_) => Err(PyRuntimeError::new_err("completion port belongs to another event loop")),
        }
    }
    pub(super) fn reserve(&self, _py: Python<'_>) -> PyResult<Ticket<PythonCompletion>> {
        self.check_pid()?;
        self.port.lock().unwrap().as_ref()
            .ok_or_else(||PyRuntimeError::new_err("completion port closed"))?.submitter().reserve()
            .map_err(|error|PyRuntimeError::new_err(format!("completion port admission: {error:?}")))
    }
    pub(super) fn track(&self, py: Python<'_>, target: Py<NativeResultWait>) -> PyResult<()> {
        self.check_pid()?;
        let key=target.as_ptr() as usize;
        let reference=py.import("weakref")?.call_method1("ref",(target.clone_ref(py),))?.unbind();
        let port=self.port.lock().unwrap();
        if port.is_none() {
            drop(port);
            target.call_method0(py,"cancel")?;
            return Err(PyRuntimeError::new_err("completion port closed during subscription"));
        }
        let old=self.observers.lock().unwrap().insert(key,reference);
        drop(port);
        drop(old);
        let observers=Arc::downgrade(&self.observers);
        target.borrow(py).bind_retirement(Box::new(move || {
            if let Some(observers)=observers.upgrade() {
                let removed=observers.lock().unwrap().remove(&key);
                drop(removed);
            }
        }));
        Ok(())
    }

}
#[pymethods]
impl NativeCompletionPort {
    #[new]
    #[pyo3(signature=(capacity=4096))]
    fn new(capacity:usize)->PyResult<Self> {
        Ok(Self {pid:std::process::id(),owner_thread:std::thread::current().id(),loop_identity:AtomicUsize::new(0),port:Mutex::new(Some(CompletionPort::new(capacity)?)),observers:Arc::new(Mutex::new(HashMap::new()))})
    }
    fn fileno(&self)->PyResult<i32> {self.check_pid()?;Ok(self.port.lock().unwrap().as_ref().map_or(-1,AsRawFd::as_raw_fd))}
    pub(super) fn drain(&self,py:Python<'_>)->PyResult<()> {
        self.check_pid()?;
        let completions=match self.port.lock().unwrap().as_mut() {
            Some(port)=>port.drain_limit(64)?, None=>return Ok(()),
        };
        let mut first_error=None;
        for completion in completions {
            let key=completion.target.as_ptr() as usize;
            let old=self.observers.lock().unwrap().remove(&key);
            drop(old);
            if let Err(error)=completion.deliver(py) {if first_error.is_none() {first_error=Some(error);}}
        }
        match first_error {Some(error)=>Err(error),None=>Ok(())}
    }
    fn close(&self,py:Python<'_>)->PyResult<()> {
        self.check_pid()?;
        // Close admission before cancellation can reenter a subscription.
        let port=self.port.lock().unwrap().take();
        let observers=std::mem::take(&mut *self.observers.lock().unwrap());
        // Detach waiters while their loop is alive; cancel never claims IO drain.
        let mut first_error=None;
        for (_,reference) in observers {
            let result=reference.call0(py).and_then(|observer| {
                if !observer.is_none(py) {observer.call_method0(py,"cancel")?;}
                Ok(())
            });
            if let Err(error)=result {if first_error.is_none() {first_error=Some(error);}}
        }
        if let Some(mut port)=port {port.close();}
        match first_error {Some(error)=>Err(error),None=>Ok(())}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancellation_retires_observer_immediately_without_a_scan_or_loop_turn() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let port=NativeCompletionPort::new(1).unwrap();
            let event_loop=py.import("asyncio").unwrap().call_method0("new_event_loop").unwrap();
            for _ in 0..1000 {
                let (sender,pending)=crate::promise::promise::<()>();
                let target=crate::bindings::future::bound_future_to_python(py,event_loop.clone().unbind(),&port,
                    async move {pending.await;Ok::<(),String>(())},|(),py|Ok(py.None()),
                    PyRuntimeError::new_err,||Ok(())).unwrap();
                assert_eq!(port.observers.lock().unwrap().len(),1);
                target.call_method0(py,"cancel").unwrap();
                assert!(port.observers.lock().unwrap().is_empty());
                drop(sender);
            }
            port.close(py).unwrap();
            event_loop.call_method0("close").unwrap();
        });
    }
    #[test]
    fn different_loop_is_rejected_before_acknowledgement_or_submission() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let port=NativeCompletionPort::new(1).unwrap();
            let asyncio=py.import("asyncio").unwrap();
            let one=asyncio.call_method0("new_event_loop").unwrap();
            let two=asyncio.call_method0("new_event_loop").unwrap();
            port.bind_loop(py,&one.clone().unbind()).unwrap();
            let submitted=std::sync::atomic::AtomicBool::new(false);
            let result=crate::bindings::future::bound_future_to_python(py,two.clone().unbind(),&port,
                async {Ok::<(),String>(())},|(),py|Ok(py.None()),PyRuntimeError::new_err,
                || {submitted.store(true,Ordering::Release);Ok(())});
            assert!(result.is_err());assert!(!submitted.load(Ordering::Acquire));
            assert!(port.reserve(py).is_ok());
            one.call_method0("close").unwrap();two.call_method0("close").unwrap();
            port.close(py).unwrap();
        });
    }

    #[test]
    fn failed_subscription_does_not_start_owned_or_detachable_work() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let event_loop = py.import("asyncio").unwrap()
                .call_method0("new_event_loop").unwrap();
            for detachable in [false, true] {
                let port = NativeCompletionPort::new(1).unwrap();
                port.bind_loop(py, &event_loop.clone().unbind()).unwrap();
                let ticket = port.reserve(py).unwrap();
                // Failure after reservation, before observer subscription.
                port.close(py).unwrap();
                let polled = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let started = std::sync::atomic::AtomicBool::new(false);
                let observed = polled.clone();
                let result = crate::bindings::future::observe_on_port(
                    py, event_loop.clone().unbind(), ticket,
                    async move { observed.store(true, Ordering::Release); Ok::<(), String>(()) },
                    |(), py| Ok(py.None()), PyRuntimeError::new_err,
                    || { started.store(true, Ordering::Release); Ok(()) },
                    detachable, Some(&port));
                assert!(result.is_err());
                assert!(!started.load(Ordering::Acquire));
                assert!(!polled.load(Ordering::Acquire));
                assert!(port.observers.lock().unwrap().is_empty());
            }
            event_loop.call_method0("close").unwrap();
        });
    }

}

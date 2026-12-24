//! Direct native result observer: one owner-loop wakeup, no Python Future copy.
use crate::bindings::python::PythonBoundary as _;
use pyo3::class::gc::{PyTraverseError, PyVisit};
use pyo3::exceptions::{PyRuntimeError, PyStopIteration};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::{Arc, Mutex};

struct Callback {
    id: u64,
    function: Py<PyAny>,
    context: Py<PyAny>,
}
struct JoinedOwner {
    source: Py<PyAny>,
    on_cancel: Option<Py<PyAny>>,
    signal_failure: Option<Py<PyAny>>,
}
struct State {
    value: Option<Py<PyAny>>,
    failure: Option<Py<PyAny>>,
    driver: std::sync::Weak<super::PythonWait>,
    event_loop: Option<Py<PyAny>>,
    callbacks: Vec<Callback>,
    next_callback: u64,
    completed: bool,
    cancelled: bool,
    cancel_drained: bool,
    blocking: bool,
    cancel_message: Option<Py<PyAny>>,
    owner_cancel: Option<Arc<dyn Fn() + Send + Sync>>,
    cancel_requested: bool,
    cancel_priority: super::OwnerCancelPriority,
    joined: Option<JoinedOwner>,
}
#[pyclass(frozen, weakref, module = "omni_flow.control_flow._native")]
pub(super) struct NativeResultWait {
    pid: u32,
    state: Arc<Mutex<State>>,
    retirement: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>,
}
impl NativeResultWait {
    fn check_pid(&self) -> PyResult<()> {
        if self.pid != std::process::id() {
            return Err(PyRuntimeError::new_err("native result observer cannot be used after fork"));
        }
        Ok(())
    }
    pub(super) fn done(&self) -> bool {
        self.pid != std::process::id() || self.state.lock().unwrap().completed
    }
    pub(super) fn new_direct(py: Python<'_>, event_loop: Py<PyAny>) -> PyResult<Py<Self>> {
        if event_loop.is_none(py) {
            return Err(PyRuntimeError::new_err("an event loop is required"));
        }
        Py::new(
            py,
            Self {
                pid: std::process::id(),
                retirement: Arc::new(Mutex::new(None)),
                state: Arc::new(Mutex::new(State {
                    joined: None,
                    value: None,
                    failure: None,
                    driver: std::sync::Weak::new(),
                    event_loop: Some(event_loop),
                    callbacks: vec![],
                    next_callback: 1,
                    completed: false,
                    cancelled: false,
                    cancel_drained: false,
                    blocking: false,
                    cancel_message: None,
                    owner_cancel: None,
                    cancel_requested: false,
                    cancel_priority: super::OwnerCancelPriority::CancelPrimary,
                })),
            },
        )
    }
    pub(super) fn bind_retirement(&self, callback: Box<dyn FnOnce() + Send>) {
        *self.retirement.lock().unwrap() = Some(callback);
        if self.done() { self.retire(); }
    }
    fn retire(&self) {
        if self.pid != std::process::id() { return; }
        let callback = self.retirement.lock().unwrap().take();
        if let Some(callback) = callback { callback(); }
    }
    /// Explicit ownership barrier. Cancellation signals the original native
    /// operation, while terminal delivery still waits for its physical result.
    pub(super) fn bind_owner_cancel(&self, callback: Arc<dyn Fn() + Send + Sync>) {
        self.bind_owner_cancel_with_priority(callback, super::OwnerCancelPriority::CancelPrimary);
    }
    pub(super) fn bind_owner_cancel_with_priority(&self, callback: Arc<dyn Fn() + Send + Sync>, priority: super::OwnerCancelPriority) {
        let mut state=self.state.lock().unwrap();
        state.owner_cancel = Some(callback);
        state.cancel_priority = priority;
    }
    pub(super) fn bind_driver(&self, driver: std::sync::Weak<super::PythonWait>) {
        self.state.lock().unwrap().driver = driver;
    }
    pub(super) fn complete_direct(
        slf: &Bound<'_, Self>,
        result: PyResult<Py<PyAny>>,
    ) -> PyResult<()> {
        Self::complete(slf, result, false)
    }

    /// Caller is the bound loop's reader; callback scheduling needs no second
    /// cross-thread notification. Cancellation from other threads uses schedule.
    pub(super) fn complete_on_loop(
        slf: &Bound<'_, Self>, result: PyResult<Py<PyAny>>,
    ) -> PyResult<()> {
        Self::complete(slf, result, true)
    }

    fn complete(slf: &Bound<'_, Self>, result: PyResult<Py<PyAny>>, on_loop: bool) -> PyResult<()> {
        slf.borrow().check_pid()?;
        let py = slf.py();
        let (value, failure) = match result {
            Ok(v) => (Some(v), None),
            Err(e) => (None, Some(e.value(py).clone().into_any().unbind())),
        };
        let (callbacks, owner_cancel, unreadable_value, joined) = {
            let this = slf.borrow();
            let mut state = this.state.lock().unwrap();
            if state.completed {
                drop(state);
                drop(value);
                drop(failure);
                return Ok(());
            }
            state.completed = true;
            state.cancelled = state.cancel_requested &&
                (state.cancel_priority == super::OwnerCancelPriority::CancelPrimary || failure.is_none());
            // Explicit owned cancellation hides success permanently. Do not
            // retain its opaque value through a cancelled observer traceback.
            let unreadable_value=if state.cancelled {value}else{state.value=value;None};
            let joined = state.joined.take();
            state.failure = failure.or_else(|| joined.as_ref().and_then(|owner|
                owner.signal_failure.as_ref().map(|error| error.clone_ref(py))));
            state.cancel_drained = state.cancelled && state.owner_cancel.is_some() && state.failure.is_none();
            state.driver = std::sync::Weak::new();
            (std::mem::take(&mut state.callbacks), state.owner_cancel.take(), unreadable_value, joined)
        };
        drop(joined);
        drop(unreadable_value);
        drop(owner_cancel);
        slf.borrow().retire();
        Self::schedule_callbacks(slf, callbacks, on_loop)
    }

    fn schedule(slf: &Bound<'_, Self>, callbacks: Vec<Callback>) -> PyResult<()> {
        Self::schedule_callbacks(slf, callbacks, false)
    }

    fn schedule_callbacks(slf: &Bound<'_, Self>, callbacks: Vec<Callback>, on_loop: bool) -> PyResult<()> {
        if callbacks.is_empty() {
            return Ok(());
        }
        slf.borrow().check_pid()?;
        let py = slf.py();
        let event_loop = slf
            .borrow()
            .state
            .lock()
            .unwrap()
            .event_loop
            .as_ref()
            .map(|v| v.clone_ref(py));
        if let Some(event_loop) = event_loop {
            if event_loop.call_method0(py, "is_closed")?.is_truthy(py)? {
                return Ok(());
            }
            for cb in callbacks {
                let kwargs = PyDict::new(py);
                kwargs.set_item("context", cb.context)?;
                event_loop.bind(py).call_method(
                    if on_loop { "call_soon" } else { "call_soon_threadsafe" },
                    (cb.function, slf.clone()),
                    Some(&kwargs),
                )?;
            }
        }
        Ok(())
    }
}
#[pymethods]
impl NativeResultWait {
    #[getter]
    fn _asyncio_future_blocking(&self) -> PyResult<bool> {
        self.check_pid()?;
        Ok(self.state.lock().unwrap().blocking)
    }
    #[setter(_asyncio_future_blocking)]
    fn set_asyncio_future_blocking(&self, value: bool) -> PyResult<()> {
        self.check_pid()?;
        self.state.lock().unwrap().blocking = value;
        Ok(())
    }
    fn get_loop(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.check_pid()?;
        self.state
            .lock()
            .unwrap()
            .event_loop
            .as_ref()
            .map(|v| v.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("cleared await adapter"))
    }
    #[pyo3(name="done")]
    fn py_done(&self) -> PyResult<bool> {
        self.check_pid()?;
        Ok(self.done())
    }
    fn cancelled(&self) -> PyResult<bool> {
        self.check_pid()?;
        Ok(self.state.lock().unwrap().cancelled)
    }
    #[pyo3(signature=(callback, *, context=None))]
    fn add_done_callback(
        slf: &Bound<'_, Self>,
        callback: Py<PyAny>,
        context: Option<Py<PyAny>>,
    ) -> PyResult<()> {
        slf.borrow().check_pid()?;
        let py = slf.py();
        let context = match context {
            Some(c) => c,
            None => py
                .import("contextvars")?
                .call_method0("copy_context")?
                .unbind(),
        };
        let mut cb = Callback {
            id: 0,
            function: callback,
            context,
        };
        let ready = {
            let this = slf.borrow();
            let mut s = this.state.lock().unwrap();
            if s.completed {
                Some(cb)
            } else {
                cb.id = s.next_callback;
                s.next_callback = s.next_callback.checked_add(1)
                    .ok_or_else(|| PyRuntimeError::new_err("future callback identity exhausted"))?;
                s.callbacks.push(cb);
                None
            }
        };
        if let Some(cb) = ready {
            Self::schedule(slf, vec![cb])?;
        }
        Ok(())
    }
    /// asyncio.shield removes its inner callback when an outer observer is
    /// cancelled. Equality and Python destructors may reenter this future;
    /// neither may execute under its native state lock.
    fn remove_done_callback(&self,py:Python<'_>,callback:Py<PyAny>)->PyResult<usize> {
        self.check_pid()?;
        let candidates={
            let state=self.state.lock().unwrap();
            state.callbacks.iter().map(|entry|(entry.id,entry.function.clone_ref(py))).collect::<Vec<_>>()
        };
        let mut matches=std::collections::HashSet::new();
        for (id,function) in candidates {
            if function.bind(py).is(callback.bind(py)) || function.bind(py).eq(callback.bind(py))? {
                matches.insert(id);
            }
        }
        let removed={
            let mut state=self.state.lock().unwrap();
            let (removed,retained):(Vec<_>,Vec<_>)=std::mem::take(&mut state.callbacks)
                .into_iter().partition(|entry|matches.contains(&entry.id));
            state.callbacks=retained;
            removed
        };
        let count=removed.len();
        drop(removed);
        Ok(count)
    }
    #[pyo3(signature=(msg=None))]
    fn cancel(slf: &Bound<'_, Self>, msg: Option<Py<PyAny>>) -> PyResult<bool> {
        slf.borrow().check_pid()?;
        let py = slf.py();
        let (owner_cancel, driver, callbacks, joined_cancel) = {
            let this = slf.borrow();
            let mut s = this.state.lock().unwrap();
            if s.completed {
                return Ok(false);
            }
            if s.joined.is_some() {
                if s.cancel_requested { return Ok(true); }
                s.cancel_requested = true;
                s.cancel_message = msg;
                let callback = s.joined.as_ref().unwrap().on_cancel.as_ref().map(|v| v.clone_ref(py));
                (None, None, vec![], Some(callback))
            } else if let Some(callback) = s.owner_cancel.clone() {
                if s.cancel_requested {return Ok(true);}
                s.cancel_requested = true;
                s.cancel_message = msg;
                (Some(callback), None, vec![], None)
            } else {
                s.completed = true;
                s.cancelled = true;
                s.cancel_message = msg;
                (None, s.driver.upgrade(), std::mem::take(&mut s.callbacks), None)
            }
        };
        if let Some(callback) = joined_cancel {
            if let Some(callback) = callback {
                if let Err(error) = callback.call0(py) {
                    let error = error.value(py).clone().into_any().unbind();
                    let this = slf.borrow();
                    let mut state = this.state.lock().unwrap();
                    if let Some(owner) = state.joined.as_mut() { owner.signal_failure = Some(error); }
                    else if state.failure.is_none() { state.failure = Some(error); }
                }
            }
            return Ok(true);
        }
        if let Some(cancel) = owner_cancel {
            // Native cancellation may reenter the same result or operation.
            // Never invoke it under the observer state lock or the GIL.
            py.without_gil(move || cancel());
            return Ok(true);
        }
        slf.borrow().retire();
        // Cancel only this observer; the native operation retains its physical owner.
        let scheduled = Self::schedule(slf, callbacks);
        if let Some(driver) = driver {
            py.without_gil(|| driver.cancel());
        }
        scheduled?;
        Ok(true)
    }
    #[getter]
    fn _cancel_message(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.check_pid()?;
        Ok(self.state.lock().unwrap().cancel_message.as_ref()
            .map(|message| message.clone_ref(py)).unwrap_or_else(|| py.None()))
    }
    fn _make_cancelled_error(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.check_pid()?;
        let (message, failure, drained) = {
            let state=self.state.lock().unwrap();
            (state.cancel_message.as_ref().map(|message| message.clone_ref(py)),
             state.failure.as_ref().map(|failure|failure.clone_ref(py)), state.cancel_drained)
        };
        let cls = if drained { py.import("omni_flow.utils.native_runtime.errors")?.getattr("OwnedFutureCancelled")? }
            else { py.import("asyncio")?.getattr("CancelledError")? };
        let value=match message {
            Some(message) => cls.call1((message,))?,
            None => cls.call0()?,
        };
        let error=PyErr::from_value(value);
        if let Some(failure)=failure {error.set_cause(py,Some(PyErr::from_value(failure.into_bound(py))));}
        Ok(error.value(py).clone().into_any().unbind())
    }
    fn result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.check_pid()?;
        let (done, cancelled, msg, value, failure, drained) = {
            let s = self.state.lock().unwrap();
            (
                s.completed,
                s.cancelled,
                s.cancel_message.as_ref().map(|v| v.clone_ref(py)),
                s.value.as_ref().map(|v| v.clone_ref(py)),
                s.failure.as_ref().map(|v| v.clone_ref(py)),
                s.cancel_drained,
            )
        };
        if cancelled {
            let cls = if drained { py.import("omni_flow.utils.native_runtime.errors")?.getattr("OwnedFutureCancelled")? }
                else { py.import("asyncio")?.getattr("CancelledError")? };
            let err = match msg {
                Some(m) => cls.call1((m,))?,
                None => cls.call0()?,
            };
            let error = PyErr::from_value(err);
            if let Some(failure) = failure {
                error.set_cause(py, Some(PyErr::from_value(failure.into_bound(py))));
            }
            return Err(error);
        }
        if !done {
            return Err(PyErr::from_value(
                py.import("asyncio")?
                    .getattr("InvalidStateError")?
                    .call0()?,
            ));
        }
        if let Some(failure) = failure {
            return Err(PyErr::from_value(failure.into_bound(py)));
        }
        if let Some(value) = value {
            return Ok(value);
        }
        Err(PyRuntimeError::new_err("cleared await observer"))
    }

    fn exception(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.check_pid()?;
        if !self.done() || self.cancelled()? {
            return self.result(py);
        }
        let failure = self
            .state
            .lock()
            .unwrap()
            .failure
            .as_ref()
            .map(|v| v.clone_ref(py));
        Ok(failure.unwrap_or_else(|| py.None()))
    }

    /// Only the SDK's private, single-consumer observation uses this transfer.
    /// Ordinary Future result()/await retain their repeatable read semantics.
    /// A Task wakeup can retain the observer until its next suspension; it must
    /// not thereby retain MM views after the caller consumed and dropped them.
    fn _take_result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let value = self.result(py)?;
        let retained = self.state.lock().unwrap().value.take();
        drop(retained);
        Ok(value)
    }

    fn __await__(slf: &Bound<'_, Self>) -> PyResult<Py<AwaitIterator>> {
        slf.borrow().check_pid()?;
        Py::new(
            slf.py(),
            AwaitIterator {
                adapter: Some(slf.clone().unbind()),
                yielded: false,
            },
        )
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if self.pid != std::process::id() { return Ok(()); }
        let s = self.state.lock().unwrap();
        visit.call(&s.value)?;
        visit.call(&s.failure)?;
        visit.call(&s.event_loop)?;
        visit.call(&s.cancel_message)?;
        if let Some(owner) = &s.joined {
            visit.call(&owner.source)?;
            visit.call(&owner.on_cancel)?;
            visit.call(&owner.signal_failure)?;
        }
        for cb in &s.callbacks {
            visit.call(&cb.function)?;
            visit.call(&cb.context)?;
        }
        Ok(())
    }
    fn __clear__(&self) {
        if self.pid != std::process::id() { return; }
        let old = {
            let mut s = self.state.lock().unwrap();
            s.completed = true;
            (
                s.value.take(),
                s.failure.take(),
                s.event_loop.take(),
                s.cancel_message.take(),
                std::mem::take(&mut s.callbacks),
                s.owner_cancel.take(),
                s.joined.take(),
            )
        };
        drop(old);
        self.retire();
    }
}
impl Drop for NativeResultWait {
    fn drop(&mut self) {
        if self.pid != std::process::id() {
            // Parent locks, Python references and retirement closures have no
            // usable owner in the child. Never acquire or destroy them there.
            std::mem::forget(self.state.clone());
            std::mem::forget(self.retirement.clone());
            return;
        }
        self.retire();
    }
}
#[pyclass(module = "omni_flow.control_flow._native")]
struct AwaitIterator {
    adapter: Option<Py<NativeResultWait>>,
    yielded: bool,
}
#[pymethods]
impl AwaitIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let adapter = self
            .adapter
            .as_ref()
            .ok_or_else(|| PyStopIteration::new_err(()))?;
        adapter.borrow(py).check_pid()?;
        // Always yield once: callers deliberately use this path for a pending Task cancellation.
        if !self.yielded {
            self.yielded = true;
            adapter.borrow(py).state.lock().unwrap().blocking = true;
            return Ok(adapter.clone_ref(py).into_any());
        }
        let adapter = self.adapter.take().unwrap();
        let value = adapter.borrow(py).result(py)?;
        Err(PyStopIteration::new_err((value,)))
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.adapter)
    }
    fn __clear__(&mut self) {
        self.adapter = None;
    }
}
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeResultWait>()?;
    Ok(())
}

/// Observe the original accepted body. This native observer owns cancellation
/// precedence and never cancels the source Future or manufactures a new body.
#[pyclass]
struct JoinedCompletion { target: Option<Py<NativeResultWait>> }
#[pymethods]
impl JoinedCompletion {
    fn __call__(&self, source: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Some(target) = &self.target {
            NativeResultWait::complete_on_loop(target.bind(source.py()), source.call_method0("result").map(Bound::unbind))?;
        }
        Ok(())
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> { visit.call(&self.target) }
    fn __clear__(&mut self) { self.target = None; }
}

#[pyfunction]
#[pyo3(signature=(source, event_loop, on_cancel=None))]
pub(super) fn native_join_owned(py: Python<'_>, source: Py<PyAny>, event_loop: Py<PyAny>, on_cancel: Option<Py<PyAny>>) -> PyResult<Py<NativeResultWait>> {
    // asyncio/native Future protocol only; worker-thread completions must first
    // enter their existing loop adapter. Cross-extension objects use Python ABI.
    let completed = source.call_method0(py, "done")?.is_truthy(py)?;
    if !completed && !source.call_method0(py, "get_loop")?.bind(py).is(event_loop.bind(py)) {
        return Err(PyRuntimeError::new_err("owned Future belongs to a different event loop"));
    }
    let target = NativeResultWait::new_direct(py, event_loop)?;
    if completed {
        NativeResultWait::complete_on_loop(target.bind(py), source.call_method0(py, "result"))?;
    } else {
        target.borrow(py).state.lock().unwrap().joined = Some(JoinedOwner {
            source: source.clone_ref(py), on_cancel, signal_failure: None,
        });
        let callback = Py::new(py, JoinedCompletion { target: Some(target.clone_ref(py)) })?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("context", py.import("contextvars")?.getattr("Context")?.call0()?)?;
        source.bind(py).call_method("add_done_callback", (callback,), Some(&kwargs))?;
    }
    Ok(target)
}

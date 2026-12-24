//! Public activity/work-ledger objects over the same native execution reducers.
use crate::{
    runtime::{activity::ActivityLedger, work::WorkLedger},
    Error,
};
use pyo3::{
    exceptions::{PyRuntimeError, PyStopIteration, PyValueError},
    prelude::*,
    types::{PyBytes, PyString, PyTuple},
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll, Waker},
};
pyo3::create_exception!(_native, WorkLedgerInvariantError, PyRuntimeError);
pyo3::create_exception!(_native, WorkLedgerCapacityError, PyRuntimeError);

enum Ledger {
    Activity(ActivityLedger),
    Work(WorkLedger),
}
impl Ledger {
    fn idle(&self) -> bool {
        match self {
            Self::Activity(value) => value.idle(),
            Self::Work(value) => value.idle(),
        }
    }
}
struct State {
    ledger: Ledger,
    waiters: HashMap<u64, Waker>,
    serial: u64,
    notified_once: bool,
}
struct IdleWait {
    state: Arc<Mutex<State>>,
    id: u64,
}
impl IdleWait {
    fn new(state: Arc<Mutex<State>>) -> Self {
        let id = {
            let mut inner = state.lock().unwrap();
            inner.serial += 1;
            inner.serial
        };
        Self { state, id }
    }
}
impl Drop for IdleWait {
    fn drop(&mut self) {
        let waiter = self.state.lock().unwrap().waiters.remove(&self.id);
        drop(waiter);
    }
}
impl Future for IdleWait {
    type Output = crate::Result<Value>;
    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.state.lock().unwrap();
        if state.ledger.idle() {
            Poll::Ready(Ok(Value::Null))
        } else {
            state.notified_once = true;
            if state
                .waiters
                .get(&self.id)
                .is_some_and(|old| old.will_wake(context.waker()))
            {
                return Poll::Pending;
            }
            drop(state);
            let waker = context.waker().clone();
            let mut state = self.state.lock().unwrap();
            if state.ledger.idle() {
                drop(state);
                drop(waker);
                return Poll::Ready(Ok(Value::Null));
            }
            let replaced = state.waiters.insert(self.id, waker);
            drop(state);
            drop(replaced);
            Poll::Pending
        }
    }
}
/// The SDK task may resume after another admission has reopened activity.
/// Recheck at Python's await-resumption boundary, rather than treating a past
/// idle notification as permanent completion. The loop itself remains native.
#[pyclass(module = "omni_flow.control_flow._native")]
struct LedgerAwaitable {
    state: Arc<Mutex<State>>,
    iterator: Option<Py<PyAny>>,
}
impl LedgerAwaitable {
    fn resume(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Py<PyAny>> {
        loop {
            if let Some(iterator) = &self.iterator {
                match iterator.call_method1(py, "send", (value.clone_ref(py),)) {
                    Ok(yielded) => return Ok(yielded),
                    Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                        self.iterator = None
                    }
                    Err(error) => return Err(error),
                }
            }
            if self.state.lock().unwrap().ledger.idle() {
                return Err(PyStopIteration::new_err(()));
            }
            let future =
                crate::python_execution::future_to_python(py, IdleWait::new(self.state.clone()))?;
            self.iterator = Some(
                py.import("asyncio")?
                    .getattr("wrap_future")?
                    .call1((future,))?
                    .call_method0("__await__")?
                    .unbind(),
            );
        }
    }
}
#[pymethods]
impl LedgerAwaitable {
    fn __await__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.resume(py, py.None())
    }
    fn send(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Py<PyAny>> {
        self.resume(py, value)
    }
    #[pyo3(signature=(*args))]
    fn throw(&mut self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        match &self.iterator {
            Some(iterator) => iterator
                .bind(py)
                .call_method1("throw", args)
                .map(Bound::unbind),
            None => Err(PyRuntimeError::new_err(
                "native idle waiter is not suspended",
            )),
        }
    }
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(iterator) = self.iterator.take() {
            iterator.call_method0(py, "close")?;
        }
        Ok(())
    }
}
fn wake(state: &mut State) -> Vec<Waker> {
    if state.ledger.idle() {
        std::mem::take(&mut state.waiters).into_values().collect()
    } else {
        vec![]
    }
}
fn notify(waiters: Vec<Waker>) {
    for waiter in waiters {
        waiter.wake();
    }
}
fn typed_error(py: Python<'_>, module: &str, name: &str, error: Error) -> PyErr {
    let message = error.to_string();
    py.import(module)
        .and_then(|module| module.getattr(name))
        .and_then(|class| class.call1((message.clone(),)))
        .map(PyErr::from_value)
        .unwrap_or_else(|_| PyRuntimeError::new_err(message))
}
fn work_error(_py: Python<'_>, error: Error) -> PyErr {
    if matches!(error, Error::Capacity(_)) {
        WorkLedgerCapacityError::new_err(error.to_string())
    } else {
        WorkLedgerInvariantError::new_err(error.to_string())
    }
}
fn identity(value: &Bound<'_, PyAny>) -> PyResult<String> {
    let id = value.extract::<String>().map_err(|_| {
        PyValueError::new_err("work and record identities must be nonempty strings")
    })?;
    if id.is_empty() {
        return Err(PyValueError::new_err(
            "work and record identities must be nonempty strings",
        ));
    }
    Ok(id)
}
fn identities(values: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let Some(values) = values else {
        return Ok(vec![]);
    };
    if values.is_instance_of::<PyString>() || values.is_instance_of::<PyBytes>() {
        return Err(PyValueError::new_err(
            "work identities must be an iterable, not a string",
        ));
    }
    values.try_iter()?.map(|value| identity(&value?)).collect()
}
#[pyclass(name = "WorkLedger", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonWorkLedger {
    state: Arc<Mutex<State>>,
}
impl PythonWorkLedger {
    pub(crate) fn native_ledger(&self) -> WorkLedger {
        let state = self.state.lock().unwrap();
        let Ledger::Work(ledger) = &state.ledger else {
            unreachable!()
        };
        ledger.clone()
    }
}
#[pymethods]
impl PythonWorkLedger {
    #[new]
    #[pyo3(signature=(root_work_id,max_work_items=100000,max_records=100000))]
    fn new(
        root_work_id: &Bound<'_, PyAny>,
        max_work_items: i64,
        max_records: i64,
    ) -> PyResult<Self> {
        let root = identity(root_work_id)?;
        if max_work_items < 1 || max_records < 1 {
            return Err(PyValueError::new_err(
                "work ledger capacities must be positive",
            ));
        }
        let ledger = WorkLedger::new(root, max_work_items as usize, max_records as usize)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            state: Arc::new(Mutex::new(State {
                ledger: Ledger::Work(ledger),
                waiters: HashMap::new(),
                serial: 0,
                notified_once: false,
            })),
        })
    }
    #[pyo3(signature=(record_id,opened=None,closed=None))]
    fn apply(
        &self,
        py: Python<'_>,
        record_id: &Bound<'_, PyAny>,
        opened: Option<&Bound<'_, PyAny>>,
        closed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let id = identity(record_id)?;
        let opening = identities(opened)?;
        let closing = identities(closed)?;
        let (result, waiters) = {
            let mut state = self.state.lock().unwrap();
            let Ledger::Work(ledger) = &mut state.ledger else {
                unreachable!()
            };
            let result = ledger.apply(&id, opening, closing);
            (result, wake(&mut state))
        };
        notify(waiters);
        result.map_err(|error| work_error(py, error))
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let state = self.state.lock().unwrap();
        let Ledger::Work(ledger) = &state.ledger else {
            unreachable!()
        };
        let value = ledger.snapshot();
        drop(state);
        crate::python_payload::to_py(py, &value)
    }
    fn wait_idle(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(Py::new(
            py,
            LedgerAwaitable {
                state: self.state.clone(),
                iterator: None,
            },
        )?
        .into_any())
    }
}
#[pyclass(
    name = "ActivityLedger",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonActivityLedger {
    state: Arc<Mutex<State>>,
}
impl PythonActivityLedger {
    pub(crate) fn mutate<T>(
        &self,
        operation: impl FnOnce(&mut ActivityLedger) -> crate::Result<T>,
    ) -> crate::Result<T> {
        let (result, waiters) = {
            let mut state = self.state.lock().unwrap();
            let Ledger::Activity(ledger) = &mut state.ledger else {
                unreachable!()
            };
            let result = operation(ledger);
            (result, wake(&mut state))
        };
        notify(waiters);
        result
    }
}
#[pymethods]
impl PythonActivityLedger {
    #[new]
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                ledger: Ledger::Activity(ActivityLedger::new()),
                waiters: HashMap::new(),
                serial: 0,
                notified_once: false,
            })),
        }
    }
    #[pyo3(signature=(kind,count=1))]
    fn acquire(&self, kind: &str, count: i64) -> PyResult<()> {
        if count <= 0 {
            return Err(PyValueError::new_err("activity count must be positive"));
        }
        self.mutate(|ledger| ledger.acquire(kind, count as u64))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    #[pyo3(signature=(kind,count=1))]
    fn release(&self, py: Python<'_>, kind: &str, count: i64) -> PyResult<()> {
        self.mutate(|ledger| {
            if count <= 0 {
                Err(Error::Runtime(format!(
                    "invalid release for activity {kind:?}"
                )))
            } else {
                ledger.release(kind, count as u64)
            }
        })
        .map_err(|error| {
            typed_error(
                py,
                "omni_flow.control_flow.sdk.payload",
                "RuntimeInvariantError",
                error,
            )
        })
    }
    fn close_source(&self) {
        self.mutate(|ledger| {
            ledger.close_source();
            Ok(())
        })
        .unwrap();
    }
    fn fix_terminal(&self, status: &str) -> PyResult<String> {
        let status = serde_json::from_value(Value::String(status.into()))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let status = self
            .mutate(|ledger| Ok(ledger.fix_terminal(status)))
            .unwrap();
        Ok(serde_json::to_value(status)
            .unwrap()
            .as_str()
            .unwrap()
            .to_owned())
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let state = self.state.lock().unwrap();
        let Ledger::Activity(ledger) = &state.ledger else {
            unreachable!()
        };
        let value = json!({"counts":ledger.counts(),"terminal":ledger.terminal(),"idle":ledger.idle(),"notified_once":state.notified_once});
        drop(state);
        crate::python_payload::to_py(py, &value)
    }
    fn wait_idle(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(Py::new(
            py,
            LedgerAwaitable {
                state: self.state.clone(),
                iterator: None,
            },
        )?
        .into_any())
    }
}
#[pyclass(name = "GCScheduler", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonGCScheduler {
    pub(crate) scheduler: crate::support::gc_scheduler::GCScheduler,
}
#[pymethods]
impl PythonGCScheduler {
    #[new]
    fn new() -> Self {
        Self {
            scheduler: crate::support::gc_scheduler::GCScheduler::new(),
        }
    }
    fn admit(&self, py: Python<'_>, session: String, gc: String) -> PyResult<Py<PyAny>> {
        let scheduler = self.scheduler.clone();
        crate::python_execution::future_to_python(py, async move {
            Ok(json!(scheduler.admit(&session, &gc).await))
        })
    }
    fn finish(&self, session: &str, gc: &str) {
        self.scheduler.on_gc_finished(session, gc);
    }
    #[pyo3(signature=(session,gc=None))]
    fn cancel(&self, session: &str, gc: Option<&str>) -> Vec<String> {
        self.scheduler.cancel(session, gc)
    }
    fn prior_gc_ids(&self, session: &str, gc: &str) -> Vec<String> {
        self.scheduler.prior_gc_ids(session, gc)
    }
    fn gc_ids_for_session(&self, session: &str) -> Vec<String> {
        self.scheduler.gc_ids_for_session(session)
    }
    fn queue_depth(&self, session: &str) -> usize {
        self.scheduler.queue_depth(session)
    }
    fn head_of(&self, session: &str) -> Option<String> {
        self.scheduler.head_of(session)
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add(
        "WorkLedgerInvariantError",
        module.py().get_type::<WorkLedgerInvariantError>(),
    )?;
    module.add(
        "WorkLedgerCapacityError",
        module.py().get_type::<WorkLedgerCapacityError>(),
    )?;
    module.add_class::<PythonGCScheduler>()?;
    module.add_class::<LedgerAwaitable>()?;
    module.add_class::<PythonWorkLedger>()?;
    module.add_class::<PythonActivityLedger>()?;
    Ok(())
}

//! Python MM and observation callbacks for the native GP lease coordinator.
//! No Python timer, renewal task, worker pool or ownership state is used here.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::discovery::registry::ServiceRegistry;
use crate::python_discovery::NativeServiceRegistry;
use crate::python_execution::future_to_python;
use crate::python_protocol::{from_python, to_python};
use crate::python_roles::PythonRequestKey;
use crate::roles::lease::{
    DownstreamAddress, LeaseAction, LeaseBackend, LeaseBackendFactory, LeaseSpec, MmAddress,
    SessionLease, SessionLeaseCoordinator, SessionLeaseGroup, LeaseFuture,
};
use crate::roles::lease_boundary::{RoleLeaseBoundary, RoleLeaseEntry};
use crate::{Error, Result};
use pyo3::exceptions::{PyException, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;
use pyo3::types::{PyDict, PyTuple};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExitSource {
    Body,
    Acquire,
    Close,
}
#[derive(Default)]
struct ExitState {
    body: Option<Arc<PyErr>>,
    current: Option<Arc<PyErr>>,
    native: Option<Error>,
    source: Option<ExitSource>,
    acquired_error: bool,
    managed: bool,
    started: bool,
}
impl ExitState {
    fn set_body(&mut self, error: Arc<PyErr>) -> (Option<Arc<PyErr>>, Option<Error>) {
        if self.body.is_none() {
            self.body = Some(error.clone());
        }
        if !self.started || self.source == Some(ExitSource::Body) {
            let previous = (self.current.replace(error), self.native.take());
            self.source = Some(ExitSource::Body);
            previous
        } else {
            // Return the unused owner as well: no Python reference is dropped
            // while the shared exit state is locked.
            (Some(error), None)
        }
    }
    fn replace_current(
        &mut self,
        error: Option<Arc<PyErr>>,
        native: Option<Error>,
        source: Option<ExitSource>,
    ) -> (Option<Arc<PyErr>>, Option<Error>) {
        let previous = (
            std::mem::replace(&mut self.current, error),
            std::mem::replace(&mut self.native, native),
        );
        self.source = source;
        previous
    }
    fn suppressed(&self) -> bool {
        self.managed && self.body.is_some() && self.current.is_none() && self.started
    }
}
fn fix_error_context(py: Python<'_>, new: &PyErr, previous: Option<&PyErr>) -> PyResult<()> {
    let Some(previous) = previous else {
        return Ok(());
    };
    let previous = previous.value(py);
    let mut value = new.value(py).clone();
    let mut visited = std::collections::HashSet::new();
    while !value.is(previous) && visited.insert(value.as_ptr() as usize) {
        let context = value.getattr("__context__")?;
        if context.is_none() {
            value.setattr("__context__", previous)?;
            break;
        }
        if context.is(previous) {
            break;
        }
        value = context.downcast_into::<pyo3::exceptions::PyBaseException>()?;
    }
    Ok(())
}
struct PythonLeaseBackend {
    dispatcher: omni_native_runtime::bindings::dispatch::DispatchSender,
    apply: Py<PyAny>,
    lookup: Option<Py<PyAny>>,
    lost: Option<Py<PyAny>>,
    registry: Option<ServiceRegistry>,
    managed_scope: bool,
    cancel: Option<Py<PyAny>>,
    exit: Option<Py<PyAny>>,
    exit_state: Arc<Mutex<ExitState>>,
    errors: Arc<Mutex<HashMap<String, Arc<PyErr>>>>,
    serial: Arc<AtomicU64>,
}
pub(crate) struct PythonBackendFactory {
    prepare: Py<PyAny>,
    backends: Mutex<Vec<Arc<PythonLeaseBackend>>>,
    errors: Arc<Mutex<HashMap<String, Arc<PyErr>>>>,
    serial: Arc<AtomicU64>,
    managed_empty: bool,
    exit_state: Arc<Mutex<ExitState>>,
}
impl PythonBackendFactory {
    fn lookup_error(&self, message: &str) -> Option<Arc<PyErr>> {
        let original = self.errors.lock().unwrap().get(message).cloned();
        if original.is_some() {
            return original;
        }
        let backends = self.backends.lock().unwrap().clone();
        for backend in backends {
            if let Some(original) = backend.lookup_error(message) {
                return Some(original);
            }
        }
        None
    }
    fn original(&self, py: Python<'_>, error: &Error) -> PyErr {
        self.lookup_error(&error.to_string()).map_or_else(
            || PyRuntimeError::new_err(error.to_string()),
            |original| original.clone_ref(py),
        )
    }
    fn set_body(&self, py: Python<'_>, error: Py<PyAny>) {
        let error = Arc::new(PyErr::from_value(error.into_bound(py)));
        let previous = self.exit_state.lock().unwrap().set_body(error);
        drop(previous);
    }
    fn suppressed(&self) -> bool {
        self.exit_state.lock().unwrap().suppressed()
    }
    pub(crate) fn new(py: Python<'_>, prepare: Py<PyAny>) -> PyResult<Arc<Self>> {
        let managed_empty = prepare
            .bind(py)
            .getattr("_native_managed_scope")
            .ok()
            .map(|flag| flag.extract::<bool>())
            .transpose()?
            .unwrap_or(false);
        Ok(Arc::new(Self {
            prepare,
            backends: Mutex::new(vec![]),
            errors: Arc::new(Mutex::new(HashMap::new())),
            serial: Arc::new(AtomicU64::new(1)),
            managed_empty,
            exit_state: Arc::new(Mutex::new(ExitState::default())),
        }))
    }
}
impl LeaseBackendFactory for PythonBackendFactory {
    fn enter_empty_scope(&self) -> bool {
        self.managed_empty
    }
    fn begin_exit(&self, acquire: Option<&Error>) {
        omni_native_runtime::bindings::python::with_python(|py| {
            let original = acquire.map(|error| Arc::new(self.original(py, error)));
            let previous = {
                let mut state = self.exit_state.lock().unwrap();
                state.started = true;
                if let Some(error) = original {
                    state.acquired_error = true;
                    Some(state.replace_current(
                        Some(error),
                        acquire.cloned(),
                        Some(ExitSource::Acquire),
                    ))
                } else {
                    None
                }
            };
            drop(previous);
        });
    }
    fn exit_error(&self, error: &Error) {
        omni_native_runtime::bindings::python::with_python(|py| {
            let original = Arc::new(self.original(py, error));
            let previous = self.exit_state.lock().unwrap().replace_current(
                Some(original),
                Some(error.clone()),
                Some(ExitSource::Close),
            );
            drop(previous);
        });
    }
    fn final_exit_error(&self, error: Option<Error>) -> Option<Error> {
        let state = self.exit_state.lock().unwrap();
        if state.managed {
            if state.source == Some(ExitSource::Close) {
                state.native.clone()
            } else {
                None
            }
        } else {
            error
        }
    }
    fn acquire_was_suppressed(&self) -> bool {
        let state = self.exit_state.lock().unwrap();
        state.managed && state.acquired_error && state.current.is_none()
    }

    fn prepare(&self, spec: &LeaseSpec) -> Result<Arc<dyn LeaseBackend>> {
        omni_native_runtime::bindings::python::with_python(|py| -> PyResult<Arc<dyn LeaseBackend>> {
            let fields = to_python(py, spec)?;
            fields.bind(py).set_item(
                "request",
                Py::new(
                    py,
                    PythonRequestKey {
                        request: spec.request.clone(),
                    },
                )?,
            )?;
            let prepared = self.prepare.call1(py, (fields,))?;
            let fields = prepared.bind(py).downcast::<PyDict>()?;
            let apply = fields
                .get_item("apply")?
                .ok_or_else(|| PyValueError::new_err("missing GP lease apply callback"))?
                .unbind();
            let optional = |key| -> PyResult<Option<Py<PyAny>>> {
                Ok(fields
                    .get_item(key)?
                    .filter(|value| !value.is_none())
                    .map(Bound::unbind))
            };
            let registry = fields
                .get_item("registry")?
                .filter(|value| !value.is_none())
                .map(|value| {
                    value
                        .extract::<PyRef<NativeServiceRegistry>>()
                        .map(|registry| registry.registry())
                })
                .transpose()?;
            let managed_scope = fields
                .get_item("managed_scope")?
                .map(|value| value.extract::<bool>())
                .transpose()?
                .unwrap_or(false);
            let dispatcher = fields.get_item("dispatcher")?
                .filter(|value| !value.is_none())
                .map(|value| value.extract::<PyRef<omni_native_runtime::bindings::dispatch::NativeDispatchPort>>()?.sender())
                .transpose()?.ok_or_else(|| PyValueError::new_err("GP lease requires an async dispatcher"))?;
            let backend = Arc::new(PythonLeaseBackend {
                dispatcher,
                apply,
                lookup: optional("lookup")?,
                lost: optional("lost")?,
                registry,
                managed_scope,
                cancel: optional("cancel")?,
                exit: optional("exit")?,
                exit_state: self.exit_state.clone(),
                errors: Arc::new(Mutex::new(HashMap::new())),
                serial: Arc::new(AtomicU64::new(1)),
            });
            if backend.exit.is_some() {
                self.exit_state.lock().unwrap().managed = true;
            }
            self.backends.lock().unwrap().push(backend.clone());
            Ok(backend)
        })
        .map_err(|error| {
            let serial = self.serial.fetch_add(1, Ordering::Relaxed);
            let native = Error::Runtime(format!("Python lease factory {serial} failed: {error}"));
            let previous = self
                .errors
                .lock()
                .unwrap()
                .insert(native.to_string(), Arc::new(error));
            drop(previous);
            native
        })
    }
}
fn unwrap_managed_result(py: Python<'_>, value: Py<PyAny>) -> PyResult<Py<PyAny>> {
    if let Ok(result) = value.bind(py).extract::<PyRef<PythonManagedLeaseResult>>() {
        result.unwrap(py)
    } else { Ok(value) }
}
impl PythonLeaseBackend {
    fn dispatch_exit(&self) -> LeaseFuture<'static, bool> {
        let dispatcher = &self.dispatcher;
        let exit = omni_native_runtime::bindings::python::with_python(|py| self.exit.as_ref().unwrap().clone_ref(py));
        let invoke_state = self.exit_state.clone();
        let exit_state = self.exit_state.clone();
        let errors = self.errors.clone();
        let serial = self.serial.clone();
        let dispatched = dispatcher.call_async(move |py| {
            let current = invoke_state.lock().unwrap().current.clone();
            let args = if let Some(error) = current {
                PyTuple::new(py, [error.get_type(py).into_any(), error.value(py).clone().into_any(),
                    error.traceback(py).map(|value| value.into_any()).unwrap_or_else(|| py.None().into_bound(py))])?
            } else { PyTuple::new(py, [py.None(), py.None(), py.None()])? };
            exit.call1(py, args)
        }, move |py, result| {
            match result.and_then(|value| unwrap_managed_result(py, value)).and_then(|value| value.bind(py).is_truthy()) {
                Ok(suppress) => {
                    if suppress { let previous = exit_state.lock().unwrap().replace_current(None, None, None); drop(previous); }
                    Ok(true)
                }
                Err(error) => {
                    let current = exit_state.lock().unwrap().current.clone();
                    let _ = fix_error_context(py, &error, current.as_ref().map(|value| value.as_ref()));
                    let id = serial.fetch_add(1, Ordering::Relaxed);
                    let native = Error::Runtime(format!("Python lease callback {id} failed: {error}"));
                    let error = Arc::new(error);
                    let previous = errors.lock().unwrap().insert(native.to_string(), error.clone()); drop(previous);
                    let previous = exit_state.lock().unwrap().replace_current(Some(error), Some(native.clone()), Some(ExitSource::Close)); drop(previous);
                    Err(native)
                }
            }
        });
        Box::pin(async move {
            dispatched.map_err(Error::Runtime)?.result.await
                .unwrap_or_else(|| Err(Error::Runtime("lease exit callback dispatcher stopped".into())))
        })
    }
    fn dispatch<T: Send + 'static>(&self, callback: &Py<PyAny>, args: Value,
        decode: impl for<'py> FnOnce(Python<'py>, Py<PyAny>) -> PyResult<T> + Send + 'static) -> LeaseFuture<'static, T> {
        let dispatcher = &self.dispatcher;
        let callback = omni_native_runtime::bindings::python::with_python(|py| callback.clone_ref(py));
        let errors = self.errors.clone(); let serial = self.serial.clone();
        let dispatched = dispatcher.call_async(move |py| {
            let args = to_python(py, &args)?;
            let tuple = PyTuple::new(py, args.bind(py).try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
            callback.call1(py, tuple)
        }, move |py, result| {
            result.and_then(|value| unwrap_managed_result(py, value)).and_then(|value| decode(py, value)).map_err(|original| {
                let id = serial.fetch_add(1, Ordering::Relaxed);
                let error = Error::Runtime(format!("Python lease callback {id} failed: {original}"));
                let previous = errors.lock().unwrap().insert(error.to_string(), Arc::new(original));
                drop(previous); error
            })
        });
        Box::pin(async move {
            dispatched.map_err(Error::Runtime)?.result.await
                .unwrap_or_else(|| Err(Error::Runtime("lease callback dispatcher stopped".into())))
        })
    }
    fn remember(&self, error: PyErr) -> Error {
        let serial = self.serial.fetch_add(1, Ordering::Relaxed);
        let native = Error::Runtime(format!("Python lease callback {serial} failed: {error}"));
        let previous = self
            .errors
            .lock()
            .unwrap()
            .insert(native.to_string(), Arc::new(error));
        drop(previous);
        native
    }
    fn lookup_error(&self, message: &str) -> Option<Arc<PyErr>> {
        self.errors.lock().unwrap().get(message).cloned()
    }
    fn raise_error(&self, py: Python<'_>, message: &str) -> PyResult<()> {
        Err(self.lookup_error(message).map_or_else(
            || PyRuntimeError::new_err(message.to_owned()),
            |error| error.clone_ref(py),
        ))
    }
}
impl LeaseBackend for PythonLeaseBackend {
    fn lookup_mm_async<'a>(&'a self, addresses: &'a [DownstreamAddress]) -> LeaseFuture<'a, Option<Vec<Option<MmAddress>>>> {
        Box::pin(async move {
            if let Some(registry) = &self.registry {
                let keys = addresses.iter().map(|address| (address.ip.clone(), address.service_port)).collect::<Vec<_>>();
                let infos = registry.batch_get_mm_info_async(&keys).await
                    .map_err(|error| self.remember(PyValueError::new_err(error.to_string())))?;
                return Ok(Some(keys.iter().map(|key| infos.get(key).and_then(|(port, ipc_path)|
                    port.map(|port| MmAddress { port, ipc_path: ipc_path.clone() }))).collect()));
            }
            let Some(callback) = &self.lookup else { return Ok(None); };
            self.dispatch(callback, json!([addresses]), |py, value| {
                if value.bind(py).is_none() { Ok(None) } else { from_python(value.bind(py)) }
            }).await
        })
    }
    fn apply_async<'a>(&'a self, action: LeaseAction, _spec: &'a LeaseSpec, subscribers: &'a [Value]) -> LeaseFuture<'a, bool> {
        if action == LeaseAction::Release && self.exit.is_some() {
            return self.dispatch_exit();
        }
        self.dispatch(&self.apply, json!([action.as_str(), subscribers]), |py, value|
            Ok(value.bind(py).is_instance_of::<PyBool>() && value.bind(py).is_truthy()?))
    }
    fn lease_lost_async(&self) -> LeaseFuture<'_, ()> {
        if let Some(callback) = &self.lost {
            self.dispatch(callback, json!([]), |_, _| Ok(()))
        } else { Box::pin(async { Ok(()) }) }
    }
    fn externally_managed(&self) -> bool {
        self.managed_scope
    }
    fn cancel_acquire(&self) {
        if let Some(cancel) = &self.cancel {
            omni_native_runtime::bindings::python::with_python(|py| {
                if let Err(error) = cancel.call0(py) {
                    error.print(py);
                }
            });
        }
    }
    fn cancelled_renewal(&self, error: &Error) -> bool {
        let Some(original) = self.lookup_error(&error.to_string()) else {
            return false;
        };
        omni_native_runtime::bindings::python::with_python(|py| {
            py.import("asyncio")
                .and_then(|module| module.getattr("CancelledError"))
                .map(|class| original.matches(py, &class).unwrap_or(false))
                .unwrap_or(false)
        })
    }
    fn suppress_release_error(&self, error: &Error) -> bool {
        if self.managed_scope {
            return false;
        }
        let original = self.lookup_error(&error.to_string());
        omni_native_runtime::bindings::python::with_python(|py| {
            original.map_or(true, |error| error.is_instance_of::<PyException>(py))
        })
    }
    fn release_failed(&self, error: &Error) {
        let original = self.lookup_error(&error.to_string());
        if let Some(original) = original {
            omni_native_runtime::bindings::python::with_python(|py| original.print(py));
        }
    }
}
#[pyclass(
    name = "SessionLeaseCoordinator",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonSessionLeaseCoordinator {
    manager: Option<SessionLeaseCoordinator>,
}
#[pyclass(
    name = "SessionGlobalParameterLease",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonSessionLease {
    lease: SessionLease,
    backend: Arc<PythonLeaseBackend>,
}
#[pyclass(
    name = "SessionGlobalParameterLeaseGroup",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonSessionLeaseGroup {
    group: SessionLeaseGroup,
    factory: Arc<PythonBackendFactory>,
}
#[pyclass(
    name = "ManagedLeaseResult",
    module = "omni_flow.control_flow._native"
)]
struct PythonManagedLeaseResult {
    value: Option<Py<PyAny>>,
    error: Option<PyErr>,
}
#[pymethods]
impl PythonManagedLeaseResult {
    #[new]
    #[pyo3(signature=(value=None,error=None))]
    fn new(value: Option<Py<PyAny>>, error: Option<Bound<'_, PyAny>>) -> Self {
        Self {
            value,
            error: error.map(PyErr::from_value),
        }
    }
    fn unwrap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(error) = &self.error {
            Err(error.clone_ref(py))
        } else {
            Ok(self
                .value
                .as_ref()
                .map(|v| v.clone_ref(py))
                .unwrap_or_else(|| py.None()))
        }
    }
}
#[pyclass(
    name = "ManagedLeaseScope",
    module = "omni_flow.control_flow._native"
)]
struct PythonManagedLeaseScope {
    producer: Arc<Mutex<ManagedProducer>>,
    acquired: Arc<crate::roles::lease::Flight>,
    exit_requested: Arc<crate::roles::lease::Flight>,
    closed: Arc<crate::roles::lease::Flight>,
}
#[derive(Default)]
struct ManagedProducer {
    task: Option<(Py<PyAny>, Py<PyAny>)>,
    driver: Option<Py<PyAny>>,
    entered: bool,
    cancelled: bool,
    issued: bool,
    acquired_result: Option<Py<PyAny>>,
    exit_result: Option<Py<PyAny>>,
    exit_args: Option<Py<PyTuple>>,
}
impl ManagedProducer {
    fn cancellation(&mut self, py: Python<'_>) -> Option<Py<PyAny>> {
        if !self.cancelled || self.issued || self.entered {
            return None;
        }
        let event_loop = self
            .task
            .as_ref()
            .map(|(_, event_loop)| event_loop.clone_ref(py));
        if event_loop.is_some() {
            self.issued = true;
        }
        event_loop
    }
}
#[pyclass]
struct ManagedCancelDelivery {
    producer: Arc<Mutex<ManagedProducer>>,
}
#[pymethods]
impl ManagedCancelDelivery {
    fn __call__(&self, py: Python<'_>) -> PyResult<()> {
        let task = {
            let producer = self.producer.lock().unwrap();
            if producer.entered {
                None
            } else {
                producer.task.as_ref().map(|(task, _)| task.clone_ref(py))
            }
        };
        if let Some(task) = task {
            task.call_method0(py, "cancel")?;
        }
        Ok(())
    }
}
impl PythonManagedLeaseScope {
    fn schedule(&self, py: Python<'_>, event_loop: Option<Py<PyAny>>) -> PyResult<()> {
        if let Some(event_loop) = event_loop {
            let callback = Py::new(
                py,
                ManagedCancelDelivery {
                    producer: self.producer.clone(),
                },
            )?;
            event_loop.call_method1(py, "call_soon_threadsafe", (callback,))?;
        }
        Ok(())
    }
    fn flight(py: Python<'_>, flight: Arc<crate::roles::lease::Flight>) -> PyResult<Py<PyAny>> {
        let ready = flight.wait();
        future_to_python(py, async move {
            ready
                .await
                .ok_or_else(|| Error::Runtime("managed SDK scope stopped".into()))??;
            Ok(Value::Bool(true))
        })
    }
}
#[pymethods]
impl PythonManagedLeaseScope {
    #[new]
    fn new() -> Self {
        Self {
            producer: Arc::new(Mutex::new(ManagedProducer::default())),
            acquired: crate::roles::lease::Flight::new(),
            exit_requested: crate::roles::lease::Flight::new(),
            closed: crate::roles::lease::Flight::new(),
        }
    }
    fn bind(&self, py: Python<'_>, task: Py<PyAny>, event_loop: Py<PyAny>) -> PyResult<()> {
        let (event_loop, previous) = {
            let mut producer = self.producer.lock().unwrap();
            let previous = producer.task.replace((task, event_loop));
            (producer.cancellation(py), previous)
        };
        drop(previous);
        self.schedule(py, event_loop)
    }
    fn retain_driver(&self, driver: Py<PyAny>) {
        let previous = self.producer.lock().unwrap().driver.replace(driver);
        drop(previous);
    }
    fn entered(&self, result: Py<PyAny>) {
        let previous = {
            let mut producer = self.producer.lock().unwrap();
            producer.entered = true;
            producer.acquired_result.replace(result)
        };
        drop(previous);
        self.acquired.complete(Ok(()));
    }
    fn complete(&self, result: Py<PyAny>) {
        let (entered, previous) = {
            let mut producer = self.producer.lock().unwrap();
            let previous = if producer.entered {
                producer.exit_result.replace(result)
            } else {
                producer.acquired_result.replace(result)
            };
            (producer.entered, previous)
        };
        drop(previous);
        if entered {
            self.closed.complete(Ok(()));
        } else {
            self.acquired.complete(Ok(()));
        }
    }
    fn wait_acquired(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Self::flight(py, self.acquired.clone())
    }
    fn wait_exit(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Self::flight(py, self.exit_requested.clone())
    }
    fn request_exit(
        &self,
        py: Python<'_>,
        kind: Py<PyAny>,
        error: Py<PyAny>,
        traceback: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        {
            let mut producer = self.producer.lock().unwrap();
            if producer.exit_args.is_none() {
                producer.exit_args = Some(PyTuple::new(py, [kind, error, traceback])?.unbind());
            }
        }
        self.exit_requested.complete(Ok(()));
        Self::flight(py, self.closed.clone())
    }
    fn exit_arguments(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        self.producer
            .lock()
            .unwrap()
            .exit_args
            .as_ref()
            .map(|v| v.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("managed SDK exit not requested"))
    }
    fn acquired_result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.producer
            .lock()
            .unwrap()
            .acquired_result
            .as_ref()
            .map(|v| v.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("managed SDK acquire not complete"))
    }
    fn exit_result(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.producer
            .lock()
            .unwrap()
            .exit_result
            .as_ref()
            .map(|v| v.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("managed SDK exit not complete"))
    }
    fn clear(&self) {
        let retired = {
            let mut producer = self.producer.lock().unwrap();
            (producer.driver.take(), producer.task.take())
        };
        drop(retired);
    }
    fn cancel(&self, py: Python<'_>) -> PyResult<()> {
        let event_loop = {
            let mut producer = self.producer.lock().unwrap();
            producer.cancelled = true;
            producer.cancellation(py)
        };
        self.schedule(py, event_loop)
    }
}
#[pyclass(
    name = "RoleLeaseBoundary",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonRoleLeaseBoundary {
    pub(crate) boundary: Option<RoleLeaseBoundary>,
}
#[pyclass(
    name = "RoleGlobalParameterLease",
    module = "omni_flow.control_flow._native"
)]
pub struct PythonRoleLeaseEntry {
    boundary: RoleLeaseBoundary,
    entry: Arc<RoleLeaseEntry>,
    factory: Arc<PythonBackendFactory>,
}
fn outcome(result: Result<()>) -> Value {
    match result {
        Ok(()) => json!({"ok":true}),
        Err(error) => json!({"ok":false,"error":error.to_string()}),
    }
}
#[pymethods]
impl PythonSessionLease {
    fn wait_acquired(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ready = self.lease.acquired();
        future_to_python(py, async move {
            Ok(outcome(ready.await.unwrap_or_else(|| {
                Err(Error::Runtime(
                    "session lease acquire coordinator stopped".into(),
                ))
            })))
        })
    }
    fn finish(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ready = self.lease.finish();
        future_to_python(py, async move {
            Ok(outcome(ready.await.unwrap_or_else(|| {
                Err(Error::Runtime(
                    "session lease close coordinator stopped".into(),
                ))
            })))
        })
    }
    fn raise_error(&self, py: Python<'_>, message: &str) -> PyResult<()> {
        self.backend.raise_error(py, message)
    }
}
#[pymethods]
impl PythonSessionLeaseGroup {
    fn set_exit_exception(&self, py: Python<'_>, error: Py<PyAny>) {
        self.factory.set_body(py, error);
    }
    #[getter]
    fn exit_suppressed(&self) -> bool {
        self.factory.suppressed()
    }

    fn wait_acquired(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ready = self.group.acquired();
        future_to_python(py, async move {
            Ok(outcome(ready.await.unwrap_or_else(|| {
                Err(Error::Runtime(
                    "session lease group acquire coordinator stopped".into(),
                ))
            })))
        })
    }
    fn request_stop(&self, py: Python<'_>) {
        py.without_gil(|| self.group.request_stop());
    }
    fn finish(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ready = self.group.finish();
        future_to_python(py, async move {
            Ok(outcome(ready.await.unwrap_or_else(|| {
                Err(Error::Runtime(
                    "session lease group close coordinator stopped".into(),
                ))
            })))
        })
    }
    fn raise_error(&self, py: Python<'_>, message: &str) -> PyResult<()> {
        factory_error(&self.factory, py, message)
    }
}
fn factory_error(factory: &PythonBackendFactory, py: Python<'_>, message: &str) -> PyResult<()> {
    Err(factory.lookup_error(message).map_or_else(
        || PyRuntimeError::new_err(message.to_owned()),
        |error| error.clone_ref(py),
    ))
}

#[pymethods]
impl PythonRoleLeaseEntry {
    fn set_exit_exception(&self, py: Python<'_>, error: Py<PyAny>) {
        self.factory.set_body(py, error);
    }
    #[getter]
    fn exit_suppressed(&self) -> bool {
        self.factory.suppressed()
    }
    fn wait_acquired(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let entry = self.entry.clone();
        future_to_python(py, async move { Ok(outcome(entry.acquired().await)) })
    }
    fn request_stop(&self, py: Python<'_>) {
        py.without_gil(|| {
            drop(self.boundary.finish_entry(&self.entry));
        });
    }
    fn finish(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let ready = self.boundary.finish_entry(&self.entry);
        future_to_python(py, async move {
            let result = ready
                .await
                .unwrap_or_else(|| Err(Error::Runtime("Role GP lease finalizer stopped".into())));
            Ok(outcome(result))
        })
    }
    fn raise_error(&self, py: Python<'_>, message: &str) -> PyResult<()> {
        factory_error(&self.factory, py, message)
    }
}
impl PythonRoleLeaseBoundary {
    fn prepare_entry(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        specs: &Bound<'_, PyAny>,
        prepare: Py<PyAny>,
    ) -> PyResult<PythonRoleLeaseEntry> {
        let request = request.request.clone();
        let specs: Vec<LeaseSpec> = from_python(specs)?;
        let factory = PythonBackendFactory::new(py, prepare)?;
        let result = py.without_gil(|| {
            self.boundary
                .as_ref()
                .unwrap()
                .prepare(request, specs, factory)
        });
        let entry = match result {
            Ok(entry) => entry,
            Err(error) => return Err(PyRuntimeError::new_err(error.to_string())),
        };
        let native_factory: Arc<dyn std::any::Any + Send + Sync> = entry.factory();
        let factory = native_factory
            .downcast::<PythonBackendFactory>()
            .map_err(|_| {
                PyRuntimeError::new_err("Role lease callback owner has an incompatible boundary")
            })?;
        Ok(PythonRoleLeaseEntry {
            boundary: self.boundary.as_ref().unwrap().clone(),
            entry,
            factory,
        })
    }
}
#[pymethods]
impl PythonRoleLeaseBoundary {
    #[new]
    fn new(py: Python<'_>) -> PyResult<Self> {
        let boundary = py
            .without_gil(|| RoleLeaseBoundary::new())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(Self {
            boundary: Some(boundary),
        })
    }
    fn prepare_origin(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        specs: &Bound<'_, PyAny>,
        prepare: Py<PyAny>,
    ) -> PyResult<PythonRoleLeaseEntry> {
        self.prepare_entry(py, request, specs, prepare)
    }
    fn finish(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<()> {
        let request = request.request.clone();
        let entry = self.boundary.as_ref().unwrap().get(&request);
        let result = py
            .without_gil(|| {
                self.boundary
                    .as_ref()
                    .unwrap()
                    .finish(&request)
                    .blocking_wait()
            })
            .unwrap_or_else(|| Err(Error::Runtime("Role GP lease finalizer stopped".into())));
        let factory = entry.and_then(|entry| {
            let factory: Arc<dyn std::any::Any + Send + Sync> = entry.factory();
            factory.downcast::<PythonBackendFactory>().ok()
        });
        match result {
            Ok(()) => Ok(()),
            Err(error) => match factory {
                Some(factory) => factory_error(&factory, py, &error.to_string()),
                None => Err(PyRuntimeError::new_err(error.to_string())),
            },
        }
    }
    #[pyo3(signature=(request,exit_exception=None))]
    fn finish_future(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        exit_exception: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let boundary = self.boundary.as_ref().unwrap();
        let owner = boundary
            .get(&request)
            .map(|entry| {
                let factory: Arc<dyn std::any::Any + Send + Sync> = entry.factory();
                let factory = factory.downcast::<PythonBackendFactory>().map_err(|_| {
                    PyRuntimeError::new_err("incompatible Role lease callback owner")
                })?;
                if let Some(error) = &exit_exception {
                    factory.set_body(py, error.clone_ref(py));
                }
                Py::new(
                    py,
                    PythonRoleLeaseEntry {
                        boundary: boundary.clone(),
                        entry,
                        factory,
                    },
                )
            })
            .transpose()?;
        // The native close task survives dropped/cancelled Python waiters.
        let ready = boundary.finish(&request);
        let future = future_to_python(py, async move {
            Ok(outcome(ready.await.unwrap_or_else(|| {
                Err(Error::Runtime("Role GP lease finalizer stopped".into()))
            })))
        })?;
        if let Some(owner) = owner {
            future.bind(py).setattr("_lease_error_owner", owner)?;
        }
        Ok(future)
    }
    fn quarantine(&self, request: &PythonRequestKey, reason: String) -> PyResult<()> {
        let request = request.request.clone();
        self.boundary.as_ref().unwrap().quarantine(&request, reason);
        Ok(())
    }
    #[getter]
    fn active_count(&self) -> usize {
        self.boundary.as_ref().unwrap().active_count()
    }
    #[getter]
    fn physical_count(&self) -> usize {
        self.boundary.as_ref().unwrap().physical_count()
    }
    #[getter]
    fn callback_owner_count(&self) -> usize {
        self.boundary.as_ref().unwrap().active_count()
    }
}
impl Drop for PythonRoleLeaseBoundary {
    fn drop(&mut self) {
        let boundary = self.boundary.take();
        omni_native_runtime::bindings::python::with_python(|py| py.without_gil(|| drop(boundary)));
    }
}
#[pymethods]
impl PythonSessionLeaseCoordinator {
    #[new]
    fn new(py: Python<'_>) -> PyResult<Self> {
        let manager = py
            .without_gil(|| SessionLeaseCoordinator::new())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(Self {
            manager: Some(manager),
        })
    }
    #[pyo3(signature=(spec,apply,dispatcher,lookup=None,lost=None,registry=None))]
    fn begin(
        &self,
        spec: &Bound<'_, PyAny>,
        apply: Py<PyAny>,
        dispatcher: &omni_native_runtime::bindings::dispatch::NativeDispatchPort,
        lookup: Option<Py<PyAny>>,
        lost: Option<Py<PyAny>>,
        registry: Option<&NativeServiceRegistry>,
    ) -> PyResult<PythonSessionLease> {
        let raw: Value = from_python(spec)?;
        let spec: LeaseSpec = serde_json::from_value(raw.clone())
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        for (field, actual) in [
            ("legacy_session_id", spec.request.session_id()),
            ("legacy_owner_id", spec.request.gc_id()),
        ] {
            if raw
                .get(field)
                .is_some_and(|legacy| !legacy.is_null() && legacy.as_str() != Some(actual))
            {
                return Err(PyValueError::new_err(
                    "legacy lifecycle identity disagrees with request",
                ));
            }
        }
        let backend = Arc::new(PythonLeaseBackend {
            dispatcher: dispatcher.sender()?,
            apply,
            lookup,
            lost,
            registry: registry.map(NativeServiceRegistry::registry),
            managed_scope: false,
            cancel: None,
            exit: None,
            exit_state: Arc::new(Mutex::new(ExitState::default())),
            errors: Arc::new(Mutex::new(HashMap::new())),
            serial: Arc::new(AtomicU64::new(1)),
        });
        let lease = self
            .manager
            .as_ref()
            .unwrap()
            .begin(spec, backend.clone())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(PythonSessionLease { lease, backend })
    }
    fn begin_group(
        &self,
        py: Python<'_>,
        specs: &Bound<'_, PyAny>,
        prepare: Py<PyAny>,
    ) -> PyResult<PythonSessionLeaseGroup> {
        let specs: Vec<LeaseSpec> = from_python(specs)?;
        let factory = PythonBackendFactory::new(py, prepare)?;
        let group = py.without_gil(|| {
            self.manager
                .as_ref()
                .unwrap()
                .begin_group(specs, factory.clone())
        });
        Ok(PythonSessionLeaseGroup { group, factory })
    }
    #[getter]
    fn active_count(&self) -> usize {
        self.manager.as_ref().unwrap().active_count()
    }
    #[staticmethod]
    #[pyo3(signature=(registry,local_role,plan_nodes,consumer_roles=None))]
    fn subscribers(
        py: Python<'_>,
        registry: &NativeServiceRegistry,
        local_role: &str,
        plan_nodes: Vec<String>,
        consumer_roles: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        let nodes: BTreeSet<String> = plan_nodes.into_iter().collect();
        let roles: Option<BTreeSet<String>> =
            consumer_roles.map(|roles| roles.into_iter().collect());
        let registry = registry.registry();
        let subscribers = py
            .without_gil(|| {
                registry.global_parameter_subscribers(local_role, &nodes, roles.as_ref())
            })
            .map_err(|error| match error {
                crate::discovery::DiscoveryError::Invalid(_) => {
                    PyValueError::new_err(error.to_string())
                }
                _ => PyRuntimeError::new_err(error.to_string()),
            })?;
        to_python(py, &subscribers)
    }
}
impl Drop for PythonSessionLeaseCoordinator {
    fn drop(&mut self) {
        let manager = self.manager.take();
        omni_native_runtime::bindings::python::with_python(|py| py.without_gil(|| drop(manager)));
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonSessionLeaseCoordinator>()?;
    module.add_class::<PythonManagedLeaseScope>()?;
    module.add_class::<PythonManagedLeaseResult>()?;
    module.add_class::<PythonSessionLease>()?;
    module.add_class::<PythonSessionLeaseGroup>()?;
    module.add_class::<PythonRoleLeaseBoundary>()?;
    module.add_class::<PythonRoleLeaseEntry>()?;
    Ok(())
}

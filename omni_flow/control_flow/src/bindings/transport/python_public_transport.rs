//! Public SDK transport objects over the native ingress and routing core.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::execution::invocation::CancellationToken;
use crate::execution::ExecutionTransport;
use crate::protocol::{codec::event_from_wire, Event, RequestKey, TerminalStatus};
use crate::python_execution::future_to_python_with_error;
use crate::python_roles::PythonRequestKey;
use crate::support::promise::{promise, Promise};
use crate::transport::{
    delivery::AttemptPolicy,
    network::{NativeTransport, SdkBoundary},
    registry::{HandlerRegistry, HandlerSet},
    routing::CanonicalRouteCache,
    Endpoint, MessageFamily,
};
use crate::{Error, Result};
use pyo3::{
    exceptions::{PyRuntimeError, PyTimeoutError, PyValueError},
    prelude::*,
};
use serde_json::{json, Value};
use sha2::Digest;
use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

thread_local! {static SDK_LOOP:RefCell<Option<Arc<Py<PyAny>>>>=const{RefCell::new(None)};}
thread_local! {static SDK_CANCEL:RefCell<Option<CancellationToken>>=const{RefCell::new(None)};}
thread_local! {static SDK_CAPACITY_CANCEL:RefCell<Option<CancellationToken>>=const{RefCell::new(None)};}
thread_local! {static SDK_RETAIN:RefCell<Option<Arc<AtomicBool>>>=const{RefCell::new(None)};}
fn observing<T>(retained: Arc<AtomicBool>, operation: impl FnOnce() -> T) -> T {
    struct Guard(Option<Arc<AtomicBool>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            SDK_RETAIN.with(|slot| {
                slot.replace(self.0.take());
            });
        }
    }
    let old = SDK_RETAIN.with(|slot| slot.replace(Some(retained)));
    let _guard = Guard(old);
    operation()
}
fn cancellable<T>(token: CancellationToken, operation: impl FnOnce() -> T) -> T {
    struct Guard(Option<CancellationToken>);
    impl Drop for Guard {
        fn drop(&mut self) {
            SDK_CANCEL.with(|slot| {
                slot.replace(self.0.take());
            });
        }
    }
    let old = SDK_CANCEL.with(|slot| slot.replace(Some(token)));
    let _guard = Guard(old);
    operation()
}
fn attached<T>(event_loop: Arc<Py<PyAny>>, operation: impl FnOnce() -> T) -> T {
    struct Guard(Option<Arc<Py<PyAny>>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            SDK_LOOP.with(|slot| {
                let old = slot.replace(self.0.take());
                drop(old);
            });
        }
    }
    let old = SDK_LOOP.with(|slot| slot.replace(Some(event_loop)));
    let _guard = Guard(old);
    operation()
}
struct SdkFuture<T> {
    future: crate::transport::network::TransportFuture<'static, T>,
    event_loop: Arc<Py<PyAny>>,
    cancellation: Option<CancellationToken>,
    retained: Option<Arc<AtomicBool>>,
}
/// A context fence stops retries after known rejection. It does not abandon
/// the physical RPC already executing; that owner still supplies its ACK.
struct CapacityFuture {
    future: crate::transport::network::TransportFuture<'static, ()>,
    token: CancellationToken,
}
impl Future for CapacityFuture {
    type Output = Result<()>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        struct Guard(Option<CancellationToken>);
        impl Drop for Guard {
            fn drop(&mut self) {
                SDK_CAPACITY_CANCEL.with(|slot| {
                    slot.replace(self.0.take());
                });
            }
        }
        let old = SDK_CAPACITY_CANCEL.with(|slot| slot.replace(Some(self.token.clone())));
        let _guard = Guard(old);
        self.future.as_mut().poll(cx)
    }
}
impl<T> Future for SdkFuture<T> {
    type Output = Result<T>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let owner = self.event_loop.clone();
        let token = self.cancellation.clone();
        let retained = self.retained.clone();
        attached(owner, || {
            let mut poll = || self.future.as_mut().poll(cx);
            let poll = || match retained {
                Some(retained) => observing(retained, poll),
                None => poll(),
            };
            match token {
                Some(token) => cancellable(token, poll),
                None => poll(),
            }
        })
    }
}
fn parse<T: serde::de::DeserializeOwned>(value: &Bound<'_, PyAny>) -> PyResult<T> {
    crate::python_protocol::from_python(value)
}
fn object<T: serde::Serialize>(value: &T) -> PyResult<Py<PyAny>> {
    omni_native_runtime::bindings::python::with_python(|py| crate::python_protocol::to_python(py, value))
}
/// SDK control callbacks receive the actual native request identity. Wire event
/// dictionaries keep their protocol shape for the selected codec.
pub(crate) fn sdk_payload(py: Python<'_>, kind: &str, value: &Value) -> PyResult<Py<PyAny>> {
    if kind == "cancelled" {
        return Ok(Py::new(
            py,
            PythonRequestKey {
                request: serde_json::from_value(value.clone())
                    .map_err(|error| PyValueError::new_err(error.to_string()))?,
            },
        )?
        .into_any());
    }
    let payload = crate::python_payload::to_py(py, value)?;
    if let Some(request) = value.get("request") {
        payload.bind(py).set_item(
            "request",
            PythonRequestKey {
                request: serde_json::from_value(request.clone())
                    .map_err(|error| PyValueError::new_err(error.to_string()))?,
            },
        )?;
    }
    Ok(payload)
}
/// Only selected SDK memory hooks materialize their control fields and event.
/// The validated event remains native until the user's consumer decodes it.
pub(crate) fn memory_sdk_payload(
    py: Python<'_>,
    kind: &str,
    payload: &crate::transport::memory_engine::MemorySdkPayload,
) -> PyResult<Py<PyAny>> {
    let value = sdk_payload(py, kind, &payload.value)?;
    if let Some(event) = &payload.event {
        value.bind(py).set_item(
            "event",
            crate::python_runtime_codec::event_carrier(py, event.clone())?,
        )?;
    }
    Ok(value)
}
/// Prove a default memory method without running user descriptors on a worker.
/// Unusual attribute storage keeps the original SDK callback/loop path.
pub(crate) struct MemoryHookSelection {
    transport: Py<PyAny>,
    default_type: Py<pyo3::types::PyType>,
    getattribute: Py<PyAny>,
    dictionary: Py<PyAny>,
    abc_meta: Py<pyo3::types::PyType>,
    type_getattribute: Py<PyAny>,
}
impl MemoryHookSelection {
    pub(crate) fn new(
        py: Python<'_>,
        transport: Py<PyAny>,
        default_type: Py<pyo3::types::PyType>,
    ) -> PyResult<Self> {
        let abc_meta = py
            .import("abc")?
            .getattr("ABCMeta")?
            .downcast_into::<pyo3::types::PyType>()?;
        let type_getattribute = py
            .get_type::<pyo3::types::PyType>()
            .getattr("__getattribute__")?;
        let standard_abc = Self::standard_abc(&abc_meta, &type_getattribute)?;
        let dictionary = Self::stored(
            default_type.bind(py),
            "__dict__",
            standard_abc.then_some(&abc_meta),
        )?
        .unwrap_or_else(|| py.None().into_bound(py))
        .unbind();
        Ok(Self {
            transport,
            default_type,
            getattribute: py
                .get_type::<pyo3::types::PyAny>()
                .getattr("__getattribute__")?
                .unbind(),
            dictionary,
            abc_meta: abc_meta.unbind(),
            type_getattribute: type_getattribute.unbind(),
        })
    }
    fn standard_abc(
        meta: &Bound<'_, pyo3::types::PyType>,
        getattribute: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        Ok(Self::stored(meta, "__getattribute__", None)?
            .is_some_and(|value| value.is(getattribute))
            && Self::stored(meta, "__getattr__", None)?.is_none())
    }
    fn stored<'py>(
        class: &Bound<'py, pyo3::types::PyType>,
        name: &str,
        abc_meta: Option<&Bound<'py, pyo3::types::PyType>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        for base in class.mro().iter() {
            // A custom metaclass may execute arbitrary Python on attribute
            // access. Do not invoke it here or assume its lookup is default.
            let meta = base.get_type();
            if !meta.is(&class.py().get_type::<pyo3::types::PyType>())
                && !abc_meta.is_some_and(|abc| meta.is(abc))
            {
                return Ok(None);
            }
            let dictionary = base.getattr("__dict__")?;
            let value = dictionary.call_method1("get", (name,))?;
            if !value.is_none()
                || dictionary
                    .call_method1("__contains__", (name,))?
                    .is_truthy()?
            {
                return Ok(Some(value));
            }
        }
        Ok(None)
    }
    pub(crate) fn requires_hook(&self, py: Python<'_>, name: &str) -> PyResult<bool> {
        let transport = self.transport.call0(py)?;
        if transport.is_none(py) {
            return Ok(true);
        }
        let transport = transport.bind(py);
        let class = transport.get_type();
        let abc_meta = self.abc_meta.bind(py);
        let standard_abc = Self::standard_abc(abc_meta, self.type_getattribute.bind(py))?;
        let allowed_meta = standard_abc.then_some(abc_meta);
        if !Self::stored(&class, "__getattribute__", allowed_meta)?
            .is_some_and(|value| value.is(self.getattribute.bind(py)))
            || !Self::stored(&class, "__dict__", allowed_meta)?
                .is_some_and(|value| value.is(self.dictionary.bind(py)))
        {
            return Ok(true);
        }
        let dictionary = transport.getattr("__dict__")?;
        let Ok(dictionary) = dictionary.downcast_exact::<pyo3::types::PyDict>() else {
            return Ok(true);
        };
        if dictionary.contains(name)? {
            return Ok(true);
        }
        let Some(default) = Self::stored(self.default_type.bind(py), name, allowed_meta)? else {
            return Ok(true);
        };
        if !default.is_instance_of::<pyo3::types::PyFunction>() {
            return Ok(true);
        }
        Ok(!Self::stored(&class, name, allowed_meta)?.is_some_and(|value| value.is(&default)))
    }
}
fn local_owner_identity(py: Python<'_>) -> PyResult<u64> {
    let owner = py
        .import("omni_flow.control_flow.sdk.transport")?
        .getattr("LOCAL_DELIVERY_CONTEXT")?
        .call_method0("get")?;
    Ok(if owner.is_none() {
        0
    } else {
        owner.as_ptr() as u64
    })
}
#[derive(Default)]
struct Errors {
    serial: AtomicU64,
}
/// Mandatory SDK transport exceptions retain their Python identity while
/// preserving their transport-failure classification at the native boundary.
pub(crate) fn transport_callback_error(error: PyErr) -> Error {
    let transport_failure = omni_native_runtime::bindings::python::with_python(|py| {
        error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py)
            || error.is_instance_of::<pyo3::exceptions::PyOSError>(py)
            || py
                .import("omni_flow.control_flow.sdk.transport")
                .and_then(|module| module.getattr("DeliveryFailed"))
                .is_ok_and(|class| error.value(py).is_instance(&class).unwrap_or(false))
    });
    match Errors::default().capture(error) {
        Error::Sdk {
            key,
            message,
            detail,
            uncertain,
            pending_delivery,
            rpc,
        } => Error::Sdk {
            key,
            message,
            detail,
            uncertain,
            pending_delivery,
            rpc: rpc || transport_failure,
        },
        error => error,
    }
}
impl Errors {
    fn capture(&self, error: PyErr) -> Error {
        omni_native_runtime::bindings::python::with_python(|py| {
            let error = error
                .value(py)
                .getattr("_native_original")
                .ok()
                .filter(|value| !value.is_none())
                .map(PyErr::from_value)
                .unwrap_or(error);
            let mut source = Some(error.value(py).clone().into_any());
            let mut seen = HashSet::new();
            let mut uncertain = false;
            while let Some(value) = source {
                if !seen.insert(value.as_ptr() as usize) {
                    break;
                }
                if py
                    .import("omni_flow.control_flow.sdk.backpressure")
                    .and_then(|module| module.getattr("ResourceDrainError"))
                    .is_ok_and(|class| value.is_instance(&class).unwrap_or(false))
                {
                    uncertain = true;
                    break;
                }
                source = value
                    .getattr("__cause__")
                    .ok()
                    .filter(|value| !value.is_none())
                    .or_else(|| {
                        value
                            .getattr("__context__")
                            .ok()
                            .filter(|value| !value.is_none())
                    });
            }
            let cancelled = py
                .import("asyncio")
                .and_then(|module| module.getattr("CancelledError"))
                .is_ok_and(|class| error.value(py).is_instance(&class).unwrap_or(false));
            let pending_delivery = cancelled
                && error
                    .value(py)
                    .getattr("pending_delivery")
                    .is_ok_and(|value| value.is_truthy().unwrap_or(false));
            if cancelled && !uncertain && !pending_delivery {
                return Error::Settled;
            }
            let error = if cancelled && uncertain {
                py.import("omni_flow.control_flow.sdk.transport")
                    .and_then(|module| module.getattr("DeliveryFailed"))
                    .and_then(|class| class.call1(("DATA input acquisition did not drain",)))
                    .map(PyErr::from_value)
                    .unwrap_or(error)
            } else {
                error
            };
            for (module, name, kind) in [
                ("omni_flow.control_flow.sdk.backpressure", "ResourceBusy", 0),
                ("omni_flow.control_flow.sdk.transport", "RpcBusy", 1),
                ("omni_flow.control_flow.sdk.transport", "RpcTimeout", 2),
                ("omni_flow.control_flow.sdk.transport", "RpcConnectionError", 3),
            ] {
                if let Ok(class) = py.import(module).and_then(|module| module.getattr(name)) {
                    if error.value(py).is_instance(&class).unwrap_or(false) {
                        let text = error.to_string();
                        return match kind {
                            0 => Error::ResourceBusy(text),
                            1 => Error::RpcBusy(text),
                            2 => Error::RpcTimeout(text),
                            _ => Error::RpcConnection(text),
                        };
                    }
                }
            }
            let key = format!(
                "sdk-exception:{}",
                self.serial.fetch_add(1, Ordering::Relaxed)
            );
            let message = error.to_string();
            Error::Sdk {
                key,
                message,
                rpc: false,
                detail: crate::SdkErrorPayload::new(error),
                uncertain,
                pending_delivery,
            }
        })
    }
    fn unconfirmed(&self, error: &Error) -> bool {
        match error {
            Error::Sdk {
                uncertain,
                pending_delivery,
                ..
            } => *uncertain || *pending_delivery,
            _ => false,
        }
    }
    fn exception(&self, error: Error) -> PyErr {
        omni_native_runtime::bindings::python::with_python(|py| {
            if let Error::Sdk {
                detail,
                rpc,
                pending_delivery,
                ..
            } = &error
            {
                let original = detail
                    .downcast_ref::<PyErr>()
                    .map(|error| error.clone_ref(py));
                if let Some(original) = original {
                    if *rpc && !*pending_delivery {
                        let error = py
                            .import("omni_flow.control_flow.sdk.transport")
                            .and_then(|module| module.getattr("DeliveryFailed"))
                            .and_then(|class| class.call1((original.to_string(),)))
                            .map(PyErr::from_value)
                            .unwrap_or_else(|error| error);
                        error.set_cause(py, Some(original));
                        return error;
                    }
                    return original;
                }
            }
            let (class, message) = match error {
                Error::Protocol(message) => ("ProtocolInvariantError", message),
                Error::ResourceBusy(message) => {
                    return py
                        .import("omni_flow.control_flow.sdk.backpressure")
                        .and_then(|module| module.getattr("ResourceBusy"))
                        .and_then(|class| class.call1((message,)))
                        .map(PyErr::from_value)
                        .unwrap_or_else(|error| error)
                }
                Error::RpcTimeout(message) if message.contains("cancelled") => {
                    let kwargs = pyo3::types::PyDict::new(py);
                    let _ = kwargs.set_item("pending_delivery", true);
                    return py
                        .import("omni_flow.control_flow.sdk.backpressure")
                        .and_then(|module| module.getattr("CapacityRetryCancelled"))
                        .and_then(|class| class.call((message,), Some(&kwargs)))
                        .map(PyErr::from_value)
                        .unwrap_or_else(|error| error);
                }
                Error::Settled => {
                    return py
                        .import("asyncio")
                        .and_then(|module| module.getattr("CancelledError"))
                        .and_then(|class| class.call0())
                        .map(PyErr::from_value)
                        .unwrap_or_else(|error| error)
                }
                Error::RpcTimeout(message) => return PyTimeoutError::new_err(message),
                Error::Runtime(message) if message == "route resolution owner was cancelled" => {
                    return py
                        .import("asyncio")
                        .and_then(|module| module.getattr("CancelledError"))
                        .and_then(|class| class.call0())
                        .map(|value| PyErr::from_value(value))
                        .unwrap_or_else(|error| error)
                }
                Error::Runtime(message) if message.contains("route installer") => {
                    ("RouteResolutionError", message)
                }
                Error::Runtime(message) if message.contains("no handler") => {
                    ("HandlerNotFound", message)
                }
                Error::Runtime(message)
                    if message.starts_with("late business")
                        || message.contains("terminal or registration") =>
                {
                    ("LateBusinessMessage", message)
                }
                error => ("DeliveryFailed", error.to_string()),
            };
            let module = if class == "ProtocolInvariantError" {
                "omni_flow.control_flow.sdk.protocol"
            } else {
                "omni_flow.control_flow.sdk.transport"
            };
            py.import(module)
                .and_then(|module| module.getattr(class))
                .and_then(|class| class.call1((message,)))
                .map(PyErr::from_value)
                .unwrap_or_else(|error| error)
        })
    }
}
struct Completion {
    worker: Option<crate::support::worker::WorkerWait>,
    result: Mutex<Option<Result<Value>>>,
    ready: Condvar,
}
struct Call {
    state: Arc<Completion>,
    future: omni_native_runtime::bindings::future::external::ExternalFuture<Result<Value>>,
}
// DATA admission may return an opaque native lease owner. Keep that owner out
// of the JSON RPC completion path and hand it directly to the physical reader.
pub(crate) type InboundPermit = Box<dyn crate::transport::registry::AdmissionPermit>;
struct EmptyInboundPermit;
impl crate::transport::registry::AdmissionPermit for EmptyInboundPermit {
    fn commit(&mut self) {}
}
pub(crate) fn admission_permit(value: &Bound<'_, PyAny>) -> PyResult<InboundPermit> {
    if value.is_instance_of::<crate::python_admission::PythonInboundTicket>() {
        value.extract::<PyRef<'_, crate::python_admission::PythonInboundTicket>>()?.take_permit()
    } else {
        // Opaque custom returns never acquire framework resource authority.
        Ok(Box::new(EmptyInboundPermit))
    }
}
struct AdmissionCall {
    future: omni_native_runtime::bindings::future::external::ExternalFuture<Result<InboundPermit>>,
}
impl Future for AdmissionCall {
    type Output = Result<InboundPermit>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.future).poll(cx).map(|result| {
            result.unwrap_or_else(|| Err(Error::Runtime("SDK admission callback discarded".into())))
        })
    }
}
impl Call {
    async fn wait_async(self, timeout: Duration) -> Result<Value> {
        self.wait_async_kind(timeout, true).await
    }
    async fn wait_async_kind(
        mut self,
        timeout: Duration,
        physical_delivery: bool,
    ) -> Result<Value> {
        let (deadline_ready, mut deadline) = promise();
        let _deadline = crate::support::deadline::schedule(timeout, move || {
            deadline_ready.resolve(());
        })?;
        let token = if physical_delivery {
            SDK_CANCEL.with(|slot| slot.borrow().clone())
        } else {
            SDK_CAPACITY_CANCEL
                .with(|slot| slot.borrow().clone())
                .or_else(|| SDK_CANCEL.with(|slot| slot.borrow().clone()))
        };
        let (cancel_ready, mut cancelled) = promise();
        let cancel_ready = Arc::new(Mutex::new(Some(cancel_ready)));
        let _subscription = token.as_ref().map(|token| {
            token.subscribe(Arc::new(move || {
                let ready = cancel_ready.lock().unwrap().take();
                if let Some(ready) = ready {
                    ready.resolve(());
                }
            }))
        });
        std::future::poll_fn(|cx| {
            if let Poll::Ready(result) = Pin::new(&mut self).poll(cx) {
                return Poll::Ready(result);
            }
            if token.is_some() && Pin::new(&mut cancelled).poll(cx).is_ready() {
                return Poll::Ready(Err(if physical_delivery {
                    Error::RpcTimeout(
                        "SDK RPC observer cancelled with unconfirmed physical delivery".into(),
                    )
                } else {
                    Error::Settled
                }));
            }
            if Pin::new(&mut deadline).poll(cx).is_ready() {
                return Poll::Ready(Err(Error::RpcTimeout("SDK RPC attempt timed out".into())));
            }
            Poll::Pending
        })
        .await
    }
    fn wait(&self, timeout: Duration) -> Result<Value> {
        if let Some(worker) = &self.state.worker {
            let cancellation = SDK_CANCEL.with(|slot| slot.borrow().clone());
            let wake = worker.clone();
            let _subscription = cancellation
                .as_ref()
                .map(|token| token.subscribe(Arc::new(move || wake.notify())));
            let done = worker.wait_until(timeout, || {
                self.state.result.lock().unwrap().is_some()
                    || cancellation
                        .as_ref()
                        .is_some_and(CancellationToken::is_cancelled)
            });
            if let Some(result) = self.state.result.lock().unwrap().as_ref() {
                return result.clone();
            }
            return Err(Error::RpcTimeout(
                if done {
                    "SDK RPC observer cancelled with unconfirmed physical delivery"
                } else {
                    "SDK RPC attempt timed out"
                }
                .into(),
            ));
        }
        let start = Instant::now();
        let cancellation = SDK_CANCEL.with(|slot| slot.borrow().clone());
        let state = self.state.clone();
        let _subscription = cancellation.as_ref().map(|token| {
            token.subscribe(Arc::new(move || {
                let _guard = state.result.lock().unwrap();
                state.ready.notify_all();
            }))
        });
        let mut result = self.state.result.lock().unwrap();
        loop {
            if let Some(result) = result.as_ref() {
                return result.clone();
            }
            if cancellation
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
            {
                return Err(Error::RpcTimeout(
                    "SDK RPC observer cancelled with unconfirmed physical delivery".into(),
                ));
            }
            let remaining = timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                return Err(Error::RpcTimeout("SDK RPC attempt timed out".into()));
            }
            let (next, _) = self.state.ready.wait_timeout(result, remaining).unwrap();
            result = next;
        }
    }
}
impl Future for Call {
    type Output = Result<Value>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.future).poll(cx).map(|value| {
            value.unwrap_or_else(|| Err(Error::Runtime("SDK callback discarded".into())))
        })
    }
}
struct CommitState {
    callback: Py<PyAny>,
    rollback: Mutex<Option<Py<PyAny>>>,
}
#[pyclass(module = "omni_flow.control_flow._native")]
struct PythonCommitAction {
    state: Arc<CommitState>,
}
#[pymethods]
impl PythonCommitAction {
    fn commit(&self, py: Python<'_>) -> PyResult<()> {
        let value = self.state.callback.call0(py)?;
        if !value.is_none(py) && !value.bind(py).is_callable() {
            return Err(PyValueError::new_err(
                "on_new must return a rollback callable or None",
            ));
        }
        let old = self.state.rollback.lock().unwrap().replace(value);
        drop(old);
        Ok(())
    }
    fn rollback(&self, py: Python<'_>) -> PyResult<()> {
        let callback = self
            .state
            .rollback
            .lock()
            .unwrap()
            .as_ref()
            .filter(|value| !value.is_none(py))
            .map(|value| value.clone_ref(py));
        if let Some(callback) = callback {
            callback.call0(py)?;
        }
        Ok(())
    }
}
#[pyclass(module = "omni_flow.control_flow._native")]
struct PythonCommitDispatch {
    action: Py<PythonCommitAction>,
}
#[pymethods]
impl PythonCommitDispatch {
    fn __call__(
        &self,
        py: Python<'_>,
        kind: &str,
        _payload: &Bound<'_, PyAny>,
        event_loop: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Ok(py
            .import("omni_flow.control_flow.sdk.transport_zmq")?
            .getattr("_schedule_action")?
            .call1((self.action.clone_ref(py), kind, event_loop))?
            .unbind())
    }
}
struct Driver {
    callback: Py<PyAny>,
    errors: Arc<Errors>,
    readers: crate::transport::pending::PendingReaders,
}
struct ReaderScope {
    event_loop: Arc<Py<PyAny>>,
}
impl crate::transport::network::SdkReaderScope for ReaderScope {
    fn run(&self, operation: Box<dyn FnOnce() -> Result<()> + Send>) -> Result<()> {
        let owner = self.event_loop.clone();
        attached(owner, operation)
    }
    fn scope_future(
        &self,
        operation: crate::transport::network::TransportFuture<'static, ()>,
    ) -> crate::transport::network::TransportFuture<'static, ()> {
        let event_loop = self.event_loop.clone();
        Box::pin(SdkFuture {
            future: operation,
            event_loop,
            cancellation: None,
            retained: SDK_RETAIN.with(|slot| slot.borrow().clone()),
        })
    }
}
impl Driver {
    fn rpc_error(&self, path: &str, error: Error) -> Error {
        match error {
            Error::Sdk {
                key,
                message,
                rpc,
                detail,
                uncertain,
                pending_delivery,
            } => {
                let boot_mismatch = omni_native_runtime::bindings::python::with_python(|py| {
                    let original = detail
                        .downcast_ref::<PyErr>()
                        .map(|error| error.clone_ref(py));
                    original.is_some_and(|error| {
                        py.import("omni_flow.control_flow.sdk.transport")
                            .and_then(|module| module.getattr("BootIdMismatch"))
                            .is_ok_and(|class| error.value(py).is_instance(&class).unwrap_or(false))
                    })
                });
                Error::Sdk {
                    key,
                    message,
                    rpc: rpc
                        || path == crate::transport::network::family_route(MessageFamily::Data)
                            && !boot_mismatch,
                    detail,
                    uncertain,
                    pending_delivery,
                }
            }
            error => error,
        }
    }
    fn call(&self, kind: &str, value: Value, event_loop: Option<&Py<PyAny>>) -> Result<Value> {
        omni_native_runtime::bindings::python::with_python(|py| {
            let raw = sdk_payload(py, kind, &value)?;
            let event_loop = event_loop
                .map(|value| value.clone_ref(py))
                .or_else(|| {
                    SDK_LOOP.with(|slot| slot.borrow().as_ref().map(|value| value.clone_ref(py)))
                })
                .unwrap_or_else(|| py.None());
            let value = self.callback.call1(py, (kind, raw, event_loop))?;
            crate::python_protocol::wire_value(py, value.bind(py))
        })
        .map_err(|error| self.errors.capture(error))
    }
    fn schedule(&self, kind: &str, value: Value, event_loop: Option<&Py<PyAny>>) -> Result<Call> {
        omni_native_runtime::bindings::python::with_python(|py| {
            let raw = sdk_payload(py, kind, &value)?;
            let event_loop = event_loop
                .map(|value| value.clone_ref(py))
                .or_else(|| {
                    SDK_LOOP.with(|slot| slot.borrow().as_ref().map(|value| value.clone_ref(py)))
                })
                .unwrap_or_else(|| py.None());
            let scheduled = self.callback.call1(py, (kind, raw, event_loop))?;
            let state = Arc::new(Completion {
                worker: crate::support::worker::WorkerWait::current(),
                result: Mutex::new(None),
                ready: Condvar::new(),
            });
            let completed = state.clone();
            let errors = self.errors.clone();
            let future = omni_native_runtime::bindings::future::external::observe(py, scheduled,
                move |py, result| result.and_then(|value| {
                    if value.is_none(py) { Ok(Value::Null) }
                    else { crate::python_protocol::wire_value(py, value.bind(py)) }
                }).map_err(|error| errors.capture(error)),
                move |result| {
                    *completed.result.lock().unwrap() = Some(result.clone());
                    completed.ready.notify_all();
                    if let Some(worker) = &completed.worker { worker.notify(); }
                })?;
            Ok(Call { state, future })
        })
        .map_err(|error| self.errors.capture(error))
    }
    fn schedule_admission(&self, value: Value, event_loop: &Py<PyAny>) -> Result<AdmissionCall> {
        omni_native_runtime::bindings::python::with_python(|py| {
            let raw = sdk_payload(py, "admit", &value)?;
            let scheduled = self
                .callback
                .call1(py, ("admit", raw, event_loop.clone_ref(py)))?;
            let errors = self.errors.clone();
            let future = omni_native_runtime::bindings::future::external::observe(py, scheduled,
                move |py, result| result.and_then(|value| admission_permit(value.bind(py)))
                    .map_err(|error| errors.capture(error)), |_| {})?;
            Ok(AdmissionCall { future })
        })
        .map_err(|error| self.errors.capture(error))
    }
}
impl SdkBoundary for Driver {
    fn capacity_delay(&self) -> Result<Duration> {
        let config = self.call("backpressure", Value::Null, None)?;
        let delay = config
            .get("poll_interval_ms")
            .and_then(Value::as_f64)
            .filter(|delay| delay.is_finite() && *delay > 0.0)
            .ok_or_else(|| {
                Error::Protocol("backpressure.poll_interval_ms must be finite and positive".into())
            })?;
        crate::support::deadline::duration_from_seconds(delay / 1000.0)
    }
    fn wait_capacity_async<'a>(
        &'a self,
        request: &'a RequestKey,
        delay: Duration,
    ) -> crate::transport::network::TransportFuture<'a, ()> {
        Box::pin(async move {
            self.schedule(
                "capacity",
                json!({"request":request,"delay":delay.as_secs_f64()}),
                None,
            )?
            .wait_async_kind(Duration::from_secs(86400), false)
            .await
            .map(|_| ())
        })
    }
    fn settle_work_async<'a>(
        &'a self,
        batch: &'a Event,
        origin: &'a Endpoint,
        graph: &'a str,
    ) -> crate::transport::network::TransportFuture<'a, ()> {
        Box::pin(async move {
            self.schedule("settle",json!({"event":crate::protocol::codec::event_to_wire(batch)?,"origin":origin,"graph":graph}),None)?.wait_async(Duration::from_secs(86400)).await.map(|_|())
        })
    }
    fn dispatch_read_async<'a>(
        &'a self,
        delivery: crate::transport::pending::ReaderDelivery,
        operation: crate::transport::network::TransportFuture<'a, ()>,
    ) -> crate::transport::network::TransportFuture<'a, ()> {
        Box::pin(async move {
            let retained = SDK_RETAIN
                .with(|slot| slot.borrow().clone())
                .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
            self.readers
                .run_async(delivery, retained, operation, |error| {
                    self.errors.unconfirmed(error)
                })
                .await
        })
    }
    fn fence_readers_async<'a>(
        &'a self,
        request: &'a RequestKey,
        settle: Box<
            dyn Fn(
                    crate::transport::pending::ReaderDelivery,
                ) -> crate::transport::network::TransportFuture<'a, ()>
                + Send
                + Sync
                + 'a,
        >,
    ) -> crate::transport::network::TransportFuture<'a, ()> {
        Box::pin(async move {
            for (key, reader) in self.readers.request(request) {
                let (result, uncertain) = reader
                    .outcome_future()
                    .await
                    .ok_or_else(|| Error::Runtime("physical DATA reader stopped".into()))?;
                if uncertain {
                    result.as_ref().map_err(Clone::clone)?;
                }
                if result.is_err() && reader.delivery.work.is_some() {
                    let (owner, settled) = reader.claim_settlement();
                    if owner {
                        let result = crate::support::task::catch_result(
                            settle(reader.delivery.clone()),
                            "reader work settlement panicked",
                        )
                        .await;
                        reader.finish_settlement(result);
                    }
                    settled.await.ok_or_else(|| {
                        Error::Runtime("reader work settlement owner stopped".into())
                    })??;
                }
                self.readers.remove(&key, &reader);
            }
            Ok(())
        })
    }

    fn encode(&self, wire: Value) -> Result<Value> {
        self.call("encode", wire, None)
    }
    fn decode(&self, wire: &Value) -> Result<Value> {
        self.call("decode", wire.clone(), None)
    }
    fn request(
        &self,
        endpoint: &Endpoint,
        path: &str,
        wire: Value,
        timeout: Duration,
    ) -> Result<Value> {
        self.schedule(
            "rpc",
            json!({"endpoint":endpoint,"path":path,"wire":wire,"timeout":timeout.as_secs_f64()}),
            None,
        )?
        .wait(timeout)
        .map_err(|error| self.rpc_error(path, error))
    }
    fn request_async<'a>(
        &'a self,
        endpoint: &'a Endpoint,
        path: &'a str,
        wire: Value,
        timeout: Duration,
    ) -> crate::transport::network::TransportFuture<'a, Value> {
        Box::pin(async move {
            self.schedule("rpc",json!({"endpoint":endpoint,"path":path,"wire":wire,"timeout":timeout.as_secs_f64()}),None)?.wait_async(timeout).await.map_err(|error|self.rpc_error(path,error))
        })
    }
    fn policy(&self, node: &str) -> Result<AttemptPolicy> {
        let value = self.call("policy", json!(node), None)?;
        let timeout = value
            .as_f64()
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or_else(|| {
                Error::Protocol("delivery_timeout must be finite and positive".into())
            })?;
        Ok(AttemptPolicy {
            timeout: crate::support::deadline::duration_from_seconds(timeout)?,
            timeout_s: timeout,
        })
    }
    fn control_timeout(&self) -> Result<Duration> {
        let timeout = self
            .call("timeout", Value::Null, None)?
            .as_f64()
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or_else(|| Error::Protocol("send_timeout must be finite and positive".into()))?;
        crate::support::deadline::duration_from_seconds(timeout)
    }
    fn cancelled(&self, request: &RequestKey) -> bool {
        SDK_CANCEL.with(|slot| {
            slot.borrow()
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
        }) || SDK_CAPACITY_CANCEL.with(|slot| {
            slot.borrow()
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
        }) || self
            .call("cancelled", json!(request), None)
            .ok()
            .and_then(|value| value.as_bool())
            .unwrap_or(false)
    }
    fn prepare(&self, event: &Event, remote: bool) -> Result<Event> {
        event_from_wire(
            &self
                .call(
                    "prepare",
                    json!({"event":crate::protocol::codec::event_to_wire(event)?,"remote":remote}),
                    None,
                )
                .map_err(|error| {
                    Error::DeliveryRejected(format!(
                        "resource ownership transfer metadata conversion failed: {}",
                        self.errors.exception(error)
                    ))
                })?,
        )
    }
    fn clock(&self) -> Result<f64> {
        self.call("clock", Value::Null, None)?
            .as_f64()
            .filter(|clock| clock.is_finite())
            .ok_or_else(|| Error::Protocol("transport clock must return a finite number".into()))
    }
    fn wait_capacity(&self, request: &RequestKey, delay: Duration) -> Result<()> {
        self.schedule(
            "capacity",
            json!({"request":request,"delay":delay.as_secs_f64()}),
            None,
        )?
        .wait(Duration::from_secs(86400))
        .map(|_| ())
    }
    fn reader_scope(&self) -> Option<Arc<dyn crate::transport::network::SdkReaderScope>> {
        SDK_LOOP.with(|owner| owner.borrow().as_ref().map(|owner| {
            Arc::new(ReaderScope { event_loop: owner.clone() })
                as Arc<dyn crate::transport::network::SdkReaderScope>
        }))
    }
    fn validate_pending(&self, delivery: &crate::transport::pending::ReaderDelivery) -> Result<()> {
        self.readers.validate(delivery)
    }
    fn dispatch_read(
        &self,
        delivery: crate::transport::pending::ReaderDelivery,
        operation: Box<dyn FnOnce() -> Result<()> + Send + '_>,
    ) -> Result<()> {
        let retained = SDK_RETAIN
            .with(|slot| slot.borrow().clone())
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        self.readers
            .run(delivery, retained, operation, |error| {
                self.errors.unconfirmed(error)
            })
    }
    fn completed_read(&self, event: &Event) {
        self.readers.completed(event);
    }
    fn retain_read(&self, event: &Event) {
        self.readers.retain(event);
    }
    fn fence_readers(
        &self,
        request: &RequestKey,
        settle: &mut dyn FnMut(&crate::transport::pending::ReaderDelivery) -> Result<()>,
    ) -> Result<()> {
        for (key, reader) in self.readers.request(request) {
            let (result, uncertain) = reader.wait();
            if uncertain {
                return result;
            }
            if result.is_err() && reader.delivery.work.is_some() {
                let (owner, settled) = reader.claim_settlement();
                if owner {
                    reader.finish_settlement(settle(&reader.delivery));
                }
                settled.blocking_wait().ok_or_else(|| {
                    Error::Runtime("reader work settlement owner stopped".into())
                })??;
            }
            self.readers.remove(&key, &reader);
        }
        Ok(())
    }
    fn settle_work(&self, batch: &Event, origin: &Endpoint, graph: &str) -> Result<()> {
        self.schedule("settle",json!({"event":crate::protocol::codec::event_to_wire(batch)?,"origin":origin,"graph":graph}),None)?.wait(Duration::from_secs(86400)).map(|_|())
    }
}

#[pyclass(
    name = "CanonicalRouteCache",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonCanonicalRouteCache {
    cache: CanonicalRouteCache,
    driver: Arc<Driver>,
}
fn route_ordinal(ordinal: &Bound<'_, PyAny>) -> PyResult<crate::protocol::Index> {
    // Keep the ordinary scalar path inline, while preserving larger Python
    // integers in the same native index representation used by event paths.
    if let Ok(value) = ordinal.extract::<u64>() {
        return Ok(value.into());
    }
    if !ordinal.is_instance_of::<pyo3::types::PyInt>() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "ordinal must be an integer",
        ));
    }
    ordinal
        .str()?
        .to_str()?
        .parse()
        .map_err(|_| PyValueError::new_err("ordinal must be non-negative"))
}
#[pymethods]
impl PythonCanonicalRouteCache {
    #[new]
    fn new(callback: Py<PyAny>) -> Self {
        Self {
            cache: CanonicalRouteCache::new(),
            driver: Arc::new(Driver {
                callback,
                errors: Arc::new(Errors::default()),
                readers: Default::default(),
            }),
        }
    }
    fn resolve(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        node: String,
        ordinal: &Bound<'_, PyAny>,
        event_loop: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let request: RequestKey = request.request.clone();
        let ordinal = route_ordinal(ordinal)?;
        let cache = self.cache.clone();
        let driver = self.driver.clone();
        let errors = driver.errors.clone();
        future_to_python_with_error(
            py,
            async move {
                let call_driver = driver.clone();
                let endpoint = cache
                    .resolve(
                        request.clone(),
                        node.clone(),
                        ordinal.clone(),
                        move || async move {
                            let value = call_driver
                                .schedule(
                                    "resolve",
                                    json!({"request":request,"node":node,"ordinal":ordinal}),
                                    Some(&event_loop),
                                )?
                                .await?;
                            if value.get("cancelled").is_some_and(|value| value == true) {
                                return Err(Error::Runtime(
                                    "route installer request is already cancelled".into(),
                                ));
                            }
                            serde_json::from_value(value["endpoint"].clone()).map_err(|_| {
                                Error::Runtime(
                                    "route installer returned no endpoint or an invalid endpoint"
                                        .into(),
                                )
                            })
                        },
                    )
                    .await?;
                Ok(json!(endpoint))
            },
            move |error| errors.exception(error),
        )
    }
    fn peek(
        &self,
        request: &PythonRequestKey,
        node: &str,
        ordinal: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let request = request.request.clone();
        let ordinal = route_ordinal(ordinal)?;
        self.cache
            .peek(&request, node, &ordinal)
            .map(|value| object(&value))
            .transpose()
    }
    fn cleanup_request(&self, request: &PythonRequestKey) -> PyResult<usize> {
        Ok(self.cache.cleanup_request(&request.request.clone()))
    }
    fn routes(&self) -> PyResult<Py<PyAny>> {
        object(&self.cache.routes())
    }
    fn pending(&self) -> PyResult<Py<PyAny>> {
        object(&self.cache.pending())
    }
}

#[pyclass(
    name = "PublicTransport",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonPublicTransport {
    pub(crate) network: Arc<NativeTransport>,
    pub(crate) payload_store: Mutex<Option<Arc<crate::python_payload::PayloadObjectStore>>>,
    driver: Arc<Driver>,
    inflight: crate::transport::inflight::InflightLedger,
    external: Mutex<HashMap<crate::transport::DeliveryKey, (Py<PyAny>, Py<PyAny>)>>,
}

pub(crate) struct PublicEngineTransport {
    native: Arc<crate::transport::engine_adapter::EngineTransport>,
    event_loop: Arc<Py<PyAny>>,
    registered_sdk: AtomicBool,
    driver: Arc<Driver>,
}
impl PublicEngineTransport {
    pub(crate) fn set_registration_hook(
        &self,
        engine: crate::execution::WeakControlFlowEngine,
        callback: Py<PyAny>,
    ) {
        crate::python_registered_handlers::install(&self.native, engine, callback);
        self.registered_sdk.store(true, Ordering::Release);
    }
    pub(crate) fn attach(self: &Arc<Self>, engine: &crate::execution::ControlFlowEngine) {
        self.native.attach(engine);
    }

    /// Framework IO and actual SDK overrides share the physical completion
    /// contract. No blocking callback worker is needed to observe either one.
    fn publish_event(&self, event: Event, method: &'static str, target: &'static str)
        -> crate::execution::registry::ForwardFuture {
        let network = self.native.network.clone();
        let driver = self.driver.clone();
        Box::pin(SdkFuture {
            event_loop: self.event_loop.clone(),
            cancellation: None,
            retained: None,
            future: Box::pin(async move {
                if driver.call("engine_override", json!(method), None)? == Value::Bool(true) {
                    let graph = network.handlers.retained_graph_id(event.request());
                    driver.schedule("engine_event", json!({"method":method,
                        "event":crate::protocol::codec::event_to_wire(&event)?,
                        "target_node":target,"work_id":null,"graph_id":graph}), None)?
                        .wait_async(Duration::from_secs(86400)).await?;
                    Ok(())
                } else {
                    let endpoint = network.result_owner(event.request())?;
                    network.send_async(&event, target, &endpoint, None).await
                }
            }),
        })
    }
    fn scoped<T>(&self, operation: impl FnOnce() -> T) -> T {
        let owner = self.event_loop.clone();
        attached(owner, operation)
    }
}
impl PythonPublicTransport {
    pub(crate) fn engine_adapter(
        &self,
        graph: String,
        plan: &crate::graph::CompiledGraph,
        role: &str,
        event_loop: Py<PyAny>,
    ) -> Arc<PublicEngineTransport> {
        Arc::new(PublicEngineTransport {
            native: crate::transport::engine_adapter::EngineTransport::new(
                self.network.clone(),
                graph,
                plan,
                role,
            ),
            event_loop: Arc::new(event_loop),
            registered_sdk: AtomicBool::new(false),
            driver: self.driver.clone(),
        })
    }
}
impl crate::execution::ExecutionTransport for PublicEngineTransport {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        // The default currently enters Driver for override detection, route
        // resolution and SDK network boundaries. A Rust adapter is not proof
        // of a native request path, even when no business method is overridden.
        omni_native_runtime::service_abi::ExecutionContract::PYTHON_RUNTIME
    }
    fn context_registration(self: Arc<Self>, graph: String) -> crate::execution::engine::ContextInitialization {
        use crate::execution::engine::ContextInitialization;
        // Preserve the native adapter's immutable hook snapshot and executor
        // classification. The loop scope only borrows an already-owned Arc.
        match self.native.clone().context_registration(graph) {
            ContextInitialization::Native(operation) => ContextInitialization::Native(
                Arc::new(move |context| self.scoped(|| operation(context)))),
            ContextInitialization::Worker(operation) => ContextInitialization::Worker(
                Arc::new(move |context| self.scoped(|| operation(context)))),
        }
    }
    fn begin_remote_retirement(
        &self,
        request: &RequestKey,
    ) -> Result<Option<crate::transport::lifecycle::RetirementLease>> {
        self.native.begin_remote_retirement(request)
    }
    fn abort_remote_retirement(
        &self,
        request: &RequestKey,
        lease: Option<&crate::transport::lifecycle::RetirementLease>,
    ) {
        self.native.abort_remote_retirement(request, lease);
    }
    fn finish_remote_retirement(
        &self,
        request: &RequestKey,
        lease: Option<&crate::transport::lifecycle::RetirementLease>,
    ) -> Result<()> {
        self.native.finish_remote_retirement(request, lease)
    }
    fn register_origin(
        &self,
        context: &Arc<crate::execution::GraphCallContext>,
        graph: &str,
    ) -> Result<()> {
        self.scoped(|| ExecutionTransport::register_origin(self.native.as_ref(), context, graph))
    }
    fn register_remote(
        &self,
        context: &Arc<crate::execution::GraphCallContext>,
        graph: &str,
    ) -> Result<()> {
        self.scoped(|| self.native.register_remote(context, graph))
    }

    fn start_destination(self: Arc<Self>, request: RequestKey, target: String)
        -> crate::transport::network::TransportFuture<'static, String> {
        Box::pin(SdkFuture {
            event_loop: self.event_loop.clone(),
            cancellation: None,
            retained: None,
            future: self.native.clone().start_destination(request, target),
        })
    }

    fn start_destinations(self: Arc<Self>, event:Event, target:String)
        -> crate::transport::network::TransportFuture<'static,Vec<String>> {
        Box::pin(SdkFuture {event_loop:self.event_loop.clone(),cancellation:None,retained:None,
            future:self.native.clone().start_destinations(event,target)})
    }

    fn requires_destination_selection(&self,target:&str)->bool {self.native.requires_destination_selection(target)}

    fn start_route_metadata(self:Arc<Self>,event:Event,target:String)
        -> crate::transport::network::TransportFuture<'static,Event> {
        self.native.clone().start_route_metadata(event,target)
    }

    fn start_delivery(
        self: Arc<Self>,
        event: Event,
        target: String,
        work: Option<String>,
        context: Arc<crate::execution::GraphCallContext>,
    ) -> crate::execution::registry::ForwardFuture {
        let network = self.native.network.clone();
        let owner = self.event_loop.clone();
        let cancellation = context.cancellation_token();
        Box::pin(SdkFuture {
            event_loop: owner,
            cancellation: None,
            retained: None,
            future: Box::pin(CapacityFuture {
                token: cancellation,
                future: Box::pin(async move {
                    if let Some(work) = work {
                        let endpoint = crate::transport::network::NativeTransport::prepared_endpoint(&work)?;
                        network
                            .send_async(&event, &target, &endpoint, Some(&work))
                            .await
                    } else {
                        network
                            .deliver_local_registered_async(event, &target, &context)
                            .await
                    }
                }),
            }),
        })
    }


    fn start_publish_result(
        self: Arc<Self>,
        event: crate::protocol::ResultEnvelope,
    ) -> crate::execution::registry::ForwardFuture {
        self.publish_event(Event::ResultEnvelope(event), "send_result", "__result_owner__")
    }
    fn start_publish_work(self: Arc<Self>, event: crate::protocol::WorkBatch)
        -> crate::execution::registry::ForwardFuture {
        self.publish_event(Event::WorkBatch(event), "send_work", "__work_owner__")
    }

    fn start_flush(self: Arc<Self>, request: RequestKey) -> crate::execution::registry::ForwardFuture {
        self.native.clone().start_flush(request)
    }
    fn start_flush_remote_retirement(self: Arc<Self>, request: RequestKey) -> crate::execution::registry::ForwardFuture {
        self.native.clone().start_flush_remote_retirement(request)
    }



    fn start_fence(
        self: Arc<Self>,
        request: RequestKey,
        status: TerminalStatus,
        reason: String,
    ) -> crate::execution::registry::ForwardFuture {
        let operation = self.native.clone().start_fence(request, status, reason);
        let event_loop = self.event_loop.clone();
        Box::pin(SdkFuture {
            event_loop,
            cancellation: None,
            retained: None,
            future: operation,
        })
    }
    fn start_begin_closing(self: Arc<Self>, request: RequestKey, status: TerminalStatus)
        -> crate::execution::registry::ForwardFuture {
        self.native.clone().start_begin_closing(request, status)
    }

    fn start_mark_terminal(self: Arc<Self>, request: RequestKey, status: TerminalStatus)
        -> crate::execution::registry::ForwardFuture {
        // Remote physical retirement can invoke the SDK transport's RPC
        // callback. Retain its original loop on every poll, just as delivery
        // and cancellation do; a Rust executor thread is not the SDK owner.
        Box::pin(SdkFuture {
            event_loop: self.event_loop.clone(),
            cancellation: None,
            retained: None,
            future: self.native.clone().start_mark_terminal(request, status),
        })
    }

    fn publish_terminal_status(&self, request: &RequestKey, status: TerminalStatus) -> Result<()> {
        self.scoped(|| self.native.publish_terminal_status(request, status))
    }
    fn discard_request_handlers(&self, request: &RequestKey) -> Result<()> {
        self.scoped(|| self.native.discard_request_handlers(request))
    }
    fn cleanup_request(&self, request: &RequestKey) -> Result<()> {
        self.scoped(|| self.native.cleanup_request(request))
    }
    fn abort_registration(&self, context: &Arc<crate::execution::GraphCallContext>) -> Result<()> {
        self.scoped(|| self.native.abort_registration(context))
    }
}
#[pymethods]
impl PythonPublicTransport {
    #[new]
    #[pyo3(signature=(endpoint,callback,bootstrap_timeout=60.0,registry_config=None))]
    fn new(
        py: Python<'_>,
        endpoint: &Bound<'_, PyAny>,
        callback: Py<PyAny>,
        bootstrap_timeout: f64,
        registry_config: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if !bootstrap_timeout.is_finite() || bootstrap_timeout <= 0.0 {
            return Err(PyValueError::new_err(
                "bootstrap_timeout_s must be positive",
            ));
        }
        let config: Value = registry_config
            .map(parse)
            .transpose()?
            .unwrap_or_else(|| json!({}));
        let ttl = crate::transport::registry::public_config(&config)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let endpoint = parse(endpoint)?;
        let driver = Arc::new(Driver {
            callback,
            errors: Arc::new(Errors::default()),
            readers: Default::default(),
        });
        py.without_gil(|| {
            let handlers = Arc::new(
                HandlerRegistry::new(ttl)
                    .map_err(|error| driver.errors.exception(error))?,
            );
            let network = Arc::new(
                NativeTransport::new_async(
                    endpoint,
                    handlers,
                    {
                        let driver = driver.clone();
                        Arc::new(move |request, node| {
                            // Schedule under the caller's SDK loop context;
                            // physical completion is observed without a worker.
                            let call = driver.schedule("resolve", json!({"request":request,"node":node}), None);
                            Box::pin(async move {
                                let value = call?.wait_async(Duration::from_secs(86400)).await?;
                                serde_json::from_value(value).map_err(|error| {
                                    Error::Protocol(format!("invalid SDK route endpoint: {error}"))
                                })
                            })
                        })
                    },
                    Duration::from_secs(60),
                )
                .map_err(|error| driver.errors.exception(error))?,
            );
            network.set_sdk_boundary(driver.clone()).map_err(|error|driver.errors.exception(error))?;
            Ok(Self {
                network,
                payload_store: Mutex::new(None),
                driver: driver.clone(),
                inflight: Default::default(),
                external: Mutex::new(HashMap::new()),
            })
        })
    }
    #[pyo3(signature=(request,graph,generation=None))]
    fn bind_graph(
        &self,
        request: &PythonRequestKey,
        graph: &str,
        generation: Option<u64>,
    ) -> PyResult<u64> {
        self.network
            .handlers
            .bind_graph(&request.request.clone(), graph, generation)
            .map_err(|error| self.driver.errors.exception(error))
    }
    #[pyo3(signature=(request,generation=None,lease_id=None))]
    fn retire_registry(
        &self,
        request: &PythonRequestKey,
        generation: Option<u64>,
        lease_id: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let request: RequestKey = request.request.clone();
        let lease = generation.zip(lease_id).map(|(generation, lease_id)| {
            crate::transport::lifecycle::RetirementLease {
                request: request.clone(),
                generation,
                lease_id,
            }
        });
        let result = self
            .network
            .handlers
            .retire_request_cas(&request, lease.as_ref())
            .map_err(|error| self.driver.errors.exception(error))?;
        object(
            &json!({"accepted":result.accepted,"generation":result.generation,"handlers_removed":result.handlers_removed}),
        )
    }
    #[pyo3(signature=(request,graph,generation,lease_generation=None,lease_id=None))]
    fn rollback_registration(
        &self,
        request: &PythonRequestKey,
        graph: &str,
        generation: u64,
        lease_generation: Option<u64>,
        lease_id: Option<u64>,
    ) -> PyResult<bool> {
        let request: RequestKey = request.request.clone();
        let lease = lease_generation
            .zip(lease_id)
            .map(
                |(generation, lease_id)| crate::transport::lifecycle::RetirementLease {
                    request: request.clone(),
                    generation,
                    lease_id,
                },
            );
        Ok(self
            .network
            .handlers
            .rollback_registration(&request, graph, generation, lease.as_ref()))
    }
    fn clock_value(&self, value: f64) -> PyResult<()> {
        self.network
            .handlers
            .set_clock_value(value)
            .map_err(|error| self.driver.errors.exception(error))?;
        self.network.handlers.prune();
        Ok(())
    }
    fn retained_graph_id(&self, request: &PythonRequestKey) -> PyResult<Option<String>> {
        Ok(self
            .network
            .handlers
            .retained_graph_id(&request.request.clone()))
    }
    fn shared_retirement(
        &self,
        request: &PythonRequestKey,
        generation: u64,
        lease_id: u64,
    ) -> PyResult<()> {
        let request = request.request.clone();
        self.network.handlers.complete_shared_retirement(
            &request,
            &crate::transport::lifecycle::RetirementLease {
                request: request.clone(),
                generation,
                lease_id,
            },
        );
        Ok(())
    }
    #[pyo3(signature=(event,node,graph,work,event_loop,on_new=None))]
    fn dispatch_event(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        node: String,
        graph: String,
        work: Option<String>,
        event_loop: Py<PyAny>,
        on_new: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let event =
            event_from_wire(&parse(event)?).map_err(|error| self.driver.errors.exception(error))?;
        let handlers = self.network.handlers.clone();
        let local_owner = local_owner_identity(py)?;
        let on_new: Option<crate::transport::registry::OnNew> = on_new
            .map(|callback| -> PyResult<_> {
                let state = Arc::new(CommitState {
                    callback,
                    rollback: Mutex::new(None),
                });
                let action = Py::new(
                    py,
                    PythonCommitAction {
                        state: state.clone(),
                    },
                )?;
                let driver = Arc::new(Driver {
                    callback: Py::new(py, PythonCommitDispatch { action })?.into_any(),
                    errors: self.driver.errors.clone(),
                    readers: Default::default(),
                });
                Ok(Arc::new(move || {
                    driver
                        .schedule("commit", Value::Null, None)?
                        .wait(Duration::from_secs(86400))?;
                    let rollback = omni_native_runtime::bindings::python::with_python(|py| {
                        state
                            .rollback
                            .lock()
                            .unwrap()
                            .as_ref()
                            .is_some_and(|value| !value.is_none(py))
                    });
                    Ok(if rollback {
                        let driver = driver.clone();
                        Some(Arc::new(move || {
                            driver
                                .schedule("rollback", Value::Null, None)?
                                .wait(Duration::from_secs(86400))
                                .map(|_| ())
                        })
                            as crate::transport::registry::Rollback)
                    } else {
                        None
                    })
                }) as crate::transport::registry::OnNew)
            })
            .transpose()?;
        let (ready, future) = promise();
        crate::support::task::Task::spawn_background(async move {
            let result = SdkFuture {
                event_loop: Arc::new(event_loop),
                cancellation: None,
                retained: None,
                future: Box::pin(async move {
                    handlers
                        .dispatch_scoped_async(
                            &event,
                            &node,
                            &graph,
                            work.as_deref(),
                            on_new,
                            local_owner,
                        )
                        .await
                        .map(|result| match result {
                            crate::transport::registry::DispatchResult::Accepted(value) => {
                                json!({"discarded":false,"value":value})
                            }
                            crate::transport::registry::DispatchResult::DiscardedWork => {
                                json!({"discarded":true})
                            }
                        })
                }),
            }
            .await;
            ready.resolve(result);
        });
        let errors = self.driver.errors.clone();
        future_to_python_with_error(
            py,
            async move {
                future
                    .await
                    .ok_or_else(|| Error::Runtime("SDK dispatch owner stopped".into()))?
            },
            move |error| errors.exception(error),
        )
    }
    fn bind_result_owner(
        &self,
        request: &PythonRequestKey,
        owner: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let request = request.request.clone();
        self.network
            .bind_result_owner(&request, parse(owner)?)
            .map_err(|error| self.driver.errors.exception(error))
    }
    fn graph_id(&self, request: &PythonRequestKey) -> PyResult<Option<String>> {
        Ok(self.network.handlers.graph_id(&request.request.clone()))
    }
    #[pyo3(signature=(request,node,families,callback,event_loop,generation=None,begin=false,end=false,materialize=false,owner_identity=0,native_handlers=None))]
    fn register(
        &self,
        request: &PythonRequestKey,
        node: &str,
        families: Vec<String>,
        callback: Py<PyAny>,
        event_loop: Py<PyAny>,
        generation: Option<u64>,
        begin: bool,
        end: bool,
        materialize: bool,
        owner_identity: u64,
        native_handlers: Option<PyRef<crate::python_registered_handlers::NativeRegisteredHandlers>>,
    ) -> PyResult<()> {
        let request = request.request.clone();
        let callback = Arc::new(Driver {
            callback,
            errors: self.driver.errors.clone(),
            readers: self.driver.readers.clone(),
        });
        let event_loop = Arc::new(event_loop);
        let mut handlers = HandlerSet {
            owner_identity,
            requires_work: owner_identity != 0,
            ..Default::default()
        };
        if begin {
            let driver = callback.clone();
            let owner = event_loop.clone();
            handlers.async_delivery_begin = Some(Arc::new(move |event, work| {
                let driver = driver.clone();
                let owner = owner.clone();
                Box::pin(async move {
                    driver.schedule("begin",json!({"event":crate::protocol::codec::event_to_wire(&event)?,"work_id":work}),Some(&owner))?.await.map(|_|())
                })
            }));
        }
        if end {
            let driver = callback.clone();
            let owner = event_loop.clone();
            handlers.async_delivery_end = Some(Arc::new(move |event, work| {
                let driver = driver.clone();
                let owner = owner.clone();
                Box::pin(async move {
                    driver.schedule("end",json!({"event":crate::protocol::codec::event_to_wire(&event)?,"work_id":work}),Some(&owner))?.await.map(|_|())
                })
            }));
        }
        if materialize {
            let driver = callback.clone();
            let owner = event_loop.clone();
            handlers.async_materialize = Some(Arc::new(move |event| {
                let driver = driver.clone();
                let owner = owner.clone();
                Box::pin(async move {
                    if driver.call("materializer_enabled", Value::Null, Some(&owner))?
                        == Value::Bool(false)
                    {
                        return Ok(event);
                    }
                    event_from_wire(
                        &driver
                            .schedule(
                                "materialize",
                                crate::protocol::codec::event_to_wire(&event)?,
                                Some(&owner),
                            )?
                            .await?,
                    )
                })
            }));
        }
        for family in families {
            let family: MessageFamily = serde_json::from_value(json!(family))
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            let driver = callback.clone();
            let owner = event_loop.clone();
            handlers.async_handlers.insert(family,Arc::new(move|event,work|{let driver=driver.clone();let owner=owner.clone();Box::pin(async move{driver.schedule("handler",json!({"event":crate::protocol::codec::event_to_wire(&event)?,"work_id":work}),Some(&owner))?.await})}));
        }
        if let Some(native) = native_handlers {
            crate::python_registered_handlers::decorate(&mut handlers, &native)
                .map_err(|error| self.driver.errors.exception(error))?;
        }
        self.network
            .handlers
            .register(&request, node, handlers, generation)
            .map_err(|error| self.driver.errors.exception(error))
    }
    fn set_admission(&self, callback: Py<PyAny>, event_loop: Py<PyAny>) {
        let driver = Arc::new(Driver {
            callback,
            errors: self.driver.errors.clone(),
            readers: self.driver.readers.clone(),
        });
        let owner = Arc::new(event_loop);
        self.network
            .handlers
            .set_admission_async(Arc::new(move |request, node, graph| {
                let driver = driver.clone();
                let owner = owner.clone();
                Box::pin(async move {
                    driver
                        .schedule_admission(
                            json!({"request":request,"node":node,"graph":graph}),
                            &owner,
                        )?
                        .await
                })
            }));
    }
    fn set_bootstrap(&self, callback: Py<PyAny>, timeout: f64) -> PyResult<()> {
        let timeout = crate::support::deadline::duration_from_seconds(timeout)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let driver = Arc::new(Driver {
            callback,
            errors: self.driver.errors.clone(),
            readers: self.driver.readers.clone(),
        });
        let network = Arc::downgrade(&self.network);
        self.network.handlers.set_bootstrap_async(Arc::new(
            move |registry, request, node, graph, generation| {
                let driver = driver.clone();
                let network = network.clone();
                let token = registry
                    .bootstrap_cancellation(&request)
                    .unwrap_or_default();
                let owner = SDK_LOOP.with(|slot| slot.borrow().clone())
                    .unwrap_or_else(|| omni_native_runtime::bindings::python::with_python(|py| Arc::new(py.None())));
                Box::pin(SdkFuture {
                    event_loop: owner,
                    cancellation: Some(token),
                    retained: None,
                    future: Box::pin(async move {
                        let origin = network
                            .upgrade()
                            .and_then(|network| network.result_owner(&request).ok());
                        driver
                            .schedule(
                                "bootstrap",
                                json!({
                                    "request": request,
                                    "node": node,
                                    "graph": graph,
                                    "generation": generation,
                                    "origin": origin,
                                }),
                                None,
                            )?
                            .wait_async(timeout)
                            .await
                            .map(|_| ())
                    }),
                })
            },
        ));
        Ok(())
    }
    fn unregister(&self, request: &PythonRequestKey, node: &str) -> PyResult<()> {
        self.network
            .handlers
            .unregister(&request.request.clone(), node);
        Ok(())
    }
    #[pyo3(signature=(request,node,family=None))]
    fn has_handler(
        &self,
        request: &PythonRequestKey,
        node: &str,
        family: Option<String>,
    ) -> PyResult<bool> {
        let family = family
            .map(|family| {
                serde_json::from_value(json!(family))
                    .map_err(|error| PyValueError::new_err(error.to_string()))
            })
            .transpose()?;
        Ok(self
            .network
            .handlers
            .has_handler(&request.request.clone(), node, family))
    }
    fn begin_closing(&self, request: &PythonRequestKey) -> PyResult<()> {
        self.network
            .handlers
            .begin_closing(&request.request.clone())
            .map_err(|error| self.driver.errors.exception(error))
    }
    fn mark_terminal_status(&self, request: &PythonRequestKey, status: &str) -> PyResult<()> {
        let status: TerminalStatus = serde_json::from_value(Value::String(status.to_owned()))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        self.network
            .handlers
            .mark_terminal_status(&request.request.clone(), status)
            .map_err(|error| self.driver.errors.exception(error))
    }
    #[pyo3(signature=(request,status=None))]
    fn mark_terminal(&self, request: &PythonRequestKey, status: Option<String>) -> PyResult<()> {
        let status = status
            .map(|status| {
                serde_json::from_value(Value::String(status.to_owned()))
                    .map_err(|error| PyValueError::new_err(error.to_string()))
            })
            .transpose()?;
        self.network
            .handlers
            .mark_terminal(&request.request.clone(), status)
            .map_err(|error| self.driver.errors.exception(error))
    }
    fn begin_retiring(&self, request: &PythonRequestKey) -> PyResult<(u64, u64)> {
        let lease = self
            .network
            .handlers
            .begin_retiring(&request.request.clone())
            .map_err(|error| self.driver.errors.exception(error))?;
        Ok((lease.generation, lease.lease_id))
    }
    fn cancel_retiring(
        &self,
        request: &PythonRequestKey,
        generation: u64,
        lease_id: u64,
    ) -> PyResult<bool> {
        let request = request.request.clone();
        Ok(self.network.handlers.cancel_retiring(
            &request,
            &crate::transport::lifecycle::RetirementLease {
                request: request.clone(),
                generation,
                lease_id,
            },
        ))
    }
    fn wake(&self) {
        self.network.wake_capacity_waiters();
        self.network.handlers.wake_capacity();
    }
    fn capacity_waiter_count(&self) -> usize {
        self.network.capacity_waiter_count() + self.network.handlers.capacity_waiter_count()
    }
    #[getter]
    fn data_frames_sent(&self) -> u64 {
        self.network.data_frames_sent()
    }
    #[pyo3(signature=(path,wire,event_loop,route_reply=true))]
    fn receive(
        &self,
        py: Python<'_>,
        path: String,
        wire: &Bound<'_, PyAny>,
        event_loop: Py<PyAny>,
        route_reply: bool,
    ) -> PyResult<Py<PyAny>> {
        let wire: Value = parse(wire)?;
        let network = self.network.clone();
        let (ready, future) = promise();
        // Preserve arrival order through the first asynchronous admission
        // poll. Registry yields before any synchronous materializer/handler.
        // Synchronous bootstrap paths retain their background worker boundary.
        let eager = wire.get("family").and_then(Value::as_str) == Some("data")
            && wire
                .get("body")
                .and_then(|body| body.get("request"))
                .and_then(|request| serde_json::from_value::<RequestKey>(request.clone()).ok())
                .zip(wire.get("target_node").and_then(Value::as_str))
                .is_some_and(|(request, node)| {
                    if network
                        .handlers
                        .has_handler(&request, node, Some(MessageFamily::Data))
                    {
                        network.handlers.has_async_admission()
                    } else {
                        network.handlers.has_async_bootstrap()
                    }
                });
        let retained = Arc::new(AtomicBool::new(false));
        let operation = SdkFuture {
            future: Box::pin(async move { network.receive_async(&path, &wire, route_reply).await }),
            event_loop: Arc::new(event_loop),
            cancellation: None,
            retained: Some(retained.clone()),
        };
        let run = async move {
            ready.resolve(operation.await);
        };
        py.without_gil(|| {
            if eager {
                crate::support::task::Task::spawn(run)
            } else {
                crate::support::task::Task::spawn_background(run)
            }
        });
        let errors = self.driver.errors.clone();
        future_to_python_with_error(py, ObservedReceive { future, retained }, move |error| {
            errors.exception(error)
        })
    }
    fn receive_sync(
        &self,
        py: Python<'_>,
        path: &str,
        wire: &Bound<'_, PyAny>,
        event_loop: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let wire: Value = parse(wire)?;
        let response = py
            .without_gil(|| attached(Arc::new(event_loop), || self.network.receive(path, &wire)))
            .map_err(|error| self.driver.errors.exception(error))?;
        object(&response)
    }
    fn retries_aborted(&self, request: &PythonRequestKey) -> PyResult<bool> {
        Ok(self
            .network
            .handlers
            .retries_aborted(&request.request.clone()))
    }
    fn is_terminal(&self, request: &PythonRequestKey) -> PyResult<bool> {
        Ok(self.network.handlers.is_terminal(&request.request.clone()))
    }
    #[pyo3(signature=(event,target,endpoint,graph,work,event_loop))]
    fn send(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        target: String,
        endpoint: &Bound<'_, PyAny>,
        graph: Option<String>,
        work: Option<String>,
        event_loop: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let event =
            event_from_wire(&parse(event)?).map_err(|error| self.driver.errors.exception(error))?;
        let endpoint = parse(endpoint)?;
        let graph = graph
            .or_else(|| self.network.handlers.graph_id(event.request()))
            .ok_or_else(|| PyValueError::new_err("outbound delivery requires graph_id"))?;
        let origin = self
            .network
            .result_owner(event.request())
            .unwrap_or_else(|_| self.network.local_endpoint.clone());
        self.network
            .bind_request(event.request(), &graph, origin)
            .map_err(|error| self.driver.errors.exception(error))?;
        let network = self.network.clone();
        let cancellation = CancellationToken::default();
        let (ready, future) = promise();
        let operation = SdkFuture {
            future: Box::pin(async move {
                network
                    .send_async(&event, &target, &endpoint, work.as_deref())
                    .await
                    .map(|_| Value::Null)
            }),
            event_loop: Arc::new(event_loop),
            cancellation: Some(cancellation.clone()),
            retained: None,
        };
        crate::support::task::Task::spawn_background(async move {
            ready.resolve(operation.await);
        });
        let errors = self.driver.errors.clone();
        future_to_python_with_error(
            py,
            ObservedSend {
                future,
                cancellation,
            },
            move |error| errors.exception(error),
        )
    }
    fn begin_inflight(&self, request: &PythonRequestKey) -> PyResult<PythonInflightOwner> {
        let request = request.request.clone();
        self.inflight.begin(&request);
        Ok(PythonInflightOwner {
            ledger: self.inflight.clone(),
            request: Some(request),
        })
    }
    fn result_owner(&self, request: &PythonRequestKey) -> PyResult<Option<Py<PyAny>>> {
        self.network
            .result_owner(&request.request)
            .ok()
            .map(|owner| object(&owner))
            .transpose()
    }
    fn bindings(&self) -> PyResult<Py<PyAny>> {
        object(&self.network.live_bindings())
    }
    fn origin_rows(&self) -> PyResult<Py<PyAny>> {
        object(&self.network.live_result_owners())
    }
    fn pending_count(&self) -> usize {
        self.driver.readers.len()
    }
    fn pending_rows(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, Py<PyAny>)>> {
        self.driver
            .readers
            .rows()
            .into_iter()
            .map(|(key, reader)| {
                let future = reader.future();
                let errors = self.driver.errors.clone();
                let future = future_to_python_with_error(
                    py,
                    async move {
                        future.await.unwrap_or_else(|| {
                            Err(Error::Runtime("physical DATA reader disappeared".into()))
                        })?;
                        Ok(Value::Null)
                    },
                    move |error| errors.exception(error),
                )?;
                Ok((
                    sdk_payload(py, "pending", &json!({"request":key.request,"message_id":key.message_id,"family":key.family}))?,
                    future,
                ))
            })
            .collect()
    }
    fn pending_external(&self, py: Python<'_>) -> Vec<(Py<PyAny>, Py<PyAny>)> {
        self.external
            .lock()
            .unwrap()
            .values()
            .map(|(key, value)| (key.clone_ref(py), value.clone_ref(py)))
            .collect()
    }
    fn pending_insert(
        &self,
        request: &PythonRequestKey,
        family: &str,
        message_id: String,
        key: Py<PyAny>,
        value: Py<PyAny>,
    ) -> PyResult<()> {
        let family: MessageFamily = serde_json::from_value(json!(family))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let key_id = crate::transport::DeliveryKey {
            request: request.request.clone(),
            family,
            message_id,
        };
        let (old, count) = {
            let mut external = self.external.lock().unwrap();
            let old = external.insert(key_id, (key, value));
            (old, external.len())
        };
        drop(old);
        self.driver.readers.set_external_count(count);
        Ok(())
    }
    fn pending_clear(&self) {
        let removed = std::mem::take(&mut *self.external.lock().unwrap());
        drop(removed);
        self.driver.readers.clear_completed();
    }
    fn wait_capacity(&self, py: Python<'_>, delay: f64) -> PyResult<Py<PyAny>> {
        let network = self.network.clone();
        future_to_python_with_error(
            py,
            async move {
                network
                    .wait_capacity_async(crate::support::deadline::duration_from_seconds(
                        delay.max(0.0),
                    )?)
                    .await?;
                Ok(Value::Null)
            },
            |error| PyRuntimeError::new_err(error.to_string()),
        )
    }
    #[pyo3(signature=(request=None))]
    fn inflight_count(&self, request: Option<&PythonRequestKey>) -> PyResult<usize> {
        let request = request.map(|request| request.request.clone());
        Ok(self.inflight.count(request.as_ref()))
    }
    #[pyo3(signature=(request=None))]
    fn flush(&self, py: Python<'_>, request: Option<&PythonRequestKey>) -> PyResult<Py<PyAny>> {
        let request = request.map(|request| request.request.clone());
        let ledger = self.inflight.clone();
        future_to_python_with_error(
            py,
            async move {
                ledger.wait(request.as_ref()).await;
                Ok(Value::Null)
            },
            |error| PyRuntimeError::new_err(error.to_string()),
        )
    }
    fn cleanup_registry(&self, request: &PythonRequestKey) -> PyResult<()> {
        // Registry invalidation is a local mutation, including cancellation of
        // bootstrap callbacks. Transport IO is drained by cleanup_async.
        self.network.cleanup_request(&request.request)
            .map_err(|error| self.driver.errors.exception(error))?;
        self.network.drop_live_binding(&request.request);
        Ok(())
    }
    #[pyo3(signature=(request,generation=None,lease_id=None))]
    fn cleanup_async(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        generation: Option<u64>,
        lease_id: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let network = self.network.clone();
        let ledger = self.inflight.clone();
        let errors = self.driver.errors.clone();
        future_to_python_with_error(py, async move {
            if let (Some(generation), Some(lease_id)) = (generation, lease_id) {
                // SDK observers also cover new deliveries parked behind retirement.
                // Fence physical old-generation IO, excluding those deferred owners.
                network.flush_retirement_async(&request).await;
                network.handlers.wait_ingress(&request).await;
                let lease = crate::transport::lifecycle::RetirementLease {
                    request: request.clone(), generation, lease_id,
                };
                let result = network.handlers.retire_request_cas(&request, Some(&lease))?;
                if result.accepted {
                    network.drop_live_binding(&request);
                }
                Ok(json!({
                    "accepted": result.accepted,
                    "generation": result.generation,
                    "handlers_removed": result.handlers_removed,
                }))
            } else {
                ledger.wait(Some(&request)).await;
                network.flush_async(&request).await;
                network.cleanup_request(&request)?;
                network.drop_live_binding(&request);
                Ok(json!({"accepted": true}))
            }
        }, move |error| errors.exception(error))
    }
    fn admitted_requests(&self) -> Vec<PythonRequestKey> {
        self.network
            .handlers
            .admitted_requests()
            .into_iter()
            .map(|request| PythonRequestKey { request })
            .collect()
    }
    fn registry_state(&self) -> PyResult<Py<PyAny>> {
        object(&self.network.handlers.diagnostic_state())
    }
    fn tombstones(&self) -> PyResult<Py<PyAny>> {
        object(&self.network.handlers.diagnostic_tombstones())
    }
    fn terminal_hints(&self) -> PyResult<Py<PyAny>> {
        object(&self.network.handlers.diagnostic_terminal_hints())
    }
    fn is_local_owner(
        &self,
        request: &PythonRequestKey,
        node: &str,
        identity: u64,
    ) -> PyResult<bool> {
        Ok(self
            .network
            .handlers
            .is_local_owner(&request.request.clone(), node, identity))
    }
    fn flight_keys(&self) -> PyResult<Py<PyAny>> {
        object(&self.network.handlers.delivery_flight_keys().into_iter()
            .map(|key| json!({"request":key.request,"family":key.family,"message_id":key.message_id})).collect::<Vec<_>>())
    }
    fn snapshot(&self) -> PyResult<Py<PyAny>> {
        object(&self.network.snapshot())
    }
}
#[pyclass(
    name = "InflightLedger",
    module = "omni_flow.control_flow._native"
)]
struct PythonInflightLedger {
    ledger: crate::transport::inflight::InflightLedger,
}
#[pymethods]
impl PythonInflightLedger {
    #[new]
    fn new() -> Self {
        Self {
            ledger: Default::default(),
        }
    }
    fn begin(&self, request: &PythonRequestKey) -> PyResult<()> {
        self.ledger.begin(&request.request.clone());
        Ok(())
    }
    fn end(&self, request: &PythonRequestKey) -> PyResult<()> {
        self.ledger
            .end(&request.request.clone())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
    #[pyo3(signature=(request=None))]
    fn count(&self, request: Option<&PythonRequestKey>) -> PyResult<usize> {
        let request = request.map(|request| request.request.clone());
        Ok(self.ledger.count(request.as_ref()))
    }
    #[pyo3(signature=(request=None))]
    fn wait(&self, py: Python<'_>, request: Option<&PythonRequestKey>) -> PyResult<Py<PyAny>> {
        let request = request.map(|request| request.request.clone());
        let future = self.ledger.wait(request.as_ref());
        future_to_python_with_error(
            py,
            async move {
                future.await;
                Ok(Value::Null)
            },
            |error| PyRuntimeError::new_err(error.to_string()),
        )
    }
}
#[pyclass(
    name = "TransportInflightOwner",
    module = "omni_flow.control_flow._native"
)]
struct PythonInflightOwner {
    ledger: crate::transport::inflight::InflightLedger,
    request: Option<RequestKey>,
}
#[pymethods]
impl PythonInflightOwner {
    fn release(&mut self) {
        if let Some(request) = self.request.take() {
            let _ = self.ledger.end(&request);
        }
    }
}
impl Drop for PythonInflightOwner {
    fn drop(&mut self) {
        if let Some(request) = self.request.take() {
            let _ = self.ledger.end(&request);
        }
    }
}
struct ObservedReceive {
    future: Promise<Result<Value>>,
    retained: Arc<AtomicBool>,
}
impl Future for ObservedReceive {
    type Output = Result<Value>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.future).poll(cx).map(|value| {
            value.unwrap_or_else(|| Err(Error::Runtime("public receive worker stopped".into())))
        })
    }
}
impl Drop for ObservedReceive {
    fn drop(&mut self) {
        if !self.future.is_ready() {
            self.retained.store(true, Ordering::Release);
        }
    }
}
struct ObservedSend {
    future: Promise<Result<Value>>,
    cancellation: CancellationToken,
}
impl Future for ObservedSend {
    type Output = Result<Value>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.future).poll(cx).map(|value| {
            value.unwrap_or_else(|| Err(Error::Runtime("public send worker stopped".into())))
        })
    }
}
impl Drop for ObservedSend {
    fn drop(&mut self) {
        if !self.future.is_ready() {
            self.cancellation.cancel();
        }
    }
}
#[pyfunction]
fn transport_event_family(event: &Bound<'_, PyAny>) -> PyResult<String> {
    let event = event_from_wire(&parse(event)?)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(serde_json::to_value(MessageFamily::for_event(&event))
        .unwrap()
        .as_str()
        .unwrap()
        .to_owned())
}
#[pyclass(
    name = "MemoryTransport",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonMemoryTransport {
    pub(crate) core: Arc<crate::transport::memory::MemoryTransport>,
    pub(crate) payload_store: Mutex<Option<Arc<crate::python_payload::PayloadObjectStore>>>,
    driver: Arc<Driver>,
}
#[pymethods]
impl PythonMemoryTransport {
    #[new]
    #[pyo3(signature=(registry,fault,manual=false,history_capacity=10000))]
    fn new(
        registry: &PythonPublicTransport,
        fault: &Bound<'_, PyAny>,
        manual: bool,
        history_capacity: usize,
    ) -> PyResult<Self> {
        let fault = parse(fault)?;
        let core = crate::transport::memory::MemoryTransport::new(
            registry.network.handlers.clone(),
            fault,
            manual,
            history_capacity,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            core,
            payload_store: Mutex::new(None),
            driver: registry.driver.clone(),
        })
    }
    #[getter]
    fn manual(&self) -> bool {
        self.core.manual()
    }
    #[setter]
    fn set_manual(&self, value: bool) {
        self.core.set_manual(value);
    }
    #[getter]
    fn history(&self) -> Vec<(String, usize, String)> {
        self.core.history()
    }
    #[getter]
    fn history_capacity(&self) -> usize {
        self.core.history_capacity()
    }
    #[getter]
    fn history_dropped(&self) -> usize {
        self.core.history_dropped()
    }
    fn clear_history(&self) {
        self.core.clear_history();
    }
    fn worker_diagnostics(&self) -> PyResult<Py<PyAny>> {
        let (depth, bytes) = crate::support::worker::worker_helper_diagnostics();
        object(&json!({"helper_depth_peak":depth,"helper_stack_span_bytes":bytes}))
    }
    fn pending_ids(&self) -> Vec<String> {
        self.core.pending_ids()
    }
    fn retry_interval(&self, seconds: f64) -> PyResult<()> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(PyValueError::new_err("retry interval must be nonnegative"));
        }
        self.core.set_retry_interval(
            crate::support::deadline::duration_from_seconds(seconds)
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        );
        Ok(())
    }
    #[pyo3(signature=(event,node,work,event_loop,settle_callback=None))]
    fn send(
        &self,
        py: Python<'_>,
        event: &Bound<'_, PyAny>,
        node: String,
        work: Option<String>,
        event_loop: Py<PyAny>,
        settle_callback: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let settlement = settle_callback.map(|callback| {
            Arc::new(Driver {
                callback,
                errors: self.driver.errors.clone(),
                readers: Default::default(),
            })
        });
        let event =
            event_from_wire(&parse(event)?).map_err(|error| self.driver.errors.exception(error))?;
        let physical = event.clone();
        let local_owner = local_owner_identity(py)?;
        let handlers = self.core.handlers.clone();
        let owner = Arc::new(event_loop);
        let delivery: crate::transport::memory::AsyncDelivery = Arc::new(move |token, observer| {
            let physical = physical.clone();
            let handlers = handlers.clone();
            let owner = owner.clone();
            let node = node.clone();
            let work = work.clone();
            let settlement = settlement.clone();
            Box::pin(SdkFuture {
                event_loop: owner,
                cancellation: Some(token),
                retained: None,
                future: Box::pin(async move {
                    let graph = handlers
                        .retained_graph_id(physical.request())
                        .ok_or_else(|| Error::Runtime("request has no graph binding".into()))?;
                    let result = handlers
                        .dispatch_observed_async(
                            &physical,
                            &node,
                            &graph,
                            work.as_deref(),
                            None,
                            local_owner,
                            Some(observer),
                        )
                        .await?;
                    if result == crate::transport::registry::DispatchResult::DiscardedWork {
                        if let Some(work) = &work {
                            let batch = Event::WorkBatch(crate::protocol::events::WorkBatch {
                                request: physical.request().clone(),
                                message_id: format!(
                                    "discarded-work:{:x}",
                                    sha2::Sha256::digest(work.as_bytes())
                                ),
                                opened: vec![],
                                closed: vec![work.clone()],
                                terminal_status: None,
                                reason: String::new(),
                            });
                            if let Some(boundary) = &settlement {
                                boundary.schedule("settle",json!({"event":crate::protocol::codec::event_to_wire(&batch)?}),None)?.await?;
                            } else {
                                handlers
                                    .dispatch_scoped_async(
                                        &batch,
                                        "__work_owner__",
                                        &graph,
                                        None,
                                        None,
                                        0,
                                    )
                                    .await?;
                            }
                        }
                    }
                    Ok(result)
                }),
            })
        });
        let future = self
            .core
            .send_async(event, delivery)
            .map_err(|error| self.driver.errors.exception(error))?;
        let errors = self.driver.errors.clone();
        future_to_python_with_error(
            py,
            async move {
                future.await?;
                Ok(Value::Null)
            },
            move |error| errors.exception(error),
        )
    }
    #[pyo3(signature=(message_ids=None,reverse=false))]
    fn release_pending(
        &self,
        py: Python<'_>,
        message_ids: Option<Vec<String>>,
        reverse: bool,
    ) -> PyResult<Py<PyAny>> {
        let future = self
            .core
            .release_pending(message_ids, reverse)
            .map_err(|error| pyo3::exceptions::PyKeyError::new_err(error.to_string()))?;
        let errors = self.driver.errors.clone();
        future_to_python_with_error(
            py,
            async move {
                future
                    .await
                    .ok_or_else(|| Error::Runtime("manual delivery owner stopped".into()))??;
                Ok(Value::Null)
            },
            move |error| errors.exception(error),
        )
    }
    #[pyo3(signature=(request=None))]
    fn inflight_count(&self, request: Option<&PythonRequestKey>) -> PyResult<usize> {
        let request = request.map(|request| request.request.clone());
        Ok(self.core.count(request.as_ref()))
    }
    fn flush_retirement(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let core = self.core.clone();
        future_to_python_with_error(py, async move {
            core.flush_retirement(&request).await;
            core.handlers.wait_ingress(&request).await;
            Ok(Value::Null)
        }, |error| PyRuntimeError::new_err(error.to_string()))
    }
    #[pyo3(signature=(request=None))]
    fn flush(&self, py: Python<'_>, request: Option<&PythonRequestKey>) -> PyResult<Py<PyAny>> {
        let request = request.map(|request| request.request.clone());
        let future = self.core.flush(request.as_ref());
        future_to_python_with_error(
            py,
            async move {
                future.await;
                Ok(Value::Null)
            },
            |error| PyRuntimeError::new_err(error.to_string()),
        )
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonMemoryTransport>()?;
    module.add_class::<PythonCanonicalRouteCache>()?;
    module.add_class::<PythonPublicTransport>()?;
    module.add_class::<PythonInflightOwner>()?;
    module.add_class::<PythonInflightLedger>()?;
    module.add_function(wrap_pyfunction!(transport_event_family, module)?)?;
    Ok(())
}

#[cfg(test)]
mod native_scope_tests {
    use super::*;
    use crate::transport::network::SdkReaderScope;

    #[test]
    fn public_native_registration_snapshot_runs_under_held_gil_and_ignores_later_hook() {
        use crate::execution::{ControlFlowEngine, EngineOptions, ForwardRegistry};
        use crate::execution::engine::ContextInitialization;
        use crate::graph::{compiler::compile_graph, model::{StructuredGraph, Node, Dependency}};
        pyo3::prepare_freethreaded_python();
        let (engine, adapter) = Python::with_gil(|py| {
            let mut graph = StructuredGraph::default();
            graph.add_graph_call(Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]));
            let plan = Arc::new(compile_graph(&graph).unwrap());
            let endpoint = serde_json::from_value(json!({"role":"entry","instance_id":"owner",
                "boot_id":"boot","ip":"127.0.0.1","port":1,"ipc_path":"","dp_idx":null})).unwrap();
            let network = Arc::new(NativeTransport::new(endpoint,
                Arc::new(HandlerRegistry::new(Duration::from_secs(60)).unwrap()),
                Arc::new(|_, _| Err(Error::Runtime("unused resolver".into()))), Duration::from_secs(1)).unwrap());
            let native = crate::transport::engine_adapter::EngineTransport::new(network, "default".into(), &plan, "");
            let adapter = Arc::new(PublicEngineTransport { native, event_loop: Arc::new(py.None()),
                registered_sdk: AtomicBool::new(false), driver: Arc::new(Driver {
                    callback: py.None(), errors: Arc::new(Errors::default()), readers: Default::default(),
                }) });
            let engine = ControlFlowEngine::new(plan, ForwardRegistry::new(), EngineOptions::default(), Some(adapter.clone())).unwrap();
            adapter.attach(&engine);
            (engine, adapter)
        });
        let native_snapshot = adapter.clone().context_registration("default".into());
        assert!(matches!(native_snapshot, ContextInitialization::Native(_)));
        // A later setter must not change the already-classified operation.
        adapter.native.set_registration_hook(Arc::new(|_, _, _, _, _| panic!("new hook ran in old snapshot")));
        assert!(matches!(adapter.clone().context_registration("default".into()), ContextInitialization::Worker(_)));
        // Execute the captured native registration on a context created by a
        // local engine; no scheduler callback is needed to test registration.
        let local_plan = {
            let mut graph = StructuredGraph::default();
            graph.add_graph_call(Node::graph_call("entry", "run", vec![vec![Dependency::external("input")]]));
            Arc::new(compile_graph(&graph).unwrap())
        };
        let local = ControlFlowEngine::new(local_plan, ForwardRegistry::new(), EngineOptions::default(), None).unwrap();
        let context = local.start_graph_call(crate::protocol::RequestKey::new("scope", "snapshot").unwrap(),
            "run", serde_json::from_value(json!({"input":1})).unwrap(), Default::default()).unwrap().context;
        let ContextInitialization::Native(operation) = native_snapshot else { unreachable!() };
        let (sent, received) = std::sync::mpsc::channel();
        let worker = Python::with_gil(|_| {
            let worker = std::thread::spawn(move || {
                let result = operation(&context);
                sent.send(result).unwrap();
                assert!(SDK_LOOP.with(|slot| slot.borrow().is_none()));
            });
            (worker, received.recv_timeout(Duration::from_secs(1)))
        });
        worker.0.join().unwrap();
        worker.1.expect("native registration acquired the held GIL").unwrap();
        crate::support::task::block_on(local.close()).unwrap();
        crate::support::task::block_on(engine.close()).unwrap();
    }
    #[test]
    fn native_sdk_future_poll_and_reader_scope_do_not_wait_for_python_gil() {
        pyo3::prepare_freethreaded_python();
        let worker = Python::with_gil(|py| {
            let owner = Arc::new(py.None());
            let (sent, received) = std::sync::mpsc::channel();
            let worker = std::thread::spawn(move || {
                let nested = owner.clone();
                let future = SdkFuture {
                    event_loop: owner.clone(), cancellation: None, retained: None,
                    future: Box::pin(async move {
                        assert!(SDK_LOOP.with(|slot| Arc::ptr_eq(slot.borrow().as_ref().unwrap(), &nested)));
                        let scope = ReaderScope {event_loop:nested};
                        scope.run(Box::new(|| Ok(())))?;
                        Ok(())
                    }),
                };
                let result = crate::support::task::block_on(future);
                assert!(SDK_LOOP.with(|slot| slot.borrow().is_none()));
                sent.send(result).unwrap();
            });
            // Keep the GIL continuously held. A native scope must not need it
            // simply to preserve an already-owned loop reference.
            let observed = received.recv_timeout(Duration::from_secs(1));
            (worker, observed)
        });
        worker.0.join().unwrap();
        worker.1.expect("native poll tried to acquire the held GIL").unwrap();
    }
}

#[cfg(test)]
#[path = "python_public_transport/scope_tests.rs"]
mod scope_tests;

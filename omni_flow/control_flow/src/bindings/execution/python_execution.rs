//! Mandatory Python business callbacks and loop-neutral native future adapters.
//! Scheduling, streaming, cancellation, FIFO admission and drain stay native.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::execution::invocation::{CancellationToken, ForwardInvocation};
use crate::execution::{
    ControlFlowEngine, EngineOptions, Forward, ForwardRegistry, GraphCallHandle,
};
use crate::protocol::ids::RequestKey;
use crate::python::PythonCompiledGraph;
use crate::python_roles::PythonRequestKey;
use crate::runtime::models::{ActivationPayload, Fields};
use crate::{Error, Result};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::future::Future;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc, Arc, Mutex,
};
use std::task::{Poll, Waker};
mod python_start_owner;
#[path = "python_execution_context.rs"]
mod context;
#[path = "python_forward_registry.rs"]
mod forward_registry;

#[path = "python_request_initialization.rs"]
pub(crate) mod request_initialization;

fn encode<T: Serialize>(value: &T) -> PyResult<Py<PyAny>> {
    omni_native_runtime::bindings::python::with_python(|py| crate::python_protocol::to_python(py, value))
}
fn error(error: Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}
pub(crate) fn callback_error(error: PyErr) -> Error {
    omni_native_runtime::bindings::python::with_python(|py| Error::Business {
        exception_type: error
            .get_type(py)
            .name()
            .map(|name| name.to_string())
            .unwrap_or_else(|_| "Exception".into()),
        message: error
            .value(py)
            .str()
            .map(|value| value.to_string())
            .unwrap_or_else(|_| error.to_string()),
        traceback: (|| -> PyResult<String> {
            let lines = py
                .import("traceback")?
                .getattr("format_exception")?
                .call1((error.get_type(py), error.value(py), error.traceback(py)))?;
            Ok(py
                .import("builtins")?
                .getattr("str")?
                .call0()?
                .call_method1("join", (lines,))?
                .extract()?)
        })()
        .unwrap_or_default(),
    })
}

pub(crate) fn require_async_hook(py: Python<'_>, callback: &Py<PyAny>, name: &str) -> PyResult<()> {
    let is_async = py.import("omni_flow.utils.native_runtime.callbacks")?
        .getattr("is_async_coroutine_callable")?;
    if !is_async.call1((callback,))?.extract::<bool>()? {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "{name} requires an async business hook")));
    }
    Ok(())
}

// Lifecycle adaptation is actual Python business. Native leases and MM
// release futures are awaited by the Rust finalizer outside the business callback.
async fn call_role_lifecycle_dispatched(
    dispatcher:&Arc<Mutex<Option<omni_native_runtime::bindings::dispatch::DispatchSender>>>,
    callback:Arc<Py<PyAny>>,request:RequestKey,origin:Option<bool>,
)->Result<()> {
    let dispatcher=dispatcher.lock().unwrap().clone()
        .ok_or_else(||Error::Runtime("lifecycle owner loop is not bound".into()))?;
    let call=dispatcher.call_async(move |py| {
        // Callable instances can change __call__ after registration. Check the
        // actual body under the same GIL acquisition as invocation so a sync
        // replacement cannot execute blocking business on the owner loop.
        require_async_hook(py, &callback, "role lifecycle callback")?;
        match origin {
            Some(origin) => callback.call1(py,(PythonRequestKey {request},origin)),
            None => callback.call1(py,(PythonRequestKey {request},)),
        }
    },
        |_,result|result.map(|_|()).map_err(callback_error)).map_err(Error::Runtime)?;
    call.result.await.unwrap_or_else(||Err(Error::Runtime("lifecycle dispatcher stopped".into())))
}

#[derive(Clone)]
enum RoleCleanupBinding {
    Default(Arc<crate::python_role_lifecycle::RoleLifecycle>),
    Business {
        callback: Arc<Py<PyAny>>,
        dispatcher: Arc<Mutex<Option<omni_native_runtime::bindings::dispatch::DispatchSender>>>,
    },
    Empty,
}
impl RoleCleanupBinding {
    async fn run(&self, request: RequestKey, origin: Option<bool>, finalize: bool) -> Result<()> {
        match self {
            Self::Default(owner) => if finalize {
                owner.finalize(request, origin.unwrap_or(false)).await
            } else { owner.before_terminal(request).await },
            Self::Business {callback, dispatcher} =>
                call_role_lifecycle_dispatched(dispatcher, callback.clone(), request, origin).await,
            Self::Empty => Ok(()),
        }
    }
}

fn prepare_origin_start(
    inputs: &Bound<'_,PyAny>, user_meta: Option<&Bound<'_,PyAny>>,
    setup: Option<Py<PyAny>>, retain_results: bool,
) -> PyResult<(Vec<Fields>, Fields, bool, crate::execution::engine::ContextSetup)> {
        let rename = !inputs.is_instance_of::<PyList>() && !inputs.is_instance_of::<PyTuple>();
        let inputs = if rename {
            vec![crate::python_payload::fields_from_python(inputs)?]
        } else {
            inputs
                .try_iter()?
                .map(|frame| crate::python_payload::fields_from_python(&frame?))
                .collect::<PyResult<Vec<_>>>()?
        };
        let user_meta = user_meta
            .map(crate::python_payload::fields_from_python)
            .transpose()?
            .unwrap_or_default();
        let setup = if setup.is_some() {
            Some(
                Arc::new(move |context: &Arc<crate::execution::GraphCallContext>| {
                    if let Some(callback) = &setup {
                        omni_native_runtime::bindings::python::with_python(|py| {
                            callback
                                .call1(py, (context::PythonGraphCallContext::new(context.clone()),))
                                .map(|_| ())
                                .map_err(callback_error)
                        })?;
                    }
                    Ok(())
                }) as crate::execution::ContextInitializer,
            )
        } else {
            None
        };
    Ok((inputs,user_meta,rename,crate::execution::engine::ContextSetup { retain_results, skip_async_initializer: false, execution_transport: None, native_execution: None, callback: setup.map(crate::execution::engine::ContextInitialization::Worker) }))
}

// Domain activity belongs to CF; scheduling and Python completion belong to the
// shared dispatcher. Both resource hooks use the same physical completion fence.
fn dispatch_resource_hook(
    context: Arc<crate::execution::GraphCallContext>,
    dispatcher: &Arc<Mutex<Option<omni_native_runtime::bindings::dispatch::DispatchSender>>>,
    callback: Arc<Py<PyAny>>,
    reason: Option<String>,
) -> Result<()> {
    let dispatcher = dispatcher.lock().unwrap().clone().ok_or_else(||
        Error::Runtime("resource callback owner loop is not bound".into()))?;
    context.acquire_activity("control")?;
    let request = context.request.clone();
    crate::support::task::Task::spawn_background(async move {
        let result: Result<()> = async {
            let call = dispatcher.call_async(move |py| {
                require_async_hook(py,callback.as_ref(),"resource callback")?;
                let request = PythonRequestKey { request };
                match reason {
                    Some(reason) => callback.call1(py, (request, reason)),
                    None => callback.call1(py, (request,)),
                }
            }, |_py, result| result.map(|_| ()).map_err(callback_error))
                .map_err(Error::Runtime)?;
            call.result.await.ok_or_else(|| Error::Runtime(
                "resource callback dispatcher stopped before physical completion".into()))?
        }.await;
        if let Err(error) = result {
            context.record_cleanup_error(error.clone());
            context.fail_error_async(error).await;
        }
        context.release_control();
    });
    Ok(())
}

pub(crate) enum NativeOutput {
    HookResult(crate::roles::cancellation::HookResult),
    Value(Value),
    Result(Option<crate::protocol::ResultEnvelope>),
    Results(Vec<crate::protocol::ResultEnvelope>),
}
impl NativeOutput {
    pub(crate) fn into_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            Self::HookResult(result) => Ok(Py::new(
                py,
                crate::python_roles::cancel_values::PythonHookResult::from_native(py, result)?,
            )?
            .into_any()),
            Self::Value(value) => crate::python_payload::to_py(py, &value),
            Self::Result(Some(event)) => crate::python_payload::result_carrier(py, event),
            Self::Result(None) => Ok(py.None()),
            Self::Results(events) => results_to_python(py, events),
        }
    }
}
fn results_to_python(
    py: Python<'_>,
    events: Vec<crate::protocol::ResultEnvelope>,
) -> PyResult<Py<PyAny>> {
    let values = events
        .into_iter()
        .map(|event| crate::python_payload::result_carrier(py, event))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyList::new(py, values)?.into_any().unbind())
}
fn future_results_to_python<F>(py: Python<'_>, future: F) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<Vec<crate::protocol::ResultEnvelope>>> + Send + 'static,
{
    output_future_to_python(
        py,
        async move { future.await.map(NativeOutput::Results) },
        error,
    )
}
pub(crate) fn hook_future_to_python<F>(py: Python<'_>, future: F) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<crate::roles::cancellation::HookResult>> + Send + 'static,
{
    output_future_to_python(
        py,
        async move { future.await.map(NativeOutput::HookResult) },
        error,
    )
}
pub(crate) fn future_to_python<F>(py: Python<'_>, future: F) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<Value>> + Send + 'static,
{
    future_to_python_with_error(py, future, error)
}
pub(crate) fn future_to_python_with_error<F, M>(
    py: Python<'_>,
    future: F,
    exception: M,
) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<Value>> + Send + 'static,
    M: Fn(Error) -> PyErr + Send + Sync + 'static,
{
    output_future_to_python(
        py,
        async move { future.await.map(NativeOutput::Value) },
        exception,
    )
}
fn output_future_to_python<F, M>(py: Python<'_>, future: F, exception: M) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<NativeOutput>> + Send + 'static,
    M: Fn(Error) -> PyErr + Send + Sync + 'static,
{
    output_future_to_python_with_pre_poll(py, future, exception, || Ok(()))
}

/// Complete synchronous native admission and the first poll under one GIL
/// release. Admission errors still escape this call, never the returned future;
/// cancelling that future cannot undo admission or acknowledge another result.
fn output_future_to_python_with_pre_poll<F, M, P>(
    py: Python<'_>,
    future: F,
    exception: M,
    pre_poll: P,
) -> PyResult<Py<PyAny>>
where
    F: Future<Output = Result<NativeOutput>> + Send + 'static,
    M: Fn(Error) -> PyErr + Send + Sync + 'static,
    P: FnOnce() -> Result<()> + Send,
{
    let target = omni_native_runtime::bindings::future::new_future(py)?;
    let exception = Arc::new(exception);
    let admission_error = exception.clone();
    omni_native_runtime::bindings::future::observe_into_with_pre_poll(
        py, &target, future, NativeOutput::into_python, move |failure| exception(failure),
        true, || pre_poll().map_err(|failure| admission_error(failure)),
    )?;
    Ok(target)
}

enum OutputFields {
    Ready(Fields),
    Publication(Arc<omni_native_runtime::service_abi::NativeService>),
}
impl OutputFields {
    fn capture(value:&Bound<'_,PyAny>)->PyResult<Self> {
        if let Ok(capsule)=value.downcast::<pyo3::types::PyCapsule>() {
            return omni_native_runtime::bindings::service_abi::import_capsule(capsule).map(Self::Publication);
        }
        crate::python_payload::fields_from_python(value).map(Self::Ready)
    }
    async fn resolve(self)->Result<Fields> {
        match self {
            Self::Ready(fields)=>Ok(fields),
            Self::Publication(service)=>{
                let response=service.call(b"omni.graph-output/v1").await.ok_or_else(||Error::Runtime("output publication service stopped".into()))?.map_err(Error::Runtime)?;
                #[derive(serde::Deserialize)]
                #[serde(tag="status",rename_all="snake_case")]
                enum Reply {Ok {fields:Fields},Error {message:String}}
                match serde_json::from_slice(&response).map_err(|e|Error::Runtime(e.to_string()))? {
                    Reply::Ok {fields}=>Ok(fields),Reply::Error {message}=>Err(Error::Runtime(message)),
                }
            }
        }
    }
    fn synchronous(self)->Result<Fields> {
        match self {
            Self::Ready(fields)=>Ok(fields),
            Self::Publication(_)=>Err(Error::Runtime("native output publication requires the async execution contract".into())),
        }
    }
}

enum CallbackFrame {
    Yield(OutputFields),
    AcknowledgedYield(OutputFields, crate::support::promise::Resolver<Result<()>>),
    Iterator(Py<PyAny>),
    Done,
    Failed(Error),
}
#[derive(Default)]
struct CallbackWake {
    closed: bool,
    waker: Option<Waker>,
}
struct CallbackReceiver {
    receiver: mpsc::Receiver<CallbackFrame>,
    wake: Arc<Mutex<CallbackWake>>,
    first: Option<CallbackFrame>,
}
impl CallbackReceiver {
    async fn next(&mut self) -> std::result::Result<CallbackFrame, mpsc::RecvError> {
        if let Some(first) = self.first.take() {
            return Ok(first);
        }
        std::future::poll_fn(move |cx| {
            let this = &mut *self;
            // Sender and closure notification take this same lock after
            // publishing, so no frame can race with waiter registration.
            let state = this.wake.lock().unwrap();
            match this.receiver.try_recv() {
                Ok(frame) => return Poll::Ready(Ok(frame)),
                Err(mpsc::TryRecvError::Disconnected) => return Poll::Ready(Err(mpsc::RecvError)),
                Err(mpsc::TryRecvError::Empty) if state.closed => {
                    return Poll::Ready(Err(mpsc::RecvError))
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
            if state
                .waker
                .as_ref()
                .is_some_and(|old| old.will_wake(cx.waker()))
            {
                return Poll::Pending;
            }
            drop(state);
            let waker = cx.waker().clone();
            let mut state = this.wake.lock().unwrap();
            let (result, replaced) = match this.receiver.try_recv() {
                Ok(frame) => (Poll::Ready(Ok(frame)), Some(waker)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    (Poll::Ready(Err(mpsc::RecvError)), Some(waker))
                }
                Err(mpsc::TryRecvError::Empty) if state.closed => {
                    (Poll::Ready(Err(mpsc::RecvError)), Some(waker))
                }
                Err(mpsc::TryRecvError::Empty) => (Poll::Pending, state.waker.replace(waker)),
            };
            drop(state);
            drop(replaced);
            result
        })
        .await
    }
}
#[pyclass(
    name = "ForwardEmitter",
    module = "omni_flow.control_flow._native"
)]
struct PythonForwardEmitter {
    sender: mpsc::Sender<CallbackFrame>,
    worker: Option<crate::support::worker::WorkerWait>,
    wake: Option<Arc<Mutex<CallbackWake>>>,
    terminal: AtomicBool,
}
impl PythonForwardEmitter {
    fn send(&self, frame: CallbackFrame) -> PyResult<()> {
        self.sender
            .send(frame)
            .map_err(|_| PyRuntimeError::new_err("native activation stopped"))?;
        if let Some(worker) = &self.worker {
            worker.notify();
        }
        if let Some(state) = &self.wake {
            let wake = state.lock().unwrap().waker.take();
            if let Some(wake) = wake {
                wake.wake();
            }
        }
        Ok(())
    }
}
impl Drop for PythonForwardEmitter {
    fn drop(&mut self) {
        if let Some(state) = &self.wake {
            let wake = {
                let mut state = state.lock().unwrap();
                state.closed = true;
                state.waker.take()
            };
            if let Some(wake) = wake {
                wake.wake();
            }
        }
    }
}
#[pymethods]
impl PythonForwardEmitter {
    fn transfer_iterator(&self, iterator: Py<PyAny>) -> PyResult<()> {
        if self.terminal.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err(
                "business callback emitter is closed",
            ));
        }
        self.send(CallbackFrame::Iterator(iterator))
    }
    fn emit_async(&self, py: Python<'_>, fields: &Bound<'_, PyAny>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        if self.terminal.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err("business callback emitter is closed"));
        }
        let fields=OutputFields::capture(fields)?;
        let (resolve,received)=crate::support::promise::promise();
        // Reserve delivery capacity before handing the frame to the owner.
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,async move {
            received.await.ok_or_else(||Error::Runtime(
                "native activation stopped before yield acknowledgement".into()))??;
            Ok(())
        },|(),py|Ok(py.None()),error,||self.send(CallbackFrame::AcknowledgedYield(fields,resolve)))
    }
    fn emit(&self, fields: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.terminal.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err(
                "business callback emitter is closed",
            ));
        }
        self.send(CallbackFrame::Yield(
            OutputFields::capture(fields)?,
        ))
    }
    fn finish(&self) -> PyResult<()> {
        if !self.terminal.swap(true, Ordering::AcqRel) {
            self.send(CallbackFrame::Done)?;
        }
        Ok(())
    }
    #[pyo3(signature=(message,exception_type="RuntimeError",traceback=""))]
    fn fail(&self, message: String, exception_type: &str, traceback: &str) -> PyResult<()> {
        if !self.terminal.swap(true, Ordering::AcqRel) {
            self.send(CallbackFrame::Failed(Error::Business {
                exception_type: exception_type.to_owned(),
                message,
                traceback: traceback.to_owned(),
            }))?;
        }
        Ok(())
    }
}
#[pyclass(
    name = "CancellationToken",
    frozen,
    module = "omni_flow.control_flow._native"
)]
struct PythonCancellationToken {
    token: CancellationToken,
}
#[pymethods]
impl PythonCancellationToken {
    #[getter]
    fn cancelled(&self) -> bool {
        self.token.is_cancelled()
    }
    fn when_cancelled(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let future = self.token.when_cancelled();
        future_to_python(py, async move {
            future.await;
            Ok(Value::Null)
        })
    }
}
fn execute_iterator(
    iterator: Py<PyAny>,
    emit: &mut (dyn FnMut(Fields) -> Result<()> + Send),
) -> Result<()> {
    // Keep the worker's Python ThreadState attached while releasing the GIL
    // between frame pulls, RPC delivery and physical iterator close.
    omni_native_runtime::bindings::python::with_python(|py| py.without_gil(|| execute_iterator_attached(iterator, emit)))
}
fn execute_iterator_attached(
    iterator: Py<PyAny>,
    emit: &mut (dyn FnMut(Fields) -> Result<()> + Send),
) -> Result<()> {
    let result = loop {
        let next = omni_native_runtime::bindings::python::with_python(|py| -> PyResult<Option<OutputFields>> {
            match iterator.bind(py).call_method0("__next__") {
                Ok(value) => OutputFields::capture(&value).map(Some),
                Err(error) if error.is_instance_of::<PyStopIteration>(py) => Ok(None),
                Err(error) => Err(error),
            }
        })
        .map_err(callback_error);
        match next {
            Ok(Some(fields)) => {
                if let Err(error) = fields.synchronous().and_then(&mut *emit) {
                    break Err(error);
                }
            }
            Ok(None) => break Ok(()),
            Err(error) => break Err(error),
        }
    };
    let closed = omni_native_runtime::bindings::python::with_python(|py| -> PyResult<()> {
        let value = iterator.bind(py);
        if value.hasattr("close")? {
            value.call_method0("close")?;
        }
        Ok(())
    })
    .map_err(callback_error);
    result.and(closed)
}
struct PythonForward {
    callback: Arc<Py<PyAny>>,
    synchronous: bool,
    dispatch: bool,
    pub(crate) dispatcher: Arc<Mutex<Option<omni_native_runtime::bindings::dispatch::DispatchSender>>>,
    iterator_slots: Arc<omni_native_runtime::io::Semaphore>,
}
struct WorkerPython {
    worker: omni_native_runtime::bindings::business::PinnedWorker,
    target: Arc<Mutex<Option<Arc<Py<PyAny>>>>>,
}
enum ScheduledPython {
    Worker(WorkerPython),
    Dispatched(omni_native_runtime::bindings::dispatch::DispatchedCall),
}
fn cancel_worker_python(worker: omni_native_runtime::bindings::business::PinnedWorker,
                        target: &Arc<Mutex<Option<Arc<Py<PyAny>>>>>) {
    let target = target.clone();
    // Queued on the same worker as creation, so cancellation cannot overtake
    // callback creation and never needs the GIL on a native producer thread.
    let _ = worker.call(move |py| {
        let target = target.lock().unwrap().clone();
        if let Some(target) = target {
            if let Ok(cancel) = target.bind(py).getattr("cancel") {
                if cancel.is_callable() { let _ = cancel.call0(); }
            }
        }
        Ok(())
    });
}
impl ScheduledPython {
    fn cancel(&self) {
        match self {
            Self::Worker(call) => cancel_worker_python(call.worker.clone(), &call.target),
            Self::Dispatched(call) => call.cancellation.cancel(),
        }
    }
}

async fn emit_native(emit: crate::execution::registry::AsyncEmit, fields: Fields) -> Result<()> {
    run_native_forward(async move { emit(fields).await }).await
}
async fn run_native_forward(future: impl Future<Output = Result<()>> + Send + 'static) -> Result<()> {
    let (complete, delivered) = crate::support::promise::promise();
    crate::support::task::Task::spawn_background(async move {
        complete.resolve(crate::support::task::catch_result(
            future, "native forward continuation panicked",
        ).await);
    });
    delivered.await.unwrap_or_else(|| Err(Error::Runtime("native iterator delivery stopped".into())))
}

async fn execute_iterator_pinned(
    worker: omni_native_runtime::bindings::business::PinnedWorker,
    iterator: Py<PyAny>,
    emit: crate::execution::registry::AsyncEmit,
    initial: Option<Error>,
    iterator_slots: Arc<omni_native_runtime::io::Semaphore>,
    cancellation: CancellationToken,
    probe: Option<crate::observability::probes::ProbeContext>,
) -> Result<()> {
    let owner = worker.clone();
    let result = worker.run(execute_iterator_on_worker(
        owner, iterator, emit, initial, iterator_slots, cancellation, probe,
    )).map_err(callback_error)?;
    result.await.ok_or_else(||Error::Runtime("business iterator worker stopped".into()))?
}

async fn execute_iterator_on_worker(
    python_worker: omni_native_runtime::bindings::business::PinnedWorker,
    iterator: Py<PyAny>,
    emit: crate::execution::registry::AsyncEmit,
    initial: Option<Error>,
    iterator_slots: Arc<omni_native_runtime::io::Semaphore>,
    cancellation: CancellationToken,
    probe: Option<crate::observability::probes::ProbeContext>,
) -> Result<()> {
    let result = if let Some(error) = initial { Err(error) } else {
        let mut first = true;
        loop {
            // Limit actual Python advances, not streams suspended on native
            // delivery/ACK. The fixed pinned workers retain thread affinity;
            // each stream still awaits its ACK before the next advance.
            let mut admission = Box::pin(iterator_slots.acquire());
            let mut cancelled = Box::pin(cancellation.when_cancelled());
            let permit = std::future::poll_fn(|cx| {
                if cancelled.as_mut().poll(cx).is_ready() { return Poll::Ready(None); }
                admission.as_mut().poll(cx).map(|permit|Some(permit.expect("iterator admission never closes")))
            }).await;
            drop(admission);
            if permit.is_none() { break Ok(()); }
            if first {
                if let Some(probe) = &probe { probe.record("_python_iterator_ready", None, None); }
            }
            let next = python_worker.with_python(|py| -> PyResult<Option<OutputFields>> {
                if first {
                    if let Some(probe) = &probe { probe.record("_python_first_next_enter", None, None); }
                }
                let result = match iterator.bind(py).call_method0("__next__") {
                    Ok(value) => OutputFields::capture(&value).map(Some),
                    Err(error) if error.is_instance_of::<PyStopIteration>(py) => Ok(None),
                    Err(error) => Err(error),
                };
                if first {
                    if let Some(probe) = &probe { probe.record("_python_first_next_exit", None, None); }
                }
                result
            }).map_err(callback_error);
            drop(permit);
            first = false;
            match next {
                Ok(Some(fields)) => {
                    // Route/transport continuations are native work. Do not
                    // queue each IO wake behind unrelated Python callbacks
                    // on this stream's pinned business worker. The stream
                    // still joins the physical ACK before its next advance.
                    let result = match fields.resolve().await {
                        Ok(fields)=>emit_native(emit.clone(), fields).await,Err(error)=>Err(error),
                    };
                    if let Err(error) = result { break Err(error); }
                },
                Ok(None) => break Ok(()),
                Err(error) => break Err(error),
            }
        }
    };
    let closed = python_worker.with_python(|py| -> PyResult<()> {
        let value = iterator.bind(py);
        if value.hasattr("close")? { value.call_method0("close")?; }
        drop(iterator);
        Ok(())
    }).map_err(callback_error);
    result.and(closed)
}
/// Prepared native callback data stays encoded until the business callback's
/// original Python thread decodes it with its actual payload arena.
#[pyclass(
    name = "ForwardArguments",
    frozen,
    module = "omni_flow.control_flow._native"
)]
struct PythonForwardArguments {
    input: ActivationPayload,
    request: RequestKey,
    node_key: String,
    activation_id: String,
    group_id: String,
    base_path: crate::protocol::TokenPath,
    timeline: Option<Value>,
    user_meta: Fields,
    config: Fields,
}
impl PythonForwardArguments {
    fn prepare(input: ActivationPayload, invocation: &ForwardInvocation) -> Self {
        Self {
            input,
            request: invocation.request.clone(),
            node_key: invocation.node_key.clone(),
            activation_id: invocation.activation_id.clone(),
            group_id: invocation.group_id.clone(),
            base_path: invocation.base_path.clone(),
            timeline: crate::observability::probes::current_wire_context(),
            user_meta: invocation.user_meta.clone(),
            config: invocation.config.clone(),
        }
    }
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let metadata = crate::python_payload::to_py(
            py,
            &json!({
                "node_key":self.node_key, "activation_id":self.activation_id,
                "group_id":self.group_id, "base_path":self.base_path, "timeline":self.timeline,
            }),
        )?;
        metadata.bind(py).set_item(
            "request",
            PythonRequestKey {
                request: self.request.clone(),
            },
        )?;
        Ok(metadata)
    }
}
#[pymethods]
impl PythonForwardArguments {
    fn decode_invocation(
        &self,
        py: Python<'_>,
        arena: &crate::python_payload::PythonPayloadBoundary,
        cancellation: Py<PyAny>,
    ) -> PyResult<crate::python_roles::business_values::PythonForwardInvocation> {
        let user_meta = arena
            .inner
            .decode_fields(py, &self.request, &self.user_meta)?;
        let config = arena.inner.decode_fields(py, &self.request, &self.config)?;
        let path = crate::python_runtime_codec::path_to_python(py, &self.base_path)?;
        Ok(
            crate::python_roles::business_values::PythonForwardInvocation {
                values: vec![
                    Py::new(
                        py,
                        PythonRequestKey {
                            request: self.request.clone(),
                        },
                    )?
                    .into_any(),
                    pyo3::types::PyString::new(py, &self.node_key)
                        .into_any()
                        .unbind(),
                    pyo3::types::PyString::new(py, &self.activation_id)
                        .into_any()
                        .unbind(),
                    pyo3::types::PyString::new(py, &self.group_id)
                        .into_any()
                        .unbind(),
                    user_meta,
                    config,
                    path,
                    cancellation,
                    match &self.timeline {
                        Some(value) => crate::python_payload::to_py(py, value)?,
                        None => py.None(),
                    },
                ],
            },
        )
    }
    fn decode_input(
        &self,
        py: Python<'_>,
        arena: &crate::python_payload::PythonPayloadBoundary,
    ) -> PyResult<(Py<PyAny>, bool)> {
        match &self.input {
            ActivationPayload::Mapping(fields) => {
                Ok((arena.inner.decode_fields(py, &self.request, fields)?, false))
            }
            ActivationPayload::SharedMapping(fields) => {
                Ok((arena.inner.decode_fields(py, &self.request, &fields.materialize())?, false))
            }
            ActivationPayload::Grouped(grouped) => {
                let groups = PyList::empty(py);
                for fields in &grouped.groups {
                    groups.append(arena.inner.decode_fields(py, &self.request, fields)?)?;
                }
                let value = PyDict::new(py);
                value.set_item("groups", groups)?;
                value.set_item(
                    "extras",
                    arena
                        .inner
                        .decode_fields(py, &self.request, &grouped.extras)?,
                )?;
                Ok((value.into_any().unbind(), true))
            }
        }
    }
    /// Materialize encoded data only for an actual custom Python decoder.
    fn encoded(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let mut input = serde_json::to_value(&self.input)
            .map_err(|failure| PyValueError::new_err(failure.to_string()))?;
        input
            .as_object_mut()
            .unwrap()
            .insert("flat".into(), Value::Object(self.input.flat()));
        let metadata = self.metadata(py)?;
        metadata.bind(py).set_item(
            "user_meta",
            crate::python_payload::to_py(py, &Value::Object(self.user_meta.clone()))?,
        )?;
        metadata.bind(py).set_item(
            "config",
            crate::python_payload::to_py(py, &Value::Object(self.config.clone()))?,
        )?;
        Ok((crate::python_payload::to_py(py, &input)?, metadata))
    }
}

impl PythonForward {
    fn execute_synchronous(
        &self,
        input: ActivationPayload,
        invocation: &ForwardInvocation,
        emit: &mut (dyn FnMut(Fields) -> Result<()> + Send),
    ) -> Result<()> {
        let arguments = PythonForwardArguments::prepare(input, invocation);
        let iterator = omni_native_runtime::bindings::python::with_python(|py| -> PyResult<Py<PyAny>> {
            let arguments = Py::new(py, arguments)?;
            let token = Py::new(
                py,
                PythonCancellationToken {
                    token: invocation.cancellation.clone(),
                },
            )?;
            Ok(self
                .callback
                .bind(py)
                .call1((arguments, token))?
                .try_iter()?
                .into_any()
                .unbind())
        })
        .map_err(callback_error)?;
        execute_iterator(iterator, emit)
    }
}
impl Forward for PythonForward {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {omni_native_runtime::service_abi::ExecutionContract::PYTHON_RUNTIME}
    fn nonblocking_start(&self) -> bool { !self.synchronous }

    fn start(
        &self,
        input: ActivationPayload,
        invocation: &ForwardInvocation,
        _emit_sync: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit_async: crate::execution::registry::AsyncEmit,
    ) -> Result<crate::execution::registry::ForwardFuture> {
        if self.synchronous {
            let result=self.execute_synchronous(input,invocation,_emit_sync);
            return Ok(Box::pin(async move {result}));
        }
        (|| {
            let arguments = PythonForwardArguments::prepare(input, invocation);
            let (sender, receiver) = mpsc::channel();
            let wake = Arc::new(Mutex::new(CallbackWake::default()));
            let callback = self.callback.clone();
            let cancellation = invocation.cancellation.clone();
            let callback_wake = wake.clone();
            let probe = crate::observability::probes::current_context();
            let callback_probe = probe.clone();
            let on_owner_loop = self.dispatch;
            let call = move |py: Python<'_>| -> PyResult<Py<PyAny>> {
                if let Some(probe) = &callback_probe {
                    // This window includes interpreter availability and loop
                    // queueing, so it is not labelled as pure GIL wait.
                    if on_owner_loop { probe.record("_python_bridge_owner_loop_entered", None, None); }
                    probe.record("_python_callback_enter", None, None);
                }
                let arguments = Py::new(py, arguments)?;
                let emitter = Py::new(
                    py,
                    PythonForwardEmitter {
                        sender,
                        worker: None,
                        wake: Some(callback_wake),
                        terminal: AtomicBool::new(false),
                    },
                )?;
                let token = Py::new(
                    py,
                    PythonCancellationToken {
                        token: cancellation,
                    },
                )?;
                let result = callback.bind(py).call1((arguments, emitter, token)).map(Bound::unbind);
                if let Some(probe) = &callback_probe { probe.record("_python_callback_exit", None, None); }
                result
            };
            let (scheduled, mut worker_callback) = if self.dispatch {
                let dispatcher = self.dispatcher.lock().unwrap().clone()
                    .ok_or_else(|| Error::Runtime("Python owner loop dispatcher is not bound".into()))?;
                if let Some(probe) = &probe { probe.record("_python_bridge_queued", None, None); }
                (ScheduledPython::Dispatched(dispatcher.call(call).map_err(Error::Runtime)?), None)
            } else {
                let mut worker = omni_native_runtime::bindings::business::PinnedWorker::new().map_err(callback_error)?;
                if let Some(probe) = probe.clone() {
                    worker = worker.observed(Arc::new(move |stage| {
                        use omni_native_runtime::bindings::business::BusinessStage;
                        probe.record(match stage {
                            BusinessStage::Queued => "_python_bridge_queued",
                            BusinessStage::Dequeued => "_python_bridge_dequeued",
                            BusinessStage::GilRequested => "_python_bridge_gil_request",
                            BusinessStage::GilAcquired => "_python_bridge_gil_acquired",
                            BusinessStage::OwnerLoopEntered => "_python_bridge_owner_loop_entered",
                            BusinessStage::PythonReturned => "_python_bridge_python_return",
                        }, None, None);
                    }));
                }
                let target = Arc::new(Mutex::new(None));
                (ScheduledPython::Worker(WorkerPython { worker, target }), Some(call))
            };
            let pinned = match &scheduled {
                ScheduledPython::Worker(call) => Some(call.worker.clone()),
                ScheduledPython::Dispatched(_) => None,
            };
            let on_worker = pinned.is_some();
            let cancellation_target = match &scheduled {
                ScheduledPython::Worker(call) => {
                    let target = call.target.clone();
                    let worker = call.worker.clone();
                    Arc::new(move || cancel_worker_python(worker.clone(), &target)) as Arc<dyn Fn() + Send + Sync>
                }
                ScheduledPython::Dispatched(call) => {
                    let cancellation = call.cancellation.clone();
                    Arc::new(move || cancellation.cancel())
                }
            };
            let mut first_error: Option<Error> = None;
            let iterator_slots = self.iterator_slots.clone();
            let iterator_cancellation = invocation.cancellation.clone();
            // Callback creation and each synchronous iterator step share one
            // business worker. Transport/ACK waits occupy no business thread.
            let first = None;
            let mut frames = CallbackReceiver {
                receiver,
                wake,
                first,
            };
            let body = async move {
                let mut scheduled = scheduled;
                match &mut scheduled {
                    ScheduledPython::Dispatched(call) => {
                        let created=(&mut call.result).await.ok_or_else(|| Error::Runtime(
                            "Python callback dispatcher closed before invocation".into()))?.map_err(callback_error);
                        if let Err(initial)=created {
                            // An unsupported already-started provider remains
                            // physically unconfirmed on its original activity.
                            // Never retire graph resources on creation error
                            // while that original completion is still pending.
                            if let Some(receipt)=call.completion.take() {
                                if let Some(Err(cleanup))=receipt.await {return Err(Error::Runtime(format!("{initial}; callback completion failed: {cleanup}")));}
                            }
                            return Err(initial);
                        }
                    }
                    ScheduledPython::Worker(call) => {
                        let value = call.worker.with_python(worker_callback.take().expect("worker callback"))
                            .map(Arc::new).map_err(callback_error)?;
                        *call.target.lock().unwrap() = Some(value);
                    }
                }
                let callback_completion=match &mut scheduled {
                    ScheduledPython::Dispatched(call)=>call.completion.take(),ScheduledPython::Worker(_)=>None,
                };
                // Fuse only an already-transferred synchronous iterator.
                // Awaitable results and emitter streams retain native receive/
                // ACK progress even when every Python business worker is busy.
                if on_worker { frames.first = frames.receiver.try_recv().ok(); }
                let native_handoff = on_worker && !matches!(&frames.first, Some(CallbackFrame::Iterator(_)));
                let on_worker = on_worker && !native_handoff;
                let consume = async move {
                let result = loop {
                    match frames.next().await {
                        Ok(CallbackFrame::Yield(fields)) => {
                            let fields=fields.resolve().await;
                            if first_error.is_none() {
                                let delivered = match fields {
                                    Ok(fields)=>if on_worker { emit_native(emit_async.clone(), fields).await }
                                        else { emit_async(fields).await },
                                    Err(error)=>Err(error),
                                };
                                if let Err(error) = delivered {
                                    first_error = Some(error);
                                    scheduled.cancel();
                                }
                            }
                        }
                        Ok(CallbackFrame::AcknowledgedYield(fields, ack)) => {
                            let fields=fields.resolve().await;
                            let result = if let Some(error) = &first_error {
                                Err(error.clone())
                            } else {match fields {
                                Ok(fields)=>if on_worker {emit_native(emit_async.clone(), fields).await}
                                    else {emit_async(fields).await},
                                Err(error)=>Err(error),
                            }};
                            if let Err(error) = &result {
                                if first_error.is_none() {
                                    first_error = Some(error.clone());
                                }
                            }
                            let failed = result.is_err();
                            ack.resolve(result);
                            if failed {
                                scheduled.cancel();
                            }
                        }
                        Ok(CallbackFrame::Iterator(iterator)) => {
                            let worker = match &scheduled {
                                ScheduledPython::Worker(call) => call.worker.clone(),
                                ScheduledPython::Dispatched(_) => match omni_native_runtime::bindings::business::PinnedWorker::new() {
                                    Ok(worker) => worker,
                                    Err(error) => break Err(callback_error(error)),
                                },
                            };
                            let result = if on_worker {
                                execute_iterator_on_worker(worker, iterator, emit_async.clone(), first_error.clone(),
                                    iterator_slots, iterator_cancellation, probe).await
                            } else {
                                execute_iterator_pinned(worker, iterator, emit_async.clone(), first_error.clone(),
                                    iterator_slots, iterator_cancellation, probe).await
                            };
                            break first_error.take().map_or(result, Err);
                        }
                        Ok(CallbackFrame::Done) => break first_error.take().map_or(Ok(()), Err),
                        Ok(CallbackFrame::Failed(error)) => {
                            break Err(first_error.take().unwrap_or(error))
                        }
                        Err(_) => {
                            break Err(first_error.take().unwrap_or_else(|| {
                                Error::Runtime(
                                    "Python business callback ended without completion".into(),
                                )
                            }))
                        }
                    }
                };
                result
                };
                let result=if native_handoff { run_native_forward(consume).await } else { consume.await };
                // Creation must stay independent of completion so callback
                // output can make ACK progress. Join the original completion
                // only after consuming the stream, including failure/restore.
                let completed=match callback_completion {
                    Some(receipt)=>receipt.await.ok_or_else(||Error::Runtime("Python callback physical completion stopped".into()))?
                        .map_err(callback_error),None=>Ok(()),
                };
                match (result,completed) {
                    (Ok(()),result)|(result,Ok(()))=>result,
                    (Err(initial),Err(cleanup))=>Err(Error::Runtime(format!("{initial}; callback completion failed: {cleanup}"))),
                }
            };
            // Creation and the first iterator advance share one pinned poll.
            // Queue the owner before subscribing so cancellation cannot overtake
            // creation; native delivery still uses the shared IO runtime.
            let future: crate::execution::registry::ForwardFuture = match pinned {
                Some(worker) => {
                    let result = worker.run(body).map_err(callback_error)?;
                    Box::pin(async move { result.await.ok_or_else(||
                        Error::Runtime("Python business continuation stopped".into()))? })
                },
                None => Box::pin(body),
            };
            let subscription = invocation.cancellation.subscribe(cancellation_target);
            Ok(Box::pin(async move {
                let result = future.await;
                drop(subscription);
                result
            }) as crate::execution::registry::ForwardFuture)
        })()
    }

}

#[pyclass(module = "omni_flow.control_flow._native")]
struct MemoryHookCompletion {
    ready: Mutex<Option<crate::support::promise::Resolver<Result<bool>>>>,
    task: Mutex<Option<Py<PyAny>>>,
    cancelled: AtomicBool,
}
impl MemoryHookCompletion {
    fn cancel_physical(&self, py: Python<'_>) -> PyResult<()> {
        self.cancelled.store(true, Ordering::Release);
        let task = self
            .task
            .lock()
            .unwrap()
            .as_ref()
            .map(|task| task.clone_ref(py));
        if let Some(task) = task {
            let task = task.bind(py);
            task.call_method0("get_loop")?
                .call_method1("call_soon_threadsafe", (task.getattr("cancel")?,))?;
        }
        Ok(())
    }
}
#[pymethods]
impl MemoryHookCompletion {
    fn bind_task(&self, py: Python<'_>, task: Py<PyAny>) -> PyResult<()> {
        let previous = self.task.lock().unwrap().replace(task.clone_ref(py));
        drop(previous);
        // Binding runs on the SDK loop before the new Task's first step.
        if self.cancelled.load(Ordering::Acquire) {
            task.call_method0(py, "cancel")?;
        }
        Ok(())
    }
    fn __call__(&self, py: Python<'_>, future: &Bound<'_, PyAny>) {
        let result = future
            .call_method0("result")
            .and_then(|value| value.extract::<bool>())
            .map_err(crate::python_public_transport::transport_callback_error);
        let ready = self.ready.lock().unwrap().take();
        let task = self.task.lock().unwrap().take();
        drop(task);
        if let Some(ready) = ready {
            py.without_gil(|| ready.resolve(result));
        }
    }
}

/// Opaque tensor/media/business objects cross the native scheduling boundary
/// as request-scoped handles; Rust owns their strong Python reference lifetime.
#[pyclass(name = "ObjectArena", module = "omni_flow.control_flow._native")]
struct PythonObjectArena {
    objects: Mutex<HashMap<RequestKey, HashMap<String, Py<PyAny>>>>,
    serial: AtomicU64,
}
#[pymethods]
impl PythonObjectArena {
    #[new]
    fn new() -> Self {
        Self {
            objects: Mutex::new(HashMap::new()),
            serial: AtomicU64::new(0),
        }
    }
    fn put(&self, request: &PythonRequestKey, value: Py<PyAny>) -> PyResult<String> {
        let request: RequestKey = request.request.clone();
        let identity = self.serial.fetch_add(1, Ordering::Relaxed).to_string();
        self.objects
            .lock()
            .unwrap()
            .entry(request)
            .or_default()
            .insert(identity.clone(), value);
        Ok(identity)
    }
    fn get(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        identity: &str,
    ) -> PyResult<Py<PyAny>> {
        let request: RequestKey = request.request.clone();
        self.objects
            .lock()
            .unwrap()
            .get(&request)
            .and_then(|objects| objects.get(identity))
            .map(|value| value.clone_ref(py))
            .ok_or_else(|| PyKeyError::new_err("opaque value is outside its request lifetime"))
    }
    fn release(&self, request: &PythonRequestKey) -> PyResult<usize> {
        let request: RequestKey = request.request.clone();
        // Object destructors may run Python callbacks; remove before dropping.
        let objects = self.objects.lock().unwrap().remove(&request);
        Ok(objects.map_or(0, |objects| objects.len()))
    }
    fn __len__(&self) -> usize {
        self.objects
            .lock()
            .unwrap()
            .values()
            .map(HashMap::len)
            .sum()
    }
}

#[pyclass(
    name = "ControlFlowEngine",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonControlFlowEngine {
    pub(crate) engine: ControlFlowEngine,
    pub(crate) initialization: Mutex<Option<Arc<request_initialization::RequestInitialization>>>,
    forwards: ForwardRegistry,
    memory: Option<Arc<crate::transport::memory_engine::MemoryEngineTransport>>,
    public: Option<Arc<crate::python_public_transport::PublicEngineTransport>>,
    _transport: Option<Arc<dyn crate::execution::ExecutionTransport>>,
    pub(crate) dispatcher: Arc<Mutex<Option<omni_native_runtime::bindings::dispatch::DispatchSender>>>,
    iterator_slots: Arc<omni_native_runtime::io::Semaphore>,
}
fn wrap_role_forward(
    engine: &ControlFlowEngine,
    forward: Arc<dyn Forward>,
    active: Option<&crate::python_hooks::PythonActiveCancelInterfaces>,
    interface: &str,
    has_cancel: bool,
) -> PyResult<Arc<dyn Forward>> {
    Ok(match active {
        Some(active) => {
            active.active.validate_async_queries().map_err(error)?;
            Arc::new(crate::extensions::RoleForward::for_engine(
                forward, active.active.clone(), interface.into(), has_cancel, engine))
        }
        None => forward,
    })
}

#[pymethods]
impl PythonControlFlowEngine {
    #[getter]
    fn max_work_items(&self) -> usize {
        self.engine.max_work_items()
    }
    #[setter]
    fn set_max_work_items(&self, value: usize) -> PyResult<()> {
        self.engine
            .set_max_work_items(value)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[new]
    #[pyo3(signature=(plan,graph_id="default",local_role=None,worker_count=4,max_pending_activations=4096,max_work_items=100000,transport=None,max_pending_controls=256))]
    fn new(
        py: Python<'_>,
        plan: &PythonCompiledGraph,
        graph_id: &str,
        local_role: Option<String>,
        worker_count: usize,
        max_pending_activations: usize,
        max_work_items: usize,
        transport: Option<&Bound<'_, PyAny>>,
        max_pending_controls: usize,
    ) -> PyResult<Self> {
        if graph_id.is_empty() {
            return Err(PyValueError::new_err("graph_id must not be empty"));
        }
        if worker_count == 0
            || max_pending_activations == 0
            || max_pending_controls == 0
            || max_work_items == 0
        {
            return Err(PyValueError::new_err(
                "request admission limits must be positive",
            ));
        }
        let forwards = ForwardRegistry::new();
        let mut network = None;
        let mut memory = None;
        let mut public = None;
        let adapter = match transport {
            Some(transport)
                if transport.is_instance_of::<crate::python_transport::PythonNativeTransport>() =>
            {
                let transport =
                    transport.extract::<PyRef<crate::python_transport::PythonNativeTransport>>()?;
                let native = crate::transport::engine_adapter::EngineTransport::new(
                    transport.network.clone(),
                    graph_id.into(),
                    &plan.plan,
                    local_role.as_deref().ok_or_else(|| {
                        PyValueError::new_err("network execution requires local_role")
                    })?,
                );
                network = Some(native.clone());
                Some(native as Arc<dyn crate::execution::ExecutionTransport>)
            }
            Some(transport)
                if transport
                    .is_instance_of::<crate::python_public_transport::PythonMemoryTransport>() =>
            {
                let transport = transport
                    .extract::<PyRef<crate::python_public_transport::PythonMemoryTransport>>()?;
                let native = crate::transport::memory_engine::MemoryEngineTransport::new(
                    transport.core.clone(),
                    graph_id.into(),
                    &plan.plan,
                    local_role.clone(),
                );
                memory = Some(native.clone());
                Some(native as Arc<dyn crate::execution::ExecutionTransport>)
            }
            Some(transport)
                if transport
                    .is_instance_of::<crate::python_public_transport::PythonPublicTransport>() =>
            {
                let transport = transport
                    .extract::<PyRef<crate::python_public_transport::PythonPublicTransport>>()?;
                let event_loop = py
                    .import("omni_flow.control_flow.sdk.transport_zmq")?
                    .getattr("_loop_context")?
                    .call0()?
                    .unbind();
                let native = transport.engine_adapter(
                    graph_id.into(),
                    &plan.plan,
                    local_role.as_deref().unwrap_or(""),
                    event_loop,
                );
                public = Some(native.clone());
                Some(native as Arc<dyn crate::execution::ExecutionTransport>)
            }
            Some(_) => {
                return Err(PyValueError::new_err(
                    "unsupported native execution transport",
                ))
            }
            None => None,
        };
        let options = EngineOptions {
            graph_id: graph_id.into(),
            local_role,
            worker_count,
            max_pending_activations,
            max_pending_controls,
            max_work_items,
            #[cfg(test)]
            retirement_ttls: None,
        };
        let engine = py
            .without_gil(|| {
                ControlFlowEngine::new(
                    plan.plan.clone(),
                    forwards.clone(),
                    options,
                    adapter.clone(),
                )
            })
            .map_err(error)?;
        // Diagnostics are an explicit startup binding. An enabled Python log
        // sink remains visible to native export validation.
        if crate::runtime::diagnostics::enabled() {
        engine
            .set_runtime_diagnostics(Arc::new(|messages| {
                omni_native_runtime::bindings::python::with_python(|py| {
                    let result = (|| -> PyResult<()> {
                        let logger = py
                            .import("omni_flow.control_flow.tests.reducer_diagnostics")?
                            .getattr("logger")?;
                        for message in messages {
                            logger.call_method1("info", (message,))?;
                        }
                        Ok(())
                    })();
                    if let Err(error) = result {
                        error.print(py);
                    }
                })
            }))
            .map_err(error)?;
        }
        if let Some(adapter) = &network {
            adapter.attach(&engine);
        }
        if let Some(adapter) = &memory {
            adapter.attach(&engine);
        }
        if let Some(adapter) = &public {
            adapter.attach(&engine);
        }
        Ok(Self {
            engine,
            initialization: Mutex::new(None),
            forwards,
            memory,
            public,
            _transport: adapter,
            dispatcher: Arc::new(Mutex::new(None)),
            iterator_slots: Arc::new(omni_native_runtime::io::Semaphore::new(worker_count)),
        })
    }
    fn set_handler_registration(&self, callback: Py<PyAny>) -> PyResult<()> {
        if let Some(adapter) = &self.public {
            adapter.set_registration_hook(self.engine.downgrade(), callback);
        } else if let Some(adapter) = &self.memory {
            adapter.set_registration_hook(crate::python_registered_handlers::hook(
                self.engine.downgrade(),
                callback,
            ));
        } else {
            return Err(PyValueError::new_err(
                "SDK registration requires a public native transport",
            ));
        }
        Ok(())
    }
    fn set_callback_dispatcher(&self, port: &omni_native_runtime::bindings::dispatch::NativeDispatchPort) -> PyResult<()> {
        if self.engine.context_count() != 0 {
            return Err(PyRuntimeError::new_err("callback dispatcher must be bound before requests"));
        }
        *self.dispatcher.lock().unwrap() = Some(port.sender()?);
        Ok(())
    }
    #[pyo3(signature=(node,implementation,active=None,interface="",has_cancel=false,worker_count=None))]
    fn register_rust_forward(&self,node:&str,implementation:&crate::python_extensions::PythonImplementation,
        active:Option<&crate::python_hooks::PythonActiveCancelInterfaces>,interface:&str,has_cancel:bool,worker_count:Option<usize>)->PyResult<()> {
        let crate::extensions::Implementation::Forward(forward)=&implementation.implementation else {
            return Err(pyo3::exceptions::PyTypeError::new_err("expected a Rust forward implementation"));
        };
        let domain=self.engine.interface_execution_domain(if interface.is_empty(){node}else{interface},worker_count).map_err(error)?;
        let forward=Arc::new(crate::extensions::DomainForward {forward:forward.clone(),domain});
        let wrapped = wrap_role_forward(&self.engine, forward, active, interface, has_cancel)?;
        self.forwards.register(node, wrapped).map_err(error)?;
        Ok(())
    }
    #[pyo3(signature=(node,callback,synchronous=false,dispatch=false,active=None,interface="",has_cancel=false))]
    fn register_forward(
        &self,
        node: &str,
        callback: Py<PyAny>,
        synchronous: bool,
        dispatch: bool,
        active: Option<&crate::python_hooks::PythonActiveCancelInterfaces>,
        interface: &str,
        has_cancel: bool,
    ) -> PyResult<()> {
        let forward: Arc<dyn Forward> = Arc::new(PythonForward {
            callback: Arc::new(callback),
            synchronous,
            dispatch,
            dispatcher: self.dispatcher.clone(),
            iterator_slots: self.iterator_slots.clone(),
        });
        let wrapped = wrap_role_forward(&self.engine, forward, active, interface, has_cancel)?;
        self.forwards.register(node, wrapped).map_err(error)?;
        Ok(())
    }
    fn set_timeline_recorder(
        &self,
        recorder: &crate::python_observability::NativeTimelineRecorder,
    ) -> PyResult<()> {
        self.engine
            .set_timeline_recorder(recorder.recorder.clone())
            .map_err(error)
    }
    #[getter]
    fn scheduler(&self) -> crate::python_runtime_activity::PythonGCScheduler {
        crate::python_runtime_activity::PythonGCScheduler {
            scheduler: self.engine.scheduler(),
        }
    }
    fn set_scheduler(
        &self,
        scheduler: &crate::python_runtime_activity::PythonGCScheduler,
    ) -> PyResult<()> {
        self.engine
            .set_scheduler(scheduler.scheduler.clone())
            .map_err(error)
    }
    fn cancel_priors(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        callback: Py<PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let request: RequestKey = request.request.clone();
        let priors = self
            .engine
            .scheduler()
            .prior_gc_ids(request.session_id(), request.gc_id());
        let errors: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
        let exception = errors.clone();
        future_to_python_with_error(
            py,
            async move {
                for gc in priors {
                    let prior = RequestKey::new(request.session_id(), gc)?;
                    let received = omni_native_runtime::bindings::python::with_python(|py| -> crate::Result<_> {
                        let raw = Py::new(
                            py,
                            PythonRequestKey {
                                request: prior.clone(),
                            },
                        )
                        .map_err(callback_error)?;
                        let future = callback.call1(py, (raw,)).map_err(|failure| {
                            let native = callback_error(failure.clone_ref(py));
                            let previous = errors.lock().unwrap().replace(failure);
                            drop(previous);
                            native
                        })?;
                        context::sdk_completion(py, future.bind(py), errors.clone())
                            .map_err(callback_error)
                    })?;
                    received.await.ok_or_else(|| {
                        Error::Runtime("prior cancellation SDK owner stopped".into())
                    })??;
                }
                Ok(Value::Null)
            },
            move |failure| {
                omni_native_runtime::bindings::python::with_python(|py| {
                    let original = exception.lock().unwrap().take();
                    original.map_or_else(|| error(failure), |original| original.clone_ref(py))
                })
            },
        )
    }
    fn wait_cancelled(
        &self,
        py: Python<'_>,
        requests: Vec<Py<PythonRequestKey>>,
    ) -> PyResult<Py<PyAny>> {
        let requests: Vec<RequestKey> = requests
            .iter()
            .map(|request| request.borrow(py).request.clone())
            .collect();
        let engine = self.engine.clone();
        future_to_python(py, async move {
            for request in requests {
                if let Some(context) = engine.context_for_request(&request) {
                    if context.remote {
                        context.wait_remote_idle().await;
                    } else {
                        context.wait_finished().await;
                    }
                }
            }
            Ok(Value::Null)
        })
    }
    fn set_memory_hooks(
        &self,
        py: Python<'_>,
        names: Vec<String>,
        callback: Py<PyAny>,
        transport: Py<PyAny>,
        default_type: Py<pyo3::types::PyType>,
    ) -> PyResult<()> {
        let memory = self
            .memory
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("SDK memory hooks require an in-memory engine"))?;
        let selection =
            crate::python_public_transport::MemoryHookSelection::new(py, transport, default_type)?;
        memory.set_sdk_hook_selection(Arc::new(move |name| {
            omni_native_runtime::bindings::python::with_python(|py| selection.requires_hook(py, name))
                .map_err(crate::python_public_transport::transport_callback_error)
        }));
        let asynchronous = Arc::new(callback.clone_ref(py));
        memory.set_sdk_async_hooks(
            names.iter().cloned().collect(),
            Arc::new(move |name, payload, cancellation| {
                let callback = asynchronous.clone();
                Box::pin(async move {
                    let future = omni_native_runtime::bindings::python::with_python(|py| -> Result<_> {
                        let raw =
                            crate::python_public_transport::memory_sdk_payload(py, &name, &payload)
                                .map_err(callback_error)?;
                        let (ready, done) = crate::support::promise::promise();
                        let completion = Arc::new(
                            Py::new(
                                py,
                                MemoryHookCompletion {
                                    ready: Mutex::new(Some(ready)),
                                    task: Mutex::new(None),
                                    cancelled: AtomicBool::new(false),
                                },
                            )
                            .map_err(crate::python_public_transport::transport_callback_error)?,
                        );
                        let subscription = cancellation.map(|token| {
                            let completion = completion.clone();
                            token.subscribe(Arc::new(move || {
                                omni_native_runtime::bindings::python::with_python(|py| {
                                    let _ = completion.borrow(py).cancel_physical(py);
                                })
                            }))
                        });
                        callback
                            .call1(py, (name, raw, completion.clone_ref(py)))
                            .map_err(crate::python_public_transport::transport_callback_error)?;
                        Ok((completion, subscription, done))
                    })?;
                    let (physical, subscription, done) = future;
                    let result = done.await.ok_or_else(|| {
                        Error::Runtime("memory SDK completion owner stopped".into())
                    })?;
                    drop(subscription);
                    drop(physical);
                    result
                })
            }),
        );
        memory.set_sdk_hooks(
            names.into_iter().collect(),
            Arc::new(move |name, payload| {
                omni_native_runtime::bindings::python::with_python(|py| {
                    let raw =
                        crate::python_public_transport::memory_sdk_payload(py, &name, &payload)
                            .map_err(callback_error)?;
                    let future = callback
                        .call1(py, (name, raw))
                        .map_err(crate::python_public_transport::transport_callback_error)?;
                    future
                        .call_method0(py, "result")
                        .and_then(|value| value.bind(py).extract::<bool>())
                        .map_err(crate::python_public_transport::transport_callback_error)
                })
            }),
        );
        Ok(())
    }
    fn set_cancel_probe(&self, callback: Py<PyAny>) -> PyResult<()> {
        let callback = Arc::new(callback);
        let dispatcher = self.dispatcher.clone();
        self.engine.set_async_cancel_probe(Arc::new(move |request, cancellation| {
            let callback = callback.clone();
            let dispatcher = dispatcher.clone();
            Box::pin(async move {
                let dispatcher = dispatcher.lock().unwrap().clone()
                    .ok_or_else(|| Error::Runtime("Python owner loop dispatcher is not bound".into()))?;
                let call = dispatcher.call_async(move |py| {
                    callback.call1(py, (PythonRequestKey {request},))
                }, |py, result| {
                    result.and_then(|value|value.bind(py).is_truthy()).map_err(callback_error)
                }).map_err(Error::Runtime)?;
                let cancel = call.cancellation.clone();
                let subscription = cancellation.subscribe(Arc::new(move || cancel.cancel()));
                let result = call.result.await.ok_or_else(|| Error::Runtime(
                    "Python policy dispatcher closed before completion".into()))?;
                drop(subscription);
                result
            })
        })).map_err(error)
    }
    #[pyo3(signature=(uncertain=None,cancelled=None,native_service=None,active_interfaces=None,native_capacity_waiters=None))]
    fn set_resource_callbacks(
        &self,
        py:Python<'_>,
        uncertain: Option<Py<PyAny>>,
        cancelled: Option<Py<PyAny>>,
        native_service: Option<&Bound<'_,pyo3::types::PyCapsule>>,
        active_interfaces: Option<&crate::python_hooks::PythonActiveCancelInterfaces>,
        native_capacity_waiters: Option<&crate::python_public_transport::PythonPublicTransport>,
    ) -> PyResult<()> {
        for callback in [&uncertain,&cancelled].into_iter().flatten() {
            require_async_hook(py,callback,"resource callback")?;
        }
        let capacity_waiters=native_capacity_waiters.map(|transport|transport.network.clone());
        let native_cancel = match (native_service,active_interfaces) {
            (None,None) => None,
            (Some(service),Some(active)) => Some((
                omni_flow_data_flow_v2::sdk::bridge::ClientBridge::new(
                    omni_native_runtime::bindings::service_abi::import_capsule(service)?),
                active.active.clone())),
            _ => return Err(PyValueError::new_err("native resource cancellation requires its service and active-interface owner")),
        };
        use omni_native_runtime::service_abi::ExecutionContract;
        let mut effects = ExecutionContract::NATIVE;
        if uncertain.is_some() || cancelled.is_some() {
            effects = effects.union(ExecutionContract::PYTHON_RUNTIME);
        }
        if let Some((client, _)) = &native_cancel {
            effects = effects.union(client.execution_contract());
        }
        let uncertain = uncertain.map(Arc::new);
        let cancelled = cancelled.map(Arc::new);
        let dispatcher = self.dispatcher.clone();
        self.engine
            .set_native_context_initializer_with_contract(Arc::new(move |context| {
                let request = context.request.clone();
                if let Some(callback) = &uncertain {
                    let callback = callback.clone();
                    let owner = Arc::downgrade(context);
                    let dispatcher = dispatcher.clone();
                    context.register_resource_uncertain(Arc::new(move |reason| {
                        let context = owner.upgrade().ok_or(Error::Settled)?;
                        dispatch_resource_hook(context, &dispatcher, callback.clone(), Some(reason))
                    }))?;
                }
                if let Some((client,active)) = &native_cancel {
                    let client=client.clone();
                    let request=request.clone();
                    let active=active.clone();
                    let owner=Arc::downgrade(context);
                    let subscription=context.cancellation_token().subscribe(Arc::new(move || {
                        active.mark_cancelled_reason(&request,"request fenced");
                        let Some(context)=owner.upgrade() else {return;};
                        // One terminal control flight per request, reserved by
                        // this subscription. It must not be rejected because
                        // ordinary control admission is saturated.
                        if let Err(error)=context.acquire_activity("control") {
                            context.fail(error.to_string());return;
                        }
                        let client=client.clone();
                        let request=request.clone();
                        crate::support::task::Task::spawn_background(async move {
                            if let Err(error)=client.interrupt_capacity_waits(request.gc_id(),Some(request.session_id())).await {
                                let error=Error::Runtime(error.to_string());
                                context.record_cleanup_error(error.clone());
                                context.fail_error_async(error).await;
                            }
                            context.release_control();
                        });
                    }));
                    context.register_finalizer(Box::new(move || {drop(subscription);Ok(())}))?;
                }
                if let Some(waiters)=&capacity_waiters {
                    let waiters=waiters.clone();
                    let subscription=context.cancellation_token().subscribe(Arc::new(move || {
                        // This is a local notification on the existing native
                        // capacity owners, not an MM call or Python callback.
                        waiters.wake_capacity_waiters();waiters.handlers.wake_capacity();
                    }));
                    context.register_finalizer(Box::new(move || {drop(subscription);Ok(())}))?;
                }
                if let Some(callback) = &cancelled {
                    let callback = callback.clone();
                    let owner = Arc::downgrade(context);
                    let dispatcher = dispatcher.clone();
                    let subscription = context.cancellation_token().subscribe(Arc::new(move || {
                        let Some(context) = owner.upgrade() else { return; };
                        if let Err(error) = dispatch_resource_hook(context.clone(), &dispatcher, callback.clone(), None) {
                            context.record_cleanup_error(error.clone());
                            context.fail(error.to_string());
                        }
                    }));
                    context.register_finalizer(Box::new(move || { drop(subscription); Ok(()) }))?;
                }
                Ok(())
            }), effects)
            .map_err(error)
    }
    #[pyo3(signature=(admission,callback,graph_id,resources=None,pre_cleanup=None,leases=None,*,shutdown=None,memory_manager=None,lease_factory=None,lease_cancel=None,lifecycle=None,default_pre_cleanup=false,default_finalize=false))]
    fn set_role_boundary(
        &self,
        py: Python<'_>,
        admission: &crate::python_roles::PythonRoleAdmission,
        callback: Py<PyAny>,
        graph_id: String,
        resources: Option<&crate::python_resources::PythonRequestResourceCoordinator>,
        pre_cleanup: Option<Py<PyAny>>,
        leases: Option<&crate::python_lease::PythonRoleLeaseBoundary>,
        shutdown: Option<&crate::python_shutdown::PythonRoleShutdown>,
        memory_manager: Option<&Bound<'_, PyAny>>,
        lease_factory: Option<Py<PyAny>>,
        lease_cancel: Option<Py<PyAny>>,
        lifecycle: Option<&crate::python_role_lifecycle::PythonRoleLifecycle>,
        default_pre_cleanup: bool,
        default_finalize: bool,
    ) -> PyResult<()> {
        // Validate the actual bound callable before installing any initializer.
        // An async function's body is dispatched and joined by the original
        // finalizer; no synchronous IO fallback or paired-method substitution.
        require_async_hook(py, &callback, "role boundary callback")?;
        if let Some(callback) = &pre_cleanup {
            require_async_hook(py, callback, "role boundary pre_cleanup")?;
        }
        let lifecycle = lifecycle.map(|value| value.inner.clone());
        if (default_pre_cleanup || default_finalize) && lifecycle.is_none() {
            return Err(PyValueError::new_err("native default cleanup requires RoleLifecycle"));
        }
        let admission = admission.admission.clone();
        self.engine
            .set_downstream_wait_counter(admission.downstream_wait_counter());
        let callback = Arc::new(callback);
        let dispatcher = self.dispatcher.clone();
        let resources = resources.map(|value| value.manager.clone());
        let pre_cleanup = pre_cleanup.map(Arc::new);
        let leases = leases.map(|value| value.boundary.as_ref().unwrap().clone());
        let initialization = resources.clone().map(|resources|
            request_initialization::RequestInitialization::new(resources, leases.clone(),
                shutdown, memory_manager, lease_factory, lease_cancel, self.dispatcher.clone()))
            .transpose()?.map(Arc::new);
        use omni_native_runtime::service_abi::ExecutionContract;
        let mut effects = ExecutionContract::NATIVE;
        if !default_finalize || (!default_pre_cleanup && pre_cleanup.is_some()) {
            effects = effects.union(ExecutionContract::PYTHON_RUNTIME);
        }
        if let Some(owner) = &lifecycle { effects = effects.union(owner.execution_contract()); }
        if let Some(owner) = &resources { effects = effects.union(owner.execution_contract()); }
        if leases.is_some() { effects = effects.union(ExecutionContract::UNVERIFIED); }
        // Both exports use the same initializer implementation. Native exports
        // capture immutable execution bindings while preserving the original owners.
        let has_python_cleanup = !default_finalize || (!default_pre_cleanup && pre_cleanup.is_some());
        let make_initializer = move |
            resources: Option<crate::roles::resources::RequestResourceCoordinator>,
            before: RoleCleanupBinding,
            finalize: RoleCleanupBinding,
            leases: Option<crate::roles::lease_boundary::RoleLeaseBoundary>,
        | -> crate::execution::ContextInitializer {
            let admission = admission.clone();
            let graph_id = graph_id.clone();
            Arc::new(move |context| {
                let origin = !context.remote;
                let request = context.request.clone();
                let final_request = request.clone();
                let final_admission = admission.clone();
                let final_manager = resources.clone();
                let final_leases = leases.clone();
                let before = before.clone();
                let finalize = finalize.clone();
                crate::roles::context_initialization::initialize_with_cleanup(
                    context, &admission,
                    || if context.remote {
                        admission.retain_context(&request, &graph_id)
                    } else { admission.try_admit(&request, &graph_id) },
                    |_| resources.as_ref().map(|manager| manager.start_generation(request.clone())).transpose(),
                    |grant, gate| {
                        let Some(manager) = &resources else { return Ok(()); };
                        let gate = gate.as_ref().unwrap();
                        manager.mark_origin_active(&request, origin);
                        let capacity_admission = admission.clone();
                        let capacity_request = request.clone();
                        let generation = grant.generation;
                        let capacity_gate = Arc::downgrade(gate);
                        manager.set_capacity_release_with_contract(gate, Arc::new(move || {
                            if capacity_gate.upgrade().is_some_and(|gate| !gate.terminal_requested()) {
                                capacity_admission.release_idle_capacity(&capacity_request, generation);
                            } else { capacity_admission.release_running(&capacity_request, generation); }
                            Ok(())
                        }), ExecutionContract::NATIVE)?;
                        let idle_manager = manager.clone();
                        let idle_gate = gate.clone();
                        context.register_idle_releaser(Arc::new(move |completion| {
                            idle_manager.idle_release(&idle_gate)?.subscribe(completion);
                            Ok(())
                        }))?;
                        let uncertain_manager = manager.clone();
                        let uncertain_request = request.clone();
                        let uncertain_leases = leases.clone();
                        context.register_resource_uncertain(Arc::new(move |reason| {
                            if let Some(leases) = &uncertain_leases {
                                leases.quarantine(&uncertain_request, reason.clone());
                            }
                            uncertain_manager.quarantine(&uncertain_request, reason);
                            Ok(())
                        }))
                    },
                    resources.is_some(),
                    move |grant, gate| Box::pin(async move {
                        let request = final_request;
                        if let Some(manager) = final_manager {
                            let gate = gate.unwrap();
                            if let Some(reason) = manager.quarantine_reason(&request) {
                                return Err(Error::Runtime(format!("resource release quarantined: {reason}")));
                            }
                            let mut errors = vec![];
                            if let Err(error) = before.run(request.clone(), Some(origin), false).await {
                                errors.push(error.to_string());
                            }
                            if let Some(leases) = final_leases {
                                match leases.finish(&request).await {
                                    Some(Ok(())) => {},
                                    Some(Err(error)) => errors.push(error.to_string()),
                                    None => errors.push("lease finish owner stopped".into()),
                                }
                            }
                            let release = manager.terminal_release(&gate)?.wait().await
                                .unwrap_or_else(||Err(Error::Runtime("terminal release owner stopped".into())));
                            if let Err(error) = release { errors.push(error.to_string()); }
                            if !errors.is_empty() {
                                let reason = errors.join("; ");
                                manager.quarantine(&request, reason.clone());
                                return Err(Error::Runtime(reason));
                            }
                            let result = finalize.run(request.clone(), Some(origin), true).await;
                            if result.is_ok() {
                                manager.mark_origin_active(&request, false);
                                final_admission.release(&request, grant.generation);
                            } else if let Err(error) = &result {
                                manager.quarantine(&request, error.to_string());
                            }
                            result
                        } else {
                            before.run(request.clone(), Some(origin), false).await?;
                            let final_origin = matches!(&finalize, RoleCleanupBinding::Default(_)).then_some(origin);
                            let result = finalize.run(request.clone(), final_origin, true).await;
                            if result.is_ok() { final_admission.release(&request, grant.generation); }
                            result
                        }
                    }),
                )
            })
        };
        let before = if default_pre_cleanup {
            RoleCleanupBinding::Default(lifecycle.as_ref().unwrap().clone())
        } else if let Some(callback) = pre_cleanup {
            RoleCleanupBinding::Business {callback, dispatcher: dispatcher.clone()}
        } else { RoleCleanupBinding::Empty };
        let finalize = if default_finalize {
            RoleCleanupBinding::Default(lifecycle.as_ref().unwrap().clone())
        } else { RoleCleanupBinding::Business {callback, dispatcher} };
        let initializer = make_initializer(resources.clone(), before, finalize, leases.clone());
        let export = Arc::new(move || {
            if has_python_cleanup {
                return Err(Error::Runtime("native role boundary contains Python business cleanup".into()));
            }
            let leases = leases.as_ref().map(|owner| owner.native_snapshot()).transpose()?;
            let resources = resources.as_ref().map(|owner| owner.native_snapshot()).transpose()?;
            let lifecycle = lifecycle.as_ref().map(|owner| owner.native_snapshot()).transpose()?;
            let mut contract = ExecutionContract::NATIVE;
            if let Some(owner) = &resources { contract = contract.union(owner.execution_contract()); }
            if let Some(owner) = &lifecycle { contract = contract.union(owner.execution_contract()); }
            if let Some(owner) = &leases { contract = contract.union(owner.execution_contract()); }
            contract.require_native_framework("role boundary export", false).map_err(Error::Runtime)?;
            let before = if default_pre_cleanup {
                RoleCleanupBinding::Default(lifecycle.as_ref().unwrap().clone())
            } else { RoleCleanupBinding::Empty };
            let finalize = RoleCleanupBinding::Default(lifecycle.unwrap());
            Ok((make_initializer(resources, before, finalize, leases), contract))
        });
        self.engine.add_native_context_initializer_with_export(initializer, effects, export).map_err(error)?;
        *self.initialization.lock().unwrap() = initialization.clone();
        if let Some(initialization) = initialization {
            let effects = initialization.execution_contract();
            let ordinary = initialization.clone();
            self.engine.set_async_context_initializer_with_export(Arc::new(move |context| {
                let initialization = ordinary.clone();
                Box::pin(async move { initialization.run(context).await })
            }), effects, Arc::new(move || {
                let initialization = Arc::new(initialization.native_only_export()?);
                let effects = initialization.execution_contract();
                let initializer: crate::execution::engine::AsyncContextInitializer = Arc::new(move |context| {
                    let initialization = initialization.clone();
                    Box::pin(async move { initialization.run(context).await })
                });
                Ok((initializer, effects))
            })).map_err(error)?;
        }
        Ok(())
    }
    #[pyo3(signature=(request,graph_call,inputs,user_meta=None,setup=None,*,retain_results=false))]
    fn start_graph_call(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        graph_call: &str,
        inputs: &Bound<'_, PyAny>,
        user_meta: Option<&Bound<'_, PyAny>>,
        setup: Option<Py<PyAny>>,
        retain_results: bool,
    ) -> PyResult<PythonGraphCallHandle> {
        let request = request.request.clone();
        let (inputs,user_meta,rename,setup)=prepare_origin_start(inputs,user_meta,setup,retain_results)?;
        let handle = py
            .without_gil(|| {
                self.engine.start_graph_call_with_setup(
                    request, graph_call, inputs, user_meta, rename, setup,
                )
            })
            .map_err(error)?;
        Ok(PythonGraphCallHandle { handle, result_binding:None })
    }
    #[pyo3(signature=(event_loop,port,request,graph_call,inputs,user_meta=None,setup=None,*,retain_results=false))]
    fn start_graph_call_async(
        &self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        request: &PythonRequestKey, graph_call: String, inputs: &Bound<'_,PyAny>,
        user_meta: Option<&Bound<'_,PyAny>>, setup: Option<Py<PyAny>>, retain_results: bool,
    ) -> PyResult<Py<PyAny>> {
        let request=request.request.clone();let engine=self.engine.clone();
        let (inputs,user_meta,rename,setup)=prepare_origin_start(inputs,user_meta,setup,retain_results)?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {engine.start_graph_call_with_setup_async(request,&graph_call,inputs,user_meta,rename,setup,None).await},
            |handle,py|Ok(Py::new(py,PythonGraphCallHandle {handle,result_binding:None})?.into_any()),error,||Ok(()))
    }
    #[pyo3(signature=(request,graph_call,inputs,payload_lease,user_meta=None,setup=None,*,retain_results=false))]
    fn prepare_graph_start(
        &self,request:&PythonRequestKey,graph_call:String,inputs:&Bound<'_,PyAny>,
        payload_lease:Py<crate::python_payload::PythonPayloadLease>,user_meta:Option<&Bound<'_,PyAny>>,
        setup:Option<Py<PyAny>>,retain_results:bool,
    )->PyResult<python_start_owner::PythonStartOwner> {
        let request=request.request.clone();let engine=self.engine.clone();
        let (inputs,user_meta,rename,setup)=match prepare_origin_start(inputs,user_meta,setup,retain_results) {
            Ok(prepared)=>prepared,
            Err(error)=>{payload_lease.borrow(inputs.py()).abort();return Err(error);}
        };
        let context=Arc::new(Mutex::new(None));let observed=context.clone();
        Ok(python_start_owner::PythonStartOwner::new(Box::pin(async move {
            engine.start_graph_call_prepared_owned(request,&graph_call,inputs,user_meta,rename,setup,Some(observed)).await
        }),payload_lease,context))
    }
    fn receive(&self, py: Python<'_>, event: &Bound<'_, PyAny>, target: &str) -> PyResult<()> {
        let event = crate::python_runtime_codec::event_from_python(event)?;
        py.without_gil(|| self.engine.receive(event, target))
            .map_err(error)
    }
    fn receive_work_async(&self, py: Python<'_>, batch: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let event = crate::python_runtime_codec::event_from_python(batch)?;
        let crate::protocol::Event::WorkBatch(batch) = event else {
            return Err(PyValueError::new_err("expected WorkBatch"));
        };
        let engine = self.engine.clone();
        future_to_python(py, async move {
            engine.receive_work_async(batch).await?;
            Ok(Value::Null)
        })
    }
    fn receive_work(&self, py: Python<'_>, batch: &Bound<'_, PyAny>) -> PyResult<()> {
        let event = crate::python_runtime_codec::event_from_python(batch)?;
        let crate::protocol::Event::WorkBatch(batch) = event else {
            return Err(PyValueError::new_err("expected WorkBatch"));
        };
        py.without_gil(|| self.engine.receive_work(batch))
            .map_err(error)
    }
    fn cancel_gc(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        reason: &str,
    ) -> PyResult<bool> {
        let request = request.request.clone();
        Ok(py.without_gil(|| self.engine.cancel_gc(&request, reason)))
    }
    #[pyo3(signature=(request,node,graph_id,user_meta=None))]
    fn bootstrap_remote_handler(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        node: &str,
        graph_id: &str,
        user_meta: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let request = request.request.clone();
        let user_meta = user_meta
            .map(crate::python_payload::fields_from_python)
            .transpose()?
            .unwrap_or_default();
        py.without_gil(|| {
            self.engine
                .bootstrap_remote_handler(request, node, graph_id, user_meta)
        })
        .map_err(error)?;
        Ok(())
    }
    #[pyo3(signature=(request,node,graph_id,graph_call=None,user_meta=None,setup=None))]
    fn attach_remote_graph_call(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        node: &str,
        graph_id: &str,
        graph_call: Option<&str>,
        user_meta: Option<&Bound<'_, PyAny>>,
        setup: Option<Py<PyAny>>,
    ) -> PyResult<context::PythonGraphCallContext> {
        let request = request.request.clone();
        let meta = user_meta
            .map(crate::python_payload::fields_from_python)
            .transpose()?
            .unwrap_or_default();
        let setup = setup.map(|callback| {
            Arc::new(move |context: &Arc<crate::execution::GraphCallContext>| {
                omni_native_runtime::bindings::python::with_python(|py| {
                    callback
                        .call1(py, (context::PythonGraphCallContext::new(context.clone()),))
                        .map(|_| ())
                        .map_err(callback_error)
                })
            }) as crate::execution::ContextInitializer
        });
        let context = py
            .without_gil(|| {
                self.engine.bootstrap_remote_handler_prepared(
                    request, node, graph_id, graph_call, meta, setup, false,
                )
            })
            .map_err(error)?;
        Ok(context::PythonGraphCallContext::new(context))
    }
    #[pyo3(signature=(event_loop,port,request,node,graph_id,graph_call=None,user_meta=None,setup=None))]
    fn attach_remote_graph_call_async(
        &self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        request: &PythonRequestKey, node: String, graph_id: String, graph_call: Option<String>,
        user_meta: Option<&Bound<'_,PyAny>>, setup: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let meta = user_meta
            .map(crate::python_payload::fields_from_python)
            .transpose()?
            .unwrap_or_default();
        let setup = setup.map(|callback| {
            Arc::new(move |context: &Arc<crate::execution::GraphCallContext>| {
                omni_native_runtime::bindings::python::with_python(|py| {
                    callback
                        .call1(py, (context::PythonGraphCallContext::new(context.clone()),))
                        .map(|_| ())
                        .map_err(callback_error)
                })
            }) as crate::execution::ContextInitializer
        });
        let engine=self.engine.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {engine.bootstrap_remote_handler_prepared_async(request,&node,&graph_id,graph_call.as_deref(),meta,setup,false).await},
            |context,py|Ok(Py::new(py,context::PythonGraphCallContext::new(context))?.into_any()),error,||Ok(()))
    }
    fn detached_context(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        graph_call: &str,
        meta: &Bound<'_, PyAny>,
    ) -> PyResult<context::PythonGraphCallContext> {
        let request = request.request.clone();
        let meta = crate::python_payload::fields_from_python(meta)?;
        let context = py
            .without_gil(|| {
                self.engine
                    .attach_remote_graph_call_prepared(request, graph_call, meta, None, false)
            })
            .map_err(error)?;
        Ok(context::PythonGraphCallContext::new(context))
    }
    fn close_graph_call(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let engine = self.engine.clone();
        future_to_python(py, async move {
            if let Some(context) = engine.context_for_request(&request) {
                if context.remote {
                    context
                        .close_remote_physical()
                        .await
                        .ok_or_else(|| Error::Runtime("remote close owner stopped".into()))??;
                } else {
                    context.wait_finished().await;
                    context
                        .wait_drained()
                        .await
                        .ok_or_else(|| Error::Runtime("request drain owner stopped".into()))??;
                }
            }
            Ok(Value::Null)
        })
    }
    fn retire_remote(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let engine = self.engine.clone();
        future_to_python(py, async move {
            engine.retire_remote_graph_call_when_idle(&request).await?;
            Ok(Value::Null)
        })
    }
    #[pyo3(signature=(request,reason,wait=true))]
    fn cancel_gc_and_drain(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        reason: String,
        wait: bool,
    ) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let context = py.without_gil(|| self.engine.context_for_request(&request));
        future_to_python(py, async move {
            if let Some(context) = context {
                context.cancel(&reason);
                if wait {
                    let completion = if context.is_remote() {
                        context.close_remote_physical()
                    } else {
                        context.wait_drained()
                    };
                    completion.await
                        .ok_or_else(|| Error::Runtime("cancel drain owner stopped".into()))??;
                }
            }
            Ok(Value::Null)
        })
    }
    fn cancel_session(&self, py: Python<'_>, session: &str, reason: &str) -> Vec<PythonRequestKey> {
        py.without_gil(|| self.engine.cancel_session(session, reason))
            .into_iter()
            .map(|request| PythonRequestKey { request })
            .collect()
    }
    fn close(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let sender=self.dispatcher.lock().unwrap().clone();
        if let Some(sender)=sender {sender.ensure_external_close(py)?;sender.ensure_confirmed_close(py)?;}
        let engine = self.engine.clone();
        // The observer may detach, but the original engine still owns its
        // physical close until every accepted callback has drained.
        let done = omni_native_runtime::task::submit_owned(async move { engine.close().await })
            .map_err(PyRuntimeError::new_err)?;
        future_to_python(py, async move {
            done.await.ok_or_else(|| Error::Runtime("native engine close owner stopped".into()))??;
            Ok(Value::Null)
        })
    }
    fn close_with_dispatcher(&self,py:Python<'_>,port:Py<omni_native_runtime::bindings::dispatch::NativeDispatchPort>,event_loop:Py<PyAny>)->PyResult<Py<PyAny>> {
        let sender=self.dispatcher.lock().unwrap().clone().ok_or_else(||
            PyRuntimeError::new_err("engine callback dispatcher is not bound"))?;
        sender.ensure_external_close(py)?;sender.ensure_confirmed_close(py)?;
        if !port.borrow(py).owns_sender(&sender)? {
            return Err(PyValueError::new_err("close dispatcher belongs to another engine binding"));
        }
        let tail=omni_native_runtime::bindings::dispatch::NativeDispatchPort::close_action(py,port,event_loop)?;
        let engine=self.engine.clone();
        let done = omni_native_runtime::task::submit_owned(async move {
            engine.close_with(tail).await
        }).map_err(PyRuntimeError::new_err)?;
        future_to_python(py,async move {
            done.await.ok_or_else(|| Error::Runtime("native engine close owner stopped".into()))??;
            Ok(Value::Null)
        })
    }
    #[pyo3(signature=(event_loop,port,dispatcher=None,owner_loop=None))]
    fn close_owned_async(&self,py:Python<'_>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        dispatcher:Option<Py<omni_native_runtime::bindings::dispatch::NativeDispatchPort>>,
        owner_loop:Option<Py<PyAny>>)->PyResult<Py<PyAny>> {
        let sender=self.dispatcher.lock().unwrap().clone();
        if let Some(sender)=sender {sender.ensure_external_close(py)?;sender.ensure_confirmed_close(py)?;}
        let tail=match (dispatcher,owner_loop) {
            (None,None)=>None,
            (Some(dispatcher),Some(owner_loop))=>{
                let sender=self.dispatcher.lock().unwrap().clone().ok_or_else(||
                    PyRuntimeError::new_err("engine callback dispatcher is not bound"))?;
                if !dispatcher.borrow(py).owns_sender(&sender)? {
                    return Err(PyValueError::new_err("close dispatcher belongs to another engine binding"));
                }
                if owner_loop.call_method0(py,"is_closed")?.is_truthy(py)? {
                    return Err(PyRuntimeError::new_err("close the engine before closing its callback owner loop"));
                }
                Some(omni_native_runtime::bindings::dispatch::NativeDispatchPort::close_action(py,dispatcher,owner_loop)?)
            },
            _=>return Err(PyValueError::new_err("engine close requires both dispatcher and its owner loop")),
        };
        let engine=self.engine.clone();
        omni_native_runtime::bindings::future::bound_cancellable_owned_future_to_python(py,event_loop,port,
            async move {
                // Enter the same process-retained physical close as raw close;
                // observer subscription has already succeeded before this poll.
                let done=omni_native_runtime::task::submit_owned(async move {
                    match tail {Some(tail)=>engine.close_with(tail).await,None=>engine.close().await}
                }).map_err(|e|Error::Runtime(e.into()))?;
                done.await.ok_or_else(||Error::Runtime("native engine close owner stopped".into()))?
            },
            |(),py|Ok(py.None()),error,||Ok(()),Arc::new(||{}))
    }
    #[getter]
    fn context_count(&self) -> usize {
        self.engine.context_count()
    }
    fn context_for_request(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
    ) -> PyResult<Option<context::PythonGraphCallContext>> {
        let request = request.request.clone();
        Ok(py
            .without_gil(|| self.engine.context_for_request(&request))
            .map(|context| context::PythonGraphCallContext::new(context)))
    }
    #[getter]
    fn runtime_count(&self) -> usize {
        self.engine.runtime_count()
    }
    fn routes_from(&self, source: &str) -> PyResult<Py<PyAny>> {
        encode(&self.engine.routes_from(source))
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        encode(&py.without_gil(|| self.engine.snapshot()))
    }
    fn initialization_flights(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        encode(&py.without_gil(|| self.engine.initialization_flights()))
    }
    fn contexts(&self) -> Vec<context::PythonGraphCallContext> {
        self.engine
            .contexts()
            .into_iter()
            .map(context::PythonGraphCallContext::new)
            .collect()
    }
}
#[pyclass(
    name = "GraphCallHandle",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonGraphCallHandle {
    pub(crate) handle: GraphCallHandle,
    pub(crate) result_binding: Option<Arc<crate::python_graph_result::Binding>>,
}
#[pymethods]
impl PythonGraphCallHandle {
    #[getter]
    fn has_result_binding(&self)->bool {self.result_binding.is_some()}
    #[getter]
    fn result_decoder_active(&self)->bool {self.result_binding.as_ref().is_some_and(|binding|binding.decoder_active())}
    #[getter]
    fn finished(&self) -> bool {
        self.handle.context.is_finished()
    }
    fn close_result_consumer(&self, py: Python<'_>) {
        py.without_gil(|| {
            if let Some(binding)=&self.result_binding {binding.abandon();}
            self.handle.context.close_result_consumer();
        });
    }
    fn wait_started_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let context = self.handle.context.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(
            py, event_loop, port,
            async move { Ok(Value::Bool(context.wait_started().await.unwrap_or(false))) },
            |value, py| NativeOutput::Value(value).into_python(py), error, || Ok(()),
        )
    }
    fn wait_drained_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let context = self.handle.context.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(
            py, event_loop, port, context::observe_drain(context),
            |value, py| NativeOutput::Value(value).into_python(py), error, || Ok(()),
        )
    }
    #[getter]
    fn context(&self) -> context::PythonGraphCallContext {
        context::PythonGraphCallContext::new(self.handle.context.clone())
    }
    #[getter]
    fn request(&self) -> PythonRequestKey {
        PythonRequestKey {
            request: self.handle.request.clone(),
        }
    }
    fn results(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        results_to_python(py, py.without_gil(|| self.result_binding.as_ref().map(|binding|binding.results()).unwrap_or_else(||self.handle.results())))
    }
    fn wait(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let handle = self.handle.clone();
        let binding=self.result_binding.clone();
        future_results_to_python(py, async move {if let Some(binding)=binding {binding.collect(&handle,false).await}else{Ok(handle.wait().await)}})
    }
    fn drain(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let handle = self.handle.clone();
        let binding=self.result_binding.clone();
        future_results_to_python(py, async move {if let Some(binding)=binding {binding.collect(&handle,true).await}else{handle.drain().await}})
    }
    fn wait_started(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let handle = self.handle.clone();
        future_to_python(
            py,
            async move { Ok(Value::Bool(handle.wait_started().await)) },
        )
    }
    fn next_result(&self, py: Python<'_>, index: usize) -> PyResult<Py<PyAny>> {
        let handle = self.handle.clone();
        let binding=self.result_binding.clone();
        output_future_to_python_with_pre_poll(
            py,
            async move {
                Ok(NativeOutput::Result(if let Some(binding)=binding {binding.next(&handle,index).await?}else{handle.next_result(index).await.flatten()}))
            },
            error,
            || self.handle.context.acknowledge_results(index),
        )
    }
    fn next_result_async(
        &self,
        py: Python<'_>,
        index: usize,
        event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let handle = self.handle.clone();
        let Some(binding)=self.result_binding.clone() else {
            // A result subscription owns no IO or formatter mutation. Its
            // cancellation detaches only this observer; the context and its
            // accepted acknowledgement remain independently owned.
            return omni_native_runtime::bindings::future::bound_future_to_python(
                py, event_loop, port,
                async move {Ok(NativeOutput::Result(handle.next_result(index).await.flatten()))},
                NativeOutput::into_python, error,
                || self.handle.context.acknowledge_results(index).map_err(error),
            );
        };
        omni_native_runtime::bindings::future::bound_owned_future_to_python(
            py, event_loop, port,
            async move {Ok(NativeOutput::Result(binding.next(&handle,index).await?))},
            NativeOutput::into_python, error,
            || self.handle.context.acknowledge_results(index).map_err(error),
        )
    }
    fn request_cancel(&self, py: Python<'_>, reason: &str) {
        py.without_gil(|| {
            if let Some(binding)=&self.result_binding {binding.abandon();}
            self.handle.request_cancel(reason);
        });
    }
    fn register_pre_finish_finalizer(&self, callback: Py<PyAny>) -> PyResult<()> {
        self.handle
            .register_pre_finish_finalizer(move || {
                omni_native_runtime::bindings::python::with_python(|py| {
                    callback
                        .bind(py)
                        .call0()
                        .map(|_| ())
                        .map_err(callback_error)
                })
            })
            .map_err(error)
    }
    #[getter]
    fn active_activations(&self) -> usize {
        self.handle.context.active_activations()
    }
    #[getter]
    fn open_lease_count(&self) -> usize {
        self.handle.context.open_lease_count()
    }
}
#[pyfunction]
fn new_cancel_id() -> PyResult<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|failure| PyRuntimeError::new_err(failure.to_string()))?;
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    omni_native_runtime::bindings::future::register(module)?;
    omni_native_runtime::bindings::async_loop::register(module)?;
    omni_native_runtime::bindings::adapters::register(module)?;
    forward_registry::register(module)?;
    context::register(module)?;
    python_start_owner::register(module)?;
    module.add_function(wrap_pyfunction!(new_cancel_id, module)?)?;
    module.add_class::<PythonControlFlowEngine>()?;
    module.add_class::<PythonGraphCallHandle>()?;
    module.add_class::<PythonForwardEmitter>()?;
    module.add_class::<PythonForwardArguments>()?;
    module.add_class::<PythonCancellationToken>()?;
    module.add_class::<PythonObjectArena>()?;
    Ok(())
}

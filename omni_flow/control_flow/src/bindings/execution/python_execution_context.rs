//! Typed inspection and SDK observation of the genuine native request owner.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use super::{
    callback_error, encode, error, future_results_to_python, future_to_python, results_to_python,
};
use crate::{execution::GraphCallContext, protocol::ActivationOutcome, Error};
use pyo3::{exceptions::PyKeyError, prelude::*};
use serde_json::Value;
use std::sync::Arc;
use std::sync::Mutex;

// Both public context observers and handle observers join the same physical
// fence, including the owner's saved cleanup failure.
pub(super) async fn observe_drain(context: Arc<GraphCallContext>) -> crate::Result<Value> {
    context.wait_drained().await
        .ok_or_else(|| Error::Runtime("request drain owner stopped".into()))??;
    Ok(Value::Null)
}

#[pyclass(module = "omni_flow.control_flow._native")]
struct ControlObserver {
    task: Mutex<Option<Py<PyAny>>>,
}
#[pymethods]
impl ControlObserver {
    fn __call__(&self, py: Python<'_>, future: &Bound<'_, PyAny>) -> PyResult<()> {
        let task = self.task.lock().unwrap().take();
        if future.call_method0("cancelled")?.is_truthy()? {
            if let Some(task) = task {
                let task = task.bind(py);
                let event_loop = task.call_method0("get_loop")?;
                event_loop.call_method1("call_soon_threadsafe", (task.getattr("cancel")?,))?;
            }
        }
        Ok(())
    }
}
#[pyclass(module = "omni_flow.control_flow._native")]
struct ControlDone {
    context: Arc<GraphCallContext>,
    target: Py<PyAny>,
    subscription: Mutex<Option<crate::execution::invocation::CancellationSubscription>>,
}
#[pymethods]
impl ControlDone {
    fn __call__(&self, py: Python<'_>, task: &Bound<'_, PyAny>) -> PyResult<()> {
        let result = task.call_method0("result");
        let subscription = self.subscription.lock().unwrap().take();
        drop(subscription);
        if let Err(failure) = &result {
            let cancelled = py.import("asyncio")?.getattr("CancelledError")?;
            if !failure.value(py).is_instance(&cancelled)? {
                let native = callback_error(failure.clone_ref(py));
                py.without_gil(|| self.context.fail_error(&native));
            }
        }
        py.without_gil(|| self.context.release_control());
        let target = self.target.bind(py);
        if !target.call_method0("done")?.is_truthy()? {
            match result {
                Ok(value) => {
                    target.call_method1("set_result", (value,))?;
                }
                Err(error) => {
                    target.call_method1("set_exception", (error,))?;
                }
            }
        }
        Ok(())
    }
}

#[pyclass(module = "omni_flow.control_flow._native")]
struct IdleDone {
    completion: Mutex<Option<crate::execution::engine::IdleCompletion>>,
}
#[pymethods]
impl IdleDone {
    fn __call__(&self, py: Python<'_>, future: &Bound<'_, PyAny>) {
        let result = future
            .call_method0("result")
            .map(|_| ())
            .map_err(callback_error);
        let completion = self.completion.lock().unwrap().take();
        if let Some(completion) = completion {
            py.without_gil(|| completion(result));
        }
    }
}

#[pyclass(
    name = "GraphCallContext",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonGraphCallContext {
    pub(crate) context: Arc<GraphCallContext>,
    inbound: Mutex<Vec<Arc<crate::execution::engine::inbound::InboundActivity>>>,
}
impl PythonGraphCallContext {
    pub(crate) fn new(context: Arc<GraphCallContext>) -> Self {
        Self {
            context,
            inbound: Mutex::new(Vec::new()),
        }
    }
}
#[pyclass(module = "omni_flow.control_flow._native")]
struct InboundGuard {
    activity: Arc<crate::execution::engine::inbound::InboundActivity>,
    admission: Mutex<Option<crate::execution::engine::inbound::InboundAdmission>>,
}
#[pymethods]
impl InboundGuard {
    fn admit(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let admission =
            self.admission.lock().unwrap().take().ok_or_else(|| {
                error(Error::Runtime("inbound admission already observed".into()))
            })?;
        future_to_python(py, async move {
            admission.await?;
            Ok(Value::Null)
        })
    }
    fn finish(&self, py: Python<'_>) -> PyResult<()> {
        py.without_gil(|| self.activity.finish()).map_err(error)
    }
}

#[pymethods]
impl PythonGraphCallContext {
    #[pyo3(signature=(kind,data,identity,event_loop,port,error_message=None))]
    fn publish_result_async(
        &self, py: Python<'_>, kind: &str, data: &Bound<'_, PyAny>,
        identity: &Bound<'_, PyAny>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
        error_message: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let kind = serde_json::from_value(Value::String(kind.to_owned()))
            .map_err(|failure| pyo3::exceptions::PyValueError::new_err(failure.to_string()))?;
        let data = crate::python_payload::fields_from_python(data)?;
        let identity = match crate::python_protocol::canonical(py, identity)? {
            crate::protocol::ids::Canonical::Tuple(parts) | crate::protocol::ids::Canonical::List(parts) => parts,
            _ => return Err(pyo3::exceptions::PyValueError::new_err("result identity must be a tuple or list")),
        };
        let context = self.context.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let event=context.make_result_event(kind,data,identity,error_message)?;
            context.send_result_async(event.clone()).await?;
            Ok(event)
        }, |event,py|crate::python_payload::result_carrier(py,event),error,||Ok(()))
    }
    #[pyo3(signature=(wire,event_loop,port))]
    fn send_result_exact_async(
        &self, py: Python<'_>, wire: &Bound<'_, PyAny>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort,
    ) -> PyResult<Py<PyAny>> {
        let event=crate::python_runtime_codec::event_from_python(wire)?;
        let crate::protocol::Event::ResultEnvelope(event)=event else {
            return Err(error(Error::Protocol("expected result envelope".into())));
        };
        let context=self.context.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            context.send_result_async(event).await
        }, |(),py|Ok(py.None()),error,||Ok(()))
    }
    fn begin_resource_free_wait(&self, py: Python<'_>, node: &str, activation: &str) -> PyResult<()> {
        py.without_gil(|| self.context.begin_resource_free_wait(node, activation)).map_err(error)
    }
    #[pyo3(signature=(activation,event_loop,port))]
    fn end_resource_free_wait_async(&self, py: Python<'_>, activation: &str, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let pending = py.without_gil(|| self.context.end_resource_free_wait(activation)).map_err(error)?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            pending.await.ok_or_else(|| Error::Runtime("resource release owner stopped".into()))?
        }, |(),py|Ok(py.None()),error,||Ok(()))
    }
    fn acquire_activity(&self, py: Python<'_>, kind: &str) -> PyResult<()> {
        py.without_gil(|| self.context.acquire_activity(kind))
            .map_err(error)
    }
    fn release_activity(&self, py: Python<'_>, kind: &str) -> PyResult<()> {
        py.without_gil(|| self.context.release_activity(kind))
            .map_err(error)
    }
    fn inbound_guard(&self, py: Python<'_>) -> PyResult<InboundGuard> {
        let (activity, admission) = py
            .without_gil(|| self.context.begin_inbound_observer("inbound"))
            .map_err(error)?;
        Ok(InboundGuard {
            activity,
            admission: Mutex::new(Some(admission)),
        })
    }
    #[pyo3(signature=(guard,work=None))]
    fn hold_inbound(&self, guard: PyRef<'_, InboundGuard>, work: Option<&str>) {
        self.context.record_inbound_work(work);
        self.inbound.lock().unwrap().push(guard.activity.clone());
    }
    fn finish_inbound(&self, py: Python<'_>) -> PyResult<()> {
        let guard = self
            .inbound
            .lock()
            .unwrap()
            .pop()
            .ok_or_else(|| error(Error::Runtime("inbound delivery depth underflow".into())))?;
        py.without_gil(|| guard.finish()).map_err(error)
    }
    fn schedule_control(
        &self,
        py: Python<'_>,
        coroutine: Py<PyAny>,
        event_loop: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if let Err(failure) = py.without_gil(|| self.context.reserve_control()) {
            let _ = coroutine.call_method0(py, "close");
            return Err(error(failure));
        }
        let task = match event_loop.call_method1("create_task", (coroutine.clone_ref(py),)) {
            Ok(task) => task,
            Err(failure) => {
                let _ = coroutine.call_method0(py, "close");
                py.without_gil(|| self.context.release_control());
                return Err(failure);
            }
        };
        let target = omni_native_runtime::bindings::future::new_future(py)?;
        target.bind(py).call_method1(
            "add_done_callback",
            (Py::new(
                py,
                ControlObserver {
                    task: Mutex::new(Some(task.clone().unbind())),
                },
            )?,),
        )?;
        let done = Py::new(
            py,
            ControlDone {
                context: self.context.clone(),
                target: target.clone_ref(py),
                subscription: Mutex::new(None),
            },
        )?;
        task.call_method1("add_done_callback", (done.clone_ref(py),))?;
        let cancel_task = task.unbind();
        let subscription = self
            .context
            .cancellation_token()
            .subscribe(Arc::new(move || {
                omni_native_runtime::bindings::python::with_python(|py| {
                    let task = cancel_task.bind(py);
                    if let (Ok(event_loop), Ok(cancel)) =
                        (task.call_method0("get_loop"), task.getattr("cancel"))
                    {
                        let _ = event_loop.call_method1("call_soon_threadsafe", (cancel,));
                    }
                })
            }));
        *done.borrow(py).subscription.lock().unwrap() = Some(subscription);
        Ok(target)
    }
    #[getter]
    fn graph_call(&self) -> &str { &self.context.graph_call }
    #[getter]
    fn remote(&self) -> bool { self.context.remote }
    #[getter]
    fn allows_business(&self) -> bool { self.context.allows_business() }
    #[getter]
    fn started(&self) -> bool { self.context.is_started() }
    #[getter]
    fn finished(&self) -> bool { self.context.is_finished() }
    #[getter]
    fn request(&self) -> crate::python_roles::PythonRequestKey {
        crate::python_roles::PythonRequestKey {
            request: self.context.request.clone(),
        }
    }
    #[getter]
    fn identity(&self) -> usize {
        Arc::as_ptr(&self.context) as usize
    }
    fn handle(&self) -> super::PythonGraphCallHandle {
        super::PythonGraphCallHandle {
            result_binding:None,
            handle: crate::execution::GraphCallHandle {
                context: self.context.clone(),
                request: self.context.request.clone(),
            },
        }
    }
    fn snapshot(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        encode(&py.without_gil(|| self.context.diagnostic_state()))
    }
    fn decode_user_meta(
        &self,
        py: Python<'_>,
        arena: &crate::python_payload::PythonPayloadBoundary,
    ) -> PyResult<Py<PyAny>> {
        let metadata = py.without_gil(|| self.context.user_meta());
        arena
            .inner
            .decode_fields(py, &self.context.request, &metadata)
    }
    fn encoded_user_meta(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let metadata = py.without_gil(|| self.context.user_meta());
        crate::python_payload::to_py(py, &Value::Object(metadata))
    }
    fn results(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        results_to_python(py, self.context.results())
    }
    fn coordinator_nodes(&self) -> Vec<String> {
        self.context.coordinators.keys().cloned().collect()
    }
    fn coordinator_runtime(&self, node: &str) -> PyResult<crate::python::PythonNodeRuntime> {
        let coordinator = self
            .context
            .coordinators
            .get(node)
            .ok_or_else(|| PyKeyError::new_err(node.to_owned()))?;
        Ok(crate::python::PythonNodeRuntime::from_shared(
            coordinator.runtime.clone(),
        ))
    }
    fn receive(&self, py: Python<'_>, event: &Bound<'_, PyAny>, node: &str) -> PyResult<()> {
        let event = crate::python_runtime_codec::event_from_python(event)?;
        py.without_gil(|| self.context.receive(event, node))
            .map_err(error)
    }
    #[pyo3(signature=(node,activation,outcome="DONE",reason=None))]
    fn complete(
        &self,
        py: Python<'_>,
        node: &str,
        activation: &str,
        outcome: &str,
        reason: Option<&str>,
    ) -> PyResult<()> {
        let outcome: ActivationOutcome = serde_json::from_value(Value::String(outcome.to_owned()))
            .map_err(|failure| pyo3::exceptions::PyValueError::new_err(failure.to_string()))?;
        let coordinator = self
            .context
            .coordinators
            .get(node)
            .ok_or_else(|| PyKeyError::new_err(node.to_owned()))?;
        py.without_gil(|| {
            coordinator
                .complete(activation, outcome, reason)
                .and_then(|actions| self.context.run_actions(actions))
        })
        .map_err(error)
    }
    fn wait_finished(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_results_to_python(py, async move {
            Ok(context.wait_finished().await.unwrap_or_default())
        })
    }
    fn wait_drained(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        future_to_python(py, observe_drain(self.context.clone()))
    }
    fn wait_cleanup_completed(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // The completion observer joins physical teardown. The public handle's
        // drain operation separately reports retained cleanup failures.
        let context = self.context.clone();
        future_to_python(py, async move {
            let _cleanup_result = context
                .wait_drained()
                .await
                .ok_or_else(|| Error::Runtime("request drain owner stopped".into()))?;
            Ok(Value::Null)
        })
    }
    fn wait_source_drained(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_to_python(py, async move {
            context.wait_source_drained().await;
            Ok(Value::Null)
        })
    }
    fn wait_activations(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_to_python(py, async move {
            context.wait_activations().await;
            Ok(Value::Null)
        })
    }
    fn wait_heavy_drained(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_to_python(py, async move {
            context.wait_heavy_drained().await;
            Ok(Value::Null)
        })
    }
    fn wait_started(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_to_python(py, async move {
            Ok(Value::Bool(context.wait_started().await.unwrap_or(false)))
        })
    }
    fn wait_remote_idle(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_to_python(py, async move {
            context.wait_remote_idle().await;
            Ok(Value::Null)
        })
    }
    fn wait_work_incomplete(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_to_python(py, async move {
            context.wait_work_incomplete().await;
            Ok(Value::Null)
        })
    }
    fn signal_finished(&self, py: Python<'_>) {
        py.without_gil(|| self.context.signal_finished());
    }
    fn signal_work_aborted(&self, py: Python<'_>) {
        py.without_gil(|| self.context.signal_work_aborted());
    }
    #[pyo3(signature=(reason=None))]
    fn signal_work_incomplete(&self, py: Python<'_>, reason: Option<String>) {
        py.without_gil(|| self.context.signal_work_incomplete(reason));
    }
    fn work_snapshot(&self) -> PyResult<Py<PyAny>> {
        encode(&self.context.work_snapshot())
    }
    fn replace_work_ledger(&self, ledger: &crate::python_runtime_activity::PythonWorkLedger) {
        self.context.replace_work_ledger(ledger.native_ledger());
    }
    fn apply_work(&self, record: &str, opened: Vec<String>, closed: Vec<String>) -> PyResult<bool> {
        self.context
            .apply_work(record, opened, closed)
            .map_err(error)
    }
    fn wait_work_idle(&self, py: Python<'_>, incomplete: bool) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_to_python(py, async move {
            context.wait_work_idle(incomplete).await;
            Ok(Value::Null)
        })
    }
    fn wait_work_aborted(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_to_python(py, async move {
            context.wait_work_aborted().await;
            Ok(Value::Null)
        })
    }
    fn cancel(&self, py: Python<'_>, reason: &str) {
        py.without_gil(|| self.context.cancel(reason));
    }
    fn admit_activation_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move { context.admit_activation_async().await },
            |value,py|Ok(value.into_pyobject(py)?.to_owned().into_any().unbind()),error,||Ok(()))
    }
    fn mark_resource_activity(&self) {
        self.context.mark_resource_activity();
    }
    fn retire_remote_idle_async(&self, py: Python<'_>, event_loop: Py<PyAny>,
        port: &omni_native_runtime::bindings::future::NativeCompletionPort, hard: bool) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {context.retire_remote_idle_future(hard)?.await
                .ok_or_else(|| Error::Runtime("remote retirement owner stopped".into()))?},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
    fn maybe_release_idle(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        py.without_gil(|| context.retry_idle_release());
        future_to_python(py, async move {
            context
                .wait_resource_release()
                .await
                .ok_or_else(|| Error::Runtime("resource release owner stopped".into()))??;
            Ok(Value::Null)
        })
    }
    #[pyo3(signature=(ignore_error=false))]
    fn wait_idle_release(&self, py: Python<'_>, ignore_error: bool) -> PyResult<Py<PyAny>> {
        let context = self.context.clone();
        future_to_python(py, async move {
            let outcome = context
                .wait_resource_release()
                .await
                .ok_or_else(|| Error::Runtime("resource release owner stopped".into()))?;
            if !ignore_error {
                outcome?;
            }
            Ok(Value::Null)
        })
    }
    fn schedule_retirement(&self, py: Python<'_>) {
        py.without_gil(|| self.context.schedule_remote_retirement());
    }
    fn cancel_retirement_deadlines(&self, py: Python<'_>) {
        py.without_gil(|| self.context.cancel_retirement_deadlines());
    }
    fn cancel_retirement_deadline(&self, py: Python<'_>, hard: bool) {
        py.without_gil(|| self.context.cancel_retirement_deadline(hard));
    }
    fn fail(&self, py: Python<'_>, reason: String) {
        py.without_gil(|| self.context.fail(reason));
    }
    fn register_finalizer(&self, callback: Py<PyAny>) -> PyResult<()> {
        self.context
            .register_finalizer(Box::new(move || {
                omni_native_runtime::bindings::python::with_python(|py| callback.call0(py).map(|_| ()).map_err(callback_error))
            }))
            .map_err(|failure| match failure {
                Error::Settled => {
                    pyo3::exceptions::PyRuntimeError::new_err("pre-finish finalizers are closed")
                }
                failure => error(failure),
            })
    }
    fn retain_results_until_consumed(&self) -> PyResult<()> {
        self.context.retain_results_until_consumed().map_err(error)
    }
    fn close_result_consumer(&self, py: Python<'_>) {
        py.without_gil(|| self.context.close_result_consumer());
    }
    fn register_idle_releaser(&self, callback: Py<PyAny>) -> PyResult<()> {
        let callback = Arc::new(callback);
        self.context
            .register_idle_releaser(Arc::new(move |completion| {
                omni_native_runtime::bindings::python::with_python(|py| {
                    let observer = Py::new(
                        py,
                        IdleDone {
                            completion: Mutex::new(Some(completion)),
                        },
                    )
                    .map_err(callback_error)?;
                    let result = callback.call0(py).and_then(|future| {
                        future.call_method1(py, "add_done_callback", (observer.clone_ref(py),))
                    });
                    if let Err(failure) = result {
                        let completion = observer.borrow(py).completion.lock().unwrap().take();
                        if let Some(completion) = completion {
                            py.without_gil(|| completion(Err(callback_error(failure))));
                        }
                    }
                    Ok(())
                })
            }))
            .map_err(error)
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonGraphCallContext>()?;
    Ok(())
}

#[pyclass(module = "omni_flow.control_flow._native")]
struct SdkCallbackDone {
    ready: Mutex<Option<crate::support::promise::Resolver<crate::Result<()>>>>,
    error: Arc<Mutex<Option<PyErr>>>,
}
#[pymethods]
impl SdkCallbackDone {
    fn __call__(&self, py: Python<'_>, future: &Bound<'_, PyAny>) {
        let ready = self.ready.lock().unwrap().take();
        if let Some(ready) = ready {
            let result = match future.call_method0("result") {
                Ok(_) => Ok(()),
                Err(failure) => {
                    let native = callback_error(failure.clone_ref(py));
                    let previous = self.error.lock().unwrap().replace(failure);
                    drop(previous);
                    Err(native)
                }
            };
            py.without_gil(|| ready.resolve(result));
        }
    }
}
pub(crate) fn sdk_completion(
    py: Python<'_>,
    future: &Bound<'_, PyAny>,
    error: Arc<Mutex<Option<PyErr>>>,
) -> PyResult<crate::support::promise::Promise<crate::Result<()>>> {
    let (ready, received) = crate::support::promise::promise();
    future.call_method1(
        "add_done_callback",
        (Py::new(
            py,
            SdkCallbackDone {
                ready: Mutex::new(Some(ready)),
                error,
            },
        )?,),
    )?;
    Ok(received)
}

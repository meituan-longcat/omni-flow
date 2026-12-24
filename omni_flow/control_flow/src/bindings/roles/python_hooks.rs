//! Python callback/future boundaries for the native cancellation coordinator.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::python_execution::future_to_python;
use crate::python_protocol::{from_python, to_python};
use crate::python_roles::PythonRequestKey;
use crate::roles::cancellation::{HookKey, InterfaceCancelContext};
use crate::roles::hooks::{ActiveCancelInterfaces, CancelHookFlights, CancelInterfaceMember};
use crate::Error;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;
use std::sync::{Arc, Mutex};
fn error(error: Error) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}
struct PythonEndpointRegistry {
    registry: Py<PyAny>,
}
impl crate::roles::hooks::CancelEndpointRegistry for PythonEndpointRegistry {
    fn register(
        &self,
        request: &crate::protocol::RequestKey,
        interface: &str,
    ) -> crate::Result<bool> {
        omni_native_runtime::bindings::python::with_python(|py| {
            self.registry
                .call_method1(
                    py,
                    "register_cancel_interface",
                    (
                        request.session_id(),
                        request.gc_id(),
                        interface,
                        "/_cancel_graph_call_",
                    ),
                )?
                .extract(py)
        })
        .map_err(|error| Error::Runtime(error.to_string()))
    }
    fn is_cancelled(&self, request: &crate::protocol::RequestKey) -> crate::Result<bool> {
        omni_native_runtime::bindings::python::with_python(|py| {
            self.registry
                .call_method1(
                    py,
                    "is_cancelled_graph_call",
                    (request.session_id(), request.gc_id()),
                )?
                .extract(py)
        })
        .map_err(|error| Error::Runtime(error.to_string()))
    }
}

#[derive(Default)]
struct AdmissionDeliveryState {token:Option<u64>,cancelled:bool,claimed:bool}
struct AdmissionDelivery {
    state:Mutex<AdmissionDeliveryState>,active:ActiveCancelInterfaces,
    request:crate::protocol::RequestKey,interface:String,
}
impl AdmissionDelivery {
    fn cancel(&self) {
        let token={let mut state=self.state.lock().unwrap();
            if state.claimed {return;}state.cancelled=true;state.token.take()};
        self.active.leave(&self.request,&self.interface,token);
    }
}
#[pyclass(name="CancelAdmissionTicket")]
struct PythonAdmissionTicket(Arc<AdmissionDelivery>);
#[pymethods]
impl PythonAdmissionTicket {fn cancel(&self){self.0.cancel();}}
impl Drop for PythonAdmissionTicket {fn drop(&mut self){self.0.cancel();}}
#[pyclass(name="CancelAdmission")]
struct PythonCancelAdmission {value:crate::roles::hooks::CancelInterfaceAdmission,owner:Arc<AdmissionDelivery>}
impl Drop for PythonCancelAdmission {fn drop(&mut self){self.owner.cancel();}}
#[pymethods]
impl PythonCancelAdmission {
    fn take(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let result=to_python(py,&self.value)?;
        let mut state=self.owner.state.lock().unwrap();
        if state.claimed || state.cancelled {return Err(PyRuntimeError::new_err("cancel admission is no longer claimable"));}
        state.claimed=true;state.token=None;Ok(result)
    }
}

#[pyclass(
    name = "ActiveCancelInterfaces",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonActiveCancelInterfaces {
    pub(crate) active: ActiveCancelInterfaces,
}
#[pymethods]
impl PythonActiveCancelInterfaces {
    #[getter]
    fn control_count(&self) -> usize {
        self.active.control_count()
    }
    #[new]
    #[pyo3(signature = (role, registry=None))]
    fn new(role: &str, registry: Option<Py<PyAny>>) -> Self {
        Self {
            active: ActiveCancelInterfaces::new(
                role,
                registry.map(|registry| {
                    omni_native_runtime::bindings::python::with_python(|py| {
                        if let Ok(native) = registry
                            .extract::<PyRef<'_, crate::python_discovery::NativeServiceRegistry>>(
                                py,
                            )
                        {
                            Arc::new(native.registry())
                                as Arc<dyn crate::roles::hooks::CancelEndpointRegistry>
                        } else {
                            Arc::new(PythonEndpointRegistry { registry })
                                as Arc<dyn crate::roles::hooks::CancelEndpointRegistry>
                        }
                    })
                }),
            ),
        }
    }
    #[pyo3(signature = (request, interface, has_hook, node_key="", activation_id="", dp_idx=None, locally_cancelled=false))]
    fn enter(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        interface: &str,
        has_hook: bool,
        node_key: &str,
        activation_id: &str,
        dp_idx: Option<i64>,
        locally_cancelled: bool,
    ) -> PyResult<Py<PyAny>> {
        let request = request.request.clone();
        let admission = py.without_gil(|| -> PyResult<_> {
            let admission = self
                .active
                .enter(
                    &request,
                    interface,
                    has_hook,
                    CancelInterfaceMember {
                        node_key: node_key.into(),
                        activation_id: activation_id.into(),
                        dp_idx,
                    },
                    locally_cancelled,
                )
                .map_err(error)?;
            Ok(admission)
        })?;
        to_python(py, &admission)
    }
    fn validate_async_queries(&self)->PyResult<()> {self.active.validate_async_queries().map_err(error)}
    #[pyo3(signature = (request, interface, has_hook, event_loop, port, node_key="", activation_id="", dp_idx=None))]
    fn enter_async(&self, py:Python<'_>, request:&PythonRequestKey, interface:String, has_hook:bool,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        node_key:&str, activation_id:&str, dp_idx:Option<i64>)->PyResult<(Py<PyAny>,Py<PythonAdmissionTicket>)> {
        let owner=Arc::new(AdmissionDelivery {state:Mutex::new(AdmissionDeliveryState::default()),
            active:self.active.clone(),request:request.request.clone(),interface});
        let ticket=Py::new(py,PythonAdmissionTicket(owner.clone()))?;
        let node_key=node_key.to_owned();let activation_id=activation_id.to_owned();
        let pending=omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let value=owner.active.enter_async(&owner.request,&owner.interface,has_hook,CancelInterfaceMember {node_key,activation_id,dp_idx},false).await?;
            let cancelled={let mut state=owner.state.lock().unwrap();
                if state.cancelled {true}else{state.token=value.token;false}};
            if cancelled {owner.active.leave(&owner.request,&owner.interface,value.token);return Err(Error::Settled);}
            Ok::<_,Error>(PythonCancelAdmission {value,owner})
        },|admission,py|Ok(Py::new(py,admission)?.into_any()),error,||Ok(()))?;
        Ok((pending,ticket))
    }
    #[pyo3(signature = (request, interface, token=None))]
    fn leave(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        interface: &str,
        token: Option<u64>,
    ) -> PyResult<()> {
        let request = request.request.clone();
        py.without_gil(|| self.active.leave(&request, interface, token));
        Ok(())
    }
    fn context(&self, py: Python<'_>, base_context: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let base: InterfaceCancelContext = from_python(base_context)?;
        let context = self.active.context(&base);
        let result = to_python(py, &context)?;
        result.bind(py).set_item(
            "request",
            Py::new(
                py,
                PythonRequestKey {
                    request: context.request,
                },
            )?,
        )?;
        Ok(result)
    }
    fn contains(&self, request: &PythonRequestKey, interface: &str) -> PyResult<bool> {
        Ok(self.active.contains(&request.request, interface))
    }
    fn wait_done(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        interface: &str,
    ) -> PyResult<Py<PyAny>> {
        let future = self.active.wait_done(&request.request, interface);
        future_to_python(py, async move {
            future.await.ok_or_else(|| {
                Error::Runtime("active hook window discarded before drain".into())
            })?;
            Ok(Value::Null)
        })
    }
    fn probe(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<bool> {
        if let Some(cached)=self.active.try_probe_local(&request.request) {return Ok(cached);}
        let request = request.request.clone();
        py.without_gil(|| self.active.probe(&request))
            .map_err(error)
    }
    #[pyo3(signature=(request,reason=None))]
    fn mark_cancelled(&self, request: &PythonRequestKey, reason: Option<&str>) -> PyResult<()> {
        if let Some(reason) = reason {
            self.active.mark_cancelled_reason(&request.request, reason);
        } else {
            self.active.mark_cancelled(&request.request);
        }
        Ok(())
    }
    fn reason(&self, request: &PythonRequestKey) -> PyResult<Option<String>> {
        Ok(self.active.reason(&request.request))
    }
    fn __contains__(&self, key: (PyRef<'_, PythonRequestKey>, String)) -> bool {
        self.active.contains(&key.0.request, &key.1)
    }

    fn __len__(&self) -> usize {
        self.active.active_count()
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(other
            .downcast::<pyo3::types::PyDict>()
            .is_ok_and(|value| value.is_empty())
            && self.active.active_count() == 0)
    }
    #[getter]
    fn active_count(&self) -> usize {
        self.active.active_count()
    }
    #[getter]
    fn member_count(&self) -> usize {
        self.active.member_count()
    }
}

#[pyclass(
    name = "CancelHookFlights",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonCancelHookFlights {
    pub(crate) flights: CancelHookFlights,
}
// Roll back only an unaccepted public invocation. The original ledger and
// actual owner-loop FD remain the only authorities, even when cleanup fails.
fn abort_hook_start(py:Python<'_>,flights:&CancelHookFlights,key:&HookKey,
    dispatcher:&Py<omni_native_runtime::bindings::dispatch::NativeDispatchPort>,
    event_loop:&Py<PyAny>,initial:PyErr)->PyErr {
    flights.abandon(key);
    match omni_native_runtime::bindings::dispatch::NativeDispatchPort::abort_unstarted(py,dispatcher,event_loop) {
        Ok(())=>initial,
        Err(cleanup)=>{
            let error=PyRuntimeError::new_err(format!("{initial}; unstarted cancel hook dispatcher rollback failed: {cleanup}"));
            error.set_cause(py,Some(initial));error
        }
    }
}
#[pymethods]
impl PythonCancelHookFlights {
    #[new]
    fn new() -> Self {
        Self {
            flights: CancelHookFlights::default(),
        }
    }
    #[pyo3(signature=(event_loop,port,hook,context,timeout_s=5.))]
    fn invoke_async(&self,py:Python<'_>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        hook:&Bound<'_,PyAny>,context:Py<PyAny>,timeout_s:f64)->PyResult<Py<PyAny>> {
        use omni_native_runtime::bindings::{dispatch::NativeDispatchPort,future::{
            bound_future_to_python,bound_cancellable_owned_future_to_python}};
        let configured=!hook.is_none();
        if configured && (!timeout_s.is_finite() || timeout_s<=0.) {
            return Err(PyValueError::new_err("timeout_s must be finite and positive"));
        }
        let timeout=crate::support::deadline::duration_from_seconds(if configured {timeout_s}else{0.})
            .map_err(crate::python_graph_call::error)?;
        let native=context.bind(py).extract::<PyRef<'_,crate::python_roles::cancel_values::PythonInterfaceCancelContext>>()?.native(py)?;
        // Preserve the explicitly typed native implementation's own flights.
        // Public CancelHookFlights never replaces that provider's authority.
        if configured {
            let function=hook.getattr("function")?;
            if let Ok(implementation)=function.extract::<PyRef<'_,crate::python_extensions::PythonImplementation>>() {
                let callback=implementation.cancel.clone().ok_or_else(||pyo3::exceptions::PyTypeError::new_err("expected a Rust cancel implementation"))?;
                let future=callback.invoke(native,timeout);
                return bound_cancellable_owned_future_to_python(py,event_loop,port,future,
                    |result,py|Ok(Py::new(py,crate::python_roles::cancel_values::PythonHookResult::from_native(py,result)?)?.into_any()),
                    crate::python_graph_call::error,||Ok(()),Arc::new(||{}));
            }
        }
        let key=HookKey {request:native.request.clone(),cancel_id:native.cancel_id.clone(),interface_name:native.interface_name.clone()};
        let admission=self.flights.begin(key.clone(),configured);
        if !admission.owner {
            return bound_future_to_python(py,event_loop,port,async move {
                admission.result.await.ok_or_else(||Error::Runtime("cancel hook flight discarded".into()))
            },|result,py|Ok(Py::new(py,crate::python_roles::cancel_values::PythonHookResult::from_native(py,result)?)?.into_any()),
                crate::python_graph_call::error,||Ok(()));
        }
        let binding=match PythonBusinessHook::from_hook(py,hook,self.flights.clone()) {
            Ok(binding)=>binding,Err(error)=>{self.flights.abandon(&key);return Err(error);}
        };
        let dispatcher=match NativeDispatchPort::install_on_owner(py,event_loop.clone_ref(py)) {
            Ok(dispatcher)=>dispatcher,Err(error)=>{self.flights.abandon(&key);return Err(error);}
        };
        let prepared=(||->PyResult<_> {
            let sender=dispatcher.borrow(py).sender()?;
            let close=NativeDispatchPort::close_action(py,dispatcher.clone_ref(py),event_loop.clone_ref(py))?;
            Ok((sender,close))
        })();
        let (sender,close)=match prepared {
            Ok(prepared)=>prepared,
            Err(initial)=>return Err(abort_hook_start(py,&self.flights,&key,&dispatcher,&event_loop,initial)),
        };
        let cancellation=crate::execution::invocation::CancellationToken::default();
        let cancelled=cancellation.clone();let cancel_signal=cancellation.clone();
        let failure=Arc::new(Mutex::new(None));let body_failure=failure.clone();
        let flight_key=key.clone();let original=Some(Arc::new(context));
        let future=async move {
            let result=crate::support::task::catch_result(async move {
                run_hook_flight(binding,native,original,sender,flight_key,timeout,cancelled,body_failure).await;
                let result=admission.result.await.ok_or_else(||Error::Runtime("cancel hook flight discarded".into()))?;
                if let Some(error)=failure.lock().unwrap().take() {return Err(error);}
                Ok(result)
            },"cancel hook invocation owner panicked").await;
            let closed=crate::roles::shutdown::run_close(&close).await.map_err(Error::Runtime);
            match (result,closed) {
                (Err(error),Err(cleanup))=>Err(Error::Runtime(format!("{error}; dispatcher physical close failed: {cleanup}"))),
                (Err(error),Ok(()))=>Err(error),(Ok(_),Err(error))=>Err(error),(Ok(result),Ok(()))=>Ok(result),
            }
        };
        let started=Arc::new(std::sync::atomic::AtomicBool::new(false));let accepted=started.clone();
        let result=bound_cancellable_owned_future_to_python(py,event_loop.clone_ref(py),port,future,
            |result,py|Ok(Py::new(py,crate::python_roles::cancel_values::PythonHookResult::from_native(py,result)?)?.into_any()),
            crate::python_graph_call::error,move || {accepted.store(true,std::sync::atomic::Ordering::Release);Ok(())},
            Arc::new(move || {cancel_signal.cancel();}));
        if result.is_err() {
            cancellation.cancel();
            if !started.load(std::sync::atomic::Ordering::Acquire) {
                // No native body was accepted by the completion boundary.
                return Err(abort_hook_start(py,&self.flights,&key,&dispatcher,&event_loop,result.err().unwrap()));
            }
        }
        result
    }
    #[pyo3(signature=(context,configured,timeout_s=5.))]
    fn invocation(&self,py:Python<'_>,context:&crate::python_roles::cancel_values::PythonInterfaceCancelContext,configured:bool,timeout_s:f64)->PyResult<PythonHookInvocation> {
        if configured && (!timeout_s.is_finite() || timeout_s<=0.) {return Err(PyValueError::new_err("timeout_s must be finite and positive"));}
        let timeout=crate::support::deadline::duration_from_seconds(if configured{timeout_s}else{0.}).map_err(crate::python_graph_call::error)?;
        let context=context.native(py)?;
        let key=HookKey {request:context.request.clone(),cancel_id:context.cancel_id.clone(),interface_name:context.interface_name.clone()};
        let admission=self.flights.begin(key.clone(),configured);
        Ok(PythonHookInvocation {flights:self.flights.clone(),key,owner:admission.owner,timeout,timeout_s,
            ready:Mutex::new(Some(admission.result)),cancel:Default::default(),error:Default::default(),started:Default::default()})
    }
    #[pyo3(signature = (request, cancel_id, interface_name, configured=true))]
    fn begin(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        cancel_id: String,
        interface_name: String,
        configured: bool,
    ) -> PyResult<(bool, Py<PyAny>)> {
        let key = HookKey {
            request: request.request.clone(),
            cancel_id,
            interface_name,
        };
        let admission = self.flights.begin(key, configured);
        let owner = admission.owner;
        let future = crate::python_execution::hook_future_to_python(py, async move {
            let result = admission
                .result
                .await
                .ok_or_else(|| Error::Runtime("cancel hook flight discarded".into()))?;
            Ok(result)
        })?;
        Ok((owner, future))
    }
    fn finish(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        cancel_id: String,
        interface_name: String,
        result: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let key = HookKey {
            request: request.request.clone(),
            cancel_id,
            interface_name,
        };
        let result = result
            .extract::<PyRef<crate::python_roles::cancel_values::PythonHookResult>>()?
            .native(py)?;
        Ok(py.without_gil(|| self.flights.finish(&key, result)))
    }
    fn abandon(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        cancel_id: String,
        interface_name: String,
    ) -> bool {
        let key = HookKey {
            request: request.request.clone(),
            cancel_id,
            interface_name,
        };
        py.without_gil(|| self.flights.abandon(&key))
    }
    #[getter]
    fn running_count(&self) -> usize {
        self.flights.running_count()
    }
    fn __len__(&self) -> usize {
        self.flights.running_count()
    }
    fn counts(&self) -> (usize, usize) {
        (self.flights.running_count(), self.flights.completed_count())
    }
    #[getter]
    fn completed_count(&self) -> usize {
        self.flights.completed_count()
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonActiveCancelInterfaces>()?;
    module.add_class::<PythonCancelAdmission>()?;
    module.add_class::<PythonAdmissionTicket>()?;
    module.add_class::<PythonCancelHookFlights>()?;
    module.add_class::<PythonHookInvocation>()?;
    Ok(())
}


#[pyclass(name="CancelHookInvocation",module="omni_flow.control_flow._native")]
struct PythonHookInvocation {
    flights:CancelHookFlights,key:HookKey,owner:bool,timeout:std::time::Duration,timeout_s:f64,
    ready:Mutex<Option<crate::support::promise::Promise<crate::roles::cancellation::HookResult>>>,
    cancel:crate::execution::invocation::CancellationToken,
    error:Arc<Mutex<Option<Error>>>,started:std::sync::atomic::AtomicBool,
}
#[pymethods]
impl PythonHookInvocation {
    #[getter] fn owner(&self)->bool {self.owner}
    fn cancel(&self) {if self.owner {self.cancel.cancel();if !self.started.load(std::sync::atomic::Ordering::Acquire){self.flights.abandon(&self.key);}}}
    fn start(&self,py:Python<'_>,hook:&Bound<'_,PyAny>,context:Py<PyAny>,dispatcher:&omni_native_runtime::bindings::dispatch::NativeDispatchPort)->PyResult<()> {
        let binding=PythonBusinessHook::from_hook(py,hook,self.flights.clone())?;
        let native_context=context.bind(py).extract::<PyRef<'_,crate::python_roles::cancel_values::PythonInterfaceCancelContext>>()?.native(py)?;
        let sender=dispatcher.sender()?;
        if !self.owner || self.started.swap(true,std::sync::atomic::Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err("cancel hook invocation is not an unstarted owner"));
        }
        start_hook_flight(binding, native_context, Some(Arc::new(context)), sender,
            self.key.clone(),self.timeout,self.cancel.clone(),self.error.clone());
        Ok(())
    }
    fn result_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let ready=self.ready.lock().unwrap().take().ok_or_else(||PyRuntimeError::new_err("hook invocation already observed"))?;
        let failure=self.error.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let result=ready.await.ok_or_else(||Error::Runtime("cancel hook flight discarded".into()))?;
            if let Some(error)=failure.lock().unwrap().take(){return Err(error);}
            Ok(result)
        },|result,py|Ok(Py::new(py,crate::python_roles::cancel_values::PythonHookResult::from_native(py,result)?)?.into_any()),crate::python_graph_call::error,||Ok(()))
    }
}
impl Drop for PythonHookInvocation {
    fn drop(&mut self) {
        if self.owner {
            self.cancel.cancel();
            if !self.started.load(std::sync::atomic::Ordering::Acquire){self.flights.abandon(&self.key);}
        }
    }
}


/// Startup-bound business callable. Native flights, timeout, cancellation and
/// physical completion are shared by Role cancellation and the public invoker.
#[derive(Clone)]
pub(crate) struct PythonBusinessHook {
    callback: Arc<Py<PyAny>>,
    context: Arc<Py<PyAny>>,
    legacy: bool,
    returns_result: bool,
    flights: CancelHookFlights,
}
pub(crate) fn require_async_hook(py: Python<'_>, callback: &Bound<'_,PyAny>) -> PyResult<()> {
    if !py.import("omni_flow.utils.native_runtime.callbacks")?
        .getattr("is_async_coroutine_callable")?.call1((callback,))?.is_truthy()? {
        return Err(pyo3::exceptions::PyTypeError::new_err("cancel business hook must be async"));
    }
    Ok(())
}
impl PythonBusinessHook {
    pub(crate) fn from_hook(py:Python<'_>, hook:&Bound<'_,PyAny>, flights:CancelHookFlights) -> PyResult<Self> {
        let callback=hook.getattr("function")?.unbind();
        let style:String=hook.getattr("style")?.extract()?;
        let legacy=match style.as_str() {"typed"=>false,"legacy"=>true,_=>return Err(PyValueError::new_err("invalid cancel hook style"))};
        Self::new(py,callback,legacy,false,flights)
    }
    pub(crate) fn override_callback(py:Python<'_>,callback:Py<PyAny>) -> PyResult<Self> {
        Self::new(py,callback,false,true,CancelHookFlights::default())
    }
    fn new(py:Python<'_>,callback:Py<PyAny>,legacy:bool,returns_result:bool,flights:CancelHookFlights)->PyResult<Self> {
        require_async_hook(py,callback.bind(py))?;
        Ok(Self {callback:Arc::new(callback),context:Arc::new(py.import("contextvars")?.call_method0("copy_context")?.unbind()),
            legacy,returns_result,flights})
    }
    pub(crate) fn invoke(&self,context:InterfaceCancelContext,dispatcher:omni_native_runtime::bindings::dispatch::DispatchSender,
        timeout:std::time::Duration)->crate::roles::graph_call::OriginFuture<crate::roles::cancellation::HookResult> {
        let key=HookKey {request:context.request.clone(),cancel_id:context.cancel_id.clone(),interface_name:context.interface_name.clone()};
        let admission=self.flights.begin(key.clone(),true);
        if admission.owner {
            start_hook_flight(self.clone(),context,None,dispatcher,key,timeout,Default::default(),Default::default());
        }
        Box::pin(async move {admission.result.await.ok_or_else(||Error::Runtime("cancel hook flight discarded".into()))})
    }
    /// A custom invocation override may call the default implementation via
    /// super(). It must not occupy the default hook's same-key single flight.
    pub(crate) fn dispatch_override(&self,context:InterfaceCancelContext,dispatcher:omni_native_runtime::bindings::dispatch::DispatchSender,
        timeout:std::time::Duration,continuation:Option<std::sync::Weak<crate::python_cancel::HookContinuation>>)->crate::roles::graph_call::OriginFuture<crate::roles::cancellation::HookResult> {
        self.dispatch(context,None,dispatcher,timeout,Default::default(),continuation)
    }
    fn dispatch(&self,context:InterfaceCancelContext,original:Option<Arc<Py<PyAny>>>,
        dispatcher:omni_native_runtime::bindings::dispatch::DispatchSender,timeout:std::time::Duration,
        cancellation:crate::execution::invocation::CancellationToken,continuation:Option<std::sync::Weak<crate::python_cancel::HookContinuation>>)->crate::roles::graph_call::OriginFuture<crate::roles::cancellation::HookResult> {
        use crate::roles::cancellation::{HookResult,HookOutcome};
        let callback=self.callback.clone();let captured=self.context.clone();
        let legacy=self.legacy;let returns_result=self.returns_result;
        Box::pin(async move {
            let cancelled=cancellation.clone();
            let call=dispatcher.call_async(move |py| {
                if cancelled.is_cancelled() {return Err(py.import("asyncio")?.getattr("CancelledError")?.call0().map(PyErr::from_value)?);}
                require_async_hook(py,callback.bind(py))?;
                let args=if legacy {
                    pyo3::types::PyTuple::new(py,[context.request.session_id(),context.request.gc_id()])?.unbind()
                } else {
                    let context=match original {Some(context)=>context.as_ref().clone_ref(py),None=>{
                        let mut context=crate::python_roles::cancel_values::PythonInterfaceCancelContext::from_native(py,context)?;
                        context.continuation=continuation;
                        Py::new(py,context)?.into_any()
                    }};
                    pyo3::types::PyTuple::new(py,[context])?.unbind()
                };
                let captured=captured.bind(py).call_method0("copy")?;
                py.import("omni_flow.utils.native_runtime.calls")?.call_method1("invoke_on_loop_in_context",(captured,callback.bind(py),args)).map(Bound::unbind)
            },move |py,result| {
                result.and_then(|value| {
                    if returns_result {value.bind(py).extract::<PyRef<'_,crate::python_roles::cancel_values::PythonHookResult>>()?.native(py)}
                    else {Ok(HookResult {outcome:HookOutcome::Succeeded,detail:String::new()})}
                }).map_err(|error| {
                    if py.import("asyncio").and_then(|module|module.getattr("CancelledError"))
                        .is_ok_and(|class|error.value(py).is_instance(&class).unwrap_or(false)) {Error::Settled}
                    else {crate::python_public_transport::transport_callback_error(error)}
                })
            }).map_err(Error::Runtime)?;
            let stop=call.cancellation;let body=call.result;tokio::pin!(body);
            tokio::select! {biased;
                result=&mut body=>result.ok_or_else(||Error::Runtime("cancel hook dispatcher stopped".into()))?,
                _=cancellation.when_cancelled()=>{
                    stop.cancel();let result=body.await;
                    if let Some(Err(error))=result {if !matches!(error,Error::Settled){return Err(error);}}
                    Err(Error::Settled)
                },
                elapsed=omni_native_runtime::io::deadline_future(timeout)=>{
                    stop.cancel();let result=body.await;
                    elapsed.map_err(|error|Error::Runtime(error.to_string()))?;
                    let detail=match result {Some(Ok(_))|Some(Err(Error::Settled))=>format!("cancel hook timed out after {}s",timeout.as_secs_f64()),
                        Some(Err(error))=>format!("cancel hook timed out after {}s; cleanup failed: {error}",timeout.as_secs_f64()),None=>"cancel hook dispatcher stopped during timeout cleanup".into()};
                    Ok(HookResult {outcome:HookOutcome::TimedOut,detail})
                }
            }
        })
    }
}
fn start_hook_flight(binding:PythonBusinessHook,context:InterfaceCancelContext,original:Option<Arc<Py<PyAny>>>,
    dispatcher:omni_native_runtime::bindings::dispatch::DispatchSender,key:HookKey,timeout:std::time::Duration,
    cancel:crate::execution::invocation::CancellationToken,failure:Arc<Mutex<Option<Error>>>) {
    crate::support::task::Task::spawn_background(run_hook_flight(binding,context,original,dispatcher,key,timeout,cancel,failure));
}
async fn run_hook_flight(binding:PythonBusinessHook,context:InterfaceCancelContext,original:Option<Arc<Py<PyAny>>>,
    dispatcher:omni_native_runtime::bindings::dispatch::DispatchSender,key:HookKey,timeout:std::time::Duration,
    cancel:crate::execution::invocation::CancellationToken,failure:Arc<Mutex<Option<Error>>>) {
    let flights=binding.flights.clone();
    // Construct the provider Future inside the panic boundary as well as polling
    // it there. No provider code runs after the original flight is settled.
    settle_hook_flight(flights,key,cancel.clone(),failure,async move {
        binding.dispatch(context,original,dispatcher,timeout,cancel,None).await
    }).await;
}
async fn settle_hook_flight(flights:CancelHookFlights,key:HookKey,
    cancel:crate::execution::invocation::CancellationToken,failure:Arc<Mutex<Option<Error>>>,
    work:impl std::future::Future<Output=crate::Result<crate::roles::cancellation::HookResult>>) {
    use crate::roles::cancellation::{HookResult,HookOutcome};
    let result=crate::support::task::catch_result(work,"cancel hook adapter panicked").await;
    if cancel.is_cancelled() || matches!(result,Err(Error::Settled)) {
        *failure.lock().unwrap_or_else(|poison|poison.into_inner())=Some(result.err().unwrap_or(Error::Settled));
        flights.abandon(&key);
    } else {
        let result=match result {Ok(result)=>result,Err(error)=>HookResult {outcome:HookOutcome::Failed,detail:error.to_string()}};
        flights.finish(&key,result);
    }
}

#[cfg(test)]
mod public_invocation_tests {
    use super::*;
    #[test]
    fn provider_panic_settles_original_hook_flight_and_all_peers() {
        for (cancelled,delayed) in [(false,false),(false,true),(true,false),(true,true)] {
            let flights=CancelHookFlights::default();
            let key=HookKey {request:crate::protocol::RequestKey::new("session","gc").unwrap(),
                cancel_id:"cancel".into(),interface_name:"run".into()};
            let owner=flights.begin(key.clone(),true);
            let peer=flights.begin(key.clone(),true);
            assert!(owner.owner);assert!(!peer.owner);
            let cancel=crate::execution::invocation::CancellationToken::default();
            if cancelled {cancel.cancel();}
            let failure=Arc::new(Mutex::new(None));
            crate::support::task::block_on(async {
                settle_hook_flight(flights.clone(),key,cancel,failure.clone(),async {
                    if delayed {crate::support::task::yield_once().await;}
                    panic!("provider setup or poll panicked")
                }).await;
                let owner=owner.result.await.unwrap();let peer=peer.result.await.unwrap();
                assert_eq!(owner,peer);
                assert_eq!(owner.outcome,crate::roles::cancellation::HookOutcome::Failed);
                assert_eq!(owner.detail,if cancelled {"cancel hook invocation cancelled"}else{"runtime invariant: cancel hook adapter panicked"});
            });
            assert_eq!(flights.running_count(),0);
            assert_eq!(flights.completed_count(),usize::from(!cancelled));
            assert_eq!(failure.lock().unwrap().is_some(),cancelled);
        }
    }
}

//! SDK callback adaptation for the native distributed cancellation driver.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::protocol::RequestKey;
use crate::python_execution::future_to_python_with_error;
use crate::roles::cancel_coordinator::{
    CancelCoordinator, CancelDriver, CancelFuture, CancelSpec, EndpointHookOutcome, NativeCancelRpc,
};
use crate::roles::cancellation::{EndpointDrainTicket, HookResult, InterfaceCancelContext};
use crate::roles::service::RoleAdmission;
use omni_native_runtime::bindings::dispatch::{DispatchSender, NativeDispatchPort};
use crate::{Error, Result};
use pyo3::exceptions::{PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;
use std::sync::{Arc, Mutex};

fn callback_error(error: PyErr) -> Error {
    Error::Runtime(error.to_string())
}
fn cancel_error(error: Error) -> PyErr {
    match error {
        Error::Protocol(detail) => PyValueError::new_err(detail),
        Error::RpcTimeout(detail) => omni_native_runtime::bindings::python::with_python(|py| {
            let error = PyTimeoutError::new_err(detail);
            error.set_cause(
                py,
                Some(PyTimeoutError::new_err(
                    "native cancellation deadline elapsed",
                )),
            );
            error
        }),
        error => PyRuntimeError::new_err(error.to_string()),
    }
}
struct Callbacks {
    hook: Option<Py<PyAny>>,
    cancel: Option<Py<PyAny>>,
}
#[derive(Clone)]
enum BoundCancelHook { Framework, Native(crate::extensions::CancelBinding), PythonBusiness(crate::python_hooks::PythonBusinessHook) }
#[derive(Default)]
struct BindingConfiguration { revision: u64, borrowed: usize, closed: bool }
pub(crate) struct HookContinuation {
    configuration:std::sync::Weak<Mutex<BindingConfiguration>>,
    key:crate::roles::cancellation::HookKey,
    activity:Arc<omni_native_runtime::activity::Activity>,
}
struct NativeBindingBorrow { configuration: Arc<Mutex<BindingConfiguration>> }
impl Drop for NativeBindingBorrow {
    fn drop(&mut self) { self.configuration.lock().unwrap().borrowed -= 1; }
}
fn borrow_configuration(configuration: &Arc<Mutex<BindingConfiguration>>, revision: u64) -> Result<Arc<NativeBindingBorrow>> {
    let mut state=configuration.lock().unwrap();
    if state.revision!=revision { return Err(Error::Protocol("cancel bindings changed during native export".into())); }
    state.borrowed+=1;
    Ok(Arc::new(NativeBindingBorrow {configuration:configuration.clone()}))
}
struct PythonDriver {
    configuration: Arc<Mutex<BindingConfiguration>>,
    native_binding: Option<Arc<NativeBindingBorrow>>,
    native_view: bool,
    native_hooks: Mutex<std::collections::HashMap<String,BoundCancelHook>>,
    admission: RoleAdmission,
    business_override: Mutex<Option<crate::python_hooks::PythonBusinessHook>>,
    callbacks: Mutex<Option<Arc<Callbacks>>>,
    dispatcher: DispatchSender,
    active: Option<crate::roles::hooks::ActiveCancelInterfaces>,
    local: Mutex<Option<crate::roles::graph_call::LocalGraphControl>>,
}
impl PythonDriver {
    fn configure<T>(&self, change: impl FnOnce() -> T) -> Result<T> {
        let mut configuration=self.configuration.lock().unwrap();
        if configuration.closed { return Err(Error::Protocol("cancel coordinator is closed".into())); }
        if configuration.borrowed>0 {
            return Err(Error::Protocol("cancel bindings are captured by a live native graph export".into()));
        }
        let previous=change();
        configuration.revision=configuration.revision.wrapping_add(1);
        drop(configuration);
        Ok(previous)
    }
    fn callback(&self, raw: Value, hook: bool, request: Option<RequestKey>) -> CancelFuture<Value> {
        let callbacks = self.callbacks.lock().unwrap().clone();
        let Some(callbacks) = callbacks else {
            return Box::pin(async { Err(Error::Runtime("cancel coordinator closed".into())) });
        };
        let dispatcher = self.dispatcher.clone();
        Box::pin(async move {
            let call = dispatcher.call_async(move |py| {
                let callback = if hook { &callbacks.hook } else { &callbacks.cancel };
                let callback=callback.as_ref().ok_or_else(||PyValueError::new_err("unregistered cancel interface has no explicit business dispatcher"))?;
                crate::python_hooks::require_async_hook(py,callback.bind(py))?;
                let payload = crate::python_payload::to_py(py, &raw)?;
                if let Some(request) = request {
                    payload.bind(py).set_item("request", crate::python_roles::PythonRequestKey { request })?;
                }
                callback.call1(py, (payload,))
            }, |py, value| {
                value.and_then(|value| {
                    if value.is_none(py) { Ok(Value::Null) }
                    else { crate::python_protocol::wire_value(py, value.bind(py)) }
                }).map_err(callback_error)
            }).map_err(Error::Runtime)?.cancel_on_drop();
            call.await.unwrap_or_else(|| Err(Error::Runtime("cancel SDK callback discarded".into())))
        })
    }
    fn registered_hook(&self, context: InterfaceCancelContext,activity:Arc<omni_native_runtime::activity::Activity>) -> CancelFuture<HookResult> {
        let (binding,local)={
            let _configuration=self.configuration.lock().unwrap();
            (self.native_hooks.lock().unwrap().get(&context.interface_name).cloned(),self.local.lock().unwrap().clone())
        };
        let context=if let Some(active)=&self.active {active.context(&context)} else {context};
        let dispatcher=self.dispatcher.clone();
        Box::pin(async move {
            let _activity=activity;
            // This helper may be invoked independently of the distributed
            // driver. Retain the exact original contexts before invoke() can
            // eagerly begin the native flight. It remains hook-only: a super()
            // continuation must not fence its outer override's live forward.
            let _hold=local.as_ref().map(|local|local.hold_cancel_callback(&context.request)).transpose()?;
            match binding {
                Some(BoundCancelHook::Framework)=>Ok(HookResult {outcome:crate::roles::cancellation::HookOutcome::NotConfigured,detail:String::new()}),
                Some(BoundCancelHook::Native(binding))=>binding.invoke(context,std::time::Duration::from_secs(5)).await,
                Some(BoundCancelHook::PythonBusiness(binding))=>binding.invoke(context,dispatcher,std::time::Duration::from_secs(5)).await,
                None=>Err(Error::Protocol("unregistered cancel interface".into())),
            }
        })
    }
    fn hook(&self, context: InterfaceCancelContext,activity:Option<Arc<omni_native_runtime::activity::Activity>>) -> CancelFuture<(bool, HookResult)> {
        let local = self.local.lock().unwrap().clone();
        let binding=self.native_hooks.lock().unwrap().get(&context.interface_name).cloned();
        let policy=self.business_override.lock().unwrap().clone();
        if policy.is_some() || matches!(binding,Some(BoundCancelHook::PythonBusiness(_))) {
            let active_context=self.active.as_ref().map_or_else(||context.clone(),|active|active.context(&context));
            let business=match &binding {Some(BoundCancelHook::PythonBusiness(binding))=>Some(binding.clone()),_=>None};
            let dispatcher=self.dispatcher.clone();
            let continuation=activity.map(|activity|Arc::new(HookContinuation {
                configuration:Arc::downgrade(&self.configuration),activity,
                key:crate::roles::cancellation::HookKey {request:context.request.clone(),cancel_id:context.cancel_id.clone(),interface_name:context.interface_name.clone()},
            }));
            return Box::pin(async move {
                let _hold=local.as_ref().map(|local|local.hold_cancel_callback(&context.request)).transpose()?;
                if let Some(local)=&local {local.fence_admission(&context.request,&context.reason);}
                // invoke() can eagerly start the shared native hook flight.
                // Acquire the physical hold before constructing that Future.
                let future=match policy {
                    Some(policy)=>policy.dispatch_override(active_context,dispatcher,std::time::Duration::from_secs(5),continuation.as_ref().map(Arc::downgrade)),
                    None=>business.expect("Python business binding selected above").invoke(active_context,dispatcher,std::time::Duration::from_secs(5)),
                };
                let result=future.await;
                drop(continuation);
                if let Some(local)=local {local.fence(&context.request,&context.reason).await?;}
                // The startup-bound business callback owns potentially resident
                // state even when the current activation membership is empty.
                Ok((true, result?))
            });
        }
        if let Some(BoundCancelHook::Framework)=&binding {
            return Box::pin(async move {
                let local=local.ok_or_else(||Error::Runtime("framework cancel requires its native local owner".into()))?;
                // Default forwards need no business-hook membership, but their
                // admitted graph still owns cancellation and physical drain.
                let active=local.requests(context.request.session_id(),Some(context.request.gc_id()))
                    .contains(&context.request);
                let _hold=local.hold_cancel_callback(&context.request)?;
                local.fence(&context.request,&context.reason).await?;
                Ok((active, HookResult {outcome:crate::roles::cancellation::HookOutcome::NotConfigured,detail:String::new()}))
            });
        }
        if let (Some(BoundCancelHook::Native(binding)),Some(local))=(binding,local.clone()) {
            return Box::pin(async move {
                // An explicit binding can own business state between forward
                // activations. Membership describes the context, not whether
                // the business cancellation callback exists or needs to run.
                let result=local.invoke_cancel_hook(&binding,&context,std::time::Duration::from_secs(5)).await;
                // Join graph/resource drain even between activations: a
                // configured hook just handled potentially resident state.
                Ok((true, result?))
            });
        }
        if !self.callbacks.lock().unwrap().as_ref().is_some_and(|callbacks|callbacks.hook.is_some()) {
            return Box::pin(async {Err(Error::Protocol("unregistered cancel interface".into()))});
        }
        let request = context.request.clone();
        let reason = context.reason.clone();
        let raw = serde_json::to_value(&context).map_err(|error| Error::Runtime(error.to_string()));
        let future = match raw {
            Ok(mut raw) => {
                raw["_native_fenced"] = Value::Bool(local.is_some());
                self.callback(raw, true, Some(context.request))
            },
            Err(error) => Box::pin(async move { Err(error) }),
        };
        Box::pin(async move {
            let _hold = local.as_ref().map(|local| local.hold_cancel_callback(&request)).transpose()?;
            if let Some(local) = &local { local.fence_admission(&request, &reason); }
            let result = future.await;
            if let Some(local) = local { local.fence(&request, &reason).await?; }
            let value = result?;
            let active = value.get("active").and_then(Value::as_bool).unwrap_or(false);
            let hook = serde_json::from_value(value).map_err(|error| Error::Runtime(error.to_string()))?;
            Ok((active, hook))
        })
    }
    fn endpoint_owned(&self, context: InterfaceCancelContext,activity:Option<Arc<omni_native_runtime::activity::Activity>>) -> CancelFuture<EndpointHookOutcome> {
        let local = self.local.lock().unwrap().clone();
        let held = local.as_ref().map(|local|local.hold_cancel_callback(&context.request)).transpose();
        let reason = context.reason.clone();
        let future = self.hook(context,activity);
        Box::pin(async move {
            let held = held?;
            let generations = held.as_ref().map(|held|held.generations()).unwrap_or_default();
            let result = crate::support::task::catch_result(future,"cancel endpoint hook panicked").await;
            let (active, hook) = match result {
                Ok((active, hook)) => (active, Ok(hook)),
                Err(error) => (false, Err(error)),
            };
            let physical = if let Some(held) = held.as_ref().filter(|held|held.has_contexts()) {
                // hook() already owns its actual hook/MM fence result. Do not
                // issue another by-name MM interrupt after that await. Its
                // failure remains a failure even if these original Arcs drain.
                Some(held.physical_drain(&reason))
            } else {None};
            drop(held);
            match hook {
                Err(error) if physical.is_none() => Err(error),
                hook => Ok(EndpointHookOutcome {active:active||physical.is_some(),hook,physical,generations}),
            }
        })
    }
    fn begin_close(&self) {
        let mut configuration=self.configuration.lock().unwrap();
        configuration.closed=true;
        configuration.revision=configuration.revision.wrapping_add(1);
    }
    fn close(&self) {
        let (callbacks,hooks,policy,local)={
            let mut configuration=self.configuration.lock().unwrap();
            configuration.closed=true;
            configuration.revision=configuration.revision.wrapping_add(1);
            (self.callbacks.lock().unwrap().take(),
             std::mem::take(&mut *self.native_hooks.lock().unwrap()),
             self.business_override.lock().unwrap().take(),
             self.local.lock().unwrap().take())
        };
        // Actual Python callback destructors may reenter registration. Neither
        // callbacks nor map/override owners may be dropped under native locks.
        drop(callbacks);drop(hooks);drop(policy);drop(local);
    }
}
impl CancelDriver for PythonDriver {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        use omni_native_runtime::service_abi::ExecutionContract;
        // Bindings remain mutable until a complete owner freeze is available.
        // Report actual reachable business effects without calling them native.
        let bindings=self.native_hooks.lock().unwrap().values().cloned().collect::<Vec<_>>();
        let mut effects=if self.native_view {ExecutionContract::NATIVE} else {ExecutionContract::UNVERIFIED};
        for binding in bindings {effects=effects.union(match binding {
            BoundCancelHook::Framework=>ExecutionContract::NATIVE,
            BoundCancelHook::Native(binding)=>binding.callback.execution_contract(),
            BoundCancelHook::PythonBusiness(_)=>ExecutionContract::PYTHON_RUNTIME,
        });}
        if self.business_override.lock().unwrap().is_some()
            || self.callbacks.lock().unwrap().as_ref().is_some_and(|callbacks|callbacks.hook.is_some()||callbacks.cancel.is_some()) {
            effects=effects.union(ExecutionContract::PYTHON_RUNTIME);
        }
        let local=self.local.lock().unwrap().clone();
        if let Some(local)=local {effects=effects.union(local.execution_contract());}
        effects
    }
    fn native_snapshot(&self) -> Result<Arc<dyn CancelDriver>> {
        let (revision,hooks,local)={
            let configuration=self.configuration.lock().unwrap();
            if configuration.closed {return Err(Error::Protocol("cancel coordinator is closed".into()));}
            if self.business_override.lock().unwrap().is_some()
                || self.callbacks.lock().unwrap().as_ref().is_some_and(|callbacks|callbacks.hook.is_some()||callbacks.cancel.is_some()) {
                return Err(Error::Protocol("native cancellation cannot capture a Python business dispatcher".into()));
            }
            (configuration.revision,self.native_hooks.lock().unwrap().clone(),self.local.lock().unwrap().clone())
        };
        for binding in hooks.values() {
            match binding {
                BoundCancelHook::Framework=>{},
                BoundCancelHook::Native(binding)=>binding.callback.execution_contract()
                    .require_native_framework("native cancel hook",true).map_err(Error::Protocol)?,
                BoundCancelHook::PythonBusiness(_)=>return Err(Error::Protocol("native cancellation cannot capture a Python business hook".into())),
            }
        }
        let local=local.ok_or_else(||Error::Protocol("native cancellation requires its configured local owner".into()))?.native_snapshot()?;
        // Provider verification may reenter registration. Commit the borrow
        // only if the exact captured configuration still owns this revision.
        let native_binding=match &self.native_binding {
            Some(borrowed)=>borrowed.clone(),
            None=>borrow_configuration(&self.configuration,revision)?,
        };
        Ok(Arc::new(Self {
            configuration:self.configuration.clone(),native_binding:Some(native_binding),
            native_view:true,native_hooks:Mutex::new(hooks),admission:self.admission.clone(),
            business_override:Mutex::new(None),callbacks:Mutex::new(None),dispatcher:self.dispatcher.clone(),
            active:Some(local.active.clone()),local:Mutex::new(Some(local)),
        }))
    }
    fn local_requests(&self, session: &str, gc: Option<&str>) -> Result<Vec<RequestKey>> {
        let mut requests = self.admission.request_keys(session, gc);
        if let Some(active) = &self.active {
            requests.extend(active.requests(session, gc));
            requests.sort_by(|a, b| a.gc_id().cmp(b.gc_id()));
            requests.dedup();
        }
        Ok(requests)
    }
    fn local_hook(&self, context: InterfaceCancelContext) -> CancelFuture<HookResult> {
        let future = self.hook(context,None);
        Box::pin(async move { Ok(future.await?.1) })
    }
    fn endpoint_hook_owned(&self,context:InterfaceCancelContext)->CancelFuture<EndpointHookOutcome> {self.endpoint_owned(context,None)}
    fn local_hook_with_activity(&self,context:InterfaceCancelContext,activity:Arc<omni_native_runtime::activity::Activity>)->CancelFuture<HookResult> {
        let future=self.hook(context,Some(activity));
        Box::pin(async move {Ok(future.await?.1)})
    }
    fn endpoint_hook_owned_with_activity(&self,context:InterfaceCancelContext,activity:Arc<omni_native_runtime::activity::Activity>)->CancelFuture<EndpointHookOutcome> {self.endpoint_owned(context,Some(activity))}
    fn cancel_local(&self, spec: CancelSpec) -> CancelFuture<()> {
        if let Some(local) = self.local.lock().unwrap().clone() {
            return Box::pin(async move {
                local.cancel(spec.clone()).await?;
                if spec.wait {
                    for future in local.active.wait_matching(&spec.session_id, spec.gc_id.as_deref()) { future.await; }
                    for future in local.active.wait_controls(&spec.session_id, spec.gc_id.as_deref()) { future.await; }
                }
                Ok(())
            });
        }
        let active = self.active.clone();
        let session = spec.session_id.clone();
        let gc = spec.gc_id.clone();
        let wait = spec.wait;
        let raw = serde_json::to_value(&spec).map_err(|error| Error::Runtime(error.to_string()));
        let future = match raw {
            Ok(raw) => self.callback(raw, false, None),
            Err(error) => Box::pin(async move { Err(error) }),
        };
        Box::pin(async move {
            future.await?;
            if wait {
                if let Some(active) = active {
                    for future in active.wait_matching(&session, gc.as_deref()) {
                        future.await;
                    }
                    for future in active.wait_controls(&session, gc.as_deref()) {
                        future.await;
                    }
                }
            }
            Ok(())
        })
    }
    fn cancel_endpoint_local(&self, spec: CancelSpec) -> CancelFuture<()> {
        if let Some(local) = self.local.lock().unwrap().clone() {
            return Box::pin(async move { local.cancel(spec).await });
        }
        let raw = serde_json::to_value(&spec).map_err(|error| Error::Runtime(error.to_string()));
        let future = match raw {
            Ok(raw) => self.callback(raw, false, None),
            Err(error) => Box::pin(async move { Err(error) }),
        };
        Box::pin(async move {
            future.await?;
            Ok(())
        })
    }
}
#[pyclass(
    name = "CancelCoordinator",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonCancelCoordinator {
    pub(crate) coordinator: CancelCoordinator,
    driver: Arc<PythonDriver>,
}
impl PythonCancelCoordinator {
    pub(crate) fn local(&self) -> Option<crate::roles::graph_call::LocalGraphControl> {
        self.driver.local.lock().unwrap().clone()
    }
}
impl PythonCancelCoordinator {
    pub(crate) fn close_action(&self)->omni_native_runtime::close_service::Close {
        let coordinator=self.coordinator.clone();let driver=self.driver.clone();
        Arc::new(move || {let coordinator=coordinator.clone();let driver=driver.clone();Box::pin(async move {
            driver.begin_close();
            coordinator.stop().map_err(|e|e.to_string())?;
            coordinator.wait_closed().map_err(|e|e.to_string())?.await.ok_or_else(||"cancellation shutdown owner stopped".to_owned())?;
            driver.close();Ok(())
        })})
    }
}
#[pymethods]
impl PythonCancelCoordinator {
    fn register_rust_hook(&self,interface:&str,implementation:&crate::python_extensions::PythonImplementation)->PyResult<()> {
        let hook=implementation.cancel.clone().ok_or_else(||pyo3::exceptions::PyTypeError::new_err("expected a Rust cancel implementation"))?;
        let old=self.driver.configure(||self.driver.native_hooks.lock().unwrap().insert(interface.into(),BoundCancelHook::Native(hook))).map_err(cancel_error)?;
        drop(old);Ok(())
    }
    fn register_python_hook(&self,py:Python<'_>,interface:&str,hook:&Bound<'_,PyAny>,flights:&crate::python_hooks::PythonCancelHookFlights)->PyResult<()> {
        crate::nonempty(interface,"cancel interface").map_err(cancel_error)?;
        let hook=crate::python_hooks::PythonBusinessHook::from_hook(py,hook,flights.flights.clone())?;
        let old=self.driver.configure(||self.driver.native_hooks.lock().unwrap().insert(interface.into(),BoundCancelHook::PythonBusiness(hook))).map_err(cancel_error)?;
        drop(old);Ok(())
    }
    /// This explicit business dispatcher may handle arbitrary interface names.
    /// It is never inferred from absent membership or advertised as native.
    fn register_business_override(&self,py:Python<'_>,callback:Py<PyAny>)->PyResult<()> {
        let callback=crate::python_hooks::PythonBusinessHook::override_callback(py,callback)?;
        let old=self.driver.configure(||self.driver.business_override.lock().unwrap().replace(callback)).map_err(cancel_error)?;
        drop(old);Ok(())
    }
    fn invoke_registered_hook(&self,py:Python<'_>,context:&crate::python_roles::cancel_values::PythonInterfaceCancelContext)->PyResult<Py<PyAny>> {
        let native=context.native(py)?;
        let continuation=context.continuation.as_ref().and_then(std::sync::Weak::upgrade);
        let activity=if let Some(continuation)=continuation {
            let key=crate::roles::cancellation::HookKey {request:native.request.clone(),cancel_id:native.cancel_id.clone(),interface_name:native.interface_name.clone()};
            if !continuation.configuration.ptr_eq(&Arc::downgrade(&self.driver.configuration)) || continuation.key!=key {
                return Err(PyValueError::new_err("cancel hook continuation does not match its original owner"));
            }
            continuation.activity.clone()
        } else {self.coordinator.admit_hook().map_err(cancel_error)?};
        let future=self.driver.registered_hook(native,activity.clone());
        let completion=CancelCoordinator::io_owned(activity,future);
        crate::python_execution::hook_future_to_python(py,async move {
            completion.await.ok_or_else(||Error::Runtime("registered cancel hook physical owner stopped".into()))?
        })
    }
    /// Explicit startup binding after inspection found no business override.
    fn register_framework_hook(&self,interface:&str)->PyResult<()> {
        crate::nonempty(interface,"cancel interface").map_err(cancel_error)?;
        let old=self.driver.configure(||self.driver.native_hooks.lock().unwrap().insert(interface.into(),BoundCancelHook::Framework)).map_err(cancel_error)?;
        drop(old);Ok(())
    }
    #[new]
    #[pyo3(signature = (role,local_ip,local_port,admission,local_hook,cancel_local,dispatcher,registry=None,active_interfaces=None,max_concurrent_hooks=32))]
    fn new(
        role: String,
        local_ip: String,
        local_port: i64,
        admission: &crate::python_roles::PythonRoleAdmission,
        local_hook: Option<Py<PyAny>>,
        cancel_local: Option<Py<PyAny>>,
        dispatcher: &NativeDispatchPort,
        registry: Option<Py<PyAny>>,
        active_interfaces: Option<&crate::python_hooks::PythonActiveCancelInterfaces>,
        max_concurrent_hooks: usize,
    ) -> PyResult<Self> {
        omni_native_runtime::bindings::python::with_python(|py| {
            for callback in [&local_hook,&cancel_local].into_iter().flatten() {
                crate::python_hooks::require_async_hook(py,callback.bind(py))?;
            }
            Ok::<_,PyErr>(())
        })?;
        let driver = Arc::new(PythonDriver {
            configuration:Arc::default(),native_binding:None,
            native_view:false,
            native_hooks: Mutex::new(Default::default()),
            business_override: Mutex::new(None),
            admission: admission.admission.clone(),
            local: Mutex::new(None),
            active: active_interfaces.map(|active| active.active.clone()),
            dispatcher: dispatcher.sender()?,
            callbacks: Mutex::new(Some(Arc::new(Callbacks {
                hook: local_hook,
                cancel: cancel_local,
            }))),
        });
        let registry = registry.map(|registry| {
            omni_native_runtime::bindings::python::with_python(|py| -> PyResult<Arc<dyn crate::roles::cancel_coordinator::CancelDiscovery>> {
                let native = registry.extract::<PyRef<'_, crate::python_discovery::NativeServiceRegistry>>(py)
                    .map_err(|_|pyo3::exceptions::PyTypeError::new_err(
                        "cancel discovery requires NativeServiceRegistry; Python registry callbacks are unsupported"))?;
                Ok(Arc::new(native.registry()))
            })
        }).transpose()?;
        let remote = Arc::new(NativeCancelRpc {local_ip: local_ip.clone()});
        let coordinator = CancelCoordinator::new_with_hook_limit(
            role,
            local_ip,
            local_port,
            registry,
            driver.clone(),
            remote,
            max_concurrent_hooks,
        )
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(Self {
            coordinator,
            driver,
        })
    }
    #[pyo3(signature=(leases,native_service=None,fence_callback=None))]
    fn configure_local(&self, leases:&crate::python_lease::PythonRoleLeaseBoundary,
        native_service:Option<&Bound<'_,pyo3::types::PyCapsule>>,fence_callback:Option<Py<PyAny>>) -> PyResult<()> {
        let client = native_service.map(|service| omni_native_runtime::bindings::service_abi::import_capsule(service)
            .map(omni_flow_data_flow_v2::sdk::bridge::ClientBridge::new)).transpose()?;
        let active=self.driver.active.clone().ok_or_else(||PyRuntimeError::new_err("native cancellation requires active owner"))?;
        let leases = leases.boundary.as_ref().ok_or_else(||PyRuntimeError::new_err("lease boundary is closed"))?.clone();
        let mut local=crate::roles::graph_call::LocalGraphControl::new(
            self.driver.admission.clone(),active,leases,client);
        if let Some(callback)=fence_callback {
            omni_native_runtime::bindings::python::with_python(|py|crate::python_hooks::require_async_hook(py,callback.bind(py)))?;
            let callback=Arc::new(callback);let dispatcher=self.driver.dispatcher.clone();
            local.fence_adapter=Some(Arc::new(move |request,reason| {
                let callback=callback.clone();let dispatcher=dispatcher.clone();
                Box::pin(async move {
                    let call=dispatcher.call_async(move |py| {
                        crate::python_hooks::require_async_hook(py,callback.bind(py))?;
                        callback.call1(py,(crate::python_roles::PythonRequestKey {request},reason))
                    },
                        |_,result|result.map(|_|()).map_err(callback_error)).map_err(Error::Runtime)?;
                    call.result.await.ok_or_else(||Error::Runtime("custom resource cancellation stopped".into()))?
                })
            }));
        }
        let mut pending=Some(local);
        self.driver.configure(|| {
            let mut slot=self.driver.local.lock().unwrap();
            if slot.is_some() { return Err(PyRuntimeError::new_err("native local cancellation already configured")); }
            *slot=pending.take();Ok(())
        }).map_err(cancel_error)?
    }
    fn add_engine(&self, engine:&crate::python_execution::PythonControlFlowEngine)->PyResult<()> {
        self.driver.configure(|| {
            let local=self.driver.local.lock().unwrap().clone().ok_or_else(||PyRuntimeError::new_err("native local cancellation is not configured"))?;
            local.add_engine(engine.engine.clone()).map_err(cancel_error)
        }).map_err(cancel_error)?
    }
    fn cancel_local(&self, py:Python<'_>, spec:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        let spec:CancelSpec=crate::python_protocol::from_python(spec)?;
        let activity=self.coordinator.admit_hook().map_err(cancel_error)?;
        let future=self.driver.cancel_endpoint_local(spec);
        let completion=CancelCoordinator::io_owned(activity,future);
        future_to_python_with_error(py,async move {
            completion.await.ok_or_else(||Error::Runtime("local cancellation physical owner stopped".into()))??;
            Ok(Value::Null)
        },cancel_error)
    }
    fn cancel_checked(&self,py:Python<'_>,spec:&Bound<'_,PyAny>)->PyResult<Py<PyAny>> {
        let spec:CancelSpec=crate::python_protocol::from_python(spec)?;
        let wait=spec.wait;
        let future=self.coordinator.cancel(spec);
        future_to_python_with_error(py,async move {
            let receipt=future.await?;
            Ok(serde_json::json!(if wait {receipt.checked_drained_targets()?} else {receipt.checked_targets()?}))
        },cancel_error)
    }
    fn cancel(&self, py: Python<'_>, spec: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let spec: CancelSpec = crate::python_protocol::from_python(spec)?;
        let future = self.coordinator.cancel(spec);
        future_to_python_with_error(
            py,
            async move {
                serde_json::to_value(future.await?)
                    .map_err(|error| Error::Runtime(error.to_string()))
            },
            cancel_error,
        )
    }
    #[pyo3(signature=(spec,interface,wait_for_drain=false,drain_ticket=None))]
    fn endpoint(
        &self,
        py: Python<'_>,
        spec: &Bound<'_, PyAny>,
        interface: String,
        wait_for_drain: bool,
        drain_ticket: Option<&Bound<'_,PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let spec: CancelSpec = crate::python_protocol::from_python(spec)?;
        let ticket: Option<EndpointDrainTicket> = drain_ticket.map(crate::python_protocol::from_python).transpose()?;
        future_to_python_with_error(
            py,
            self.coordinator.endpoint(spec, interface, wait_for_drain, ticket),
            cancel_error,
        )
    }
    #[getter]
    fn endpoint_drain_count(&self) -> usize {
        self.coordinator.endpoint_drain_count()
    }
    fn endpoint_tasks(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.coordinator
            .endpoint_tasks()
            .into_iter()
            .map(|future| {
                future_to_python_with_error(
                    py,
                    async move {
                        let detail = future.await.ok_or_else(|| {
                            Error::Runtime("endpoint drain worker stopped".into())
                        })?;
                        if detail.is_empty() {
                            Ok(Value::Null)
                        } else {
                            Err(Error::Runtime(detail))
                        }
                    },
                    cancel_error,
                )
            })
            .collect()
    }
    fn close(&self, py: Python<'_>)->PyResult<()> {
        py.without_gil(|| {
            self.driver.begin_close();
            self.coordinator.stop().map_err(cancel_error)?;
            let drained=self.coordinator.wait_closed().map_err(cancel_error)?;let driver=self.driver.clone();
            crate::support::task::Task::try_spawn_background(async move {let _=drained.await;driver.close();})
                .map_err(|error|PyRuntimeError::new_err(error.to_string()))?;
            Ok(())
        })
    }
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let coordinator=self.coordinator.clone();
        let stopping=coordinator.clone();let driver=self.driver.clone();let stopping_driver=driver.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                coordinator.wait_closed()?.await.ok_or_else(||Error::Runtime("cancellation shutdown owner stopped".into()))?;
                driver.close();Ok(())
            },
            |(),py|Ok(py.None()),cancel_error,
            move ||{stopping_driver.begin_close();stopping.stop().map_err(cancel_error)})
    }

}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PythonCancelCoordinator>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::service_abi::ExecutionContract;
    use std::sync::atomic::{AtomicUsize,Ordering};
    struct CountHook(Arc<AtomicUsize>);
    impl crate::extensions::Cancel for CountHook {
        fn execution_contract(&self)->ExecutionContract {ExecutionContract::NATIVE}
        fn cancel(&self,_:InterfaceCancelContext,_:crate::execution::invocation::CancellationToken)->crate::roles::graph_call::OriginFuture<()> {
            let calls=self.0.clone();Box::pin(async move {calls.fetch_add(1,Ordering::SeqCst);Ok(())})
        }
    }
    fn source()->Arc<PythonDriver> {
        pyo3::prepare_freethreaded_python();
        let dispatcher=Python::with_gil(|py| {
            let owner=py.import("builtins").unwrap().getattr("object").unwrap().call0().unwrap();
            let port=py.get_type::<NativeDispatchPort>().call1((owner,)).unwrap();
            let sender=port.extract::<PyRef<'_,NativeDispatchPort>>().unwrap().sender().unwrap();
            sender
        });
        let admission=RoleAdmission::new(1,-1,true);
        let active=crate::roles::hooks::ActiveCancelInterfaces::new("worker",None);
        let local=crate::roles::graph_call::LocalGraphControl::new(admission.clone(),active.clone(),
            crate::roles::lease_boundary::RoleLeaseBoundary::new().unwrap(),None);
        Arc::new(PythonDriver {configuration:Arc::default(),native_binding:None,native_view:false,
            native_hooks:Mutex::new(Default::default()),business_override:Mutex::new(None),
            admission,local:Mutex::new(Some(local)),active:Some(active),dispatcher,callbacks:Mutex::new(None)})
    }
    fn context(id:&str)->InterfaceCancelContext {
        InterfaceCancelContext {release_session:false,request:RequestKey::new("s","g").unwrap(),cancel_id:id.into(),reason:"stop".into(),
            role:"worker".into(),interface_name:"run".into(),node_keys:vec![],activation_ids:vec![],dp_indices:vec![]}
    }
    #[test]
    fn native_cancel_views_keep_original_hook_and_configuration_borrow_until_last_drop() {
        let source=source();let original=Arc::new(AtomicUsize::new(0));let replacement=Arc::new(AtomicUsize::new(0));
        source.configure(||source.native_hooks.lock().unwrap().insert("run".into(),BoundCancelHook::Native(
            crate::extensions::CancelBinding::new(Arc::new(CountHook(original.clone())))))).unwrap();
        let first=source.native_snapshot().unwrap();let second=source.native_snapshot().unwrap();
        assert!(source.configure(||source.native_hooks.lock().unwrap().clear()).is_err());
        crate::support::task::block_on(first.local_hook(context("first"))).unwrap();
        crate::support::task::block_on(second.local_hook(context("second"))).unwrap();
        assert_eq!(original.load(Ordering::SeqCst),2);
        let cloned=first.clone();drop(first);drop(second);
        assert!(source.configure(||source.native_hooks.lock().unwrap().clear()).is_err());
        drop(cloned);
        let previous=source.configure(||source.native_hooks.lock().unwrap().insert("run".into(),BoundCancelHook::Native(
            crate::extensions::CancelBinding::new(Arc::new(CountHook(replacement.clone())))))).unwrap();
        drop(previous);
        let third=source.native_snapshot().unwrap();
        crate::support::task::block_on(third.local_hook(context("third"))).unwrap();
        assert_eq!(original.load(Ordering::SeqCst),2);assert_eq!(replacement.load(Ordering::SeqCst),1);
    }
    #[test]
    fn failed_native_cancel_export_does_not_borrow_and_reentrant_mutation_is_detected() {
        let source=source();
        struct Reenter(std::sync::Weak<PythonDriver>);
        impl crate::extensions::Cancel for Reenter {
            fn execution_contract(&self)->ExecutionContract {
                let source=self.0.upgrade().unwrap();
                source.configure(||source.native_hooks.lock().unwrap().insert("run".into(),BoundCancelHook::Framework)).unwrap();
                ExecutionContract::NATIVE
            }
            fn cancel(&self,_:InterfaceCancelContext,_:crate::execution::invocation::CancellationToken)->crate::roles::graph_call::OriginFuture<()> {Box::pin(async {Ok(())})}
        }
        source.configure(||source.native_hooks.lock().unwrap().insert("run".into(),BoundCancelHook::Native(
            crate::extensions::CancelBinding::new(Arc::new(Reenter(Arc::downgrade(&source))))))).unwrap();
        let failure=source.native_snapshot().err().expect("export accepted changed hook binding");
        assert!(failure.to_string().contains("changed during native export"),"{failure}");
        assert_eq!(source.configuration.lock().unwrap().borrowed,0);
        source.configure(||source.native_hooks.lock().unwrap().clear()).unwrap();
    }
}

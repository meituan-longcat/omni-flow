//! Native origin ownership; Python appears only at opaque values and explicit
//! provider/business callbacks. Shared by SDK and native HTTP ingress.
use crate::execution::{GraphCallHandle, invocation::CancellationToken};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::protocol::RequestKey;
use crate::python_execution::{callback_error, PythonControlFlowEngine, PythonGraphCallHandle};
use crate::python_payload::{PythonPayloadBoundary, PythonPayloadLease};
use crate::python_roles::PythonRequestKey;
use crate::roles::graph_call::{GraphStartPlan, OriginBinding, OriginFuture, cancelled_error};
use crate::runtime::models::Fields;
use crate::{Error, Result};
use omni_native_runtime::service_abi::ExecutionContract;
use omni_native_runtime::{io::StateMutex};
use omni_native_runtime::bindings::{dispatch::DispatchSender, future::{NativeCompletionPort, bound_owned_future_to_python}};
use pyo3::{prelude::*, exceptions::PyRuntimeError, types::PyDict};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex, atomic::{AtomicBool,Ordering}};
use crate::support::promise::{promise, Promise, Resolver};

/// Both HTTP materialization entry points use the actual implementation's
/// effect contract, including dependencies retained by native wrappers.
pub(crate) fn native_http_transform(binding:crate::python_extensions::TransformBinding)->Result<Arc<dyn crate::extensions::Transform>> {
    match binding {
        crate::python_extensions::TransformBinding::Rust(transform)=>{
            transform.execution_contract().require_native_framework("HTTP transform",false).map_err(Error::Runtime)?;
            Ok(transform)
        },
        crate::python_extensions::TransformBinding::Python(_)=>Err(Error::Runtime(
            "HTTP materialization requires a native Rust Transform; Python callbacks are disabled".into())),
    }
}

type Registry = crate::discovery::registry::ServiceRegistry;
pub(crate) fn error(value: Error) -> PyErr {
    if let Error::Sdk {detail,..} = &value {
        if let Some(original) = detail.downcast_ref::<PyErr>() {
            return omni_native_runtime::bindings::python::with_python(|py|original.clone_ref(py));
        }
    }
    if matches!(value, Error::Settled) {return error(cancelled_error());}
    match value {
        Error::Business {exception_type, message, ..} => omni_native_runtime::bindings::python::with_python(|py| {
            let module = if exception_type == "CancelledError" {"asyncio"} else {"builtins"};
            py.import(module).and_then(|m|m.getattr(&exception_type)).and_then(|t|t.call1((&message,)))
                .map(PyErr::from_value).unwrap_or_else(|_|PyRuntimeError::new_err(message))
        }),
        Error::Protocol(message) => crate::python::ProtocolInvariantError::new_err(message),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}
// An actual user callback may be synchronous or asynchronous. Keep invocation
// on its declared owner loop; this contains no lifecycle decisions.
#[derive(Clone)]
pub(crate) struct RegistryBinding {
    native: Registry,
}
impl RegistryBinding {
    pub(crate) fn new(py:Python<'_>, value:Py<PyAny>)->PyResult<Self> {
        let native=value.extract::<PyRef<'_,crate::python_discovery::NativeServiceRegistry>>(py)
            .map_err(|_|pyo3::exceptions::PyTypeError::new_err("request registry must bind NativeServiceRegistry; Python registry callbacks are unsupported"))?.registry();
        Ok(Self {native})
    }
    pub(crate) async fn registration(&self,request:RequestKey,remove:bool)->Result<()> {
        if remove {self.native.remove_cancel_graph_call_async(request.session_id(),request.gc_id()).await}
        else {self.native.register_cancel_graph_call_async(request.session_id(),request.gc_id(),86400).await}
            .map_err(|e|Error::Runtime(e.to_string()))
    }
    async fn targets(&self,participants:Vec<String>)->Result<Vec<(String,String,i64,String)>> {
        Ok(self.native.get_selected_roles_async(participants.iter().map(String::as_str)).await
            .map_err(|e|Error::Runtime(e.to_string()))?
            .into_iter().flat_map(|(role,instances)|instances.into_values()
                .map(move |v|(role.clone(),v.ip,v.port,v.ipc_path.unwrap_or_default()))).collect())
    }
}
struct Capability {
    all_verified: AtomicBool,
    optional_satisfied_until_ms: std::sync::atomic::AtomicU64,
    verified_roles: StateMutex<std::collections::BTreeSet<String>>,
    registry: Option<RegistryBinding>,
    participants: Vec<String>,
    plans: Mutex<Vec<Arc<crate::graph::CompiledGraph>>>,
    local_ip: String,
    check_registry: bool,
}
impl Capability {
    fn now_epoch_ms() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
    fn register_plan(&self, plan: Arc<crate::graph::CompiledGraph>) {
        let mut plans = self.plans.lock().unwrap();
        if !plans.iter().any(|existing| Arc::ptr_eq(existing, &plan)) {
            plans.push(plan);
        }
    }
    async fn verify(&self) -> Result<()> {
        if self.all_verified.load(Ordering::Acquire) {
            return Ok(());
        }
        let now_ms = Self::now_epoch_ms();
        if now_ms < self.optional_satisfied_until_ms.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut verified_roles = self.verified_roles.lock_async().await;
        if self.all_verified.load(Ordering::Acquire) {
            return Ok(());
        }
        let now_ms = Self::now_epoch_ms();
        if now_ms < self.optional_satisfied_until_ms.load(Ordering::Acquire) {
            return Ok(());
        }
        if self.check_registry {
            if let Some(registry)=&self.registry {
                let pending: Vec<String> = self
                    .participants
                    .iter()
                    .filter(|role| !verified_roles.contains(role.as_str()))
                    .cloned()
                    .collect();
                if pending.is_empty() {
                    self.all_verified.store(true, Ordering::Release);
                    return Ok(());
                }
                let targets = registry.targets(pending.clone()).await?;
                // An empty/partial cold inventory cannot prove compatibility.
                // Failed verification keeps the same gate retryable next call.
                let newly_present: std::collections::BTreeSet<String> = targets
                    .iter()
                    .map(|(role, _, _, _)| role.clone())
                    .collect();
                let mut effective_roles = verified_roles.clone();
                effective_roles.extend(newly_present.iter().cloned());
                let missing: Vec<&String> = self
                    .participants
                    .iter()
                    .filter(|participant| !effective_roles.contains(participant.as_str()))
                    .collect();
                if !missing.is_empty() {
                    let plans = self.plans.lock().unwrap().clone();
                    let missing_covered = !plans.is_empty()
                        && missing.iter().all(|role| {
                            plans.iter().any(|plan| {
                                plan.nodes()
                                    .iter()
                                    .any(|node| node.split('.').next() == Some(role.as_str()))
                            })
                        })
                        && plans
                            .iter()
                            .all(|plan| plan.is_satisfiable_with_roles(&effective_roles));
                    if !missing_covered {
                        return Err(Error::Runtime(format!(
                            "capability verification missing role {}",
                            missing[0]
                        )));
                    }
                }
                for (role, ip, port, ipc_path) in targets {
                    let (endpoint,encoding)=if !ipc_path.is_empty() && ip==self.local_ip {
                        (format!("ipc://{}",ipc_path.trim_start_matches("ipc://")),crate::transport::rpc::Encoding::MessagePack)
                    } else {(format!("tcp://{ip}:{port}"),crate::transport::rpc::Encoding::Json)};
                    let response=crate::transport::rpc::request_async(&endpoint,"/_role_status_",json!({}),std::time::Duration::from_secs(5),encoding).await?;
                    let response=if response.as_object().is_some_and(|v|v.keys().all(|k|k=="result"||k=="error")) {
                        if response.get("error").is_some_and(|e|!e.is_null() && e!=&json!(false) && e!=&json!("")) {
                            return Err(Error::Runtime(response["error"].to_string()));
                        }
                        &response["result"]
                    } else {&response};
                    if !response["capabilities"].as_array().is_some_and(|v|v.iter().any(|c|c==crate::protocol::PROTOCOL_VERSION)) {
                        return Err(Error::Runtime(format!("role {role}@{ip}:{port} cannot mix with {}",crate::protocol::PROTOCOL_VERSION)));
                    }
                }
                verified_roles.extend(newly_present);
                if self
                    .participants
                    .iter()
                    .all(|role| verified_roles.contains(role.as_str()))
                {
                    self.all_verified.store(true, Ordering::Release);
                } else if !missing.is_empty() {
                    // Optional roles absent: cache satisfiability briefly so hot
                    // concurrent requests do not serialize on Redis every call.
                    self.optional_satisfied_until_ms
                        .store(Self::now_epoch_ms().saturating_add(5_000), Ordering::Release);
                }
                return Ok(());
            }
        }
        self.all_verified.store(true, Ordering::Release);
        Ok(())
    }
}
struct OriginServices {
    initialization: Arc<crate::python_execution::request_initialization::RequestInitialization>,
    capability: Arc<Capability>,
    registry: Option<RegistryBinding>,
    dispatcher: DispatchSender,
    arena: Arc<crate::python_payload::PayloadInner>,
    local: crate::roles::graph_call::LocalGraphControl,
    resources: crate::roles::resources::RequestResourceCoordinator,
    timeline: crate::observability::TimelineRecorder,
}
#[derive(Clone)]
pub(crate) enum OriginInputs { Python(Arc<Py<PyAny>>), Json(Fields) }
type PhysicalProducer=Arc<Mutex<Option<Resolver<Result<()>>>>>;
fn observe_physical(producer:&PhysicalProducer,result:Result<()>) {
    let producer=producer.lock().unwrap().take();
    if let Some(producer)=producer {producer.resolve(result);}
}
struct PythonOriginBinding {
    services: Arc<OriginServices>,
    inputs: Mutex<Option<OriginInputs>>,
    metadata: Fields,
    control: (RequestKey,u64),
    physical: PhysicalProducer,
    native_execution:Option<Arc<crate::execution::engine::NativeExecutionBindings>>,
}
impl OriginBinding for PythonOriginBinding {
    fn native_execution(&self)->Option<Arc<crate::execution::engine::NativeExecutionBindings>> {self.native_execution.clone()}
    fn request_initialized_in_prepare(&self) -> bool { true }

    fn cleanup_observed(&self,receipt:Result<()>) {observe_physical(&self.physical,receipt);}
    fn context_setup(&self)->Option<crate::execution::engine::ContextInitialization> {
        let active=self.services.local.active.clone();let (request,id)=self.control.clone();
        Some(crate::execution::engine::ContextInitialization::Native(Arc::new(move |context|
            active.bind_control_context(&request,id,context.clone()))))
    }
    fn verify(&self)->OriginFuture<()> {
        let services=self.services.clone(); Box::pin(async move {services.capability.verify().await})
    }
    fn register(&self,request:RequestKey,remove:bool)->OriginFuture<()> {
        let registry=self.services.registry.clone();
        Box::pin(async move {
            if let Some(registry)=registry {registry.registration(request,remove).await?;}
            Ok(())
        })
    }
    fn prepare(&self,request:RequestKey,cancel:CancellationToken)->OriginFuture<(Vec<Fields>,Fields)> {
        let services=self.services.clone(); let inputs=self.inputs.lock().unwrap().take(); let mut meta=self.metadata.clone();
        let self_control=self.control.clone();
        Box::pin(async move {
            let active=services.local.active.clone();let (owner_request,id)=self_control;
            services.initialization.run_request_observed(&request,Some(&cancel),Some(Arc::new(move |scope|
                active.bind_control_scope(&owner_request,id,scope)))).await?;
            if cancel.is_cancelled() {return Err(cancelled_error());}
            let fields = match inputs.ok_or_else(||Error::Runtime("origin inputs already prepared".into()))? {
                OriginInputs::Json(fields) => {
                    validate_native_origin_fields(&fields,&meta)?;
                    fields
                },
                OriginInputs::Python(input) => {
                    // Thin Python SDK payload adaptation is separate from the
                    // native graph entry. JSON never selects this boundary.
                    if cancel.is_cancelled() {return Err(cancelled_error());}
                    let arena=services.arena.clone();let key=request.clone();
                    services.dispatcher.call_value(move |py|arena.encode_fields(&key,input.bind(py)))
                        .map_err(Error::Runtime)?.await.ok_or_else(||Error::Runtime("origin payload boundary stopped".into()))?.map_err(callback_error)?
                },
            };
            let request_id=meta.get("_request_meta").and_then(|m|m.get("request_id")).and_then(Value::as_str).unwrap_or("");
            let trace_id=format!("{}:{}",request.session_id(),request.gc_id());
            if services.timeline.enable_request_trace(&trace_id,request.gc_id(),request.session_id(),request_id) {
                if !request_id.is_empty() {meta.insert("_tl_request_id".into(),json!(request_id));}
                meta.insert("_tl_request_trace_id".into(),json!(trace_id));
            }
            Ok((vec![fields],meta))
        })
    }
    fn rollback(&self,request:RequestKey)->OriginFuture<()> {
        let services=self.services.clone();
        Box::pin(async move {
            let mut errors=vec![];
            match services.local.leases.finish(&request).await {
                Some(Ok(()))=>{},Some(Err(e))=>errors.push(e.to_string()),None=>errors.push("origin lease finish stopped".into()),
            }
            match services.resources.start_generation(request.clone()) {
                Ok(gate)=>match services.resources.terminal_release(&gate) {
                    Ok(flight)=>match flight.wait().await {Some(Ok(()))=>{},Some(Err(e))=>errors.push(e.to_string()),None=>errors.push("origin release stopped".into())},
                    Err(e)=>errors.push(e.to_string()),
                },
                Err(e)=>errors.push(e.to_string()),
            }
            // The MM provider boundary owns consumed sequence views as well as
            // the named request. End alone must not bypass provider teardown.
            if let Err(e)=services.initialization.finish_request(&request,true).await {errors.push(e.to_string());}
            services.arena.retire(&request);
            if errors.is_empty(){Ok(())}else{Err(Error::Runtime(errors.join("; ")))}
        })
    }
}
struct PythonResultBinding {
    context:Arc<Py<PyAny>>,
    dispatcher: DispatchSender,
    callback: Arc<Py<PyAny>>,
    cancel_callback: Option<Arc<Py<PyAny>>>,
}
impl crate::roles::graph_call::ResultBinding for PythonResultBinding {
    fn result(&self,envelope:crate::protocol::ResultEnvelope,token:CancellationToken)->OriginFuture<bool> {
        let dispatcher=self.dispatcher.clone();let callback=self.callback.clone();let context=self.context.clone();
        Box::pin(async move {
            let call=dispatcher.call_async(move |py| {
                let frame=crate::python_execution::NativeOutput::Result(Some(envelope)).into_python(py)?;
                py.import("omni_flow.utils.native_runtime.calls")?.getattr("invoke_on_loop_in_context")?
                    .call1((context.as_ref(),callback.as_ref(),(frame,))).map(|value|value.unbind())
            },|py,value|value.map(|v|!(v.bind(py).is_instance_of::<pyo3::types::PyBool>() && v.extract::<bool>(py).is_ok_and(|v|!v))).map_err(crate::python_public_transport::transport_callback_error))
                .map_err(Error::Runtime)?;
            let cancellation=call.cancellation.clone();
            let _subscription=token.subscribe(Arc::new(move ||cancellation.cancel()));
            call.result.await.ok_or_else(||Error::Runtime("result business callback stopped".into()))?
        })
    }
    fn cancelled(&self)->OriginFuture<()> {
        let dispatcher=self.dispatcher.clone();let callback=self.cancel_callback.clone();let context=self.context.clone();
        Box::pin(async move {
            if let Some(callback)=callback {
                let call=dispatcher.call_async(move |py|
                    py.import("omni_flow.utils.native_runtime.calls")?.getattr("invoke_on_loop_in_context")?
                        .call1((context.as_ref(),callback.as_ref())).map(|value|value.unbind()),
                    |_,result|result.map(|_|()).map_err(crate::python_public_transport::transport_callback_error)).map_err(Error::Runtime)?;
                call.result.await.ok_or_else(||Error::Runtime("cancel notification callback stopped".into()))??;
            }
            Ok(())
        })
    }
}
struct Started {
    handle: GraphCallHandle,
    result_binding:Option<Arc<crate::python_graph_result::Binding>>,
    lease: Arc<PythonPayloadLease>,
}
impl Started {
    fn consumer(&self, inner:Arc<dyn crate::roles::graph_call::ResultBinding>)->Arc<dyn crate::roles::graph_call::ResultBinding> {
        match &self.result_binding {Some(binding)=>Arc::new(crate::python_graph_result::Consumer {inner,binding:binding.clone()}),None=>inner}
    }
}
#[derive(Default)]
struct StartState {
    result: Option<Result<Arc<Started>>>,
    waiters: Vec<Resolver<Result<Arc<Started>>>>,
}
impl StartState {
    fn wait(&mut self)->Promise<Result<Arc<Started>>> {
        let (resolve,future)=promise();
        if let Some(result)=&self.result {resolve.resolve(result.clone());} else {self.waiters.push(resolve);}
        future
    }
}
#[pyclass(name="GraphStartTicket",module="omni_flow.control_flow._native")]
pub(crate) struct PythonGraphStartTicket {
    token: CancellationToken,
    context: Arc<Mutex<Option<Arc<crate::execution::GraphCallContext>>>>,
    state: Arc<Mutex<StartState>>,
    dispatcher: DispatchSender,
    transferred: AtomicBool,
}
impl Drop for PythonGraphStartTicket {
    fn drop(&mut self) {
        if self.transferred.load(Ordering::Acquire) {return;}
        let token=self.token.clone();let context=self.context.clone();
        let ready=self.state.lock().unwrap().wait();
        crate::support::task::Task::spawn_background(async move {
            token.cancel();
            let _=ready.await;
            let context=context.lock().unwrap().clone();
            if let Some(context)=context {
                let _=crate::roles::graph_call::drain_graph_context(context,"unclaimed graph start ticket dropped").await;
            }
        });
    }
}
impl PythonGraphStartTicket {
    pub(crate) fn cancellation(&self)->CancellationToken {self.token.clone()}
    pub(crate) async fn consume_native(&self, binding:Arc<dyn crate::roles::graph_call::ResultBinding>,
        timeout:Option<std::time::Duration>)->Result<()> {
        self.transferred.store(true,Ordering::Release);
        let ready=self.state.lock().unwrap().wait();
        match ready.await.ok_or_else(||Error::Runtime("origin owner stopped".into()))? {
            Ok(started)=>crate::roles::graph_call::consume_graph(started.handle.clone(),self.token.clone(),started.consumer(binding),timeout).await,
            Err(error)=>{if self.token.is_cancelled(){binding.cancelled().await?;}Err(error)},
        }
    }
}
#[pymethods]
impl PythonGraphStartTicket {
    fn accept(&self) {self.transferred.store(true,Ordering::Release);}
    fn cancel(&self) {
        self.token.cancel();
        let context=self.context.lock().unwrap().clone();
        if let Some(context)=context.filter(|context|!context.initialization_failed()) {
            context.cancel("origin observer cancelled");
        }
    }
    fn result_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        let ready=self.state.lock().unwrap().wait();
        bound_owned_future_to_python(py,event_loop,port,async move {ready.await.ok_or_else(||Error::Runtime("origin owner stopped".into()))?},
            |started,py| {
                let handle=Py::new(py,PythonGraphCallHandle {handle:started.handle.clone(),result_binding:started.result_binding.clone()})?;
                // Keep one native lease owner, exposed through a small proxy.
                let lease=Py::new(py,PythonOriginPayloadLease {inner:started.lease.clone()})?;
                Ok((handle,lease).into_pyobject(py)?.unbind().into_any())
            },error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,on_result,on_cancel=None,timeout=None))]
    fn consume_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
        on_result:Py<PyAny>,on_cancel:Option<Py<PyAny>>,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        use crate::roles::graph_call::ResultBinding;
        let timeout=timeout.filter(|v|*v>0.).map(crate::support::deadline::duration_from_seconds).transpose().map_err(error)?;
        let ready=self.state.lock().unwrap().wait();let token=self.token.clone();
        let context=Arc::new(py.import("contextvars")?.call_method0("copy_context")?.unbind());
        let binding=Arc::new(PythonResultBinding {context,dispatcher:self.dispatcher.clone(),callback:Arc::new(on_result),cancel_callback:on_cancel.map(Arc::new)});
        let future=bound_owned_future_to_python(py,event_loop,port,async move {
            let started=ready.await.ok_or_else(||Error::Runtime("origin owner stopped".into()))?;
            match started {
                Ok(started)=>crate::roles::graph_call::consume_graph(started.handle.clone(),token,started.consumer(binding),timeout).await,
                Err(original)=>{
                    if token.is_cancelled() {binding.cancelled().await?;}
                    Err(original)
                }
            }
        },|(),py|Ok(py.None()),error,||Ok(()))?;
        self.transferred.store(true,Ordering::Release);
        Ok(future)
    }
    fn drain_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.cancel();
        let ready=self.state.lock().unwrap().wait();let context=self.context.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {
            let _=ready.await;
            let context=context.lock().unwrap().clone();
            if let Some(context)=context {
                crate::roles::graph_call::drain_graph_context(context,"origin observer cancelled").await?;
            }
            Ok(())
        },|(),py|Ok(py.None()),error,||Ok(()))
    }
}
#[pyclass(name="OriginPayloadLease",module="omni_flow.control_flow._native")]
struct PythonOriginPayloadLease {inner:Arc<PythonPayloadLease>}
#[pymethods]
impl PythonOriginPayloadLease {
    fn abort(&self){self.inner.abort();}
    fn retire_on_drain(&self,_handle:&PythonGraphCallHandle) {} // Bound before publishing the handle.
}
#[derive(Clone)]
pub(crate) struct NativeGraphPlan {
    pub(crate) plan: GraphStartPlan,
    services: Arc<OriginServices>,
    shutdown: crate::python_shutdown::AdmissionOwner,
    result_binding:Option<crate::python_graph_result::Plan>,
    native_execution:Option<Arc<crate::execution::engine::NativeExecutionBindings>>,
}
fn validate_native_origin_fields(inputs:&Fields,metadata:&Fields)->Result<()> {
    // Typed tensor descriptors are already consumed directly by native InputBridge.
    // Only unsupported/opaque contracts would require Python reconstruction.
    if metadata.values().any(crate::python_payload::PayloadInner::has_reserved_json)
        || crate::python_payload::PayloadInner::native_input_parameters(inputs).is_none() {
        return Err(Error::Runtime("native graph inputs require plain JSON or native tensor metadata; Python object/adapter reconstruction is unsupported".into()));
    }
    Ok(())
}


impl crate::extensions::GraphClient for NativeGraphPlan {
    fn execution_contract(&self) -> ExecutionContract {
        let mut effects = self.native_execution.as_ref().map_or_else(||self.plan.engine.execution_contract(),|view|view.execution_contract())
            .union(self.plan.resources.execution_contract())
            .union(self.plan.cancellation.execution_contract())
            .union(self.services.initialization.execution_contract());
        // Local leases and custom admission can retain externally supplied
        // implementations. Their effects must not disappear behind an origin
        // wrapper merely because all origin operations are Rust Futures.
        effects = effects.union(self.plan.local.execution_contract());
        if self.plan.probe.is_some() { effects = effects.union(ExecutionContract::UNVERIFIED); }
        if let Some(binding) = &self.result_binding { effects = effects.union(binding.execution_contract()); }
        effects
    }
    fn native_snapshot(&self)->Result<Arc<dyn crate::extensions::GraphClient>> {Ok(Arc::new(self.native_only_export()?))}
    fn call(&self, request:crate::extensions::GraphRequest, consumer:Arc<dyn crate::roles::graph_call::ResultBinding>)->OriginFuture<()> {
        let plan=self.clone();
        crate::extensions::owned_call(request.cancellation.clone(),move |cancellation| {
            Box::pin(async move {
                if cancellation.is_cancelled(){return Err(Error::Settled);}
                validate_native_origin_fields(&request.inputs,&request.metadata)?;
                let ticket=plan.start(request.request,OriginInputs::Json(request.inputs),request.metadata,request.cancel_pre_call,None,None)?;
                let token=ticket.cancellation();
                let body=ticket.consume_native(consumer,request.timeout);tokio::pin!(body);
                tokio::select! {biased; result=&mut body=>result, _=cancellation.cancelled()=>{token.cancel();body.await}}
            })
        })
    }
    fn cancel(&self,spec:crate::roles::cancel_coordinator::CancelSpec)->OriginFuture<crate::roles::cancellation::CancelReceipt> {
        let coordinator=self.plan.cancellation.clone();
        crate::extensions::owned_call(Default::default(),move |_|Box::pin(async move {coordinator.cancel(spec).await}))
    }
}
fn project_formatter_request(value:&Value)->Result<Fields> {
    let fields=value.as_object().ok_or_else(||Error::Protocol("input_request must be an object".into()))?;
    omni_flow_compute_entry::chat_request::output_request(fields).map_err(|error|Error::Protocol(error.to_string()))
}
impl NativeGraphPlan {
    fn native_only_export(&self)->Result<Self> {
        if self.native_execution.is_some() {return Ok(self.clone());}
        if self.plan.probe.is_some() {return Err(Error::Protocol("native graph cannot export custom admission callbacks".into()));}
        let native_execution=self.plan.engine.native_execution_snapshot()?;
        let initialization=Arc::new(self.services.initialization.native_only_export()?);
        let local=self.plan.local.native_snapshot()?;
        let resources=self.plan.resources.native_snapshot()?;
        let cancellation=self.plan.cancellation.native_snapshot()?;
        let mut snapshot=self.clone();
        snapshot.plan.local=local.clone();snapshot.plan.resources=resources.clone();snapshot.plan.cancellation=cancellation;
        snapshot.services=Arc::new(OriginServices {initialization,capability:self.services.capability.clone(),registry:self.services.registry.clone(),
            dispatcher:self.services.dispatcher.clone(),arena:self.services.arena.clone(),local,resources,timeline:self.services.timeline.clone()});
        snapshot.native_execution=Some(native_execution);
        crate::extensions::GraphClient::execution_contract(&snapshot).require_native_framework("native graph export",true).map_err(Error::Protocol)?;
        Ok(snapshot)
    }

    pub(crate) fn formats_results(&self)->bool {self.result_binding.is_some()}
    pub(crate) async fn materialize_media(&self, values:Vec<String>, callback:crate::python_extensions::TransformBinding) -> Result<Vec<Value>> {
        // Validate even an empty input: payload contents must never select a
        // Python callback or conceal a non-native implementation binding.
        let transform=native_http_transform(callback)?;
        let mut result=Vec::with_capacity(values.len());
        for value in values {
            transform.execution_contract().require_native_framework("HTTP media transform",false).map_err(Error::Runtime)?;
            let part=transform.transform(Value::String(value))?;
            if !part.is_null(){result.push(part);}
        }
        Ok(result)
    }
    pub(crate) fn bind_http_trace(&self, exchange:&crate::transport::http::Exchange, request:&RequestKey, role:&str) {
        if let Some(trace)=&exchange.trace {
            trace.mark("http_graph_call_entered");
            trace.bind(self.services.timeline.clone(),crate::observability::SpanKey::for_request(request,role,"http.ingress","http",""));
        }
    }
    pub(crate) async fn materialize_fields(&self, _request:RequestKey, fields:Fields, callback:crate::python_extensions::TransformBinding, _materialize_plain:bool, _asynchronous:bool, cancellation:&CancellationToken) -> Result<Value> {
        let transform=native_http_transform(callback)?;
        if cancellation.is_cancelled(){return Err(Error::Settled);}
        // Native converters consume the wire descriptor directly. Decoding it
        // into a Python arena would recreate a request-time fallback.
        transform.transform(Value::Object(fields))
    }
    pub(crate) fn start(&self, request:RequestKey, inputs:OriginInputs, metadata:Fields,
        cancel_pre_call:bool, plan:Option<GraphStartPlan>, lease:Option<Arc<PythonPayloadLease>>) -> Result<PythonGraphStartTicket> {
        let mut native_guards:Vec<Box<dyn Send+Sync>>=Vec::new();
        if self.native_execution.is_some() {
            crate::extensions::GraphClient::execution_contract(self).require_native_framework("native graph call",true).map_err(Error::Protocol)?;
            let OriginInputs::Json(fields)=&inputs else {return Err(Error::Protocol("native graph export requires wire inputs".into()));};
            validate_native_origin_fields(fields,&metadata)?;
            native_guards.push(Box::new(self.plan.local.native_scope(&request)?));
            native_guards.push(Box::new(self.services.arena.native_scope(&request)?));
            native_guards.push(Box::new(self.plan.local.leases.native_scope(&request)?));
            native_guards.push(Box::new(self.services.initialization.native_scope(&request)?));
        }
        let result_plan=self.result_binding.clone();
        let format_request=if result_plan.is_some() {
            let project=|value:&Value|->Result<Fields> {
                match value {
                    Value::String(text)=>{
                        let value:Value=serde_json::from_str(text).map_err(|e|Error::Protocol(e.to_string()))?;
                        project_formatter_request(&value)
                    },
                    value=>project_formatter_request(value),
                }
            };
            Some(match &inputs {
                OriginInputs::Json(fields)=>project(fields.get("input_request").ok_or_else(||Error::Protocol("result conversion requires input_request".into()))?)?,
                OriginInputs::Python(input)=>{
                    let value=omni_native_runtime::bindings::python::with_python(|py| {
                        let request=input.bind(py).get_item("input_request")?;
                        crate::python_protocol::from_python(&request)
                    }).map_err(callback_error)?;
                    project(&value)?
                },
            })
        }else{None};
        let plan=plan.unwrap_or_else(||self.plan.clone());
        let lease=lease.unwrap_or_else(||Arc::new(self.services.arena.lease(&request)));
        lease.abort();
        let admission=self.shutdown.enter()?;
        let (id,token)=plan.local.active.begin_control(&request)?;
        let (physical_ready,physical_pending)=promise();
        if let Err(error)=plan.local.active.bind_control_physical(&request,id,omni_native_runtime::io::receipt::Receipt::new(physical_pending)) {
            plan.local.active.complete_control(&request,id);return Err(error);
        }
        let physical=Arc::new(Mutex::new(Some(physical_ready)));
        let context=Arc::new(Mutex::new(None));
        let ticket=PythonGraphStartTicket {token:token.clone(),context:context.clone(),
            state:Arc::new(Mutex::new(StartState::default())),dispatcher:self.services.dispatcher.clone(),transferred:AtomicBool::new(false)};
        let state=ticket.state.clone();
        let binding=Arc::new(PythonOriginBinding {services:self.services.clone(),inputs:Mutex::new(Some(inputs)),metadata,control:(request.clone(),id),physical:physical.clone(),native_execution:self.native_execution.clone()});
        let origin_body = async move {
            let _native_guards=native_guards;
            let mut start_attempted=false;
            let result=async {
                let result_binding=if let Some(result_plan)=result_plan {
                    Some(omni_native_runtime::task::submit_cpu(move ||result_plan.bind(&format_request.unwrap()))
                        .map_err(|e|Error::Runtime(e.into()))?.await.ok_or_else(||Error::Runtime("result formatter owner stopped".into()))??)
                }else{None};
                start_attempted=true;
                let handle=plan.start_captured(request.clone(),token,binding.clone(),cancel_pre_call,context).await?;
                if let Err(error)=plan.local.active.finish_control_start(&request,id) {
                    handle.request_cancel("origin control setup failed");handle.context.close_result_consumer();
                    let drained=handle.wait_physical().await;
                    let _=binding.register(request.clone(),true).await;
                    observe_physical(&physical,drained);return Err(error);
                }
                lease.bind_handle(&handle);Ok(Arc::new(Started {handle,lease:lease.clone(),result_binding}))
            }.await;
            if result.is_err(){
                lease.abort();
                // Result-formatter setup precedes all admission/provider/MM
                // work. Later errors are observed only by original rollback.
                if !start_attempted {observe_physical(&physical,Ok(()));}
                plan.local.active.complete_control(&request,id);
            }
            let handle=result.as_ref().ok().map(|started|started.handle.clone());
            drop(admission);
            let waiters={let mut state=state.lock().unwrap();state.result=Some(result.clone());std::mem::take(&mut state.waiters)};
            for waiter in waiters {waiter.resolve(result.clone());}
            if let Some(handle)=handle {
                // The start observer gets its handle immediately. The same
                // owned body retains the exact owner until original cleanup
                // (including actual business hooks and IO) has completed.
                observe_physical(&physical,handle.wait_physical().await);
                plan.local.active.complete_control(&request,id);
            }
        };
        if omni_native_runtime::task::in_native_execution()
            && std::thread::current()
                .name()
                .is_some_and(|name| name.starts_with("bridge-future-"))
        {
            crate::support::task::Task::spawn(origin_body);
        } else {
            crate::support::task::Task::spawn_background(origin_body);
        }
        Ok(ticket)
    }
}
#[pyclass(name="GraphStartPlan",module="omni_flow.control_flow._native")]
pub(crate) struct PythonGraphStartPlan {
    pub(crate) native: NativeGraphPlan,
    probe: Option<Arc<crate::python_admission::PythonAdmissionProbe>>,
}
#[pymethods]
impl PythonGraphStartPlan {
    /// Export immutable execution bindings of this same graph owner.
    fn native_only_export(&self,py:Python<'_>)->PyResult<Self> {
        let native=py.without_gil(||self.native.native_only_export()).map_err(error)?;
        Ok(Self {native,probe:None})
    }

    #[pyo3(signature=(config,native_output=None))]
    fn configure_result(&mut self,py:Python<'_>,config:&Bound<'_,PyAny>,native_output:Option<(Py<pyo3::types::PyCapsule>,String)>)->PyResult<()> {
        let config=crate::python_protocol::from_python(config)?;
        let output=native_output.map(|(capsule,target)|omni_native_runtime::bindings::service_abi::import_capsule(capsule.bind(py))
            .map(|service|omni_flow_data_flow_v2::sdk::output::OutputBridge::new(service,target))).transpose()?;
        self.native.result_binding=py.without_gil(||crate::python_graph_result::Plan::new(config,output)).map_err(error)?;
        Ok(())
    }
    #[getter]
    fn uses_custom_admission(&self)->bool {self.native.plan.probe.is_some()}
    #[new]
    #[pyo3(signature=(engine,graph_id,graph_call,cancel,resources,shutdown,arena,timeline,participants,local_ip,registry=None,capability_checker=None,admission_probe=None,event_loop=None,poll_interval=0.005,check_registry=true,lease_factory=None,warning_callback=None,warn_after=5.0,warn_interval=5.0,capability_plan=None,serialize_sessions=false))]
    fn new(py:Python<'_>,engine:&PythonControlFlowEngine,graph_id:String,graph_call:String,
        cancel:&crate::python_cancel::PythonCancelCoordinator,resources:&crate::python_resources::PythonRequestResourceCoordinator,
        shutdown:&crate::python_shutdown::PythonRoleShutdown,arena:Py<PythonPayloadBoundary>,
        timeline:&crate::python_observability::NativeTimelineRecorder,participants:Vec<String>,local_ip:String,
        registry:Option<Py<PyAny>>,
        capability_checker:Option<Py<PyAny>>,admission_probe:Option<Py<PyAny>>,event_loop:Option<Py<PyAny>>,poll_interval:f64,check_registry:bool,lease_factory:Option<Py<PyAny>>,warning_callback:Option<Py<PyAny>>,warn_after:f64,warn_interval:f64,capability_plan:Option<&PythonGraphStartPlan>,serialize_sessions:bool)->PyResult<Self> {
        let _ = event_loop;
        if capability_checker.is_some() {
            return Err(pyo3::exceptions::PyTypeError::new_err("Python capability checker is unsupported; use the native registry capability protocol"));
        }
        let local=cancel.local().ok_or_else(||PyRuntimeError::new_err("origin requires configured native local cancellation"))?;
        let dispatcher=engine.dispatcher.lock().unwrap().clone().ok_or_else(||PyRuntimeError::new_err("origin owner loop not bound"))?;
        let initialization=engine.initialization.lock().unwrap().clone().ok_or_else(||PyRuntimeError::new_err("origin role boundary not configured"))?;
        let initialization=Arc::new(initialization.with_lease_factory(lease_factory)?);
        let registry=registry.map(|value|RegistryBinding::new(py,value)).transpose()?;
        let compiled_plan = engine.engine.compiled_graph();
        let capability = capability_plan
            .map(|plan| {
                let cap = plan.native.services.capability.clone();
                cap.register_plan(compiled_plan.clone());
                cap
            })
            .unwrap_or_else(|| {
                Arc::new(Capability {
                    all_verified: AtomicBool::new(false),
                    optional_satisfied_until_ms: std::sync::atomic::AtomicU64::new(0),
                    verified_roles: StateMutex::new(std::collections::BTreeSet::new()),
                    registry: registry.clone(),
                    participants,
                    plans: Mutex::new(vec![compiled_plan]),
                    local_ip,
                    check_registry,
                })
            });
        let services=Arc::new(OriginServices {initialization,capability,registry,dispatcher,
            arena:arena.borrow(py).inner.clone(),local:local.clone(),resources:resources.manager.clone(),timeline:timeline.recorder.clone()});
        let probe=admission_probe.map(|callback| {
            let interval=crate::support::deadline::duration_from_seconds(poll_interval).map_err(error)?;
            let probe=crate::python_admission::PythonAdmissionProbe::new(py,callback,services.dispatcher.clone(),warning_callback,
                crate::support::deadline::duration_from_seconds(warn_after).map_err(error)?,
                crate::support::deadline::duration_from_seconds(warn_interval).map_err(error)?)?;
            Ok::<_,PyErr>((Arc::new(probe),interval))
        }).transpose()?;
        let native_probe=probe.as_ref().map(|(value,interval)|(value.clone() as Arc<dyn crate::roles::service::admission_probe::AdmissionProbe>,*interval));
        let serialization = serialize_sessions.then(|| capability_plan.and_then(|plan|plan.native.plan.serialization.clone())
            .unwrap_or_else(||Arc::new(crate::roles::session_serial::SessionSerial::default())));
        Ok(Self {native:NativeGraphPlan {plan:GraphStartPlan {serialization,graph_id,graph_call,engine:engine.engine.clone(),local,resources:resources.manager.clone(),cancellation:cancel.coordinator.clone(),probe:native_probe},
            services,shutdown:shutdown.admission_owner(),result_binding:None,native_execution:None},probe:probe.map(|(value,_)|value)})
    }
    #[pyo3(signature=(request,inputs,meta=None,user_meta=None,cancel_pre_call=true))]
    fn start(&self,py:Python<'_>,request:&PythonRequestKey,inputs:Py<PyAny>,meta:Option<&Bound<'_,PyDict>>,
        user_meta:Option<&Bound<'_,PyDict>>,cancel_pre_call:bool)->PyResult<PythonGraphStartTicket> {
        let lease=Arc::new(self.native.services.arena.lease(&request.request));
        lease.abort(); // Unpublished/error exits may release values; a bound engine still pins them.
        let metadata=PyDict::new(py);
        if let Some(user)=user_meta {metadata.update(user.as_mapping())?;}
        let request_meta=meta.cloned().unwrap_or_else(||PyDict::new(py));
        metadata.set_item("_request_meta",&request_meta)?;
        metadata.set_item("dp_room",request_meta.get_item("dp_room")?.unwrap_or_else(||0i64.into_pyobject(py).unwrap().into_any()))?;
        let metadata=self.native.services.arena.encode_fields(&request.request,metadata.as_any())?;
        let mut plan=self.native.plan.clone();
        if let Some(probe)=&self.probe {
            let interval=plan.probe.as_ref().unwrap().1;
            plan.probe=Some((Arc::new(probe.for_current_context(py)?),interval));
        }
        self.native.start(request.request.clone(), OriginInputs::Python(Arc::new(inputs)), metadata,
            cancel_pre_call, Some(plan), Some(lease)).map_err(error)
    }
}
pub(crate) fn register(module:&Bound<'_,PyModule>)->PyResult<()> {
    module.add_class::<PythonGraphStartPlan>()?;
    module.add_class::<PythonGraphStartTicket>()?;
    module.add_class::<PythonOriginPayloadLease>()?;
    Ok(())
}

#[cfg(test)]
mod native_materialization_tests {
    use super::*;
    use omni_native_runtime::service_abi::ExecutionContract;
    use std::sync::atomic::AtomicUsize;

    struct Probe {
        effects: ExecutionContract,
        calls: Arc<AtomicUsize>,
    }
    impl crate::extensions::Transform for Probe {
        fn execution_contract(&self)->ExecutionContract {self.effects}
        fn transform(&self,value:Value)->Result<Value> {
            self.calls.fetch_add(1,Ordering::SeqCst);
            Ok(value)
        }
    }

    #[test]
    fn http_rejects_unverified_python_and_numeric_dependencies_before_transform() {
        for effects in [ExecutionContract::UNVERIFIED,ExecutionContract::PYTHON_RUNTIME,
            ExecutionContract::MODEL_COMPUTE,ExecutionContract::NATIVE.union(ExecutionContract::PYTHON_RUNTIME)] {
            let calls=Arc::new(AtomicUsize::new(0));
            let transform=Arc::new(Probe {effects,calls:calls.clone()});
            assert!(native_http_transform(crate::python_extensions::TransformBinding::Rust(transform)).is_err());
            assert_eq!(calls.load(Ordering::SeqCst),0);
        }
    }

    #[test]
    fn http_keeps_actual_native_transform_and_wire_descriptors() {
        let calls=Arc::new(AtomicUsize::new(0));
        let transform=Arc::new(Probe {effects:ExecutionContract::NATIVE,calls:calls.clone()});
        let transform=native_http_transform(crate::python_extensions::TransformBinding::Rust(transform)).unwrap();
        let value=json!({"input":{"descriptor":[1,2,3]},"empty":null});
        assert_eq!(transform.transform(value.clone()).unwrap(),value);
        assert_eq!(calls.load(Ordering::SeqCst),1);
    }
}

#[cfg(test)]
mod native_origin_contract_tests {
    use super::*;
    #[test]
    fn native_tensor_metadata_is_not_misclassified_as_python_payload() {
        let input:Fields=serde_json::from_value(serde_json::json!({
            "tokens":[{"__omni_transport_adapter_v1__":"omni.tensor-meta/v1",
                "value":{"shape":[64],"dtype":"int64","device":"cpu"}}],
            "options":{"stream":true}})).unwrap();
        assert!(validate_native_origin_fields(&input,&Fields::new()).is_ok());
    }
    #[test]
    fn unsupported_or_malformed_input_contracts_fail_before_admission() {
        for value in [
            serde_json::json!({"__omni_flow_python_object__":"opaque"}),
            serde_json::json!([{"__omni_transport_adapter_v1__":"custom","value":{}}]),
            serde_json::json!([{"__omni_transport_adapter_v1__":"omni.tensor-meta/v1","value":{"shape":"invalid"}}]),
        ] {
            let fields=[("input".into(),value)].into_iter().collect::<Fields>();
            assert!(validate_native_origin_fields(&fields,&Fields::new()).is_err());
        }
    }
}

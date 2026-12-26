//! Input adaptation shares native flights and the root owner-loop dispatcher.
//! Only Tensor/Python object conversion runs with the GIL; MM IO suspends.
use super::*;
use omni_native_runtime::{promise::{promise,Promise}};
use omni_native_runtime::bindings::{dispatch::DispatchSender};
pyo3::create_exception!(_native, NativeInputCancelled, pyo3::exceptions::PyException);
// The phase proof remains Rust-owned. A Python exception, even one whose
// class was observed during an earlier SDK call, cannot manufacture it.
#[derive(Clone,PartialEq,Eq)]
pub(super) struct InputIdentity {
    pub request:RequestKey, pub delivery:String, pub target:String,
}
impl InputIdentity {
    pub fn new(event:&DataEvent)->Self {Self {request:event.request.clone(),
        delivery:event.delivery_id.clone(),target:event.target_node.clone()}}
}
pub(super) enum InboundFailure {
    InputNotAcquired {identity:InputIdentity,cause:omni_flow_data_flow_v2::DataFlowError},
    NativeInputRejected {identity:InputIdentity,reason:String},
    Unknown(PyErr),
}
impl From<PyErr> for InboundFailure {fn from(cause:PyErr)->Self {Self::Unknown(cause)}}
#[derive(Debug)]
pub(crate) enum NativeMediaFailure {
    Boundary(PyErr),
    Service {cause:omni_native_runtime::media_scope::Failure,native:bool},
}
impl From<PyErr> for NativeMediaFailure {fn from(cause:PyErr)->Self {Self::Boundary(cause)}}
impl NativeMediaFailure {
    fn into_python(self)->PyErr {match self {
        Self::Boundary(cause)=>cause,Self::Service {cause,..}=>PyRuntimeError::new_err(cause.to_string()),
    }}
    fn into_inbound(self,event:&InputIdentity)->InboundFailure {match self {
        Self::Boundary(cause)=>InboundFailure::Unknown(cause),
        Self::Service {cause,native:true}=>InboundFailure::NativeInputRejected {identity:event.clone(),reason:cause.to_string()},
        Self::Service {cause,native:false}=>InboundFailure::Unknown(PyRuntimeError::new_err(cause.to_string())),
    }}
}
impl InboundFailure {
    pub fn into_python(self)->PyErr {match self {
        Self::InputNotAcquired {cause,..}=>input_failure(cause),
        Self::NativeInputRejected {reason,..}=>PyRuntimeError::new_err(reason),Self::Unknown(cause)=>cause,
    }}
}
fn preload_failure(event:&DataEvent,cause:omni_flow_data_flow_v2::DataFlowError)->InboundFailure {
    if matches!(cause,omni_flow_data_flow_v2::DataFlowError::Cancelled) {return input_failure(cause).into();}
    InboundFailure::InputNotAcquired {identity:InputIdentity::new(event),cause}
}
pub(super) fn unacquired_input_reason(cause:&InboundFailure,event:&InputIdentity)->Option<String> {
    match cause {
        InboundFailure::InputNotAcquired {identity,cause} if identity==event=>Some(cause.to_string()),
        InboundFailure::NativeInputRejected {identity,reason} if identity==event=>Some(reason.clone()),_=>None,
    }
}
fn input_failure(cause:omni_flow_data_flow_v2::DataFlowError)->PyErr {
    match cause {
        omni_flow_data_flow_v2::DataFlowError::Cancelled=>NativeInputCancelled::new_err("native input cancelled"),
        other=>PyRuntimeError::new_err(other.to_string()),
    }
}
pub(super) fn inbound_error(cause:PyErr)->Error {
    omni_native_runtime::bindings::python::with_python(|py| {
        if cause.is_instance_of::<NativeInputCancelled>(py) {Error::Settled} else {error(cause)}
    })
}
#[derive(Clone)]
pub(super) enum PythonMode { Inline, Owner(DispatchSender) }
impl PythonMode {
    async fn adapt<T,F>(&self,callback:F)->PyResult<T>
    where T:Send+'static,F:for<'py> FnOnce(Python<'py>)->PyResult<T>+Send+'static {
        match self {
            Self::Inline=>omni_native_runtime::bindings::python::with_python(callback),
            Self::Owner(sender)=>sender.call_value(callback).map_err(PyRuntimeError::new_err)?
                .await.ok_or_else(||PyRuntimeError::new_err("payload dispatcher closed"))?,
        }
    }
}
type Mark=Option<Arc<dyn Fn()+Send+Sync>>;
/// Unowned wire values must be inline. Owned local business references are
/// validated against their original arena before this physical-resource check.
fn validate_inline_payload(payload:&Fields,subscribers:Option<&Value>)->omni_flow_data_flow_v2::Result<()> {
    let subscriber_intent=subscribers.is_some_and(|value|match value {
        Value::Object(groups)=>groups.values().any(|names|!matches!(names,Value::Array(names) if names.is_empty())),
        _=>true,
    });
    if has_inbound_boundary(payload) || subscriber_intent {
        return Err(omni_flow_data_flow_v2::DataFlowError::Invalid(
            "inline-only native resource provider cannot acquire tensor, media or preload resources".into()));
    }
    Ok(())
}
// An arena reference can be a same-process business value without requiring
// Data Flow IO. Only the original request arena can prove that ownership.
// Inspect builtin containers, never arbitrary business attributes/callbacks.
fn validate_local_value(py:Python<'_>,value:&Bound<'_,PyAny>,seen:&mut std::collections::HashSet<usize>,depth:usize)->PyResult<()> {
    if depth>128 {return Err(PyTypeError::new_err("local input nesting exceeds 128"));}
    if !seen.insert(value.as_ptr() as usize) {return Ok(());}
    let modules=py.import("sys")?.getattr("modules")?;
    for (module,names) in [("omni_flow.data_flow.client.types",&["AllocationInfo","TensorReplicaSet"][..]),("torch",&["Tensor"][..])] {
        if let Some(module)=modules.downcast::<PyDict>()?.get_item(module)? {
            for name in names {
                if let Ok(kind)=module.getattr(*name) {
                    if value.is_instance(&kind)? {return Err(PyTypeError::new_err("local input contains a tensor or allocation descriptor"));}
                }
            }
        }
    }
    if let Ok(text)=value.downcast_exact::<PyString>() {
        if text.to_str()?.starts_with("omniflow-media://v2/") {return Err(PyTypeError::new_err("local input contains a media resource"));}
    } else if let Ok(items)=value.downcast_exact::<PyList>() {
        for item in items.iter() {validate_local_value(py,&item,seen,depth+1)?;}
    } else if let Ok(items)=value.downcast_exact::<PyTuple>() {
        for item in items.iter() {validate_local_value(py,&item,seen,depth+1)?;}
    } else if let Ok(items)=value.downcast_exact::<PyDict>() {
        if items.contains(ADAPTER)? || items.contains(REF)? {return Err(PyTypeError::new_err("local input contains a reserved resource descriptor"));}
        for (_,item) in items.iter() {validate_local_value(py,&item,seen,depth+1)?;}
    }
    Ok(())
}
fn validate_owned_inline_payload(arena:&PayloadInner,py:Python<'_>,event:&DataEvent)->PyResult<()> {
    fn inspect(arena:&PayloadInner,py:Python<'_>,request:&RequestKey,value:&mut Value)->PyResult<()> {
        match value {
            Value::Object(fields) if fields.contains_key(REF)=> {
                if fields.len()!=1 {return Err(PyTypeError::new_err("local object reference cannot carry resource metadata"));}
                let id=fields.get(REF).and_then(Value::as_str).ok_or_else(||PyTypeError::new_err("invalid local object reference"))?;
                let object=arena.get(py,request,id)?;
                validate_local_value(py,object.bind(py),&mut Default::default(),0)?;
                *value=Value::Null;
            },
            Value::Object(fields)=>for value in fields.values_mut() {inspect(arena,py,request,value)?;},
            Value::Array(values)=>for value in values {inspect(arena,py,request,value)?;},
            _=>{},
        }
        Ok(())
    }
    let mut fields=(*event.payload).clone();
    for value in fields.values_mut() {inspect(arena,py,&event.request,value)?;}
    validate_inline_payload(&fields,event.framework_meta.get("global_parameter_subscribers"))
        .map_err(|error|PyTypeError::new_err(error.to_string()))
}
struct Prepared {
    payload:Arc<Py<PyAny>>, tensors:Arc<Py<PyAny>>, local:Arc<Py<PyAny>>,
    has_tensors:bool, changed:bool, names:Vec<String>, identity:Option<String>,
}
// Adjacent synchronous adaptation stays in one owner-loop callback. Only
// actual media IO splits decode from preparation.
enum InboundPreparation {
    Ready(Prepared),
    Localize { tree: omni_native_runtime::bindings::tree::Tree, uris: Vec<String>, provider: Arc<MediaProvider> },
}
impl Flight {
    fn observe(&self)->Promise<Result<Fields>> {
        let (ready,result)=promise();let state=self.value.lock().unwrap();
        if let Some(value)=state.as_ref() {ready.resolve(value.clone());}
        else {self.waiters.lock().unwrap().push(ready);}
        result
    }
    fn complete(&self,result:PyResult<Fields>) {
        let result=result.map_err(|cause| {let failure=error(&cause);*self.python_error.lock().unwrap()=Some(cause);failure});
        self.complete_result(result);
    }
    // Only reviewed native producers can publish a delivery-phase proof.
    // Python failures always enter complete() and remain ordinary Runtime errors.
    fn complete_result(&self,result:Result<Fields>) {
        let waiting={let mut value=self.value.lock().unwrap();*value=Some(result.clone());
            std::mem::take(&mut *self.waiters.lock().unwrap())};
        self.ready.notify_all();for ready in waiting {ready.resolve(result.clone());}
    }
}
/// An immutable provider view. All IO stays on the existing request/MM/media
/// owners; it contains neither Python projections nor a second input ledger.
struct NativeInboundBindings {
    _binding:NativePayloadBindingLease,
    input:Option<omni_flow_data_flow_v2::sdk::input::InputBridge>,
    preload:Option<(omni_flow_data_flow_v2::sdk::bridge::ClientBridge,String,String,String,bool)>,
    media:Option<Arc<crate::roles::media_scopes::MediaScopes>>,
    inline_only:bool,
}
impl NativeInboundBindings {
    async fn prepare(&self,event:DataEvent,plan:Arc<crate::graph::compiler::CompiledGraph>,context:Arc<crate::execution::GraphCallContext>)->Result<DataEvent> {
        let identity=InputIdentity::new(&event);
        self.prepare_unacquired(event,plan,context.clone()).await.map_err(|error|match error {
            Error::Settled|Error::DeliveryRejected(_)=>error,
            // The coordinator has not received this delivery yet. This is a
            // graph-reader phase proof, never proof that MM/media acquired no
            // resources: their original request owners still join and release
            // all accepted IO, retaining quarantine if a fence is unconfirmed.
            error=>context.reject_unacquired_input(&identity.request,&identity.delivery,&identity.target,error.to_string()),
        })
    }
    async fn prepare_unacquired(&self,mut event:DataEvent,plan:Arc<crate::graph::compiler::CompiledGraph>,context:Arc<crate::execution::GraphCallContext>)->Result<DataEvent> {
        crate::protocol::native_wire::data_event(&event)?;
        // DATA acknowledgement permits the upstream producer to retire. A
        // result-consumption ACK protects this sink's ownership, not a foreign
        // producer whose delivery has already completed. Physical sources must
        // therefore pass through the same request-owned input handoff here.
        let sink=plan.graph_call_nodes.contains_key(&event.target_node);
        if self.inline_only {
            validate_inline_payload(&event.payload,event.framework_meta.get("global_parameter_subscribers"))
                .map_err(|error|context.reject_unacquired_input(&event.request,&event.delivery_id,&event.target_node,error.to_string()))?;
            return Ok(event);
        }
        if let Some(subscribers)=event.framework_meta.get("global_parameter_subscribers") {
            if let Some((client,model,revision,local_endpoint,enable_preload))=self.preload.as_ref() {
                context.mark_resource_activity();
                client.call(omni_flow_data_flow_v2::sdk::bridge::ClientCommand::PreloadSubscribers {
                    name:event.request.gc_id().into(),session:event.request.session_id().into(),model:model.clone(),revision:revision.clone(),local_endpoint:local_endpoint.clone(),subscribers:subscribers.clone(),enable_preload:*enable_preload,
                }).await.map_err(|error|match error {
                    omni_flow_data_flow_v2::DataFlowError::Cancelled=>Error::Settled,
                    error=>context.reject_unacquired_input(&event.request,&event.delivery_id,&event.target_node,error.to_string()),
                })?;
            } else {
                return Err(Error::Protocol("native input has no subscriber preload service".into()));
            }
        }
        if !sink {
            if let Some(spec) = crate::protocol::events::extract_early_kv_prefetch(&event) {
                if let Some((client, ..)) = self.preload.as_ref() {
                    context.mark_resource_activity();
                    match client.call(omni_flow_data_flow_v2::sdk::bridge::ClientCommand::EarlyKvPrefetch {
                        name: event.request.gc_id().into(),
                        session: event.request.session_id().into(),
                        dp_rank: spec.dp_rank,
                        page_size: spec.page_size,
                        total_tokens: spec.total_tokens,
                        page_ids: spec.page_ids,
                    }).await {
                        Ok(_) => {}
                        Err(omni_flow_data_flow_v2::DataFlowError::Cancelled) => return Err(Error::Settled),
                        Err(_) => {}
                    }
                }
            }
        }
        let mut uris=Vec::new();for value in event.payload.values() {collect_wire_media(value,&mut uris);}
        if !uris.is_empty() {
            let media=self.media.as_ref().ok_or_else(||Error::Protocol("native input requires the original RoleMediaScopes importer".into()))?;
            context.mark_resource_activity();
            let localized=media.import_uris(event.request.clone(),uris.clone()).await?;
            let replacements=uris.into_iter().zip(localized).collect();
            for value in event.payload.values_mut() {replace_wire_media(value,&replacements);}
        }
        let mut parameters=PayloadInner::native_input_parameters(&event.payload).ok_or_else(||Error::Protocol("native input requires plain JSON or native tensor metadata".into()))?;
        // Inline result values already own their data. Only physical source
        // capabilities need a new request-owned lease before DATA is ACKed.
        if sink {parameters.retain(|_,items|items.iter().any(|item|item.allocation.source.is_some()));}
        if parameters.is_empty() {return Ok(event);}
        let service=self.input.as_ref().ok_or_else(||Error::Protocol("native input tensor provider is absent".into()))?;
        context.mark_resource_activity();let devices=plan.input_devices(&event.target_node,&event.group_id);
        let result=service.prepare(omni_flow_data_flow_v2::sdk::input::InputRequest {
            request:event.request.gc_id().into(),session:Some(event.request.session_id().into()),
            parameters,targets:devices.into_iter().collect(),
        }).await.map_err(|error|match error {omni_flow_data_flow_v2::DataFlowError::Cancelled=>Error::Settled,error=>Error::Runtime(error.to_string())})?;
        for (name,items) in result.0 {
            event.payload.insert(name,Value::Array(items.iter().map(|value|serde_json::json!({ADAPTER:if sink {"omni.tensor-meta/v1"}else{"omni.allocation-info/v1"},
                "value":omni_flow_data_flow_v2::sdk::metadata::MaterializedWire(value)})).collect()));
        }
        Ok(event)
    }
}
impl PayloadInner {
    pub(crate) fn native_inbound_snapshot(self:&Arc<Self>)->Result<(crate::execution::engine::AsyncInboundMaterializer,omni_native_runtime::service_abi::ExecutionContract)> {
        use omni_native_runtime::service_abi::ExecutionContract;
        let binding={let mut state=self.native_binding_state.lock().unwrap();
            if state.media_rebinding {return Err(Error::Protocol("payload media binding is being configured".into()));}
            state.native_borrows+=1;
            NativeInboundBindings {_binding:NativePayloadBindingLease {state:self.native_binding_state.clone()},
                input:self.native_input.lock().unwrap().clone(),preload:self.native_preload.lock().unwrap().clone(),
                media:self.native_media.lock().unwrap().clone(),inline_only:self.native_inline_only.load(Ordering::Acquire)}
        };
        if !binding.inline_only && binding.input.is_none() {return Err(Error::Protocol("native input export requires an actual InputBridge provider".into()));}
        let mut effects=ExecutionContract::NATIVE;
        if let Some(input)=&binding.input {effects=effects.union(input.execution_contract());}
        if let Some((preload,_,_,_,_))=&binding.preload {effects=effects.union(preload.execution_contract());}
        if let Some(media)=&binding.media {effects=effects.union(media.execution_contract());media.require_native_import()?;}
        effects.require_native_framework("native input providers",false).map_err(Error::Protocol)?;
        let binding=Arc::new(binding);
        Ok((Arc::new(move |event,plan,context| {let binding=binding.clone();Box::pin(async move {binding.prepare(event,plan,context).await})}),effects))
    }

    fn prepare_inbound(&self,py:Python<'_>,event:&DataEvent,devices:&indexmap::IndexMap<String,String>,localized:Arc<Py<PyAny>>,media_changed:bool)->PyResult<Prepared> {
        let payload=localized.bind(py).downcast::<PyDict>()?;
        // Only nonempty SDK lists can contain tensor metadata. Ordinary
        // opaque tuples/objects must not cold-load the Torch SDK merely
        // because they crossed an in-process control-flow boundary.
        let tensor = if payload.iter().any(|(_, value)| {
            value
                .downcast::<PyList>()
                .is_ok_and(|items| !items.is_empty())
        }) {
            Some(
                crate::python_allocation::data_flow_types_module(py)?
                    .getattr("AllocationInfo")?,
            )
        } else {
            None
        };
        let tensor_payload = PyDict::new(py);
        let reusable = PyDict::new(py);
        let local = PyDict::new(py);
        for (name, values) in payload.iter() {
            if let Ok(items) = values.downcast::<PyList>() {
                if !items.is_empty()
                    && items.iter().all(|value| {
                        tensor
                            .as_ref()
                            .is_some_and(|tensor| value.is_instance(tensor).unwrap_or(false))
                    })
                {
                    tensor_payload.set_item(&name, items)?;
                    if items.iter().all(|item| {
                        item.getattr("value").is_ok_and(|value| value.is_none())
                            && item
                                .getattr("is_tensor")
                                .is_ok_and(|value| value.is_truthy().unwrap_or(false))
                    }) {
                        reusable.set_item(&name, items)?;
                    } else {
                        local.set_item(&name, items)?;
                    }
                }
            }
        }

        let (names,identity)=if reusable.is_empty() {(vec![],None)} else {
            let mut names = reusable
                .keys()
                .iter()
                .map(|name| name.extract::<String>())
                .collect::<PyResult<Vec<_>>>()?;
            names.sort();
            let mut identity = vec![Value::String(event.event_id.clone())];
            for name in &names {
                let values = reusable.get_item(name)?.unwrap();
                let mut items = vec![];
                for item in values.try_iter()? {
                    let item = item?;
                    let mut properties = vec![];
                    for field in [
                        "shape",
                        "dtype",
                        "device",
                        "source",
                        "replica_group",
                        "replica_index",
                    ] {
                        let value = item.getattr(field)?;
                        properties.push(self.wire_value(py, &value)?);
                    }
                    items.push(Value::Array(properties));
                }
                identity.push(serde_json::json!([
                    name,
                    devices.get(name).map(String::as_str).unwrap_or("cpu"),
                    items
                ]));
            }

            (names,Some(serde_json::to_string(&identity).unwrap()))
        };
        let has_tensors=!tensor_payload.is_empty();
        Ok(Prepared {payload:localized,tensors:Arc::new(tensor_payload.into_any().unbind()),
            local:Arc::new(local.into_any().unbind()),has_tensors,changed:media_changed,names,identity})
    }
    async fn native_input_fields(service:omni_flow_data_flow_v2::sdk::input::InputBridge,event:&DataEvent,
        parameters:std::collections::BTreeMap<String,Vec<omni_flow_data_flow_v2::sdk::metadata::MetaInfo>>,
        devices:&indexmap::IndexMap<String,String>)->omni_flow_data_flow_v2::Result<Fields> {
        let result=service.prepare(omni_flow_data_flow_v2::sdk::input::InputRequest {
            request:event.request.gc_id().to_owned(),session:Some(event.request.session_id().to_owned()),
            parameters,targets:devices.iter().map(|(k,v)|(k.clone(),v.clone())).collect(),
        }).await?;
        result.0.into_iter().map(|(name,items)| {
            let items=items.iter().map(|v|serde_json::json!({ADAPTER:"omni.allocation-info/v1",
                "value":omni_flow_data_flow_v2::sdk::metadata::MaterializedWire(v)})).collect();
            Ok((name,Value::Array(items)))
        }).collect()
    }
    pub(crate) fn native_input_parameters(fields:&Fields)->Option<std::collections::BTreeMap<String,Vec<omni_flow_data_flow_v2::sdk::metadata::MetaInfo>>> {
        let mut parameters=std::collections::BTreeMap::new();
        for (name,value) in fields {
            if !Self::has_reserved_json(value) {continue;}
            let items=value.as_array()?;
            if items.is_empty() {return None;}
            let inputs=items.iter().map(|item| {
                let object=item.as_object()?;
                if object.len()!=2 || object.get(ADAPTER)?.as_str()? != "omni.tensor-meta/v1" {return None;}
                serde::Deserialize::deserialize(object.get("value")?).ok()
            }).collect::<Option<Vec<_>>>()?;
            parameters.insert(name.clone(),inputs);
        }
        Some(parameters)
    }
    fn wire_input_fields(fields:&mut Fields)->Option<(std::collections::BTreeMap<String,Vec<omni_flow_data_flow_v2::sdk::metadata::MetaInfo>>,Fields)> {
        let parameters=Self::native_input_parameters(fields)?;
        let mut plain=std::mem::take(fields);
        plain.retain(|name,_|!parameters.contains_key(name));
        Some((parameters,plain))
    }
    async fn copy_inbound(self:&Arc<Self>,mode:&PythonMode,event:DataEvent,payload:Arc<Py<PyAny>>,devices:indexmap::IndexMap<String,String>,mark:Mark)->std::result::Result<Fields,InboundFailure> {
        if let Some(mark)=mark {mark();}
        let service=self.native_input.lock().unwrap().clone();
        if let Some(service)=service {
            let boundary=self.clone();
            let parameters=mode.adapt(move |py| {
                let data=payload.bind(py).downcast::<PyDict>()?;
                data.iter().map(|(name,items)| {
                    let values=items.try_iter()?.map(|item| {
                        let item=item?;
                        let value=boundary.wire_value(py,&item)?;
                        serde::Deserialize::deserialize(&value["value"]).map_err(|e|PyValueError::new_err(e.to_string()))
                    }).collect::<PyResult<Vec<_>>>()?;
                    Ok((name.extract::<String>()?,values))
                }).collect::<PyResult<std::collections::BTreeMap<_,_>>>()
            }).await?;
            let native=service.execution_contract().require_native_framework("inbound input failure phase",false).is_ok();
            return Self::native_input_fields(service,&event,parameters,&devices).await.map_err(|cause|match cause {
                omni_flow_data_flow_v2::DataFlowError::Cancelled=>input_failure(cause).into(),
                cause if native=>InboundFailure::NativeInputRejected {identity:InputIdentity::new(&event),reason:cause.to_string()},
                cause=>input_failure(cause).into(),
            });
        }
        let boundary=self.clone();
        let copied=match mode {
            PythonMode::Inline=>mode.adapt(move |py|boundary.copy(py,&event,payload.bind(py).downcast()?,&devices,None)).await,
            PythonMode::Owner(sender)=> {
                let request=event.request.clone();let converted=self.clone();
                sender.call_async(move |py| {
                    let memory=boundary.memory(py)?;
                    let recorder=boundary.timeline.lock().unwrap().as_ref().map(|value|value.clone_ref(py));
                    let target=PyDict::new(py);
                    for (name,_) in payload.bind(py).downcast::<PyDict>()?.iter() {
                        let name:String=name.extract()?;
                        target.set_item(&name,devices.get(&name).map(String::as_str).unwrap_or("cpu"))?;
                    }
                    py.import("omni_flow.control_flow.sdk.payload")?.getattr("copy_inbound_async")?
                        .call1((memory,recorder,event.request.gc_id(),event.request.session_id(),
                            event.target_node,event.event_id,payload.as_ref(),target)).map(Bound::unbind)
                },move |py,result|result.and_then(|value|converted.encode_fields(&request,value.bind(py))))
                    .map_err(PyRuntimeError::new_err)?.result.await
                    .ok_or_else(||PyRuntimeError::new_err("input copy dispatcher stopped"))?
            }
        };
        Ok(copied?)
    }
    fn bound_media_uri(&self, request: &RequestKey, uri: &str) -> bool {
        self.media_leases.lock().unwrap().get(request).is_some_and(|batch|
            batch.leases.lock().unwrap().iter().any(|lease| match lease {
                MediaLease::Scope(lease) => lease.uris.lock().unwrap().iter().any(|value| value == uri),
                _ => false,
            }))
    }
    async fn localize_uris(&self, request: &RequestKey, provider: Arc<MediaProvider>, uris: Vec<String>) -> PyResult<Vec<String>> {
        self.localize_uris_native(request,provider,uris).await.map_err(NativeMediaFailure::into_python)
    }
    async fn localize_uris_native(&self, request: &RequestKey, provider: Arc<MediaProvider>, uris: Vec<String>) -> std::result::Result<Vec<String>,NativeMediaFailure> {
        if uris.is_empty() { return Ok(vec![]); }
        let lease = Arc::new(NativeMediaLease { provider: provider.clone(), scope: Mutex::new(None), uris: Mutex::new(vec![]) });
        // Mount before Create as well as Import. A lost Create response cannot
        // turn the missing token into an empty/successfully released lease set.
        // The provider retains its original store/scopes, never a second owner.
        self.retain_media(request, MediaLease::Scope(lease.clone()))?;
        let native=provider.client.execution_contract().require_native_framework("inbound media failure phase",false).is_ok();
        let scope = provider.client.create(request.gc_id().into(), request.session_id().into()).await
            .map_err(|cause|NativeMediaFailure::Service {cause,native})?;
        *lease.scope.lock().unwrap() = Some(scope);
        let mut localized = Vec::with_capacity(uris.len());
        for batch in uris.chunks(omni_native_runtime::media_scope::IMPORT_BATCH) {
            let values = provider.client.import(scope, batch.to_vec()).await
                .map_err(|cause|NativeMediaFailure::Service {cause,native})?;
            lease.uris.lock().unwrap().extend(values.iter().cloned());
            localized.extend(values);
        }
        Ok(localized)
    }
    /// Shared post-parse boundary for JSON contexts as well as DATA fields.
    /// This remains on the original PayloadInner request owner. Cross-library
    /// callers must use a versioned byte service, never pass this Rust owner.
    pub(crate) async fn localize_wire_media(&self, request: &RequestKey, payload: &mut Fields, mark: Mark) -> std::result::Result<(),NativeMediaFailure> {
        let mut uris = Vec::new();
        for value in payload.values() { collect_wire_media(value, &mut uris); }
        uris.retain(|uri| !self.bound_media_uri(request, uri));
        if uris.is_empty() { return Ok(()); }
        let provider = self.media.lock().unwrap().clone().ok_or_else(||
            PyTypeError::new_err("media input requires a negotiated native inbound scope provider"))?;
        if let Some(mark) = mark { mark(); }
        let values = self.localize_uris_native(request, provider, uris.clone()).await?;
        let replacements = uris.into_iter().zip(values).collect::<std::collections::BTreeMap<_,_>>();
        for value in payload.values_mut() { replace_wire_media(value, &replacements); }
        Ok(())
    }
    pub(super) async fn inbound_async(self:&Arc<Self>,mut event:DataEvent,devices:indexmap::IndexMap<String,String>,mode:PythonMode,mark:Mark)->std::result::Result<DataEvent,InboundFailure> {
        if self.native_inline_only.load(Ordering::Acquire) {
            if event.payload.values().any(Self::has_reserved_json) {
                let arena=self.clone();let input=event.clone();
                mode.adapt(move |py|validate_owned_inline_payload(&arena,py,&input)).await
                    .map_err(|cause|preload_failure(&event,omni_flow_data_flow_v2::DataFlowError::Invalid(cause.to_string())))?;
            } else {
                validate_inline_payload(&event.payload,event.framework_meta.get("global_parameter_subscribers"))
                    .map_err(|cause|preload_failure(&event,cause))?;
            }
            return Ok(event);
        }
        if let Some(subscribers)=event.framework_meta.get("global_parameter_subscribers") {
            let preload=self.native_preload.lock().unwrap().clone();
            if let Some((client,model,revision,local_endpoint,enable_preload))=preload {
                if let Some(mark)=mark.as_ref() {mark();}
                client.call(omni_flow_data_flow_v2::sdk::bridge::ClientCommand::PreloadSubscribers {
                    name:event.request.gc_id().into(),session:event.request.session_id().into(),model,revision,local_endpoint,subscribers:subscribers.clone(),enable_preload
                }).await.map_err(|cause|preload_failure(&event,cause))?;
            }
        }
        if let Some(spec) = crate::protocol::events::extract_early_kv_prefetch(&event) {
            let preload = self.native_preload.lock().unwrap().clone();
            if let Some((client, ..)) = preload {
                if let Some(mark) = mark.as_ref() { mark(); }
                match client.call(omni_flow_data_flow_v2::sdk::bridge::ClientCommand::EarlyKvPrefetch {
                    name: event.request.gc_id().into(),
                    session: event.request.session_id().into(),
                    dp_rank: spec.dp_rank,
                    page_size: spec.page_size,
                    total_tokens: spec.total_tokens,
                    page_ids: spec.page_ids,
                }).await {
                    Ok(_) => {}
                    Err(omni_flow_data_flow_v2::DataFlowError::Cancelled) => {
                        return Err(preload_failure(&event, omni_flow_data_flow_v2::DataFlowError::Cancelled));
                    }
                    Err(_) => {}
                }
            }
        }
        if !has_inbound_boundary(&event.payload) {return Ok(event);}
        let media_identity=InputIdentity::new(&event);
        self.localize_wire_media(&event.request, &mut event.payload, mark.clone()).await
            .map_err(|cause|cause.into_inbound(&media_identity))?;
        // Media-only JSON needs no Python decode or callback. The eventual
        // business object decoder projects LocalizedMediaUri from this lease.
        if !event.payload.values().any(Self::has_reserved_json) { return Ok(event); }
        let service=self.native_input.lock().unwrap().clone();
        // Fully wire-owned tensor inputs and plain/media fields share the
        // same native input service without decoding unrelated Python DTOs.
        if let Some(service)=service {
            if let Some((parameters,plain))=Self::wire_input_fields(&mut event.payload) {
                    if let Some(mark)=mark.as_ref() {mark();}
                    let identity=format!("native-input:{}:{}:{}",event.event_id,
                        serde_json::to_string(&parameters).map_err(|e|PyValueError::new_err(e.to_string()))?,
                        serde_json::to_string(&devices).map_err(|e|PyValueError::new_err(e.to_string()))?);
                    let key=(event.request.clone(),identity);
                    let (flight,owner)={let _guard=self.python_request_guard(&event.request)?;let mut flights=self.flights.lock().unwrap();match flights.get(&key) {
                        Some(f)=>(f.clone(),false),None=> {
                            let f=Arc::new(Flight {value:Mutex::new(None),python_error:Mutex::new(None),cleanup:AtomicBool::new(true),ready:Condvar::new(),waiters:Mutex::new(vec![])});
                            flights.insert(key.clone(),f.clone());(f,true)
                        }
                    }};
                    if owner {
                        let input=event.clone();let target=devices.clone();let complete=flight.clone();let boundary=self.clone();
                        let native=service.execution_contract().require_native_framework("inbound input failure phase",false).is_ok();
                        omni_native_runtime::task::Task::spawn_background(async move {
                            let result=match omni_native_runtime::task::catch_unwind(Self::native_input_fields(service,&input,parameters,&target)).await {
                                Ok(result)=>result.map_err(|cause|match cause {
                                    omni_flow_data_flow_v2::DataFlowError::Cancelled=>Error::Settled,
                                    // The input future settled before coordinator.receive;
                                    // original MM cleanup still owns every partial IO fence.
                                    cause if native=>Error::DeliveryRejected(cause.to_string()),
                                    cause=>Error::Runtime(cause.to_string()),
                                }),
                                Err(_)=>Err(Error::Runtime("native input plan panicked".into())),
                            };
                            let failed=result.is_err();complete.complete_result(result);
                            if failed && complete.cleanup.load(Ordering::Acquire) {let mut flights=boundary.flights.lock().unwrap();if flights.get(&key).is_some_and(|old|Arc::ptr_eq(old,&complete)) {flights.remove(&key);}}
                        });
                    }
                    let result=flight.observe().await.ok_or_else(||PyRuntimeError::new_err("native input owner stopped"))?;
                    let mut copied=match result {
                        Ok(value)=>value,
                        Err(Error::DeliveryRejected(reason))=>return Err(InboundFailure::NativeInputRejected {identity:InputIdentity::new(&event),reason}),
                        Err(Error::Settled)=>return Err(input_failure(omni_flow_data_flow_v2::DataFlowError::Cancelled).into()),
                        Err(failure)=>return Err(mode.adapt(move |py|Ok(flight.python_error.lock().unwrap().as_ref()
                            .map(|error|error.clone_ref(py)).unwrap_or_else(||PyRuntimeError::new_err(failure.to_string())))).await?.into()),
                    };
                    copied.extend(plain);
                    return Ok(DataEvent {payload: (copied).into(),..event});
            }
        }
        let boundary=self.clone();let input=event.clone();let target=devices.clone();
        let preparation=mode.adapt(move |py| {
            let decoded=boundary.decode_fields(py,&input.request,&input.payload)?;
            let provider = boundary.media.lock().unwrap().clone();
            if provider.is_none() {
                // Opaque/cyclic local business objects without a configured
                // media boundary retain their original identity and contract.
                return boundary.prepare_inbound(py,&input,&target,Arc::new(decoded),false)
                    .map(InboundPreparation::Ready);
            }
            let mut uris = Vec::new();
            let tree = omni_native_runtime::bindings::tree::TreeCodec::new(py)?.capture(decoded.bind(py), &mut |value| {
                let Ok(text) = value.downcast::<pyo3::types::PyString>() else { return Ok(None); };
                let uri = text.to_str()?;
                if !uri.starts_with("omniflow-media://v2/") || boundary.bound_media_uri(&input.request, uri) { return Ok(None); }
                let index = match uris.iter().position(|value| value == uri) {
                    Some(index) => index,
                    None => { let index = uris.len(); uris.push(uri.to_owned()); index },
                };
                Ok(Some(index))
            })?;
            if uris.is_empty() {
                boundary.prepare_inbound(py,&input,&target,Arc::new(decoded),false).map(InboundPreparation::Ready)
            } else {
                let provider = provider.expect("checked native media provider");
                Ok(InboundPreparation::Localize { tree, uris, provider })
            }
        }).await?;
        let prepared=match preparation {
            InboundPreparation::Ready(prepared)=>prepared,
            InboundPreparation::Localize { tree, uris, provider }=> {
                if let Some(mark)=&mark {mark();}
                let values = self.localize_uris_native(&event.request, provider, uris).await
                    .map_err(|cause|cause.into_inbound(&InputIdentity::new(&event)))?;
                let boundary=self.clone();let input=event.clone();let target=devices.clone();
                mode.adapt(move |py| {
                    let values = values.iter().map(|uri| boundary.decode(py, &input.request, &Value::String(uri.clone())))
                        .collect::<PyResult<Vec<_>>>()?;
                    let localized = Arc::new(tree.rebuild(py, &values)?);
                    boundary.prepare_inbound(py, &input, &target, localized, true)
                }).await?
            }
        };
        if !prepared.has_tensors && !prepared.changed {return Ok(event);}
        let copied=if !prepared.has_tensors {Fields::new()}
        else if let Some(identity)=prepared.identity {
            let key=(event.request.clone(),identity);
            let (flight,owner)={let _guard=self.python_request_guard(&event.request)?;let mut flights=self.flights.lock().unwrap();
                match flights.get(&key) {Some(flight)=>(flight.clone(),false),None=> {
                    let flight=Arc::new(Flight {value:Mutex::new(None),python_error:Mutex::new(None),
                        cleanup:AtomicBool::new(true),ready:Condvar::new(),waiters:Mutex::new(vec![])});
                    flights.insert(key.clone(),flight.clone());(flight,true)
                }}
            };
            if owner {
                let boundary=self.clone();let operation=flight.clone();let input=event.clone();
                let inline=matches!(&mode,PythonMode::Inline);
                let mode=mode.clone();let target=devices.clone();let tensors=prepared.tensors.clone();let mark=mark.clone();
                let perform=async move {
                    let result=omni_native_runtime::task::catch_unwind(
                        boundary.copy_inbound(&mode,input,tensors,target,mark)).await
                        .unwrap_or_else(|_|Err(InboundFailure::Unknown(PyRuntimeError::new_err("MM materializer panicked"))));
                    let failed=result.is_err();
                    match result {
                        Ok(fields)=>operation.complete_result(Ok(fields)),
                        Err(InboundFailure::NativeInputRejected {reason,..})=>operation.complete_result(Err(Error::DeliveryRejected(reason))),
                        Err(InboundFailure::InputNotAcquired {cause,..})=>operation.complete_result(Err(Error::DeliveryRejected(cause.to_string()))),
                        Err(InboundFailure::Unknown(py_err))=> {
                            let is_cancel=omni_native_runtime::bindings::python::with_python(|py|py_err.is_instance_of::<NativeInputCancelled>(py));
                            if is_cancel {operation.complete_result(Err(Error::Settled));}else{operation.complete(Err(py_err));}
                        }
                    }
                    if failed && operation.cleanup.load(Ordering::Acquire) {
                        let mut flights=boundary.flights.lock().unwrap();
                        if flights.get(&key).is_some_and(|old|Arc::ptr_eq(old,&operation)) {flights.remove(&key);}
                    }
                };
                // Explicit synchronous callers retain their callback thread.
                // An async observer cannot abandon the shared copy owner.
                if inline {perform.await;}
                else {omni_native_runtime::task::Task::spawn_background(perform);}
            }
            let result=flight.observe().await.ok_or_else(||PyRuntimeError::new_err("input copy owner stopped"))?;
            let completed=match result {
                Ok(value)=>value,
                Err(Error::DeliveryRejected(reason))=>return Err(InboundFailure::NativeInputRejected {identity:InputIdentity::new(&event),reason}),
                Err(Error::Settled)=>return Err(input_failure(omni_flow_data_flow_v2::DataFlowError::Cancelled).into()),
                Err(failure)=>return Err(mode.adapt(move |py|Ok(flight.python_error.lock().unwrap().as_ref()
                    .map(|error|error.clone_ref(py)).unwrap_or_else(||PyRuntimeError::new_err(failure.to_string())))).await?.into()),
            };
            if owner {completed} else {
                let mut shared=prepared.names.into_iter().map(|name|completed.get(&name).cloned()
                    .map(|value|(name,value)).ok_or_else(||PyValueError::new_err("reusable MM copy omitted a field")))
                    .collect::<PyResult<Fields>>()?;
                let local=prepared.local.clone();
                let has_local=mode.adapt(move |py|Ok(!local.bind(py).downcast::<PyDict>()?.is_empty())).await?;
                if has_local {shared.extend(self.copy_inbound(&mode,event.clone(),prepared.local,devices,mark).await?);}
                shared
            }
        } else {self.copy_inbound(&mode,event.clone(),prepared.tensors,devices,mark).await?};
        // The MM result is already encoded in its completion callback. When
        // it replaces every input field, encoding the shadowed original
        // payload would only enqueue another owner-loop/GIL round trip.
        // Partial/custom copies and mixed opaque fields still use the merge
        // below; media leases and physical copy flights remain unchanged.
        if event.payload.keys().all(|name| copied.contains_key(name)) {
            let mut output=event;output.payload=copied.into();return Ok(output);
        }
        let boundary=self.clone();let request=event.request.clone();
        let mut fields=mode.adapt(move |py|boundary.encode_fields(&request,prepared.payload.bind(py))).await?;
        fields.extend(copied);let mut output=event;output.payload=fields.into();Ok(output)
    }
}
// Reserved adapter/opaque nodes are not JSON business containers. They are
// captured once by TreeCodec only when actual Python adaptation is necessary.
// A native value adapter owns its inline JSON, but any media capabilities
// inside that JSON still need the same handoff as an unwrapped business tree.
// Never interpret physical tensor source/placement metadata as business data.
fn inline_media_value(value: &Value) -> bool {
    value.get(ADAPTER).and_then(Value::as_str)==Some("omni.tensor-meta/v1")
        && value.as_object().is_some_and(|object|object.len()==2)
        && value.get("value").is_some_and(|meta|
            meta.get("is_tensor")==Some(&Value::Bool(false))
            && meta.get("source")==Some(&Value::Null)
            && matches!(meta.get("dtype").and_then(Value::as_str),Some("str"|"json"))
            && meta.get("value").is_some())
}
fn collect_wire_media(value: &Value, uris: &mut Vec<String>) {
    if inline_media_value(value) {collect_wire_media(&value["value"]["value"],uris);return;}
    match value {
        Value::String(uri) if uri.starts_with("omniflow-media://v2/") => {
            if !uris.contains(uri) { uris.push(uri.clone()); }
        }
        Value::String(text) if text.contains("omniflow-media://v2/") => {
            if let Ok(nested) = serde_json::from_str::<Value>(text) {
                if matches!(nested, Value::Object(_) | Value::Array(_)) {
                    collect_wire_media(&nested, uris);
                }
            }
        }
        Value::Array(values) => for value in values { collect_wire_media(value, uris); },
        Value::Object(values) if !values.contains_key(REF) && !values.contains_key(ADAPTER) =>
            for value in values.values() { collect_wire_media(value, uris); },
        _ => {},
    }
}
fn replace_wire_media(value: &mut Value, replacements: &std::collections::BTreeMap<String, String>) -> bool {
    if inline_media_value(value) {return replace_wire_media(&mut value["value"]["value"],replacements);}
    match value {
        Value::String(uri) => {
            if let Some(value) = replacements.get(uri) {
                *uri = value.clone();
                return true;
            }
            if uri.contains("omniflow-media://v2/") {
                if let Ok(mut nested) = serde_json::from_str::<Value>(uri) {
                    if matches!(nested, Value::Object(_) | Value::Array(_))
                        && replace_wire_media(&mut nested, replacements)
                    {
                        if let Ok(serialized) = serde_json::to_string(&nested) {
                            *uri = serialized;
                            return true;
                        }
                    }
                }
            }
            false
        }
        Value::Array(values) => {
            let mut changed = false;
            for value in values { changed |= replace_wire_media(value, replacements); }
            changed
        }
        Value::Object(values) if !values.contains_key(REF) && !values.contains_key(ADAPTER) => {
            let mut changed = false;
            for value in values.values_mut() { changed |= replace_wire_media(value, replacements); }
            changed
        }
        _ => false,
    }
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;
    // These tests exercise native service/lease receipts only. They are not
    // substitutes for the real Host/remote media integration gates.
    struct ImportProvider {
        fail_create: bool,
        fail_import: bool,
        release_calls: std::sync::atomic::AtomicUsize,
        fail_release: std::sync::atomic::AtomicUsize,
        release_gate: Mutex<Option<Promise<Vec<u8>>>>,
        release_started: (Mutex<bool>, Condvar),
    }
    impl omni_native_runtime::service_abi::Service for ImportProvider {
        fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
            omni_native_runtime::service_abi::ExecutionContract::NATIVE
        }
        fn call(&self, bytes: Vec<u8>) -> omni_native_runtime::service_abi::ServiceFuture {
            use omni_native_runtime::media_scope::{Command, Reply, Failure, Scope, CHUNK_BYTES, IMPORT_BATCH};
            let reply = match Command::decode(&bytes).unwrap() {
                Command::Describe => Reply::Capabilities { chunk: CHUNK_BYTES as u64 },
                Command::DescribeImport => Reply::ImportCapabilities { batch: IMPORT_BATCH as u64 },
                Command::Create { .. } if self.fail_create => Reply::Failed(Failure::unknown("create response lost")),
                Command::Create { .. } => Reply::Scope(Scope { request: 11, id: 12 }),
                Command::Import { .. } if self.fail_import => Reply::Failed(Failure::unknown("import completion lost")),
                Command::Import { uris, .. } => Reply::References(uris),
                Command::Release { .. } => {
                    self.release_calls.fetch_add(1, Ordering::Relaxed);
                    *self.release_started.0.lock().unwrap() = true;
                    self.release_started.1.notify_all();
                    if let Some(gate) = self.release_gate.lock().unwrap().take() {
                        return Box::pin(async move { gate.await.unwrap_or_else(||
                            Reply::Failed(Failure::unknown("release gate dropped")).encode().unwrap()) });
                    }
                    if self.fail_release.fetch_update(Ordering::AcqRel, Ordering::Acquire,
                        |count| count.checked_sub(1)).is_ok() {
                        Reply::Failed(Failure::unknown("release completion lost"))
                    } else { Reply::Released }
                }
                _ => Reply::Failed(Failure::invalid("publication not used by import test")),
            };
            Box::pin(async move { reply.encode().unwrap() })
        }
    }
    fn import_fixture(fail_create: bool, fail_import: bool, fail_release: usize,
        gate: Option<Promise<Vec<u8>>>) -> (Arc<PayloadInner>, Arc<MediaProvider>, Arc<ImportProvider>) {
        use omni_native_runtime::service_abi::{ExportedService, NativeService};
        pyo3::prepare_freethreaded_python();
        let provider = Arc::new(ImportProvider { fail_create, fail_import,
            release_calls: std::sync::atomic::AtomicUsize::new(0),
            fail_release: std::sync::atomic::AtomicUsize::new(fail_release), release_gate: Mutex::new(gate), release_started: (Mutex::new(false), Condvar::new()) });
        let service = ExportedService::new(provider.clone());
        let service = unsafe { NativeService::import(service.table(), Arc::new(())) }.unwrap();
        let client = omni_native_runtime::task::block_on(async {
            let client = omni_native_runtime::media_scope::Client::bind(service).await.unwrap();
            client.require_import().await.unwrap(); client
        });
        let project = Python::with_gil(|py| Arc::new(py.None()));
        (PythonPayloadBoundary::new().inner, Arc::new(MediaProvider { client, project }), provider)
    }
    #[test]
    fn native_media_create_and_import_failure_keep_the_original_lease() {
        for (create, import) in [(true, false), (false, true)] {
            let (boundary, provider, calls) = import_fixture(create, import, 0, None);
            let mut event=input();let request=event.request.clone();
            event.payload.insert("media".into(),Value::String("omniflow-media://v2/test".into()));
            *boundary.media.lock().unwrap()=Some(provider);
            let failure=omni_native_runtime::task::block_on(boundary.inbound_async(event.clone(),indexmap::IndexMap::new(),PythonMode::Inline,None)).unwrap_err();
            assert!(unacquired_input_reason(&failure,&InputIdentity::new(&event)).is_some(),"native media failure lost its pre-receive phase");
            assert_eq!(boundary.media_leases.lock().unwrap()[&request].leases.lock().unwrap().len(), 1);
            let released = omni_native_runtime::task::block_on(boundary.release_media_async(&request, None));
            if create {
                assert!(released.is_err(), "missing scope token cannot manufacture a release ACK");
                assert_eq!(calls.release_calls.load(Ordering::Relaxed), 0);
                assert_eq!(boundary.media_leases.lock().unwrap().len(), 1);
            } else {
                assert!(released.is_ok());
                assert!(boundary.media_leases.lock().unwrap().is_empty());
                assert_eq!(calls.release_calls.load(Ordering::Relaxed), 1);
            }
        }
    }
    #[test]
    fn native_media_release_error_retains_receipt_until_original_retry() {
        let (boundary, provider, calls) = import_fixture(false, false, 1, None);
        let request = input().request;
        omni_native_runtime::task::block_on(boundary.localize_uris(&request, provider,
            vec!["omniflow-media://v2/test".into()])).unwrap();
        assert!(omni_native_runtime::task::block_on(boundary.release_media_async(&request, None)).is_err());
        assert_eq!(boundary.media_leases.lock().unwrap()[&request].leases.lock().unwrap().len(), 1);
        omni_native_runtime::task::block_on(boundary.release_media_async(&request, None)).unwrap();
        assert_eq!(calls.release_calls.load(Ordering::Relaxed), 2);
        assert!(boundary.media_leases.lock().unwrap().is_empty());
    }
    #[test]
    fn concurrent_native_media_releases_join_the_same_pending_receipt() {
        use std::{future::Future, task::{Context, Waker}};
        let (complete, gate) = promise();
        let (boundary, provider, calls) = import_fixture(false, false, 0, Some(gate));
        let request = input().request;
        omni_native_runtime::task::block_on(boundary.localize_uris(&request, provider,
            vec!["omniflow-media://v2/test".into()])).unwrap();
        let mut observers = (0..32).map(|_| Box::pin(boundary.release_media_async(&request, None))).collect::<Vec<_>>();
        let mut context = Context::from_waker(Waker::noop());
        for observer in &mut observers { assert!(observer.as_mut().poll(&mut context).is_pending()); }
        let (started, timeout) = calls.release_started.1.wait_timeout_while(
            calls.release_started.0.lock().unwrap(), std::time::Duration::from_secs(3), |started| !*started).unwrap();
        assert!(*started && !timeout.timed_out());
        drop(started);
        assert_eq!(calls.release_calls.load(Ordering::Relaxed), 1);
        complete.resolve(omni_native_runtime::media_scope::Reply::Released.encode().unwrap());
        for observer in observers { omni_native_runtime::task::block_on(observer).unwrap(); }
        assert_eq!(calls.release_calls.load(Ordering::Relaxed), 1);
        assert!(boundary.media_leases.lock().unwrap().is_empty());
    }
    #[test]
    fn dropped_media_release_observer_does_not_remove_the_original_receipt() {
        use std::{future::Future, task::{Context, Waker}};
        let (complete, gate) = promise();
        let (boundary, provider, _) = import_fixture(false, false, 0, Some(gate));
        let request = input().request;
        omni_native_runtime::task::block_on(boundary.localize_uris(&request, provider,
            vec!["omniflow-media://v2/test".into()])).unwrap();
        let mut observer = Box::pin(boundary.release_media_async(&request, None));
        assert!(observer.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
        drop(observer);
        assert_eq!(boundary.media_leases.lock().unwrap()[&request].leases.lock().unwrap().len(), 1);
        complete.resolve(omni_native_runtime::media_scope::Reply::Released.encode().unwrap());
        omni_native_runtime::task::block_on(boundary.release_media_async(&request, None)).unwrap();
        assert!(boundary.media_leases.lock().unwrap().is_empty());
    }
    #[test]
    fn wire_media_and_tensor_metadata_keep_distinct_native_boundaries() {
        let adapter = serde_json::json!({(ADAPTER):"omni.tensor-meta/v1","value":{"opaque":"omniflow-media://v2/not-business"}});
        let mut value = serde_json::json!({"media":["omniflow-media://v2/source","omniflow-media://v2/source"],"tensor":adapter});
        let mut uris = vec![]; collect_wire_media(&value, &mut uris);
        assert_eq!(uris, ["omniflow-media://v2/source"]);
        replace_wire_media(&mut value, &[(uris[0].clone(), "omniflow-media://v2/local".into())].into_iter().collect());
        assert_eq!(value["media"][0], "omniflow-media://v2/local");
        assert_eq!(value["tensor"], adapter);
        let mut nested_json = serde_json::json!({
            "input_extra_infos": serde_json::json!({"reference_audio": "omniflow-media://v2/source"}).to_string()
        });
        let mut nested_uris = vec![];
        collect_wire_media(&nested_json, &mut nested_uris);
        assert_eq!(nested_uris, ["omniflow-media://v2/source"]);
        assert!(replace_wire_media(
            &mut nested_json,
            &[(nested_uris[0].clone(), "omniflow-media://v2/local".into())].into_iter().collect(),
        ));
        let parsed: Value = serde_json::from_str(nested_json["input_extra_infos"].as_str().unwrap()).unwrap();
        assert_eq!(parsed["reference_audio"], "omniflow-media://v2/local");
    }
    #[test]
    fn native_inline_business_media_is_acquired_without_rewriting_tensor_sources() {
        let source="omniflow-media://v2/producer";
        let mut value=omni_flow_data_flow_v2::sdk::graph_output::value(
            serde_json::json!({"audio":[source],"label":"unchanged"})).unwrap();
        let mut uris=Vec::new();collect_wire_media(&value,&mut uris);
        assert_eq!(uris,vec![source]);
        replace_wire_media(&mut value,&[(source.into(),"omniflow-media://v2/consumer".into())].into_iter().collect());
        assert_eq!(value["value"]["value"]["audio"][0],"omniflow-media://v2/consumer");
        assert_eq!(value["value"]["value"]["label"],"unchanged");
        let physical=serde_json::json!({ADAPTER:"omni.tensor-meta/v1","value":{
            "is_tensor":true,"dtype":"torch.float32","source":{"name":source},"value":null}});
        uris.clear();collect_wire_media(&physical,&mut uris);assert!(uris.is_empty());
    }
    #[test]
    fn resource_free_provider_rejects_boundaries_before_acquisition() {
        let plain=serde_json::from_value(serde_json::json!({"text":"hello","ids":[1,2],"nested":{"ok":true}})).unwrap();
        assert!(validate_inline_payload(&plain,None).is_ok());
        assert!(validate_inline_payload(&plain,Some(&serde_json::json!({"unused":[]}))).is_ok());
        for subscribers in [serde_json::json!({"history":["source"]}),serde_json::json!({"history":null}),serde_json::json!([])] {
            assert!(validate_inline_payload(&plain,Some(&subscribers)).is_err());
        }
        for resource in [
            serde_json::json!({(ADAPTER):{"type":"tensor"}}),
            serde_json::json!({(REF):"opaque-handle"}),
            serde_json::json!({"nested":["omniflow-media://v2/object"]}),
        ] {
            let payload=[("input".into(),resource)].into_iter().collect();
            assert!(validate_inline_payload(&payload,None).is_err());
        }
    }
    fn input()->DataEvent {
        let request=RequestKey::new("preflight","request").unwrap();
        serde_json::from_value(serde_json::json!({"request":request,"event_id":"event","delivery_id":"delivery",
            "activation_id":"activation","source_node":"entry.graph_call.run","target_node":"worker.interface.run",
            "route_id":"route","group_id":"group","slot_id":"slot","path":[],"payload":{},
            "order_lane_id":"lane","broadcast_ordinal":0,"user_meta":{},"framework_meta":{}})).unwrap()
    }
    #[test]
    fn ordinary_input_failure_proof_and_media_startup_enforce_actual_provider_effects() {
        use omni_native_runtime::service_abi::{ExecutionContract,ExportedService,NativeService,Service,ServiceFuture};
        struct FailingInput {effects:ExecutionContract,calls:Arc<AtomicUsize>}
        impl Service for FailingInput {
            fn execution_contract(&self)->ExecutionContract {self.effects}
            fn call(&self,_:Vec<u8>)->ServiceFuture {
                self.calls.fetch_add(1,Ordering::SeqCst);
                Box::pin(async {serde_json::to_vec(&serde_json::json!({"status":"error","kind":"stale","message":"retired original input source"})).unwrap()})
            }
        }
        struct MediaEffects {effects:ExecutionContract,provider:Arc<ImportProvider>,calls:Arc<AtomicUsize>}
        impl Service for MediaEffects {
            fn execution_contract(&self)->ExecutionContract {self.effects}
            fn call(&self,bytes:Vec<u8>)->ServiceFuture {self.calls.fetch_add(1,Ordering::SeqCst);self.provider.call(bytes)}
        }
        pyo3::prepare_freethreaded_python();
        for effects in [ExecutionContract::NATIVE,ExecutionContract::UNVERIFIED,ExecutionContract::PYTHON_RUNTIME,ExecutionContract::MODEL_COMPUTE] {
            let calls=Arc::new(AtomicUsize::new(0));
            let exported=ExportedService::new(Arc::new(FailingInput {effects,calls:calls.clone()}));
            let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
            let arena=PythonPayloadBoundary::new().inner;
            *arena.native_input.lock().unwrap()=Some(omni_flow_data_flow_v2::sdk::input::InputBridge::new(service));
            let mut event=input();
            event.payload.insert("tokens".into(),serde_json::json!([{ADAPTER:"omni.tensor-meta/v1","value":{"shape":[1],"dtype":"int64","device":"cpu","value":[7]}}]));
            let failure=omni_native_runtime::task::block_on(arena.inbound_async(event.clone(),indexmap::IndexMap::new(),PythonMode::Inline,None)).unwrap_err();
            assert_eq!(calls.load(Ordering::SeqCst),1,"ordinary SDK refused the actual provider call");
            assert_eq!(unacquired_input_reason(&failure,&InputIdentity::new(&event)).is_some(),effects==ExecutionContract::NATIVE);
            assert!(failure.into_python().to_string().contains("retired original input source"));

            let (arena,projection,provider)=import_fixture(true,false,0,None);
            let media_calls=Arc::new(AtomicUsize::new(0));
            let exported=ExportedService::new(Arc::new(MediaEffects {effects,provider:provider.clone(),calls:media_calls.clone()}));
            let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
            let client=match omni_native_runtime::task::block_on(omni_native_runtime::media_scope::Client::bind(service)) {
                Ok(client)=>client,
                Err(failure)=> {
                    assert_ne!(effects,ExecutionContract::NATIVE);
                    assert!(!failure.unconfirmed,"startup rejection submitted no media operation");
                    assert_eq!(media_calls.load(Ordering::SeqCst),0,"unverified media provider was called before startup rejection");
                    assert!(arena.media_leases.lock().unwrap().is_empty());
                    assert_eq!(provider.release_calls.load(Ordering::SeqCst),0);
                    continue;
                },
            };
            assert_eq!(effects,ExecutionContract::NATIVE,"unverified media provider passed startup binding");
            omni_native_runtime::task::block_on(client.require_import()).unwrap();
            *arena.media.lock().unwrap()=Some(Arc::new(MediaProvider {client,project:projection.project.clone()}));
            let mut event=input();event.payload.insert("media".into(),Value::String("omniflow-media://v2/test".into()));
            let failure=omni_native_runtime::task::block_on(arena.inbound_async(event.clone(),indexmap::IndexMap::new(),PythonMode::Inline,None)).unwrap_err();
            assert_eq!(unacquired_input_reason(&failure,&InputIdentity::new(&event)).is_some(),effects==ExecutionContract::NATIVE);
            assert!(failure.into_python().to_string().contains("create response lost"));
            assert_eq!(media_calls.load(Ordering::SeqCst),3,"native media must negotiate Describe/DescribeImport then submit Create");
            assert_eq!(arena.media_leases.lock().unwrap()[&event.request].leases.lock().unwrap().len(),1,"failure classification dropped the original uncertain Create lease");
            assert_eq!(provider.release_calls.load(Ordering::SeqCst),0);
        }
    }
    #[test]
    fn mixed_payload_copy_inbound_native_failure_preserves_delivery_rejection() {
        use omni_native_runtime::service_abi::{ExecutionContract,ExportedService,NativeService,Service,ServiceFuture};
        struct ExhaustedRemoteSource {effects:ExecutionContract,calls:Arc<AtomicUsize>}
        impl Service for ExhaustedRemoteSource {
            fn execution_contract(&self)->ExecutionContract {self.effects}
            fn call(&self,_:Vec<u8>)->ServiceFuture {
                self.calls.fetch_add(1,Ordering::SeqCst);
                Box::pin(async {
                    serde_json::to_vec(&serde_json::json!({
                        "status":"error",
                        "kind":"exhausted",
                        "message":"remote tensor source busy until connect deadline: remote source staging capacity"
                    })).unwrap()
                })
            }
        }
        pyo3::prepare_freethreaded_python();
        for effects in [ExecutionContract::NATIVE,ExecutionContract::UNVERIFIED] {
            let calls=Arc::new(AtomicUsize::new(0));
            let exported=ExportedService::new(Arc::new(ExhaustedRemoteSource {effects,calls:calls.clone()}));
            let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
            let arena=PythonPayloadBoundary::new().inner;
            *arena.native_input.lock().unwrap()=Some(omni_flow_data_flow_v2::sdk::input::InputBridge::new(service));
            let event=input();
            let tensors=Python::with_gil(|py| -> PyResult<Arc<Py<PyAny>>> {
                let types_mod=crate::python_allocation::data_flow_types_module(py)?;
                let alloc_cls=types_mod.getattr("AllocationInfo")?;
                let alloc=alloc_cls.call1((vec![1i64],"int64","cpu"))?;
                alloc.setattr("is_tensor",true)?;
                alloc.setattr("value",py.None())?;
                let dict=PyDict::new(py);
                dict.set_item("tokens",PyList::new(py,[alloc])?)?;
                Ok(Arc::new(dict.into_any().unbind()))
            }).unwrap();
            let failure=omni_native_runtime::task::block_on(
                arena.copy_inbound(&PythonMode::Inline,event.clone(),tensors,indexmap::IndexMap::new(),None),
            ).unwrap_err();
            assert_eq!(calls.load(Ordering::SeqCst),1);
            assert_eq!(
                unacquired_input_reason(&failure,&InputIdentity::new(&event)).is_some(),
                effects==ExecutionContract::NATIVE,
                "mixed-payload copy_inbound must preserve NativeInputRejected for native InputBridge failures"
            );
            assert!(failure.into_python().to_string().contains("remote source staging capacity"));
        }
    }
    #[test]
    fn unacquired_input_is_a_private_phase_and_exact_delivery_proof() {
        pyo3::prepare_freethreaded_python();
        let event=input();let identity=InputIdentity::new(&event);
        let cause=||preload_failure(&event,omni_flow_data_flow_v2::DataFlowError::Quarantined("global IO retained by request owner".into()));
        assert!(unacquired_input_reason(&cause(),&identity).is_some());
        let mut different=input();different.delivery_id="other-delivery".into();
        assert!(unacquired_input_reason(&cause(),&InputIdentity::new(&different)).is_none());
        different=input();different.request=RequestKey::new("preflight","replacement").unwrap();
        assert!(unacquired_input_reason(&cause(),&InputIdentity::new(&different)).is_none());
        different=input();different.target_node="other.interface.run".into();
        assert!(unacquired_input_reason(&cause(),&InputIdentity::new(&different)).is_none());
        // The same MM failure after input acquisition and arbitrary Python
        // failures cannot borrow a preflight proof from their error text.
        let acquired=input_failure(omni_flow_data_flow_v2::DataFlowError::Quarantined("global IO retained by request owner".into()));
        assert!(unacquired_input_reason(&acquired.into(),&identity).is_none());
        assert!(unacquired_input_reason(&PyRuntimeError::new_err("input reader not acquired").into(),&identity).is_none());
        let native=||InboundFailure::NativeInputRejected {identity:identity.clone(),reason:"stale original input source".into()};
        assert_eq!(unacquired_input_reason(&native(),&identity).as_deref(),Some("stale original input source"));
        assert!(unacquired_input_reason(&native(),&InputIdentity::new(&different)).is_none());
        let exposed=native().into_python();
        let flight=Flight {value:Mutex::new(None),python_error:Mutex::new(None),cleanup:AtomicBool::new(true),ready:Condvar::new(),waiters:Mutex::new(vec![])};
        let observed=flight.observe();flight.complete(Err(exposed));
        assert!(matches!(crate::support::task::block_on(observed),Some(Err(Error::Runtime(_)))),"Python exception adaptation cannot reintroduce a native phase proof");
        assert!(unacquired_input_reason(&PyRuntimeError::new_err("stale original input source").into(),&identity).is_none());
        let sdk_exception=cause().into_python();
        let replay=Python::with_gil(|py| {
            let value=sdk_exception.value(py);
            let args=value.getattr("args").unwrap().downcast_into::<pyo3::types::PyTuple>().unwrap();
            PyErr::from_value(value.get_type().call1(args).unwrap())
        });
        assert!(unacquired_input_reason(&replay.into(),&identity).is_none(),
            "a Python rethrow of the observed SDK type and arguments cannot recreate a Rust phase proof");
        assert!(matches!(inbound_error(cause().into_python()),Error::Runtime(_)),"ordinary SDK adaptation cannot grant native ownership proof");
        assert_eq!(inbound_error(preload_failure(&event,omni_flow_data_flow_v2::DataFlowError::Cancelled).into_python()),Error::Settled);
    }
    #[test]
    fn native_cancel_retains_its_type_through_the_shared_input_flight() {
        pyo3::prepare_freethreaded_python();
        let flight=Flight {value:Mutex::new(None),python_error:Mutex::new(None),
            cleanup:AtomicBool::new(true),ready:Condvar::new(),waiters:Mutex::new(vec![])};
        let observer=flight.observe();
        flight.complete(Err(input_failure(omni_flow_data_flow_v2::DataFlowError::Cancelled)));
        assert!(crate::support::task::block_on(observer).unwrap().is_err());
        let cause=Python::with_gil(|py|flight.python_error.lock().unwrap().as_ref().unwrap().clone_ref(py));
        assert_eq!(inbound_error(cause),Error::Settled);
        // Identical text in an ordinary failure is never interpreted as a
        // cancellation, and uncertain physical completion remains an error.
        assert!(matches!(inbound_error(PyRuntimeError::new_err("native input cancelled")),Error::Runtime(_)));
        assert!(matches!(inbound_error(input_failure(omni_flow_data_flow_v2::DataFlowError::Quarantined("IO unconfirmed".into()))),Error::Runtime(_)));
    }
}

#[cfg(test)]
mod native_export_tests {
    use super::*;
    use omni_native_runtime::service_abi::{ExecutionContract,ExportedService,NativeService,Service,ServiceFuture};
    struct Provider {effects:ExecutionContract,calls:Arc<AtomicUsize>}
    impl Service for Provider {
        fn execution_contract(&self)->ExecutionContract {self.effects}
        fn call(&self,_:Vec<u8>)->ServiceFuture {self.calls.fetch_add(1,Ordering::SeqCst);Box::pin(async {b"{}".to_vec()})}
    }
    #[test]
    fn native_input_export_validates_actual_service_before_io_and_releases_failed_borrows() {
        let arena=PythonPayloadBoundary::new().inner;let calls=Arc::new(AtomicUsize::new(0));
        assert!(arena.native_inbound_snapshot().is_err());
        for effects in [ExecutionContract::UNVERIFIED,ExecutionContract::PYTHON_RUNTIME,ExecutionContract::MODEL_COMPUTE] {
            let exported=ExportedService::new(Arc::new(Provider {effects,calls:calls.clone()}));
            let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
            *arena.native_input.lock().unwrap()=Some(omni_flow_data_flow_v2::sdk::input::InputBridge::new(service));
            assert!(arena.native_inbound_snapshot().is_err());
            assert_eq!(arena.native_binding_state.lock().unwrap().native_borrows,0);
        }
        assert_eq!(calls.load(Ordering::SeqCst),0);
        let exported=ExportedService::new(Arc::new(Provider {effects:ExecutionContract::NATIVE,calls:calls.clone()}));
        let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        *arena.native_input.lock().unwrap()=Some(omni_flow_data_flow_v2::sdk::input::InputBridge::new(service));
        let (view,effects)=arena.native_inbound_snapshot().unwrap();assert_eq!(effects,ExecutionContract::NATIVE);
        assert_eq!(arena.native_binding_state.lock().unwrap().native_borrows,1);
        drop(view);assert_eq!(arena.native_binding_state.lock().unwrap().native_borrows,0);
        assert_eq!(calls.load(Ordering::SeqCst),0);
    }
    #[test]
    fn native_inbound_submits_tensor_to_captured_service_and_keeps_failures_out_of_forward() {
        use crate::execution::{engine::{ContextSetup,ControlFlowEngine,EngineOptions},registry::{AsyncEmit,Forward,ForwardFuture,ForwardRegistry},invocation::ForwardInvocation};
        use crate::graph::{compiler::compile_graph,model::{Dependency,Node,StructuredGraph}};
        use crate::runtime::models::ActivationPayload;
        use omni_flow_data_flow_v2::sdk::input::InputRequest;
        struct Input {seen:Arc<Mutex<Vec<InputRequest>>>,fail:bool}
        impl Service for Input {
            fn execution_contract(&self)->ExecutionContract {ExecutionContract::NATIVE}
            fn call(&self,bytes:Vec<u8>)->ServiceFuture {
                let input:InputRequest=serde_json::from_slice(&bytes).unwrap();
                let field=input.parameters.keys().next().unwrap().clone();
                self.seen.lock().unwrap().push(input);
                let reply=if self.fail {serde_json::json!({"status":"error","kind":"quarantined","message":"input IO retained by original owner"})}
                else {serde_json::json!({"status":"ok","data":{(field):[{"shape":[1],"dtype":"int64","device":"cpu","is_tensor":true,"value":[41]}]}})};
                Box::pin(async move {serde_json::to_vec(&reply).unwrap()})
            }
        }
        struct Consume(Arc<AtomicUsize>);
        impl Forward for Consume {
            fn execution_contract(&self)->ExecutionContract {ExecutionContract::NATIVE}
            fn nonblocking_start(&self)->bool {true}
            fn start(&self,input:ActivationPayload,_:&ForwardInvocation,emit:&mut(dyn FnMut(Fields)->Result<()>+Send),_:AsyncEmit)->Result<ForwardFuture> {
                self.0.fetch_add(1,Ordering::SeqCst);
                let fields=input.flat();let tensor=&fields["input"][0];
                assert_eq!(tensor[ADAPTER],"omni.allocation-info/v1","forward received unprepared wire input");
                assert_eq!(tensor["value"]["value"],serde_json::json!([41]));
                // A sink must acquire a request-owned input before upstream DATA
                // acknowledgement allows the original producer to release.
                emit([("answer".into(),serde_json::json!([{ADAPTER:"omni.tensor-meta/v1","value":{
                    "shape":[1],"dtype":"int64","device":"cpu","is_tensor":true,
                    "source":{"name":"physical-producer-output"}}}]))].into_iter().collect())?;
                Ok(Box::pin(async {Ok(())}))
            }
        }
        for fail in [false,true] {
            let mut graph=StructuredGraph::default();
            let mut root=Node::graph_call("entry","run",vec![vec![Dependency::external("input")]]);
            root.wait_outputs_or=vec![vec![Dependency::new("worker.interface.consume","answer","answer")]];
            graph.add_graph_call(root);
            let mut dependency=Dependency::new("entry.graph_call.run","input","input");dependency.device="cpu".into();
            graph.add_interface(Node::interface("worker","consume",vec![vec![dependency]]));
            let plan=Arc::new(compile_graph(&graph).unwrap());
            let seen=Arc::new(Mutex::new(Vec::new()));let forwards=Arc::new(AtomicUsize::new(0));
            let exported=ExportedService::new(Arc::new(Input {seen:seen.clone(),fail}));
            let service=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
            let arena=PythonPayloadBoundary::new().inner;
            *arena.native_input.lock().unwrap()=Some(omni_flow_data_flow_v2::sdk::input::InputBridge::new(service));
            let registry=ForwardRegistry::new();registry.register("worker.interface.consume",Arc::new(Consume(forwards.clone()))).unwrap();
            let engine=ControlFlowEngine::new(plan,registry,EngineOptions::default(),None).unwrap();
            let uncertain=Arc::new(AtomicUsize::new(0));let observed=uncertain.clone();
            let initialize:crate::execution::engine::ContextInitializer=Arc::new(move |context| {
                let observed=observed.clone();context.register_resource_uncertain(Arc::new(move |_| {observed.fetch_add(1,Ordering::SeqCst);Ok(())}))
            });
            let exported_initializer=initialize.clone();
            engine.set_native_context_initializer_with_export(initialize,ExecutionContract::NATIVE,
                Arc::new(move ||Ok((exported_initializer.clone(),ExecutionContract::NATIVE)))).unwrap();
            let source=arena.clone();
            engine.set_async_inbound_materializer_with_export(Arc::new(|_,_,_|Box::pin(async {Err(Error::Runtime("ordinary input callback must not run".into()))})),
                Arc::new(move ||source.native_inbound_snapshot())).unwrap();
            let view=engine.native_execution_snapshot().unwrap();
            let request=RequestKey::new("native-input",if fail {"failed"}else{"prepared"}).unwrap();
            let scope=arena.native_scope(&request).unwrap();
            let fields=[("input".into(),serde_json::json!([{ADAPTER:"omni.tensor-meta/v1","value":{"shape":[1],"dtype":"int64","device":"cpu","value":[7]}}]))].into_iter().collect();
            let handle=engine.start_graph_call_with_setup(request.clone(),"run",vec![fields],Fields::new(),true,
                ContextSetup {retain_results:false,skip_async_initializer:false,execution_transport:None,native_execution:Some(view),callback:None}).unwrap();
            let frames=crate::support::task::block_on(handle.drain()).unwrap();
            let seen=seen.lock().unwrap();assert_eq!(seen.len(),if fail {1}else{2},"sink acknowledged an unowned source or input prepare was replayed");
            assert_eq!(seen[0].request,request.gc_id());assert_eq!(seen[0].session.as_deref(),Some(request.session_id()));
            assert_eq!(seen[0].targets,[("input".into(),"cpu".into())].into_iter().collect());
            assert_eq!(seen[0].parameters["input"][0].allocation.value,serde_json::json!([7]));
            assert_eq!(forwards.load(Ordering::SeqCst),usize::from(!fail));
            assert_eq!(uncertain.load(Ordering::SeqCst),0,"input failure invented an acquired graph reader; MM still owns its independent physical fence");
            if fail {assert!(frames.iter().any(|frame|frame.kind==crate::protocol::ResultKind::Error),"{frames:?}");}
            else {
                assert!(seen[1].parameters["answer"][0].allocation.source.is_some());
                for frame in &frames {crate::protocol::native_wire::event(&Event::ResultEnvelope(frame.clone())).unwrap();}
                assert!(frames.iter().any(|frame|frame.data.get("answer").is_some_and(|value|
                    value[0][ADAPTER]=="omni.tensor-meta/v1" && value[0]["value"]["value"]==serde_json::json!([41]))),"{frames:?}");
            }
            drop(seen);drop(scope);crate::support::task::block_on(engine.close()).unwrap();
            assert_eq!(engine.context_count(),0);
        }
    }
    #[test]
    fn native_input_export_cannot_observe_partially_rebound_media_configuration() {
        let arena=PythonPayloadBoundary::new().inner;
        arena.native_inline_only.store(true,Ordering::Release);
        let mut transaction=arena.reserve_native_media_rebind(None).unwrap();
        assert!(arena.native_inbound_snapshot().is_err());
        assert_eq!(arena.native_binding_state.lock().unwrap().native_borrows,0);
        transaction.commit();
        assert!(arena.native_inbound_snapshot().is_err(),"snapshot observed a transaction before its lifecycle revision committed");
        drop(transaction);
        let (view,effects)=arena.native_inbound_snapshot().unwrap();assert_eq!(effects,ExecutionContract::NATIVE);
        drop(view);
    }
}

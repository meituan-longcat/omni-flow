//! Opaque Python values and business callbacks around the native batch actor.
//! Admission, cancellation, collection and physical input lifetime stay native.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::python_roles::PythonRequestKey;
#[path="python_batch_scope.rs"]
mod callback_scope;
pub(crate) use callback_scope::BatchCloseGuard;
use crate::support::batching::{
    BatchBackend, BatchError, BatchInput, BatchReservation, BatchResult, BatchFuture, BatchOutput, DynamicBatchingManager,
    NoBatchingManager,
};
use indexmap::IndexMap;
use futures_util::FutureExt as _;
use omni_flow_data_flow_v2::sdk::{bridge::{ClientBridge,RequestBinding},graph_output::{self,GroupOutputReply}};
use omni_native_runtime::{bindings::{dispatch::DispatchSender,business::PinnedWorker},service_abi::NativeService};
use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};
use crate::python_execution::request_initialization::NativeCleanup;
use crate::roles::resources::{RequestResourceCoordinator, RequestResourceHold};
use omni_native_runtime::bindings::{errors::PhysicalFailureTypes, async_loop::{NativeBusinessReceipt,BusinessJoinFailure}};
use pyo3::{
    exceptions::{PyRuntimeError, PyStopIteration, PyValueError},
    prelude::*,
    types::{PyDict, PyInt, PyList, PyTuple},
    PyTraverseError, PyVisit,
};
use serde_json::{Map, Value};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
};

struct NativeBatchInput {
    request: crate::protocol::RequestKey,
    user_meta: crate::runtime::models::Fields,
    config: crate::runtime::models::Fields,
    fields: crate::runtime::models::Fields,
}

struct Entry {
    inputs: Mutex<Option<(Py<PyAny>, Py<PyAny>)>>,
    native_inputs: Mutex<Option<NativeBatchInput>>,
    physical_unknown: AtomicBool,
    failure_types: Arc<PhysicalFailureTypes>,
    retained_hold: Mutex<Option<RequestResourceHold>>,
    retained_resources: Option<Arc<BatchResources>>,
    retained_receipt: Mutex<Option<Arc<NativeBusinessReceipt>>>,
    numerical_owners: Mutex<Vec<Py<PyAny>>>,
    outputs: Mutex<HashMap<u64, Py<PyAny>>>,
    native_outputs: Mutex<HashMap<u64, Value>>,
    native_result: bool,
    direct_json: bool,
    native_failure:Mutex<Option<String>>,
    serial: AtomicU64,
    exception: Mutex<Option<PyErr>>,
    release_exception: Mutex<Option<PyErr>>,
    observation_links: Option<Py<PyAny>>,
}
impl Entry {
    fn take_direct_json(&self, value: Value) -> PyResult<Map<String, Value>> {
        let fields = value
            .as_object()
            .ok_or_else(|| PyRuntimeError::new_err("native batch result requires fields"))?;
        let mut outputs = self.native_outputs.lock().unwrap();
        let mut out = Map::with_capacity(fields.len());
        for (name, val) in fields {
            let resolved = match val {
                Value::Number(n) => {
                    let id = n
                        .as_u64()
                        .ok_or_else(|| PyRuntimeError::new_err("invalid direct batch reference"))?;
                    outputs
                        .remove(&id)
                        .ok_or_else(|| PyRuntimeError::new_err("direct batch output missing"))?
                }
                Value::Array(items) => {
                    let mut arr = Vec::with_capacity(items.len());
                    for item in items {
                        let id = item
                            .as_u64()
                            .ok_or_else(|| PyRuntimeError::new_err("invalid direct batch reference"))?;
                        arr.push(
                            outputs
                                .remove(&id)
                                .ok_or_else(|| PyRuntimeError::new_err("direct batch output missing"))?,
                        );
                    }
                    Value::Array(arr)
                }
                other => other.clone(),
            };
            out.insert(name.clone(), resolved);
        }
        Ok(out)
    }
    fn remember(&self, value: &Bound<'_, PyAny>) -> Value {
        let identity = self.serial.fetch_add(1, Ordering::Relaxed);
        self.outputs
            .lock()
            .unwrap()
            .insert(identity, value.clone().unbind());
        identity.into()
    }
    fn result(&self, value: &Bound<'_, PyAny>) -> PyResult<Value> {
        if value.is_none() {
            return Ok(Value::Null);
        }
        if self.direct_json {
            if let Ok(fields) = value.downcast::<PyDict>() {
                let mut map = Map::with_capacity(fields.len());
                for (name, val) in fields.iter() {
                    let name: String = name.extract()?;
                    let converted = crate::python_protocol::from_python(&val)?;
                    map.insert(name, converted);
                }
                return Ok(self.remember_native(map));
            }
            return Err(PyRuntimeError::new_err("native dynamic batch callback must return a dict per dispatch"));
        }
        if let Ok(fields) = value.downcast::<PyDict>() {
            let mut encoded = Map::new();
            for (name, value) in fields.iter() {
                let Ok(name) = name.extract::<String>() else {
                    return Ok(self.remember(fields.as_any()));
                };
                encoded.insert(name, self.remember(&value));
            }
            Ok(Value::Object(encoded))
        } else {
            Ok(self.remember(value))
        }
    }
    fn remember_native(&self, fields:Map<String,Value>)->Value {
        let mut outputs=self.native_outputs.lock().unwrap();
        Value::Object(fields.into_iter().map(|(name,value)|{
            let identity=self.serial.fetch_add(1,Ordering::Relaxed);
            outputs.insert(identity,value);(name,identity.into())
        }).collect())
    }
    fn native_fields(&self,value:Value)->PyResult<Map<String,Value>> {
        let fields=value.as_object().ok_or_else(||PyRuntimeError::new_err("native batch result requires fields"))?;
        let outputs=self.native_outputs.lock().unwrap();
        fields.iter().map(|(name,value)|{
            // The original coordinator gathers multi-frame fields in order.
            // Each opaque identity denotes a complete allocation list; merge
            // those lists natively without constructing Python DTOs.
            let identities=if let Value::Array(values)=value{values.clone()}else{vec![value.clone()]};
            let mut items=Vec::new();
            for value in identities {
                let identity=value.as_u64().ok_or_else(||PyRuntimeError::new_err("invalid native output reference"))?;
                let value=outputs.get(&identity).and_then(Value::as_array)
                    .ok_or_else(||PyRuntimeError::new_err("native batch output is outside its lifetime"))?;
                items.extend(value.iter().cloned());
            }
            Ok((name.clone(),Value::Array(items)))
        }).collect()
    }
    fn decode(&self, py: Python<'_>, value: Value) -> PyResult<Py<PyAny>> {
        if self.native_result {
            let fields=self.native_fields(value)?;
            return Ok(pyo3::types::PyCapsule::new_with_destructor(py,
                omni_native_runtime::service_abi::ExportedService::new(Arc::new(graph_output::CompletedOutput(fields))),
                Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
                |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))?.into_any().unbind());
        }
        match value {
            Value::Number(identity) => self
                .outputs
                .lock()
                .unwrap()
                .get(
                    &identity
                        .as_u64()
                        .ok_or_else(|| PyRuntimeError::new_err("invalid batch object reference"))?,
                )
                .map(|value| value.clone_ref(py))
                .ok_or_else(|| PyRuntimeError::new_err("batch output is outside its lifetime")),
            Value::Object(fields) => {
                let result = PyDict::new(py);
                for (name, value) in fields {
                    result.set_item(name, self.decode(py, value)?)?;
                }
                Ok(result.into_any().unbind())
            }
            Value::Array(values) => {
                let decoded = values
                    .into_iter()
                    .map(|value| self.decode(py, value))
                    .collect::<PyResult<Vec<_>>>()?;
                Ok(PyList::new(py, decoded)?.into_any().unbind())
            }
            Value::Null => Ok(py.None()),
            _ => Err(PyRuntimeError::new_err("invalid native batch result")),
        }
    }
    fn failed(&self, py: Python<'_>, error: &PyErr) {
        let unknown=self.failure_types.unconfirmed(py,error).unwrap_or(true);
        let was_unknown=self.physical_unknown.fetch_or(unknown,Ordering::AcqRel);
        let mut stored=self.exception.lock().unwrap();
        // Keep the first unconfirmed error and its original traceback/owners.
        // Later ordinary iterator-close errors cannot replace its fence state.
        if !was_unknown {*stored=Some(error.clone_ref(py));}
    }
    fn unknown(&self,py:Python<'_>,message:&str,cause:Option<PyErr>) {
        let error=self.failure_types.unknown_error(py,message,cause);
        self.physical_unknown.store(true,Ordering::Release);
        let mut stored=self.exception.lock().unwrap();
        if stored.is_none() || !stored.as_ref().is_some_and(|old|self.failure_types.unconfirmed(py,old).unwrap_or(true)) {
            *stored=Some(error);
        }
    }
    fn unknown_exception(&self,py:Python<'_>,message:&str)->PyErr {
        self.failure_types.unknown_error(py,message,self.exception.lock().unwrap().as_ref().map(|error|error.clone_ref(py)))
    }
}
impl Drop for Entry {
    fn drop(&mut self) {
        if self.physical_unknown.load(Ordering::Acquire) {
            // No numerical completion proof exists. Releasing even just the
            // last Python reference could free CUDA/media storage still in use.
            // Retain the original owner's objects, as QueuedCompute does for
            // Unknown; a provider/MM cleanup is not a numerical fence.
            std::mem::forget(self.inputs.get_mut().unwrap().take());
            std::mem::forget(std::mem::take(self.outputs.get_mut().unwrap()));
            std::mem::forget(self.exception.get_mut().unwrap().take());
            std::mem::forget(self.release_exception.get_mut().unwrap().take());
            std::mem::forget(self.retained_hold.get_mut().unwrap().take());
            std::mem::forget(self.retained_resources.take());
            std::mem::forget(self.retained_receipt.get_mut().unwrap().take());
            std::mem::forget(std::mem::take(self.numerical_owners.get_mut().unwrap()));
            std::mem::forget(self.observation_links.take());
        }
    }

}
/// Retained interfaces to the original request/provider owners. This contains
/// no request index, resource ledger, executor or lifecycle state authority.
struct BatchResources {
    requests:RequestBinding,
    cleanup:NativeCleanup,
    capture:Py<PyAny>,
    failure_types:Arc<PhysicalFailureTypes>,
    coordinator:RequestResourceCoordinator,
    dispatcher:DispatchSender,
    interface:String,
    unconfirmed:Mutex<HashMap<String,String>>,
}
impl BatchResources {
    fn bind(py:Python<'_>,binding:&Bound<'_,PyTuple>)->PyResult<Self> {
        if binding.len()!=7 {return Err(PyValueError::new_err("invalid native batch resource binding"));}
        let client=ClientBridge::new(omni_native_runtime::bindings::service_abi::import_capsule(binding.get_item(0)?.downcast()?)?);
        client.require_native_framework("dynamic batch admission",false).map_err(PyValueError::new_err)?;
        let requests=py.without_gil(||omni_native_runtime::task::block_on(client.request_binding()))
            .map_err(|e|PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {requests,cleanup:NativeCleanup::from_binding(&binding.get_item(1)?)?,
            capture:binding.get_item(2)?.unbind(),
            failure_types:Arc::new(PhysicalFailureTypes::bind(py,&binding.get_item(3)?)?),
            coordinator:binding.get_item(4)?.extract::<PyRef<'_,crate::python_resources::PythonRequestResourceCoordinator>>()?.manager.clone(),
            dispatcher:binding.get_item(5)?.extract::<PyRef<'_,omni_native_runtime::bindings::dispatch::NativeDispatchPort>>()?.sender()?,
            interface:binding.get_item(6)?.extract()?,unconfirmed:Mutex::new(HashMap::new())})
    }
    async fn drain_unconfirmed(&self)->crate::Result<()> {
        // These are retry receipts in the original batch owner, not another
        // resource ledger. Only the original MM/provider can confirm release.
        let names=self.unconfirmed.lock().unwrap().keys().cloned().collect::<Vec<_>>();
        let results=omni_native_runtime::task::collect_bounded(names.into_iter().map(|name|async move {
            let result=self.cleanup.call_named(name.clone(),None,"finish_request",true,self.dispatcher.clone()).await;
            if result.is_ok(){self.unconfirmed.lock().unwrap().remove(&name);}
            result
        }),std::num::NonZeroUsize::new(16).unwrap()).await;
        let errors=results.into_iter().filter_map(|result|result.err()).map(|error|error.to_string()).collect::<Vec<_>>();
        if errors.is_empty(){Ok(())}else{Err(crate::Error::Runtime(format!("batch resource drain unconfirmed: {}",errors.join("; "))))}
    }
    fn quarantine(&self,members:&IndexMap<String,crate::protocol::RequestKey>,reason:&str) {
        for request in members.values(){self.coordinator.quarantine(request,reason.to_owned());}
    }
}
struct Boundary {
    callback: Mutex<Option<Py<PyAny>>>,
    interface_name: String,
    failure_types:Arc<PhysicalFailureTypes>,
    resources:Option<Arc<BatchResources>>,
    progress:Option<omni_native_runtime::bindings::async_loop::NativeProgress>,
    active_emitters: Mutex<HashMap<u64, Py<PythonBatchEmitter>>>,
    entries: Mutex<HashMap<u64, Arc<Entry>>>,
    serial: AtomicU64,
}
struct ActiveBatch<'a> {
    boundary: &'a Boundary,
    identity: Arc<u64>,
}
impl Drop for ActiveBatch<'_> {
    fn drop(&mut self) {
        let emitter = self
            .boundary
            .active_emitters
            .lock()
            .unwrap()
            .remove(self.identity.as_ref());
        drop(emitter);
    }
}
enum Frame {
    Yield(Value),
    Publication(Arc<NativeService>),
    Acknowledged(Box<Frame>,omni_native_runtime::promise::Resolver<BatchResult<()>>),
    Iterator(Py<PyAny>),
    Done,
    Failed(String),
}
#[pyclass(name = "BatchEmitter", module = "omni_flow.control_flow._native")]
struct PythonBatchEmitter {
    sender: UnboundedSender<Frame>,
    entries: IndexMap<String, Arc<Entry>>,
    terminal: AtomicBool,
    resources:Option<Arc<BatchResources>>,
    batch_name:Option<String>,
    targets:Option<Py<PyDict>>,
}
impl PythonBatchEmitter {
    fn frame(&self, value: &Bound<'_, PyAny>) -> PyResult<Frame> {
        let Ok(frame) = value.downcast::<PyDict>() else {
            return Ok(Frame::Yield(Value::Null));
        };
        if let Some(resources)=&self.resources {
            // This bound PyO3 operation only captures model Tensor metadata and
            // PyObject owners. It performs no Python resource orchestration.
            let targets = self.targets.as_ref().expect("batch targets bound with resources");
            let publication=resources.capture.bind(value.py()).call1((frame,self.batch_name.as_deref(),targets.bind(value.py())))?;
            return omni_native_runtime::bindings::service_abi::import_capsule(publication.downcast()?).map(Frame::Publication);
        }
        let mut encoded = Map::new();
        for (dispatch, value) in frame.iter() {
            let Ok(dispatch) = dispatch.extract::<String>() else {
                continue;
            };
            if let Some(entry) = self.entries.get(&dispatch) {
                encoded.insert(dispatch, entry.result(&value)?);
            }
        }
        Ok(Frame::Yield(Value::Object(encoded)))
    }
}
#[pymethods]
impl PythonBatchEmitter {
    fn emit(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.terminal.load(Ordering::Acquire) {
            return Err(PyRuntimeError::new_err("batch emitter is closed"));
        }
        if self.resources.is_some(){return Err(pyo3::exceptions::PyTypeError::new_err("native output publication requires await emit_async"));}
        self.sender
            .send(self.frame(value)?)
            .map_err(|_| PyRuntimeError::new_err("native batch stopped"))
    }
    fn emit_async(&self,py:Python<'_>,value:&Bound<'_,PyAny>,event_loop:Py<PyAny>,
        port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        if self.terminal.load(Ordering::Acquire){return Err(PyRuntimeError::new_err("batch emitter is closed"));}
        let frame=self.frame(value)?;
        let (complete,ack)=omni_native_runtime::promise::promise();
        self.sender.send(Frame::Acknowledged(Box::new(frame),complete))
            .map_err(|_|PyRuntimeError::new_err("native batch stopped"))?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move{ack.await.unwrap_or_else(||Err(BatchError::Backend("batch publication ACK stopped".into())))},
            |(),py|Ok(py.None()),|error:BatchError|PyRuntimeError::new_err(error.to_string()),||Ok(()))
    }
    fn transfer_iterator(&self, iterator: Py<PyAny>) -> PyResult<()> {
        if self.terminal.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err("batch emitter is closed"));
        }
        self.sender
            .send(Frame::Iterator(iterator))
            .map_err(|_| PyRuntimeError::new_err("native batch stopped"))
    }
    fn finish(&self) -> PyResult<()> {
        if !self.terminal.swap(true, Ordering::AcqRel) {
            self.sender
                .send(Frame::Done)
                .map_err(|_| PyRuntimeError::new_err("native batch stopped"))?;
        }
        Ok(())
    }
    fn fail(&self, py: Python<'_>, exception: &Bound<'_, PyAny>) -> PyResult<()> {
        if !self.terminal.swap(true, Ordering::AcqRel) {
            let error = PyErr::from_value(exception.clone());
            for entry in self.entries.values() {
                entry.failed(py, &error);
            }
            self.sender
                .send(Frame::Failed(error.to_string()))
                .map_err(|_| PyRuntimeError::new_err("native batch stopped"))?;
        }
        Ok(())
    }
}
impl BatchBackend for Boundary {
    fn is_async(&self) -> bool { true }
    fn execute_owned(self:Arc<Self>,batch:IndexMap<String,BatchInput>,emit:BatchOutput)->Option<BatchFuture> {
        Some(Box::pin(async move {self.execute_async(batch,emit).await}))
    }
    fn execute(&self,_batch:IndexMap<String,BatchInput>,_emit:&mut dyn FnMut(Value)->BatchResult<()>)->BatchResult<()> {
        Err(BatchError::Backend("Python numerical batching requires the native owned async execution contract".into()))
    }
}
async fn numerical<T,F>(worker:&PinnedWorker,entries:&IndexMap<String,Arc<Entry>>,callback:F)->BatchResult<T>
where T:Send+'static,F:for<'py> FnOnce(Python<'py>)->PyResult<T>+Send+'static {
    let accepted=worker.call(callback).map_err(|error|BatchError::Backend(error.to_string()))?;
    match accepted.await {
        Some(Ok(value))=>Ok(value),
        Some(Err(error))=>{
            omni_native_runtime::bindings::python::with_python(|py|for entry in entries.values(){entry.failed(py,&error);});
            Err(BatchError::Backend(error.to_string()))
        },
        None=>{
            let message="numerical batch worker stopped before physical return";
            omni_native_runtime::bindings::python::with_python(|py|for entry in entries.values(){entry.unknown(py,message,None);});
            Err(BatchError::Backend(message.into()))
        },
    }
}

impl Boundary {
    async fn execute_async(self:Arc<Self>,batch:IndexMap<String,BatchInput>,emit:BatchOutput)->BatchResult<()> {
        let members=batch.iter().map(|(dispatch,input)|(dispatch.clone(),input.request_key.clone())).collect::<IndexMap<_,_>>();
        let entries={
            let state=self.entries.lock().unwrap();
            batch.iter().map(|(dispatch,input)|{
                let identity=input.input_params.as_u64().ok_or_else(||BatchError::Backend("invalid native batch input identity".into()))?;
                let entry=state.get(&identity).cloned().ok_or_else(||BatchError::Backend("batch input is outside its physical lifetime".into()))?;
                Ok((dispatch.clone(),entry))
            }).collect::<BatchResult<IndexMap<_,_>>>()?
        };
        let worker=PinnedWorker::new().map_err(|error|BatchError::Backend(error.to_string()))?;
        let scope = if crate::observability::config::is_enabled() {
            let observed_entries=entries.clone();let interface=self.interface_name.clone();
            numerical(&worker,&entries,move|py|{
                let observation=py.import("omni_flow.control_flow.sdk.compute_observability")?;
                if !observation.call_method0("enabled")?.is_truthy()?{return Ok(None);}
                let groups=observed_entries.values().filter_map(|entry|entry.observation_links.as_ref().map(|links|links.clone_ref(py))).collect::<Vec<_>>();
                let merged=observation.call_method1("merge",(PyList::new(py,groups)?,))?;
                let scope=observation.call_method1("scope",(merged,format!("dynamic_batch/{interface}")))?;
                scope.call_method0("__enter__")?;Ok(Some(scope.unbind()))
            }).await?
        } else {
            None
        };
        let result=self.execute_batch(&worker,&entries,&members,&emit).await;
        let closed=if let Some(scope)=scope{numerical(&worker,&entries,move|py|{
            scope.bind(py).call_method1("__exit__",(py.None(),py.None(),py.None()))?;Ok(())
        }).await}else{Ok(())};
        match (result,closed){
            (Ok(()),result)=>result,(Err(error),Ok(()))=>Err(error),
            (Err(error),Err(closed))=>Err(BatchError::Backend(format!("{error}; numerical context close: {closed}"))),
        }
    }
    async fn execute_batch(
        self:&Arc<Self>,worker:&PinnedWorker,entries:&IndexMap<String,Arc<Entry>>,members:&IndexMap<String,crate::protocol::RequestKey>,
        emit:&BatchOutput,
    )->BatchResult<()> {
        let Some(resources)=&self.resources else{return self.run_batch(worker,entries,members,None,&mut false,emit).await};
        let context=crate::roles::service::batch_resource_context(&resources.interface,members)
            .map_err(|e|BatchError::Backend(e.to_string()))?;
        // Admission and resource IO suspend this original batch Future. No
        // numerical worker is reserved while the MM/provider is pending.
        let began=resources.requests.begin(&context.batch_rid,None).await;
        let mut handoff_failed=false;
        let result=match began {
            Ok(_scope)=>match omni_native_runtime::task::catch_unwind(
                self.run_batch(worker,entries,members,Some(&context.batch_rid),&mut handoff_failed,emit)).await {
                    Ok(result)=>result,Err(_)=>{
                        handoff_failed=true;
                        omni_native_runtime::bindings::python::with_python(|py|for entry in entries.values(){entry.unknown(py,"native batch resource stage panicked",None);});
                        Err(BatchError::Backend("native batch resource stage panicked".into()))
                    },
                },
            Err(error)=>Err(BatchError::Backend(error.to_string())),
        };
        handoff_failed |= entries.values().any(|entry|entry.physical_unknown.load(Ordering::Acquire));
        if handoff_failed {
            let reason=format!("batch output handoff unconfirmed: {}: {}",context.batch_rid,
                result.as_ref().err().map(ToString::to_string).unwrap_or_else(||"unknown physical outcome".into()));
            resources.quarantine(members,&reason);
            resources.unconfirmed.lock().unwrap().insert(context.batch_rid,reason.clone());
            for entry in entries.values(){*entry.native_failure.lock().unwrap()=Some(reason.clone());}
            // Preserve the original provider's request and uncertain grants.
            // A failed publication is not a successful physical-drain receipt.
            return result;
        }
        let cleanup=resources.cleanup.call_named(
            context.batch_rid.clone(),None,"finish_request",result.is_err(),resources.dispatcher.clone()).await
            .map_err(|e|BatchError::Release(e.to_string()));
        if let Err(error)=&cleanup{
            let reason=match &result{Ok(())=>error.to_string(),Err(first)=>format!("{first}; {error}")};
            resources.quarantine(members,&reason);
            resources.unconfirmed.lock().unwrap().insert(context.batch_rid,reason.clone());
            for entry in entries.values(){*entry.native_failure.lock().unwrap()=Some(reason.clone());}
        }
        match (result,cleanup){
            (Ok(()),result)=>result,(Err(error),Ok(()))=>Err(error),
            (Err(error),Err(cleanup))=>Err(BatchError::Backend(format!("{error}; {cleanup}"))),
        }
    }
    async fn emit_frame(&self,frame:Frame,entries:&IndexMap<String,Arc<Entry>>,handoff_failed:&mut bool,
        emit:&BatchOutput,deliver:bool)->BatchResult<()> {
        match frame {
            Frame::Yield(value)=>if deliver{emit(value)}else{Ok(())},
            Frame::Publication(service)=>{
                let result=async {
                    let reply=service.call(graph_output::GROUP_OUTPUT_PROTOCOL).await
                        .ok_or_else(||BatchError::Backend("group publication service stopped".into()))?
                        .map_err(BatchError::Backend)?;
                    match serde_json::from_slice::<GroupOutputReply>(&reply).map_err(|e|BatchError::Backend(e.to_string()))? {
                        GroupOutputReply::Ok {groups}=>Ok(groups),
                        GroupOutputReply::Error {message}=>Err(BatchError::Backend(message)),
                    }
                }.await;
                let groups=match result {Ok(groups)=>groups,Err(error)=>{*handoff_failed=true;return Err(error)}};
                let mut output=Map::new();
                for (dispatch,fields) in groups {
                    let Some(entry)=entries.get(&dispatch) else{*handoff_failed=true;return Err(BatchError::Backend("unknown batch output dispatch".into()))};
                    let Value::Object(fields)=fields else{*handoff_failed=true;return Err(BatchError::Backend("batch output requires fields".into()))};
                    output.insert(dispatch,entry.remember_native(fields));
                }
                if deliver{emit(Value::Object(output))}else{Ok(())}
            },
            _=>Err(BatchError::Backend("invalid batch publication frame".into())),
        }
    }
    async fn run_batch(
        self:&Arc<Self>,worker:&PinnedWorker,
        entries: &IndexMap<String, Arc<Entry>>,
        members:&IndexMap<String,crate::protocol::RequestKey>,
        batch_name:Option<&str>,handoff_failed:&mut bool,
        emit: &BatchOutput,
    ) -> BatchResult<()> {
        let active = ActiveBatch {
            boundary: self,
            identity: Arc::new(self.serial.fetch_add(1, Ordering::Relaxed)),
        };
        let (sender, mut receiver) = unbounded_channel::<Frame>();
        let boundary=self.clone();let entries_for_call=(*entries).clone();let members=(*members).clone();let batch_name=batch_name.map(str::to_owned);
        let identity=*active.identity;
        let callback_scope=callback_scope::BatchCallbackScope::new(self.clone(),active.identity.clone());
        let initial_scope=callback_scope.clone();
        let (emitter, _scheduled, scheduled_receipt) =numerical(worker,entries,move |py| -> PyResult<(Arc<Py<PythonBatchEmitter>>,Py<PyAny>,Option<PyResult<Option<Arc<NativeBusinessReceipt>>>>)> {
                let callback = boundary
                    .callback
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|callback| callback.clone_ref(py))
                    .ok_or_else(|| PyRuntimeError::new_err("batch manager closed"))?;
                let input = PyDict::new(py);
                for (dispatch, entry) in &entries_for_call {
                    let values = if let Some((meta, params)) = entry
                        .inputs
                        .lock()
                        .unwrap()
                        .as_ref()
                    {
                        (meta.clone_ref(py), params.clone_ref(py))
                    } else if let Some(native) = entry.native_inputs.lock().unwrap().take() {
                        let dp_room: i64 = native
                            .user_meta
                            .get("dp_room")
                            .and_then(|v| v.as_i64())
                            .unwrap_or(0);
                        let req_meta = match native.user_meta.get("_request_meta") {
                            Some(Value::Object(m)) => crate::python_protocol::to_python(py, &Value::Object(m.clone()))?,
                            _ => PyDict::new(py).into_any().unbind(),
                        };
                        let filtered = PyDict::new(py);
                        for (k, v) in &native.user_meta {
                            if k != "_request_meta" && k != "dp_room" {
                                filtered.set_item(k, crate::python_protocol::to_python(py, v)?)?;
                            }
                        }
                        let cfg = crate::python_protocol::to_python(py, &Value::Object(native.config))?;
                        let meta = Py::new(
                            py,
                            crate::python_roles::business_values::PythonRequestMeta {
                                values: vec![
                                    native.request.session_id().into_pyobject(py)?.into_any().unbind(),
                                    dp_room.into_pyobject(py)?.into_any().unbind(),
                                    req_meta,
                                    filtered.into_any().unbind(),
                                    native.request.gc_id().into_pyobject(py)?.into_any().unbind(),
                                    cfg,
                                ],
                            },
                        )?
                        .into_any();
                        let params = crate::python_protocol::to_python(py, &Value::Object(native.fields))?;
                        (meta, params)
                    } else {
                        return Err(PyRuntimeError::new_err("batch inputs already released"));
                    };
                    input.set_item(dispatch, values)?;
                }
                let emitter = Py::new(
                    py,
                    PythonBatchEmitter {
                        sender,
                        entries: entries_for_call.clone(),
                        terminal: AtomicBool::new(false),
                        resources:boundary.resources.clone(),batch_name:batch_name.clone(),
                        targets: if boundary.resources.is_some() {
                            let targets=PyDict::new(py);
                            for (dispatch,request) in &members {
                                targets.set_item(dispatch,(request.session_id(),request.gc_id()))?;
                            }
                            Some(targets.unbind())
                        } else {
                            None
                        },
                    },
                )?;
                boundary.active_emitters
                    .lock()
                    .unwrap()
                    .insert(identity, emitter.clone_ref(py));
                let called=initial_scope.call(py,|| {
                    if boundary.resources.is_some(){callback.bind(py).call1((input,emitter.clone_ref(py),batch_name.as_deref()))}
                    else{callback.bind(py).call1((input,emitter.clone_ref(py)))}
                });
                let scheduled = match called {
                    Ok(value) => value.unbind(),
                    Err(error) => {
                        for entry in entries_for_call.values() {
                            entry.failed(py, &error);
                        }
                        return Err(error);
                    }
                };
                for entry in entries_for_call.values() {
                    entry.numerical_owners.lock().unwrap().push(scheduled.clone_ref(py));
                }
                let receipt = boundary.progress.as_ref().map(|progress| {
                    if scheduled.bind(py).is_none() {
                        Ok(None)
                    } else {
                        progress.retain_business(py, scheduled.bind(py)).map(|r| Some(Arc::new(r)))
                    }
                });
                Ok((Arc::new(emitter), scheduled, receipt))
            }).await?;
        let mut failure:Option<BatchError>=None;
        let outcome=async { loop {
            match receiver.recv().await {
                Some(frame @ (Frame::Yield(_)|Frame::Publication(_))) => {
                    // An async numerical producer may already have accepted
                    // more frames. Drain every accepted publication and its
                    // terminal callback before returning an earlier failure.
                    let deliver=failure.is_none();
                    if let Err(error)=self.emit_frame(frame,entries,handoff_failed,emit,deliver).await {failure=Some(match failure.take(){Some(first)=>BatchError::Backend(format!("{first}; {error}")),None=>error});}
                },
                Some(Frame::Acknowledged(frame,complete))=>{
                    let result=self.emit_frame(*frame,entries,handoff_failed,emit,failure.is_none()).await;
                    // Publication itself owns accepted IO. ACK loss/cancelled
                    // observation cannot cancel it or advance the producer.
                    complete.resolve(result.clone());
                    if let Err(error)=result{failure=Some(match failure.take(){
                        Some(first)=>BatchError::Backend(format!("{first}; {error}")),None=>error,
                    });}
                },
                Some(Frame::Done) => return failure.map_or(Ok(()),Err),
                Some(Frame::Failed(error)) => return Err(match failure{
                    Some(first)=>BatchError::Backend(format!("{first}; {error}")),None=>BatchError::Backend(error),
                }),
                Some(Frame::Iterator(iterator)) => {
                    omni_native_runtime::bindings::python::with_python(|py|for entry in entries.values(){
                        entry.numerical_owners.lock().unwrap().push(iterator.clone_ref(py));
                    });
                    let iterator=Arc::new(iterator);
                    let outcome = loop {
                        let iterator_step=iterator.clone();let emitter_step=emitter.clone();let entries_step=(*entries).clone();
                        let step_scope=callback_scope.clone();
                        let next = numerical(worker,entries,move |py| -> PyResult<Option<Frame>> {
                            step_scope.call(py,||match iterator_step.bind(py).call_method0("__next__") {
                                Ok(frame) => emitter_step.borrow(py).frame(&frame).map(Some),
                                Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                                    Ok(None)
                                }
                                Err(error) => {
                                    for entry in entries_step.values() {
                                        entry.failed(py, &error);
                                    }
                                    Err(error)
                                }
                            }
                            )
                        }).await;
                        match next {
                            Ok(Some(frame)) => {
                                if let Err(error) = self.emit_frame(frame,entries,handoff_failed,emit,failure.is_none()).await {
                                    break Err(error);
                                }
                            }
                            Ok(None) => break Ok(()),
                            Err(error) => break Err(error),
                        }
                    };
                    let entries_closed=(*entries).clone();
                    let close_scope=callback_scope.clone();
                    let closed = numerical(worker,entries,move|py| -> PyResult<()> {
                        close_scope.call(py,|| {
                        if iterator.bind(py).hasattr("close")? {
                            if let Err(error) = iterator.bind(py).call_method0("close") {
                                for entry in entries_closed.values() {
                                    entry.failed(py, &error);
                                }
                                return Err(error);
                            }
                        }
                        Ok(())
                        })
                    }).await;
                    let outcome=match (failure,outcome){
                        (None,result)=>result,(Some(first),Ok(()))=>Err(first),
                        (Some(first),Err(error))=>Err(BatchError::Backend(format!("{first}; {error}"))),
                    };
                    return match (outcome,closed){
                        (Ok(()),result)=>result,(Err(error),Ok(()))=>Err(error),
                        (Err(error),Err(closed))=>Err(BatchError::Backend(format!("{error}; iterator close: {closed}"))),
                    };
                }
                None => {
                    let error="Python batch callback ended without completion";
                    omni_native_runtime::bindings::python::with_python(|py|for entry in entries.values(){entry.unknown(py,error,None);});
                    return Err(BatchError::Backend(match failure{
                        Some(first)=>format!("{first}; {error}"),None=>error.into(),
                    }))
                }
            }
        }}.await;
        // Emitter Done is a protocol terminal, not a coroutine completion
        // fence. Join this exact shared-loop receipt before resource teardown.
        let joined=if let Some(receipt)=scheduled_receipt {
            match receipt {
                Ok(Some(receipt))=>{
                    let joined=receipt.join_classified().await;
                    let result=match joined {
                        Ok(_)=>Ok(()),
                        Err(BusinessJoinFailure::Completed(error))=>{
                            omni_native_runtime::bindings::python::with_python(|py|for entry in entries.values(){entry.failed(py,&error);});
                            Err(BatchError::Backend(error.to_string()))
                        },
                        Err(BusinessJoinFailure::Unconfirmed(error))=>{
                            omni_native_runtime::bindings::python::with_python(|py|for entry in entries.values(){
                                entry.unknown(py,"numerical callback completion transport unconfirmed",Some(error.clone_ref(py)));
                            });
                            Err(BatchError::Backend(error.to_string()))
                        },
                    };
                    for entry in entries.values(){if entry.physical_unknown.load(Ordering::Acquire){
                        *entry.retained_receipt.lock().unwrap()=Some(receipt.clone());
                    }}
                    result
                },
                Ok(None)=>Ok(()),
                Err(error)=>{
                    *handoff_failed=true;
                    omni_native_runtime::bindings::python::with_python(|py|for entry in entries.values(){
                        entry.unknown(py,"numerical callback receipt unavailable",Some(error.clone_ref(py)));
                    });
                    Err(BatchError::Backend(error.to_string()))
                },
            }
        }else{Ok(())};
        if !entries.values().any(|entry|entry.physical_unknown.load(Ordering::Acquire)) {
            for entry in entries.values(){entry.numerical_owners.lock().unwrap().clear();}
        }

        match (outcome,joined){
            (Ok(()),result)=>result,(Err(error),Ok(()))=>Err(error),
            (Err(error),Err(joined))=>Err(BatchError::Backend(format!("{error}; numerical callback drain: {joined}"))),
        }
    }
}
fn batch_exception(py: Python<'_>, entry: &Entry, error: BatchError) -> PyErr {
    if entry.physical_unknown.load(Ordering::Acquire) {
        return entry.unknown_exception(py,"batch numerical physical completion unconfirmed");
    }
    match &error {
        BatchError::Cancelled(_) | BatchError::Stopped => {
            match py
                .import("asyncio")
                .and_then(|module| module.getattr("CancelledError"))
                .and_then(|kind| kind.call1((error.to_string(),)))
            {
                Ok(value) => PyErr::from_value(value),
                Err(error) => error,
            }
        }
        BatchError::Release(_) if entry.native_failure.lock().unwrap().is_some()=>
            PyRuntimeError::new_err(entry.native_failure.lock().unwrap().clone().unwrap()),
        BatchError::Release(_) => entry
            .release_exception
            .lock()
            .unwrap()
            .as_ref()
            .map(|error| error.clone_ref(py))
            .unwrap_or_else(|| PyRuntimeError::new_err(error.to_string())),
        _ if entry.native_failure.lock().unwrap().is_some()=>
            PyRuntimeError::new_err(entry.native_failure.lock().unwrap().clone().unwrap()),
        _ => entry
            .exception
            .lock()
            .unwrap()
            .as_ref()
            .map(|error| error.clone_ref(py))
            .unwrap_or_else(|| PyRuntimeError::new_err(error.to_string())),
    }
}
type BatchClose=futures_util::future::Shared<std::pin::Pin<Box<dyn std::future::Future<Output=std::result::Result<(),String>>+Send>>>;
#[pyclass(
    name = "DynamicBatchingManager",
    module = "omni_flow.control_flow._native"
)]
pub(crate) struct PythonDynamicBatchingManager {
    manager: DynamicBatchingManager,
    boundary: Arc<Boundary>,
    native_backend: bool,
    closing:Arc<Mutex<Option<BatchClose>>>,
}
impl PythonDynamicBatchingManager {
    pub(crate) fn close_guard(&self)->BatchCloseGuard {BatchCloseGuard::new(&self.boundary)}
    pub(crate) fn close_action(&self)->omni_native_runtime::close_service::Close {
        let manager=self.manager.clone();let boundary=self.boundary.clone();let closing=self.closing.clone();
        let native_backend=self.native_backend;
        std::sync::Arc::new(move || {
            let owner=Self {manager:manager.clone(),boundary:boundary.clone(),native_backend,closing:closing.clone()};
            Box::pin(owner.close_owned())
        })
    }
    fn close_owned(&self)->BatchClose {
        self.manager.stop();
        let close={
            let mut closing=self.closing.lock().unwrap();
            // Failure retains original provider receipts for a later explicit
            // retry. Concurrent observers of one attempt share its same result.
            if closing.as_ref().and_then(|close|close.peek()).is_some_and(|result|result.is_err()) {*closing=None;}
            closing.get_or_insert_with(||{
                let manager=self.manager.clone();let boundary=self.boundary.clone();
                async move {
                    manager.close().await;
                    if boundary.entries.lock().unwrap().values().any(|entry|entry.physical_unknown.load(Ordering::Acquire)) {
                        return Err("batch numerical physical completion unconfirmed".into());
                    }
                    if let Some(resources)=&boundary.resources{resources.drain_unconfirmed().await.map_err(|error|error.to_string())?;}
                    if let Some(progress)=&boundary.progress {
                        omni_native_runtime::bindings::python::with_python(|py|progress.close_drained(py))
                            .map_err(|error|error.to_string())?;
                    }
                    let callback=boundary.callback.lock().unwrap().take();drop(callback);
                    Ok(())
                }.boxed().shared()
            }).clone()
        };
        close
    }
}
struct BatchSize(usize);
impl<'py> FromPyObject<'py> for BatchSize {
    fn extract_bound(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        if value.is_instance_of::<PyInt>() {
            // Python always takes the first item before checking the size.
            // Keep the SDK's public integer; only bound the native collection.
            if value.le(1usize)? {
                return Ok(Self(1));
            }
            if value.gt(usize::MAX)? {
                return Ok(Self(usize::MAX));
            }
        }
        value.extract().map(Self)
    }
}
#[pymethods]
impl PythonDynamicBatchingManager {
    #[new]
    #[pyo3(signature=(callback,max_batch_size=BatchSize(32),max_wait_ms=20.0,max_concurrent_batches=1,interface_name="",native_resources=None,callback_host=None,dispatch_immediately_when_idle=false))]
    #[pyo3(
        text_signature = "(callback,max_batch_size=32,max_wait_ms=20.0,max_concurrent_batches=1,interface_name='',native_resources=None,callback_host=None,dispatch_immediately_when_idle=False)"
    )]
    fn new(
        py:Python<'_>,callback: Py<PyAny>,
        max_batch_size: BatchSize,
        max_wait_ms: f64,
        max_concurrent_batches: usize,
        interface_name: &str,
        native_resources:Option<&Bound<'_,PyTuple>>,
        callback_host:Option<&Bound<'_,PyAny>>,
        dispatch_immediately_when_idle: bool,
    ) -> PyResult<Self> {
        if !max_wait_ms.is_finite() || max_wait_ms < 0.0 {
            return Err(PyValueError::new_err(
                "max_wait_ms must be finite and nonnegative",
            ));
        }
        let resources=native_resources.map(|value|BatchResources::bind(py,value).map(Arc::new)).transpose()?;
        let failure_types=if let Some(resources)=&resources{resources.failure_types.clone()}
            else{Arc::new(PhysicalFailureTypes::new(py,Vec::new(),Vec::new())?)};
        let rust_backend = if let Ok(rust_impl) = callback
            .bind(py)
            .extract::<PyRef<'_, crate::python_extensions::PythonImplementation>>()
        {
            if let crate::extensions::Implementation::BatchForward(backend) =
                &rust_impl.implementation
            {
                Some(backend.clone())
            } else {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "dynamic batching RustImplementation must be a batch_forward",
                ));
            }
        } else {
            None
        };
        let native_backend = rust_backend.is_some();
        let boundary = Arc::new(Boundary {
            callback: Mutex::new(if native_backend { None } else { Some(callback) }),
            interface_name: interface_name.into(),
            resources, failure_types,
            progress:callback_host.map(omni_native_runtime::bindings::async_loop::native_progress).transpose()?,
            active_emitters: Mutex::new(HashMap::new()),
            entries: Mutex::new(HashMap::new()),
            serial: AtomicU64::new(0),
        });
        let wait = crate::support::deadline::duration_from_seconds(max_wait_ms / 1000.0)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let backend: Arc<dyn BatchBackend> = rust_backend.unwrap_or_else(|| boundary.clone());
        let manager = DynamicBatchingManager::new_with_options(
            max_batch_size.0,
            wait,
            max_concurrent_batches,
            dispatch_immediately_when_idle,
            backend,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { manager, boundary, native_backend, closing:Arc::new(Mutex::new(None)) })
    }
    #[pyo3(signature=(request,meta,input_params,input_lease=None,deferred=false,dispatcher=None))]
    fn enqueue_request(
        &self,
        py: Python<'_>,
        request: &PythonRequestKey,
        meta: Py<PyAny>,
        input_params: Py<PyAny>,
        input_lease: Option<Py<PyAny>>,
        deferred: bool,
        dispatcher: Option<&omni_native_runtime::bindings::dispatch::NativeDispatchPort>,
    ) -> PyResult<Py<PyAny>> {
        if self.manager.is_stopping() {
            return Err(PyRuntimeError::new_err("batch manager is closing"));
        }
        if dispatcher.is_some() {
            return Err(pyo3::exceptions::PyTypeError::new_err("batch release uses its original native resource hold; Python release dispatchers are unsupported"));
        }
        let native_lease=input_lease.as_ref().map(|lease| {
            lease.bind(py).extract::<PyRef<'_,crate::python_resources::PythonRequestResourceHold>>()
                .map(|value|value.hold.clone()).map_err(|_|pyo3::exceptions::PyTypeError::new_err(
                    "batch input lifetime requires RequestResourceHold; Python release callbacks are unsupported"))
        }).transpose()?;
        let target = omni_native_runtime::bindings::future::new_future(py)?;
        let identity = self.boundary.serial.fetch_add(1, Ordering::Relaxed);
        let observation_links = {
            let observation = py.import("omni_flow.control_flow.sdk.compute_observability")?;
            if observation.call_method0("enabled")?.is_truthy()? {
                Some(
                    observation
                        .call_method1(
                            "capture",
                            (Py::new(
                                py,
                                PythonRequestKey {
                                    request: request.request.clone(),
                                },
                            )?,),
                        )?
                        .unbind(),
                )
            } else {
                None
            }
        };
        let entry = Arc::new(Entry {
            inputs: Mutex::new(Some((meta, input_params))),
            native_inputs: Mutex::new(None),
            physical_unknown:AtomicBool::new(false),failure_types:self.boundary.failure_types.clone(),
            retained_hold:Mutex::new(None),retained_resources:self.boundary.resources.clone(),
            retained_receipt:Mutex::new(None),numerical_owners:Mutex::new(Vec::new()),
            outputs: Mutex::new(HashMap::new()),
            native_outputs:Mutex::new(HashMap::new()),native_result:self.boundary.resources.is_some(),
            direct_json: false,
            native_failure:Mutex::new(None),
            serial: AtomicU64::new(0),
            exception: Mutex::new(None),
            release_exception: Mutex::new(None),
            observation_links,
        });
        // Validation/capture can execute Python. Recheck after that boundary,
        // before accepting input ownership; close/stop bind under the GIL.
        if self.manager.is_stopping() {
            return Err(PyRuntimeError::new_err("batch manager is closing"));
        }
        self.boundary
            .entries
            .lock()
            .unwrap()
            .insert(identity, entry.clone());
        let owner = self.boundary.clone();
        let input = entry.clone();
        let lease = Box::pin(async move {
            // Keep the Python lease and opaque inputs alive through physical release.
            let _input_lease = input_lease;
            if input.physical_unknown.load(Ordering::Acquire) {
                // release_async first releases media, so even invoking it is
                // forbidden until the original numerical fence is confirmed.
                *input.retained_hold.lock().unwrap()=native_lease;
                return Err(BatchError::Release("numerical physical completion unconfirmed".into()));
            }
            let result = if let Some(lease) = native_lease {
                lease.release_async().await.map_err(|error| PyRuntimeError::new_err(error.to_string()))
            } else {
                Ok(())
            };
            if let Err(error) = &result {
                omni_native_runtime::bindings::python::with_python(|py| {
                    let old = input
                        .release_exception
                        .lock()
                        .unwrap()
                        .replace(error.clone_ref(py));
                    drop(old);
                });
            }
            let removed = owner.entries.lock().unwrap().remove(&identity);
            let values = input.inputs.lock().unwrap().take();
            drop(removed);
            drop(values);
            result.map_err(|error| BatchError::Release(error.to_string()))
        });
        let (reservation, submission) = self.manager.reserve_request(
            request.request.clone(),
            Value::Null,
            identity.into(),
            Some(lease),
        );
        let failure_entry = entry.clone();
        omni_native_runtime::bindings::future::observe_into(
            py, &target, submission,
            move |value, py| entry.decode(py, value),
            move |error| omni_native_runtime::bindings::python::with_python(|py| batch_exception(py, &failure_entry, error)),
            false,
        )?;
        if deferred {
            let reservation = Py::new(py, PythonBatchReservation { reservation })?;
            Ok(PyTuple::new(py, [target, reservation.into_any()])?
                .unbind()
                .into_any())
        } else {
            py.without_gil(|| reservation.submit());
            Ok(target)
        }
    }
    fn native_forward(
        &self,
        resources: &crate::python_resources::PythonRequestResourceCoordinator,
    ) -> PyResult<crate::python_extensions::PythonImplementation> {
        let forward: Arc<dyn crate::execution::Forward> = if self.native_backend {
            Arc::new(PureNativeBatchedForward {
                manager: self.manager.clone(),
                resources: resources.manager.clone(),
            })
        } else {
            Arc::new(NativeBatchedForward {
                manager: self.manager.clone(),
                boundary: self.boundary.clone(),
                resources: resources.manager.clone(),
            })
        };
        Ok(crate::python_extensions::PythonImplementation {
            implementation: crate::extensions::Implementation::Forward(forward),
            cancel: None,
            name: format!("dynamic_batch:{}", self.boundary.interface_name),
        })
    }
    fn cancel_request(&self, request: &PythonRequestKey) {
        self.manager.cancel_request(&request.request);
    }
    fn stop(&self) {
        self.manager.stop();
    }
    fn close(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let close=self.close_owned();
        let boundary=self.boundary.clone();
        crate::python_execution::future_to_python_with_error(py,async move {
            close.await.map_err(crate::Error::Runtime)?;Ok(Value::Null)
        },move|error|omni_native_runtime::bindings::python::with_python(|py|{
            let entries=boundary.entries.lock().unwrap();
            if let Some(entry)=entries.values().find(|entry|entry.physical_unknown.load(Ordering::Acquire)) {
                entry.unknown_exception(py,"batch close cannot confirm numerical physical drain")
            }else{PyRuntimeError::new_err(error.to_string())}
        }))
    }
    fn pending_tasks(&self, py: Python<'_>) -> Vec<Py<PythonBatchEmitter>> {
        self.boundary
            .active_emitters
            .lock()
            .unwrap()
            .values()
            .map(|value| value.clone_ref(py))
            .collect()
    }
    #[getter]
    fn stopped(&self) -> bool {
        self.manager.is_stopping()
    }
    #[getter]
    fn active_input_count(&self) -> usize {
        self.manager.active_input_count()
    }
    fn __len__(&self) -> usize {
        self.manager.active_input_count()
    }
    fn is_set(&self) -> bool {
        self.manager.active_input_count() == 0
    }
}
#[pyclass(
    name = "BatchReservation",
    module = "omni_flow.control_flow._native"
)]
struct PythonBatchReservation {
    reservation: BatchReservation,
}
#[pymethods]
impl PythonBatchReservation {
    fn submit(&self, py: Python<'_>) {
        py.without_gil(|| self.reservation.submit());
    }
    fn reject(&self, py: Python<'_>) {
        py.without_gil(|| self.reservation.reject());
    }
}
#[pyclass(name = "BatchingFence", module = "omni_flow.control_flow._native")]
pub(crate) struct PythonBatchingFence {
    pub(crate) fence: NoBatchingManager,
}
#[pymethods]
impl PythonBatchingFence {
    fn __contains__(&self, request: &PythonRequestKey) -> bool {
        self.fence.contains(&request.request)
    }
    fn __len__(&self) -> usize {
        self.fence.len()
    }
    #[new]
    fn new() -> Self {
        Self {
            fence: NoBatchingManager::default(),
        }
    }
    fn check(&self, py: Python<'_>, request: &PythonRequestKey) -> PyResult<()> {
        self.fence.check(&request.request).map_err(|error| {
            py.import("asyncio")
                .and_then(|module| module.getattr("CancelledError"))
                .and_then(|kind| kind.call1((error.to_string(),)))
                .map(PyErr::from_value)
                .unwrap_or_else(|error| error)
        })
    }
    fn cancel_request(&self, request: &PythonRequestKey) {
        self.fence.cancel_request(&request.request);
    }
    fn forget_request(&self, request: &PythonRequestKey) {
        self.fence.forget_request(&request.request);
    }
    fn close(&self) {
        self.fence.close();
    }
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<DynamicBatchAdmission>()?;
    module.add_class::<PythonBatchEmitter>()?;
    module.add_class::<PythonDynamicBatchingManager>()?;
    module.add_class::<PythonBatchReservation>()?;
    module.add_class::<PythonBatchingFence>()?;
    Ok(())
}

#[pyclass(
    name = "DynamicBatchAdmission",
    module = "omni_flow.control_flow._native",
    weakref
)]
struct DynamicBatchAdmission {
    values: Vec<Py<PyAny>>,
}
#[pymethods]
impl DynamicBatchAdmission {
    #[new]
    #[pyo3(signature=(*args, **kwargs))]
    fn new(
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        Ok(Self {
            values: crate::python_roles::business_values::arguments(
                py,
                args,
                kwargs,
                &["input_params", "result", "completed"],
                0,
                |i| {
                    if i == 2 {
                        Ok(false.into_pyobject(py)?.to_owned().into_any().unbind())
                    } else {
                        Ok(py.None())
                    }
                },
            )?,
        })
    }
    #[getter]
    fn input_params(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[0].clone_ref(py)
    }
    #[getter]
    fn result(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[1].clone_ref(py)
    }
    #[getter]
    fn completed(&self, py: Python<'_>) -> Py<PyAny> {
        self.values[2].clone_ref(py)
    }

    fn __repr__(slf: Py<Self>, py: Python<'_>) -> PyResult<String> {
        let Some(_guard) =
            crate::python_roles::business_values::ReprGuard::enter(slf.as_ptr() as usize)
        else {
            return Ok("...".into());
        };
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let fields = ["input_params", "result", "completed"]
            .iter()
            .zip(values)
            .map(|(k, v)| Ok(format!("{k}={}", v.bind(py).repr()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(format!("DynamicBatchAdmission({})", fields.join(", ")))
    }
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for v in &self.values {
            visit.call(v)?;
        }
        Ok(())
    }
    fn __clear__(&mut self, py: Python<'_>) {
        for v in &mut self.values {
            *v = py.None();
        }
    }
    fn __eq__(slf: Py<Self>, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let left = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        let Ok(other) = other.extract::<PyRef<'_, Self>>() else {
            return Ok(py.NotImplemented());
        };
        let right = other
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        drop(other);
        Ok(
            crate::python_roles::business_values::equal(py, &left, &right)?
                .into_pyobject(py)?
                .to_owned()
                .into_any()
                .unbind(),
        )
    }
    fn __hash__(slf: Py<Self>, py: Python<'_>) -> PyResult<isize> {
        let values = slf
            .borrow(py)
            .values
            .iter()
            .map(|v| v.clone_ref(py))
            .collect::<Vec<_>>();
        PyTuple::new(py, values)?.hash()
    }

    #[classmethod]
    fn enqueue(
        cls: &Bound<'_, pyo3::types::PyType>,
        input_params: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Ok(cls.call1((input_params,))?.unbind())
    }
    #[classmethod]
    fn complete(
        cls: &Bound<'_, pyo3::types::PyType>,
        result: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Ok(cls.call1((cls.py().None(), result, true))?.unbind())
    }
}

#[cfg(test)]
mod numerical_physical_failure_tests {
    use super::*;
    #[test]
    fn original_worker_panic_marks_original_entry_unknown_and_retains_input() {
        pyo3::prepare_freethreaded_python();
        let entry=omni_native_runtime::bindings::python::with_python(|py|Arc::new(Entry {
            inputs:Mutex::new(Some((py.None(),py.None()))),
            native_inputs:Mutex::new(None),
            physical_unknown:AtomicBool::new(false),
            failure_types:Arc::new(PhysicalFailureTypes::new(py,Vec::new(),Vec::new()).unwrap()),
            retained_hold:Mutex::new(None),retained_resources:None,retained_receipt:Mutex::new(None),
            numerical_owners:Mutex::new(Vec::new()),outputs:Mutex::new(HashMap::new()),
            native_outputs:Mutex::new(HashMap::new()),native_result:false,direct_json:false,native_failure:Mutex::new(None),
            serial:AtomicU64::new(0),exception:Mutex::new(None),release_exception:Mutex::new(None),observation_links:None,
        }));
        let entries=IndexMap::from([("member".into(),entry.clone())]);
        let worker=PinnedWorker::new().unwrap();
        let result:BatchResult<()>=omni_native_runtime::task::block_on(numerical(&worker,&entries,|_|panic!("lost numerical return")));
        assert!(result.is_err());
        assert!(entry.physical_unknown.load(Ordering::Acquire));
        assert!(entry.inputs.lock().unwrap().is_some());
        assert!(entry.exception.lock().unwrap().is_some());
    }
}

struct NativeBatchedForward {
    manager: DynamicBatchingManager,
    boundary: Arc<Boundary>,
    resources: RequestResourceCoordinator,
}
impl crate::execution::Forward for NativeBatchedForward {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::PYTHON_RUNTIME
    }
    fn nonblocking_start(&self) -> bool {
        true
    }
    fn nonblocking_future(&self) -> bool {
        true
    }
    fn emits_single_frame(&self) -> bool {
        true
    }
    fn start(
        &self,
        input: crate::runtime::models::ActivationPayload,
        invocation: &crate::execution::invocation::ForwardInvocation,
        _emit_sync: &mut (dyn FnMut(crate::runtime::models::Fields) -> crate::Result<()> + Send),
        emit_async: crate::execution::registry::AsyncEmit,
    ) -> crate::Result<crate::execution::registry::ForwardFuture> {
        if self.manager.is_stopping() {
            return Err(crate::Error::Runtime("batch manager is closing".into()));
        }
        let request = invocation.request.clone();
        let cancelled = invocation.cancellation.clone();
        let hold = self.resources.acquire_hold(&request, None)?;
        let fields = input.flat();
        let identity = self.boundary.serial.fetch_add(1, Ordering::Relaxed);
        let native_result = self.boundary.resources.is_some();
        let entry = Arc::new(Entry {
            inputs: Mutex::new(None),
            native_inputs: Mutex::new(Some(NativeBatchInput {
                request: request.clone(),
                user_meta: invocation.user_meta.clone(),
                config: invocation.config.clone(),
                fields,
            })),
            physical_unknown: AtomicBool::new(false),
            failure_types: self.boundary.failure_types.clone(),
            retained_hold: Mutex::new(None),
            retained_resources: self.boundary.resources.clone(),
            retained_receipt: Mutex::new(None),
            numerical_owners: Mutex::new(Vec::new()),
            outputs: Mutex::new(HashMap::new()),
            native_outputs: Mutex::new(HashMap::new()),
            native_result,
            direct_json: !native_result,
            native_failure: Mutex::new(None),
            serial: AtomicU64::new(0),
            exception: Mutex::new(None),
            release_exception: Mutex::new(None),
            observation_links: None,
        });
        if self.manager.is_stopping() {
            return Err(crate::Error::Runtime("batch manager is closing".into()));
        }
        self.boundary.entries.lock().unwrap().insert(identity, entry.clone());
        let owner = self.boundary.clone();
        let lease_entry = entry.clone();
        let inline_lease: crate::support::batching::InlineLease = Box::new(move || {
            if lease_entry.physical_unknown.load(Ordering::Acquire) {
                *lease_entry.retained_hold.lock().unwrap() = Some(hold);
                return Ok(Err(BatchError::Release(
                    "numerical physical completion unconfirmed".into(),
                )));
            }
            if let Some(result) = hold.try_release_sync() {
                let removed = owner.entries.lock().unwrap().remove(&identity);
                let values = lease_entry.inputs.lock().unwrap().take();
                let native_values = lease_entry.native_inputs.lock().unwrap().take();
                drop(removed);
                drop(values);
                drop(native_values);
                return Ok(result.map_err(|error| BatchError::Release(error.to_string())));
            }
            Err(Box::pin(async move {
                let result = hold.release_async().await;
                let removed = owner.entries.lock().unwrap().remove(&identity);
                let values = lease_entry.inputs.lock().unwrap().take();
                let native_values = lease_entry.native_inputs.lock().unwrap().take();
                drop(removed);
                drop(values);
                drop(native_values);
                result.map_err(|error| BatchError::Release(error.to_string()))
            }))
        });
        let (reservation, submission) = self.manager.reserve_request_inline_lease(
            request.clone(),
            Value::Null,
            identity.into(),
            inline_lease,
        );
        reservation.submit();
        let manager = self.manager.clone();
        Ok(Box::pin(async move {
            let result = tokio::select! {
                biased;
                res = submission => res,
                _ = cancelled.when_cancelled() => {
                    manager.cancel_request(&request);
                    return Err(crate::Error::Settled);
                }
            };
            let value = match result {
                Ok(value) => value,
                Err(BatchError::Cancelled(_)) => return Err(crate::Error::Settled),
                Err(error) => return Err(crate::Error::Runtime(error.to_string())),
            };
            if value.is_null() {
                return Ok(());
            }
            let out_fields = if entry.native_result {
                entry
                    .native_fields(value)
                    .map_err(|e| crate::Error::Runtime(e.to_string()))?
            } else {
                entry
                    .take_direct_json(value)
                    .map_err(|e| crate::Error::Runtime(e.to_string()))?
            };
            emit_async(out_fields).await
        }))
    }
}

struct PureNativeBatchedForward {
    manager: DynamicBatchingManager,
    resources: RequestResourceCoordinator,
}
impl crate::execution::Forward for PureNativeBatchedForward {
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::NATIVE
    }
    fn nonblocking_start(&self) -> bool {
        true
    }
    fn nonblocking_future(&self) -> bool {
        true
    }
    fn emits_single_frame(&self) -> bool {
        true
    }
    fn start(
        &self,
        input: crate::runtime::models::ActivationPayload,
        invocation: &crate::execution::invocation::ForwardInvocation,
        _emit_sync: &mut (dyn FnMut(crate::runtime::models::Fields) -> crate::Result<()> + Send),
        emit_async: crate::execution::registry::AsyncEmit,
    ) -> crate::Result<crate::execution::registry::ForwardFuture> {
        if self.manager.is_stopping() {
            return Err(crate::Error::Runtime("batch manager is closing".into()));
        }
        let request = invocation.request.clone();
        let cancelled = invocation.cancellation.clone();
        let hold = self.resources.acquire_hold(&request, None)?;
        let fields = input.into_flat();
        let inline_lease: crate::support::batching::InlineLease = Box::new(move || {
            if let Some(result) = hold.try_release_sync() {
                return Ok(result.map_err(|error| BatchError::Release(error.to_string())));
            }
            Err(Box::pin(async move {
                hold.release_async()
                    .await
                    .map_err(|error| BatchError::Release(error.to_string()))
            }))
        });
        let (reservation, submission) = self.manager.reserve_request_inline_lease(
            request.clone(),
            Value::Null,
            Value::Object(fields),
            inline_lease,
        );
        reservation.submit();
        let manager = self.manager.clone();
        Ok(Box::pin(async move {
            let result = tokio::select! {
                biased;
                res = submission => res,
                _ = cancelled.when_cancelled() => {
                    manager.cancel_request(&request);
                    return Err(crate::Error::Settled);
                }
            };
            let value = match result {
                Ok(value) => value,
                Err(BatchError::Cancelled(_)) => return Err(crate::Error::Settled),
                Err(error) => return Err(crate::Error::Runtime(error.to_string())),
            };
            match value {
                Value::Null => Ok(()),
                Value::Object(fields) => emit_async(fields).await,
                _ => Err(crate::Error::Runtime(
                    "native batch forward output must be an object".into(),
                )),
            }
        }))
    }
    fn supports_activation_batch(&self) -> bool {
        true
    }
    fn start_activation_batch(
        &self,
        inputs: Vec<crate::runtime::models::ActivationPayload>,
        invocation: &crate::execution::invocation::ForwardInvocation,
        emit_indexed: crate::execution::registry::AsyncEmitIndexedBatch,
    ) -> crate::Result<crate::execution::registry::ForwardFuture> {
        if self.manager.is_stopping() {
            return Err(crate::Error::Runtime("batch manager is closing".into()));
        }
        let count = inputs.len();
        if count == 0 {
            return Ok(Box::pin(async { Ok(()) }));
        }
        let request = invocation.request.clone();
        let cancelled = invocation.cancellation.clone();
        let hold = self.resources.acquire_hold(&request, None)?;
        let batch_items: Vec<Value> = inputs
            .into_iter()
            .map(|input| Value::Object(input.into_flat()))
            .collect();
        let inline_lease: crate::support::batching::InlineLease = Box::new(move || {
            if let Some(result) = hold.try_release_sync() {
                return Ok(result.map_err(|error| BatchError::Release(error.to_string())));
            }
            Err(Box::pin(async move {
                hold.release_async()
                    .await
                    .map_err(|error| BatchError::Release(error.to_string()))
            }))
        });
        let submission =
            self.manager
                .submit_batch_shared_lease(request.clone(), batch_items, inline_lease);
        let manager = self.manager.clone();
        Ok(Box::pin(async move {
            let results = tokio::select! {
                biased;
                res = submission => res.ok_or_else(|| crate::Error::Runtime("batch coordinator stopped".into()))?,
                _ = cancelled.when_cancelled() => {
                    manager.cancel_request(&request);
                    return Err(crate::Error::Settled);
                }
            };
            let mut outputs = Vec::with_capacity(results.len());
            for (idx, result) in results.into_iter().enumerate() {
                let value = match result {
                    Ok(value) => value,
                    Err(BatchError::Cancelled(_)) => return Err(crate::Error::Settled),
                    Err(error) => return Err(crate::Error::Runtime(error.to_string())),
                };
                match value {
                    Value::Null => {}
                    Value::Object(fields) => outputs.push((idx, fields)),
                    _ => {
                        return Err(crate::Error::Runtime(
                            "native batch forward output must be an object".into(),
                        ));
                    }
                }
            }
            if outputs.is_empty() {
                return Ok(());
            }
            emit_indexed(outputs).await
        }))
    }
}

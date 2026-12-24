//! The original embedding transaction's scheduler-facing continuation.
//!
//! Original native RPC agreement and sender receipts govern admission/delivery.
//! Only numerical computation and tensor adaptation cross Python; preparing and
//! closing IO never create a Python Future or coroutine.
//! Capacity bounds both live transactions and CompletionPort observations; the original phase/grant remain the
//! only physical authority. This replaces embedding entries in Python's RPC
//! pending list, rather than keeping a second copy of that list.
use std::{collections::BTreeMap,sync::{Arc,Mutex}};
#[path="embedding_transport.rs"] mod transport;
use pyo3::{prelude::*,exceptions::{PyRuntimeError,PyValueError},types::PyDict};
use omni_native_runtime::completion_port::{CompletionPort,Ticket,CompleteError};
use crate::serving_computation::{self,NativeEmbeddingPreparation};
use omni_native_runtime::bindings::python::PythonBoundary as _;

#[pyfunction]
pub(crate) fn describe_embedding_tensors(py:Python<'_>,outputs:&Bound<'_,PyDict>,stream:Option<u64>)->PyResult<Py<PyAny>> {
    let mut names=Vec::with_capacity(outputs.len());
    let mut specs=Vec::with_capacity(outputs.len());
    for (name,tensor) in outputs.iter() {
        let actual=if tensor.getattr("device")?.getattr("type")?.extract::<String>()?=="cpu" {None}else{stream};
        let parsed=crate::grant::TensorCopy::capture(py,tensor.unbind(),actual,false)?;
        let spec=parsed.pending_spec()?;
        names.push(name.extract::<String>()?);
        specs.push(omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(spec.dtype,spec.shape.clone()));
    }
    crate::value::project(py,&serde_json::json!({"names":names,"specs":specs})).map(Bound::unbind)
}

enum Stage {
    Preparing,
    Prepared,
    Computing,
    Closing,
    Reply,
    Unknown(String),
}
struct Entry {
    request:Py<PyAny>,
    ordinal:Option<u32>,
    numerical_outputs:Option<Py<PyAny>>,
    stage:Stage,
    prepared:Option<NativeEmbeddingPreparation>,
    response:Option<Py<PyAny>>,
    native_output:Option<serde_json::Value>,
    delivery:transport::Delivery,
    completion_failure:Option<String>,
    observation:Option<omni_native_runtime::bindings::async_loop::NativeObservation>,
}
enum Event {
    Prepared(u64,Result<NativeEmbeddingPreparation,String>),
    Closed(u64,Result<Option<String>,String>),
}
struct State {next:u64,accepting:bool,entries:BTreeMap<u64,Entry>}
impl State {
    fn admit(&self,capacity:usize)->PyResult<()> {
        if !self.accepting {return Err(PyRuntimeError::new_err("embedding control is closed"));}
        if self.entries.len()>=capacity {return Err(PyRuntimeError::new_err("embedding active transaction capacity exhausted"));}
        Ok(())
    }
}
struct Owner {
    capacity:usize,
    collective:Mutex<Option<Py<crate::rpc_completions::NativeRpcCompletions>>>,
    sender:Mutex<Option<transport::Binding>>,
    pipeline_stages:std::sync::atomic::AtomicU32,
    progress:Option<omni_native_runtime::bindings::async_loop::NativeProgress>,
    pid:u32,
    thread:std::thread::ThreadId,
    state:Mutex<State>,
    port:Mutex<Option<CompletionPort<Event>>>,
}
struct AcceptedObservation {owner:Arc<Owner>,id:u64,completed:bool,progress:Option<omni_native_runtime::bindings::async_loop::NativeObservation>}
impl Drop for AcceptedObservation {
    fn drop(&mut self) {
        if !self.completed && self.owner.pid==std::process::id() {
            {
                if let Some(entry)=self.owner.state.lock().unwrap().entries.get_mut(&self.id) {
                    entry.stage=Stage::Unknown("native embedding continuation stopped before physical confirmation".into());
                }
            }
            self.owner.signal(self.id,self.progress.as_ref());
        }
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        let entries=std::mem::take(&mut self.state.get_mut().unwrap_or_else(|e|e.into_inner()).entries);
        if self.pid!=std::process::id() || entries.values().any(|entry|!matches!(entry.stage,Stage::Reply)) {
            // Losing the observer is not an IO fence. Keep original grants,
            // source tensors and any accepted preparation still in the port.
            // A fatal/unknown engine teardown reclaims these at process exit.
            // No new owner or retry loop can fabricate physical completion.
            std::mem::forget(entries);
            if let Some(port)=self.port.get_mut().unwrap_or_else(|e|e.into_inner()).take() {std::mem::forget(port);}
        }
        // Reply-only entries have the original confirmed close receipt.
    }
}
async fn finish_io<P,C>(phase:P,close:C)->Result<Option<String>,String>
where P:std::future::Future<Output=omni_flow_data_flow_v2::Result<()>>,
      C:std::future::Future<Output=omni_flow_data_flow_v2::Result<()>> {
    let mut failures=Vec::new();
    // A settled cancellation still drains the independent accepted grant.
    // Physical uncertainty cannot authorize its close/release path.
    if let Err(error)=phase.await {
        if matches!(error,omni_flow_data_flow_v2::DataFlowError::Cancelled|omni_flow_data_flow_v2::DataFlowError::OperationFailed(_)) {
            failures.push(error.to_string());
        }else{return Err(error.to_string());}
    }
    if let Err(error)=close.await {
        if matches!(error,omni_flow_data_flow_v2::DataFlowError::Cancelled|omni_flow_data_flow_v2::DataFlowError::OperationFailed(_)) {
            failures.push(error.to_string());
        }else{return Err(error.to_string());}
    }
    Ok((!failures.is_empty()).then(||failures.join("; ")))
}
impl Owner {
    fn observation(&self)->PyResult<Option<omni_native_runtime::bindings::async_loop::NativeObservation>> {
        self.progress.as_ref().map(|progress|progress.observe()
            .map_err(PyRuntimeError::new_err)).transpose()
    }
    fn signal(&self,id:u64,observation:Option<&omni_native_runtime::bindings::async_loop::NativeObservation>) {
        if let Some(observation)=observation {
            if let Err(error)=observation.signal() {
                if let Some(entry)=self.state.lock().unwrap().entries.get_mut(&id) {entry.stage=Stage::Unknown(error);}
            }
        }
    }
    fn notification_failed(&self,failure:CompleteError<Event>) {
        let (event,message)=match failure {
            CompleteError::Closed(event)=>(event,"embedding completion port closed".to_owned()),
            CompleteError::Notify(error,event)=>(event,format!("embedding completion notification: {error}")),
        };
        {let mut state=self.state.lock().unwrap();
        match event {
            Event::Prepared(id,result)=>if let Some(entry)=state.entries.get_mut(&id) {
                if let Ok(prepared)=result {entry.prepared=Some(prepared);}
                entry.stage=Stage::Unknown(message);
            },
            Event::Closed(id,_)=>if let Some(entry)=state.entries.get_mut(&id) {entry.stage=Stage::Unknown(message);},
        }}
    }
    fn check(&self)->PyResult<()> {
        if self.pid!=std::process::id() || self.thread!=std::thread::current().id() {
            return Err(PyRuntimeError::new_err("embedding control belongs to its original scheduler thread/process"));
        }
        Ok(())
    }
    fn reserve(&self)->PyResult<Ticket<Event>> {
        self.port.lock().unwrap().as_ref().expect("live embedding completion port").submitter().reserve()
            .map_err(|e|PyRuntimeError::new_err(format!("embedding continuation admission: {e:?}")))
    }
    fn drain(&self)->PyResult<()> {
        self.check()?;
        let events=self.port.lock().unwrap().as_mut().expect("live embedding completion port").drain_limit(4096)?;
        let mut state=self.state.lock().unwrap();
        for event in events {
            match event {
                Event::Prepared(id,result)=> {
                    let entry=state.entries.get_mut(&id).ok_or_else(||PyRuntimeError::new_err("embedding preparation lost its transaction"))?;
                    if !matches!(entry.stage,Stage::Preparing) {return Err(PyRuntimeError::new_err("duplicate embedding preparation completion"));}
                    match result {
                        Ok(prepared)=>{entry.prepared=Some(prepared);entry.stage=Stage::Prepared;},
                        Err(error)=>entry.stage=Stage::Unknown(error),
                    }
                    if let Some(observation)=entry.observation.take() {observation.observed();}
                },
                Event::Closed(id,result)=> {
                    let entry=state.entries.get_mut(&id).ok_or_else(||PyRuntimeError::new_err("embedding close lost its transaction"))?;
                    if !matches!(entry.stage,Stage::Closing) {return Err(PyRuntimeError::new_err("duplicate embedding close completion"));}
                    entry.stage=match result {Ok(failure)=>{
                        entry.completion_failure=match (entry.completion_failure.take(),failure) {
                            (Some(a),Some(b))=>Some(format!("{a}; {b}")),(a,b)=>a.or(b),
                        };Stage::Reply},Err(error)=>Stage::Unknown(error)};
                    if let Some(observation)=entry.observation.take() {observation.observed();}
                },
            }
        }
        // Notification failure or an interrupted continuation retains Unknown
        // directly in the original entry instead of queuing an Event. Returning
        // that projection observes its wake-up too: uncertainty retains every
        // physical handle, but cannot leave a permanently ready notification.
        // A late signal on this same observation is harmless after observed().
        for entry in state.entries.values_mut() {
            if matches!(entry.stage,Stage::Unknown(_)) {
                if let Some(observation)=entry.observation.take() {observation.observed();}
            }
        }
        Ok(())
    }
}
#[pyclass]
pub(crate) struct NativeEmbeddingControl {owner:Arc<Owner>}
/// Startup-bound projection of the original embedding transaction owner.
/// This endpoint does not allocate another queue, receipt or resource owner.
#[pyclass(frozen)]
pub(crate) struct NativeEmbeddingEndpoint {
    owner:Arc<Owner>, client:Py<crate::client::Client>,
    participant:u32, writer:bool, ordinal:Option<u32>,
}
impl NativeEmbeddingEndpoint {
    pub(crate) fn submit_owned(&self,py:Python<'_>,request:Py<PyAny>)->PyResult<()> {
        self.owner.check()?;
        NativeEmbeddingControl {owner:self.owner.clone()}.submit_request(
            py,&self.client.borrow(py),request,self.participant,self.writer,self.ordinal)
    }
}
#[pymethods]
impl NativeEmbeddingEndpoint {
    fn __call__(&self,py:Python<'_>,request:Py<PyAny>)->PyResult<()> {
        self.submit_owned(py,request)
    }
}

#[pyclass]
pub(crate) struct NativeEmbeddingStep {owner:Arc<Owner>,id:u64}

#[pymethods]
impl NativeEmbeddingControl {
    #[new]
    #[pyo3(signature=(capacity=4096,progress=None))]
    fn new(capacity:usize,progress:Option<&Bound<'_,PyAny>>)->PyResult<Self> {
        let progress=progress.map(omni_native_runtime::bindings::async_loop::native_progress).transpose()?;
        Ok(Self {owner:Arc::new(Owner {capacity,sender:Mutex::new(None),collective:Mutex::new(None),pipeline_stages:std::sync::atomic::AtomicU32::new(1),progress,pid:std::process::id(),thread:std::thread::current().id(),
            state:Mutex::new(State {next:1,accepting:true,entries:Default::default()}),
            port:Mutex::new(Some(CompletionPort::new(capacity)?)),})})
    }
    #[pyo3(signature=(client,participant,writer,ordinal=None))]
    fn bind_request_endpoint(&self,py:Python<'_>,client:Py<crate::client::Client>,participant:u32,writer:bool,ordinal:Option<u32>)->PyResult<NativeEmbeddingEndpoint> {
        self.owner.check()?;
        client.borrow(py).inner.owner().map_err(crate::client::error)?;
        {
            let state=self.owner.state.lock().unwrap();
            if !state.accepting || !state.entries.is_empty() {
                return Err(PyRuntimeError::new_err("embedding endpoint must bind before admission and close"));
            }
        }
        Ok(NativeEmbeddingEndpoint {owner:self.owner.clone(),client,participant,writer,ordinal})
    }
    #[pyo3(signature=(client,request,participant,phase,ordinal=None,ticket_json=None,output_capability_json=None))]
    fn submit(&self,client:&crate::client::Client,request:Py<PyAny>,participant:u32,phase:u32,
        ordinal:Option<u32>,ticket_json:Option<&str>,output_capability_json:Option<&str>)->PyResult<()> {
        self.owner.check()?;
        if self.owner.pipeline_stages.load(std::sync::atomic::Ordering::Relaxed)!=1 {
            return Err(PyRuntimeError::new_err("pipeline embedding requires independent stage-local transport"));
        }
        let (ticket,capability)=serving_computation::embedding_arguments(ticket_json,output_capability_json)?;
        let completion=self.owner.reserve()?;
        let observation=self.owner.observation()?;
        let progress=observation.clone();
        let id={let mut state=self.owner.state.lock().unwrap();
            state.admit(self.owner.capacity)?;
            let id=state.next;state.next=id.checked_add(1).ok_or_else(||PyRuntimeError::new_err("embedding continuation identity exhausted"))?;
            state.entries.insert(id,Entry {request,ordinal,numerical_outputs:None,stage:Stage::Preparing,prepared:None,response:None,native_output:None,delivery:Default::default(),completion_failure:None,observation});id};
        let inner=client.inner.clone();let completions=client.completions.clone();
        // Keep this original transaction alive through accepted IO even if its
        // Python observer is dropped. No Python conversion runs on this task.
        let owner=self.owner.clone();
        let result=omni_native_runtime::task::Task::try_spawn_background(async move {
            let mut observation=AcceptedObservation {owner:owner.clone(),id,completed:false,progress:progress.clone()};
            let result=serving_computation::prepare_embedding_owned(inner,completions,ticket,participant,phase,ordinal,capability)
                .await.map_err(|e|e.to_string());
            if let Err(failure)=completion.complete(Event::Prepared(id,result)) {
                owner.notification_failed(failure);
            }
            owner.signal(id,progress.as_ref());
            observation.completed=true;
        });
        if let Err(error)=result {
            let removed={self.owner.state.lock().unwrap().entries.remove(&id)};
            drop(removed);
            return Err(PyRuntimeError::new_err(error));
        }
        Ok(())
    }
    #[pyo3(signature=(client,request,participant,writer,ordinal=None))]
    fn submit_request(&self,py:Python<'_>,client:&crate::client::Client,request:Py<PyAny>,participant:u32,writer:bool,ordinal:Option<u32>)->PyResult<()> {
        self.owner.check()?;
        let metadata=crate::value::capture(&request.bind(py).getattr("aux_info")?)?;
        let ticket=metadata.get("native_serving_computation").filter(|value|!value.is_null())
            .map(|value|value.as_str().ok_or_else(||PyValueError::new_err("embedding serving ticket must be serialized native capability")))
            .transpose()?;
        let action=metadata.get("native_action").and_then(serde_json::Value::as_str);
        let phase=match action {
            Some("describe_embedding_outputs")=>0,
            Some("write_embedding_outputs")=>metadata.get("native_embedding_phase").and_then(serde_json::Value::as_u64)
                .filter(|phase|*phase<=1).ok_or_else(||PyValueError::new_err("embedding write requires declared phase 0 or 1"))? as u32,
            _=>return Err(PyValueError::new_err("unsupported serving embedding action")),
        };
        let capability=if writer && action==Some("write_embedding_outputs") {
            Some(serde_json::to_string(metadata.get("bundle").and_then(|value|value.get("capability"))
                .ok_or_else(||PyValueError::new_err("embedding write requires parent capability"))?)
                .map_err(|error|PyValueError::new_err(error.to_string()))?)
        }else{None};
        self.submit(client,request,participant,phase,ordinal,ticket,capability.as_deref())
    }
    #[pyo3(signature=(group,pipeline_stages=1))]
    fn bind_collective(&self,group:Py<crate::rpc_completions::NativeRpcCompletions>,pipeline_stages:u32)->PyResult<()> {
        self.owner.check()?;
        let mut binding=self.owner.collective.lock().unwrap();
        if binding.is_some() || !self.owner.state.lock().unwrap().entries.is_empty() {
            return Err(PyRuntimeError::new_err("embedding collective must bind once before admission"));
        }
        if pipeline_stages==0 {return Err(PyValueError::new_err("pipeline stage count must be positive"));}
        self.owner.pipeline_stages.store(pipeline_stages,std::sync::atomic::Ordering::Relaxed);
        *binding=Some(group);Ok(())
    }
    #[pyo3(signature=(sender=None))]
    fn bind_sender(&self,py:Python<'_>,sender:Option<&Bound<'_,pyo3::types::PyCapsule>>)->PyResult<()> {
        transport::bind(self,py,sender)
    }
    pub(crate) fn deliver_ready_owned(&self,py:Python<'_>,compute:&Bound<'_,PyAny>)->PyResult<()> {
        transport::deliver(self,py,compute)
    }
    fn snapshot(&self)->PyResult<Vec<NativeEmbeddingStep>> {
        self.owner.drain()?;
        Ok(self.owner.state.lock().unwrap().entries.keys()
            .map(|&id|NativeEmbeddingStep {owner:self.owner.clone(),id}).collect())
    }
    #[getter]
    pub(crate) fn pending(&self)->PyResult<bool> {self.owner.check()?;Ok(!self.owner.state.lock().unwrap().entries.is_empty())}
    pub(crate) fn close(&self)->PyResult<()> {
        self.owner.drain()?;
        let mut state=self.owner.state.lock().unwrap();
        if !state.entries.is_empty() {return Err(PyRuntimeError::new_err("embedding control must join original transactions before close"));}
        state.accepting=false;Ok(())
    }
}
impl NativeEmbeddingControl {
    pub(crate) fn owns_endpoint(&self, endpoint: &NativeEmbeddingEndpoint) -> bool {
        Arc::ptr_eq(&self.owner, &endpoint.owner)
    }
    pub(crate) fn quiesce_for_shutdown_owned(&self)->PyResult<()> {
        self.owner.check()?;
        let mut state=self.owner.state.lock().unwrap();
        if !state.entries.is_empty() {
            return Err(PyRuntimeError::new_err("worker shutdown requires drained original embedding transactions"));
        }
        state.accepting=false;
        Ok(())
    }
    /// Progress original MM transactions and invoke only numerical computation.
    /// Response transport must acknowledge each returned original step.
    fn progress_compute(&self,py:Python<'_>,compute:&Bound<'_,PyAny>)
        ->PyResult<Vec<NativeEmbeddingStep>> {
        let steps=self.snapshot()?;
        if steps.is_empty() {return Ok(vec![]);}
        let group=self.owner.collective.lock().unwrap().as_ref().map(|value|value.clone_ref(py))
            .ok_or_else(||PyRuntimeError::new_err("embedding original collective not bound"))?;
        let mut rows=Vec::with_capacity(steps.len());
        for step in &steps {
            let request=step.request(py)?;
            let metadata=crate::value::capture(&request.bind(py).getattr("aux_info")?)?;
            rows.push(serde_json::json!({"action":metadata.get("native_action"),"phase":metadata.get("native_embedding_phase"),
                "rid":request.bind(py).getattr("rid")?.extract::<String>()?,
                "ready":step.ready()?,"compute":step.needs_compute()?,"unknown":step.uncertainty()?,"failure":step.failure()?}));
        }
        let peers=group.borrow(py).exchange(py,"embedding",serde_json::Value::Array(rows.clone()))?;
        for peer in &peers {
            let peer=peer.as_array().ok_or_else(||PyRuntimeError::new_err("embedding cohort malformed"))?;
            if peer.len()!=rows.len() || peer.iter().zip(&rows).any(|(a,b)|a["rid"]!=b["rid"] || a["action"]!=b["action"] || a["phase"]!=b["phase"]) {
                for step in &steps {step.quarantine("embedding cohort identity mismatch".into())?;}
                return Err(crate::client::NativeQuarantined::new_err("embedding cohort identity mismatch"));
            }
        }
        let mut replies=vec![];
        for (index,step) in steps.into_iter().enumerate() {
            let errors=match agreed_stage(&rows[index], &peers, index) {
                Ok(Some(errors))=>errors,
                Ok(None)=>continue,
                Err(message)=>{step.quarantine(message.clone())?;
                    return Err(crate::client::NativeQuarantined::new_err(message));}
            };
            let request=step.request(py)?;
            if step.needs_compute()? {
                step.begin_compute()?;
                let result=(|| {
                    if errors.is_empty() {
                        let result=compute.call1((request.clone_ref(py),))?;
                        let (outputs,stream,failure):(Py<PyDict>,u64,Option<String>)=result.extract()?;
                        step.complete_tensor_outputs(py,outputs.bind(py),stream,failure)
                    }else{step.complete_tensor_outputs(py,&PyDict::new(py),0,Some(errors.join("; ")))}
                })();
                if let Err(error)=result {step.quarantine(format!("embedding numerical continuation unconfirmed: {error}"))?;return Err(error);}
            }else{
                let mut state=self.owner.state.lock().unwrap();
                let entry=state.entries.get_mut(&step.id).ok_or_else(||PyRuntimeError::new_err("embedding original reply absent"))?;
                if entry.delivery.started {continue;}
                if !errors.is_empty() {
                    entry.native_output=Some(serde_json::json!({}));
                    entry.completion_failure=Some(errors.join("; "));
                }
                drop(state);
                replies.push(step);
            }
        }
        Ok(replies)
    }
}
// The caller validates the exact cohort identity before selecting any row.
// A locally ready/failed observation cannot advance while a peer is pending.
fn agreed_stage(local:&serde_json::Value,peers:&[serde_json::Value],index:usize)
    ->Result<Option<Vec<String>>,String> {
    if peers.iter().any(|peer|peer[index]["ready"]!=true) {return Ok(None);}
    let unknown=peers.iter().filter_map(|peer|peer[index]["unknown"].as_str()).collect::<Vec<_>>();
    if !unknown.is_empty() {return Err(unknown.join("; "));}
    if peers.iter().any(|peer|peer[index]["compute"]!=local["compute"]) {
        return Err("embedding peers reached different physical stages".into());
    }
    Ok(Some(peers.iter().filter_map(|peer|peer[index]["failure"].as_str()).map(str::to_owned).collect()))
}
impl NativeEmbeddingStep {
    fn read<T>(&self,read:impl FnOnce(&Entry)->PyResult<T>)->PyResult<T> {
        self.owner.check()?;
        let state=self.owner.state.lock().unwrap();
        read(state.entries.get(&self.id).ok_or_else(||PyRuntimeError::new_err("embedding step already retired"))?)
    }
}

#[cfg(test)]
mod tests {
    #[pyclass]
    struct NumericalDropProbe(std::sync::Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for NumericalDropProbe {
        fn drop(&mut self) {self.0.fetch_add(1,std::sync::atomic::Ordering::SeqCst);}
    }
    #[test]
    fn abandoned_unknown_keeps_numerical_source_but_confirmed_reply_can_drop_it() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            for confirmed in [false,true] {
                let drops=std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let control=NativeEmbeddingControl::new(1,None).unwrap();
                let step=entry(py,&control,if confirmed {Stage::Reply}else{Stage::Unknown("physical fence absent".into())},None);
                control.owner.state.lock().unwrap().entries.get_mut(&1).unwrap().numerical_outputs=
                    Some(Py::new(py,NumericalDropProbe(drops.clone())).unwrap().into_any());
                drop(step);drop(control);
                assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst),usize::from(confirmed));
            }
        });
    }

    use super::*;
    fn prepared(failure:Option<&str>,uncertain:bool)->NativeEmbeddingPreparation {
        NativeEmbeddingPreparation {phase:None,output:None,failure:failure.map(str::to_owned),uncertain}
    }
    #[test]
    fn settled_cancel_drains_grant_but_unknown_phase_cannot_release_it() {
        use omni_flow_data_flow_v2::DataFlowError;
        use std::sync::atomic::{AtomicUsize,Ordering};
        for unknown in [false,true] {
            let closes=AtomicUsize::new(0);
            let phase=async {if unknown {Err(DataFlowError::Quarantined("stream unknown".into()))}
                else {Err(DataFlowError::Cancelled)}};
            let close=async {closes.fetch_add(1,Ordering::SeqCst);Ok(())};
            let result=omni_native_runtime::task::block_on(finish_io(phase,close));
            assert_eq!(closes.load(Ordering::SeqCst),usize::from(!unknown));
            if unknown {assert!(result.is_err());}else{assert!(result.unwrap().unwrap().contains("cancelled"));}
        }
        let result=omni_native_runtime::task::block_on(finish_io(async {Ok(())},async {
            Err(omni_flow_data_flow_v2::DataFlowError::Transfer("grant close lost".into()))}));
        assert!(result.is_err());
    }
    #[test]
    fn native_diagnostic_requires_physical_reply_and_bound_sender_blocks_early_retire() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let control=NativeEmbeddingControl::new(1,None).unwrap();
            let step=entry(py,&control,Stage::Closing,None);
            {let mut state=control.owner.state.lock().unwrap();let row=state.entries.get_mut(&1).unwrap();
             row.native_output=Some(serde_json::json!({"names":["field"]}));row.completion_failure=Some("settled numerical failure".into());}
            assert!(step.native_result(py).is_err());assert!(step.retire().is_err());
            control.owner.state.lock().unwrap().entries.get_mut(&1).unwrap().stage=Stage::Reply;
            let value=crate::value::capture(step.native_result(py).unwrap().bind(py)).unwrap();
            assert_eq!(value,serde_json::json!({"output_dict":{"names":["field"]},"error":"settled numerical failure"}));
            // Metadata-only fixture: this checks acceptance policy, not MM IO.
            *control.owner.sender.lock().unwrap()=Some(transport::Binding::observer_only());
            assert!(step.retire().is_err());
            control.owner.state.lock().unwrap().entries.get_mut(&1).unwrap().delivery.accepted=true;
            step.retire().unwrap();control.close().unwrap();
        });
    }
    fn entry(py:Python<'_>,control:&NativeEmbeddingControl,stage:Stage,prepared:Option<NativeEmbeddingPreparation>)->NativeEmbeddingStep {
        control.owner.state.lock().unwrap().entries.insert(1,Entry {request:py.None(),ordinal:None,numerical_outputs:None,stage,prepared,response:None,native_output:None,delivery:Default::default(),completion_failure:None,observation:None});
        NativeEmbeddingStep {owner:control.owner.clone(),id:1}
    }
    #[test]
    fn original_transaction_survives_observer_and_requires_both_completion_edges() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let control=NativeEmbeddingControl::new(2,None).unwrap();
            let observer=entry(py,&control,Stage::Preparing,None);
            assert!(!observer.ready().unwrap());drop(observer);
            assert!(control.pending().unwrap());assert!(control.close().is_err());
            assert!(control.owner.reserve().unwrap().complete(Event::Prepared(1,Ok(prepared(None,false)))).is_ok());
            let steps=control.snapshot().unwrap();let step=&steps[0];
            assert!(step.ready().unwrap());assert!(step.needs_compute().unwrap());
            assert!(step.response(py).is_err());assert!(step.retire().is_err());
            step.begin_compute().unwrap();assert!(step.begin_compute().is_err());
            // Model result alone cannot expose a response; native close is a
            // separate edge. This is a protocol fixture, not a physical fence.
            {let mut state=control.owner.state.lock().unwrap();let entry=state.entries.get_mut(&1).unwrap();
                entry.stage=Stage::Closing;entry.response=Some(py.None());}
            assert!(!step.ready().unwrap());assert!(step.response(py).is_err());
            assert!(control.owner.reserve().unwrap().complete(Event::Closed(1,Ok(None))).is_ok());
            control.snapshot().unwrap();assert!(step.ready().unwrap());assert!(!step.needs_compute().unwrap());
            step.response(py).unwrap();step.retire().unwrap();
            assert!(!control.pending().unwrap());control.close().unwrap();
        });
    }
    #[test]
    fn unknown_preparation_or_close_never_authorizes_compute_ack_or_retirement() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let control=NativeEmbeddingControl::new(2,None).unwrap();
            let step=entry(py,&control,Stage::Prepared,Some(prepared(Some("lost claim response"),true)));
            assert_eq!(step.uncertainty().unwrap().as_deref(),Some("lost claim response"));
            assert!(step.begin_compute().is_err());assert!(step.response(py).is_err());assert!(step.retire().is_err());
            {let mut state=control.owner.state.lock().unwrap();state.entries.get_mut(&1).unwrap().stage=Stage::Closing;}
            assert!(control.owner.reserve().unwrap().complete(Event::Closed(1,Err("close unknown".into()))).is_ok());
            control.snapshot().unwrap();assert_eq!(step.uncertainty().unwrap().as_deref(),Some("close unknown"));
            assert!(step.response(py).is_err());assert!(step.retire().is_err());assert!(control.close().is_err());
            assert!(control.owner.state.lock().unwrap().entries[&1].prepared.is_some());
        });
    }
    #[test]
    fn original_embedding_stage_waits_for_all_peers_before_compute_or_failure() {
        let row=|ready,compute,failure:Option<&str>,unknown:Option<&str>|serde_json::json!(
            {"ready":ready,"compute":compute,"failure":failure,"unknown":unknown});
        let local=row(true,true,None,None);
        for failure in [None,Some("peer prepare failed")] {
            let pending=row(false,true,failure,None);
            assert_eq!(agreed_stage(&local,&[serde_json::json!([local.clone()]),serde_json::json!([pending])],0).unwrap(),None);
            let ready=row(true,true,failure,None);
            assert_eq!(agreed_stage(&local,&[serde_json::json!([local.clone()]),serde_json::json!([ready])],0).unwrap(),
                Some(failure.into_iter().map(str::to_owned).collect()));
        }
        let unknown=row(true,true,None,Some("physical fence absent"));
        assert!(agreed_stage(&local,&[serde_json::json!([local.clone()]),serde_json::json!([unknown])],0).is_err());
        let closing=row(true,false,None,None);
        assert!(agreed_stage(&local,&[serde_json::json!([local.clone()]),serde_json::json!([closing])],0).is_err());
    }
    #[test]
    fn unknown_numerical_continuation_is_never_replayed_by_progress_or_close() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let control=NativeEmbeddingControl::new(1,None).unwrap();
            let group=py.get_type::<crate::rpc_completions::NativeRpcCompletions>()
                .call1((vec![0i64],0usize)).unwrap().extract().unwrap();
            control.bind_collective(group,1).unwrap();
            let step=entry(py,&control,Stage::Prepared,Some(prepared(None,false)));
            let locals=PyDict::new(py);
            py.run(&std::ffi::CString::new("from types import SimpleNamespace\ncalls=[]\nrequest=SimpleNamespace(rid='original',aux_info={'native_action':'describe_embedding','native_embedding_phase':1})\ndef compute(request):\n calls.append(request)\n raise RuntimeError('physical completion unknown')\n").unwrap(),Some(&locals),Some(&locals)).unwrap();
            let request=locals.get_item("request").unwrap().unwrap();
            control.owner.state.lock().unwrap().entries.get_mut(&1).unwrap().request=request.clone().unbind();
            let compute=locals.get_item("compute").unwrap().unwrap();
            assert!(control.progress_compute(py,&compute).err().unwrap().to_string().contains("physical completion unknown"));
            for _ in 0..2 {
                assert!(control.progress_compute(py,&compute).is_err());
                assert!(control.close().is_err());
                assert!(step.response(py).is_err());assert!(step.retire().is_err());
            }
            let calls=locals.get_item("calls").unwrap().unwrap();
            assert_eq!(calls.len().unwrap(),1);assert!(calls.get_item(0).unwrap().is(&request));
            assert!(control.owner.state.lock().unwrap().entries[&1].prepared.is_some());
        });
    }
    #[test]
    fn notification_failure_keeps_original_preparation_and_bounded_admission() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let control=NativeEmbeddingControl::new(1,None).unwrap();
            let step=entry(py,&control,Stage::Preparing,None);
            let ticket=control.owner.reserve().unwrap();assert!(control.owner.reserve().is_err());drop(ticket);
            assert!(control.owner.reserve().is_ok());
            assert!(control.owner.state.lock().unwrap().admit(1).is_err());
            // Draining a notification does not retire the original transaction.
            control.owner.reserve().unwrap().complete(Event::Prepared(1,Ok(prepared(None,false)))).ok().unwrap();
            control.snapshot().unwrap();
            assert!(control.owner.state.lock().unwrap().admit(1).is_err());
            control.owner.notification_failed(CompleteError::Closed(Event::Prepared(1,Ok(prepared(None,false)))));
            assert!(step.uncertainty().unwrap().is_some());assert!(step.begin_compute().is_err());
            assert!(control.owner.state.lock().unwrap().entries[&1].prepared.is_some());
        });
    }
    #[test]
    fn stopped_native_observation_marks_unknown_and_preserves_original_transaction() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let control=NativeEmbeddingControl::new(1,None).unwrap();
            let step=entry(py,&control,Stage::Closing,Some(prepared(None,false)));
            drop(AcceptedObservation {owner:control.owner.clone(),id:1,completed:false,progress:None});
            assert!(step.uncertainty().unwrap().unwrap().contains("stopped"));
            assert!(step.response(py).is_err());assert!(step.retire().is_err());assert!(control.close().is_err());
            assert!(control.owner.state.lock().unwrap().entries[&1].prepared.is_some());
        });
    }
    #[test]
    fn observed_unknown_consumes_only_notification_and_original_host_waits_again() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let module=PyModule::new(py,"embedding_progress_contract").unwrap();
            omni_native_runtime::bindings::async_loop::register(&module).unwrap();
            for failure in 0..3 {
                let host=module.getattr("NativeAsyncLoop").unwrap().call0().unwrap();
                let control=NativeEmbeddingControl::new(1,Some(&host)).unwrap();
                let step=entry(py,&control,if failure==1 {Stage::Closing}else{Stage::Preparing},
                    (failure!=0).then(||prepared(None,false)));
                let observation=control.owner.observation().unwrap().unwrap();
                control.owner.state.lock().unwrap().entries.get_mut(&1).unwrap().observation=Some(observation.clone());
                match failure {
                    0=>control.owner.notification_failed(CompleteError::Closed(Event::Prepared(1,Ok(prepared(None,false))))),
                    1=>control.owner.notification_failed(CompleteError::Notify(std::io::Error::other("lost wake"),Event::Closed(1,Ok(None)))),
                    _=>drop(AcceptedObservation {owner:control.owner.clone(),id:1,completed:false,progress:Some(observation.clone())}),
                }
                observation.signal().unwrap();
                assert!(host.call_method0("close").is_err()); // Unknown not observed yet.
                control.snapshot().unwrap();
                assert!(step.uncertainty().unwrap().is_some());
                assert!(control.owner.state.lock().unwrap().entries[&1].prepared.is_some());
                assert!(control.owner.state.lock().unwrap().entries[&1].observation.is_none());
                assert!(step.begin_compute().is_err());assert!(step.response(py).is_err());assert!(step.retire().is_err());
                assert!(control.close().is_err()); // Physical uncertainty remains authoritative.
                observation.signal().unwrap(); // A late duplicate cannot re-arm observed delivery.
                let began=std::time::Instant::now();
                host.call_method1("wait_for_progress",(40,)).unwrap();
                assert!(began.elapsed()>=std::time::Duration::from_millis(20));
                host.call_method0("close").unwrap(); // Notification owner is independently drained.
            }
        });
    }
    #[test]
    fn known_preparation_error_still_requires_original_close_before_error_reply() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let control=NativeEmbeddingControl::new(1,None).unwrap();
            let step=entry(py,&control,Stage::Prepared,Some(prepared(Some("request rejected"),false)));
            assert!(step.uncertainty().unwrap().is_none());assert_eq!(step.failure().unwrap().as_deref(),Some("request rejected"));
            step.begin_compute().unwrap();
            step.complete_compute(py,"known failure".into_pyobject(py).unwrap().into_any().unbind(),0).unwrap();
            let deadline=std::time::Instant::now()+std::time::Duration::from_secs(3);
            loop {
                control.snapshot().unwrap();if step.ready().unwrap(){break;}
                assert!(std::time::Instant::now()<deadline);
                py.without_gil(||std::thread::sleep(std::time::Duration::from_millis(1)));
            }
            assert!(step.uncertainty().unwrap().is_none());
            assert_eq!(step.response(py).unwrap().extract::<String>(py).unwrap(),"known failure");
            step.retire().unwrap();control.close().unwrap();
        });
    }
}
#[pymethods]
impl NativeEmbeddingStep {
    #[getter]
    fn ready(&self)->PyResult<bool> {self.read(|e|Ok(matches!(e.stage,Stage::Prepared|Stage::Reply|Stage::Unknown(_))))}
    #[getter]
    fn needs_compute(&self)->PyResult<bool> {self.read(|e|Ok(matches!(e.stage,Stage::Prepared)))}
    #[getter]
    fn failure(&self)->PyResult<Option<String>> {self.read(|e|Ok(e.completion_failure.clone().or_else(||e.prepared.as_ref().and_then(|v|v.failure.clone()))))}
    #[getter]
    fn uncertainty(&self)->PyResult<Option<String>> {
        self.read(|e|Ok(match &e.stage {Stage::Unknown(error)=>Some(error.clone()),_
            =>e.prepared.as_ref().filter(|v|v.uncertain).and_then(|v|v.failure.clone())}))
    }
    #[getter]
    fn request(&self,py:Python<'_>)->PyResult<Py<PyAny>> {self.read(|e|Ok(e.request.clone_ref(py)))}
    fn begin_compute(&self)->PyResult<NativeEmbeddingPreparation> {
        self.owner.check()?;
        let mut state=self.owner.state.lock().unwrap();
        let entry=state.entries.get_mut(&self.id).ok_or_else(||PyRuntimeError::new_err("embedding transaction absent"))?;
        if !matches!(entry.stage,Stage::Prepared) {return Err(PyRuntimeError::new_err("embedding compute requires confirmed native preparation"));}
        let prepared=entry.prepared.as_ref().unwrap();
        if prepared.uncertain {return Err(crate::client::NativeQuarantined::new_err("embedding preparation unconfirmed"));}
        let prepared=prepared.clone();entry.stage=Stage::Computing;Ok(prepared)
    }
    fn quarantine(&self,message:String)->PyResult<()> {
        self.owner.check()?;
        let mut state=self.owner.state.lock().unwrap();
        let entry=state.entries.get_mut(&self.id).ok_or_else(||PyRuntimeError::new_err("embedding transaction absent"))?;
        entry.stage=Stage::Unknown(message);Ok(())
    }
    fn complete_compute(&self,py:Python<'_>,response:Py<PyAny>,stream:u64)->PyResult<()> {
        self.complete_with_copy(py,response,stream,None,None)
    }
    /// Numerical callbacks return tensors only. Description/schema checking,
    /// parent-grant copy and physical close stay on this original transaction.
    #[pyo3(signature=(outputs,stream,failure=None))]
    fn complete_tensor_outputs(&self,py:Python<'_>,outputs:&Bound<'_,PyDict>,stream:u64,failure:Option<String>)->PyResult<()> {
        // Retain every source before any metadata conversion can fail. The
        // original transaction drops them only after physical close + delivery.
        {
            let mut state=self.owner.state.lock().unwrap();
            let entry=state.entries.get_mut(&self.id).ok_or_else(||PyRuntimeError::new_err("embedding transaction absent"))?;
            if !matches!(entry.stage,Stage::Computing) {return Err(PyRuntimeError::new_err("embedding compute completion is not paired"));}
            entry.numerical_outputs=Some(outputs.clone().unbind().into_any());
        }
        let request=self.request(py)?;
        let prepared=self.read(|entry|entry.prepared.clone().ok_or_else(||PyRuntimeError::new_err("embedding preparation absent")))?;
        let projected:PyResult<(serde_json::Value,Option<crate::grant::PreparedTensorCopy>)>=if failure.is_some() {Ok((serde_json::json!({}),None))} else {(|| {
            let metadata=crate::value::capture(&request.bind(py).getattr("aux_info")?)?;
            let action=metadata.get("native_action").and_then(serde_json::Value::as_str)
                .ok_or_else(||PyValueError::new_err("embedding output action absent"))?;
            if action!="describe_embedding_outputs" && action!="write_embedding_outputs" {
                return Err(PyValueError::new_err("unsupported embedding output action"));
            }
            if outputs.is_empty() {
                if prepared.output.is_some() {return Err(PyValueError::new_err("embedding writer returned no fields"));}
                return Ok((serde_json::json!({}),None));
            }
            let mut names=Vec::with_capacity(outputs.len());
            let mut specs=Vec::with_capacity(outputs.len());
            let mut bindings=Vec::with_capacity(outputs.len());
            for (index,(name,tensor)) in outputs.iter().enumerate() {
                names.push(name.extract::<String>()?);
                let device=tensor.getattr("device")?.getattr("type")?.extract::<String>()?;
                let actual_stream=if device=="cpu" {None}else{Some(stream)};
                let copy=crate::grant::TensorCopy::capture(py,tensor.clone().unbind(),actual_stream,false)?;
                let spec=copy.pending_spec()?;
                specs.push(omni_flow_data_flow_v2::tmp_param::TensorSpec::contiguous(spec.dtype,spec.shape.clone()));
                bindings.push((tensor.unbind(),index,0,actual_stream));
            }
            if action=="describe_embedding_outputs" {
                if prepared.output.is_some() {return Err(PyValueError::new_err("description phase cannot own output write grant"));}
                return Ok((serde_json::json!({"names":names,"specs":specs}),None));
            }
            if action!="write_embedding_outputs" {return Err(PyValueError::new_err("unsupported embedding output action"));}
            let bundle=metadata.get("bundle").ok_or_else(||PyValueError::new_err("embedding output bundle absent"))?;
            if bundle.get("device").and_then(serde_json::Value::as_str)!=Some("cpu") {
                return Err(PyValueError::new_err("embedding output requires the parent Host staging grant"));
            }
            let expected_names:Vec<String>=serde_json::from_value(bundle.get("logical_names").cloned().unwrap_or_default())
                .map_err(|error|PyValueError::new_err(error.to_string()))?;
            let expected:Vec<omni_flow_data_flow_v2::tmp_param::TensorSpec>=serde_json::from_value(bundle.get("specs").cloned().unwrap_or_default())
                .map_err(|error|PyValueError::new_err(error.to_string()))?;
            if names!=expected_names || specs!=expected {
                return Err(PyValueError::new_err("embedding output specification changed between description and write"));
            }
            let grant=prepared.output.clone().ok_or_else(||PyValueError::new_err("embedding output lacks its original prepared grant"))?;
            let copy=crate::grant::PreparedTensorCopy::capture_planned(py,grant,bindings,expected,None)?;
            Ok((serde_json::json!({"completed":true}),Some(copy)))
        })()};
        let (value,copy,failure)=match projected {
            Ok((value,copy))=>(value,copy,failure),
            Err(error)=>(serde_json::json!({}),None,Some(error.to_string())),
        };
        {
            let mut state=self.owner.state.lock().unwrap();
            let entry=state.entries.get_mut(&self.id).ok_or_else(||PyRuntimeError::new_err("embedding original transaction absent"))?;
            entry.native_output=Some(value);
        }
        // Numerical output stays typed in this original Entry. No response
        // class construction, JSON projection or Python transport roundtrip.
        let response=py.None();
        self.complete_with_copy(py,response,stream,copy,failure)
    }
    /// Explicit diagnostic-only builtin projection. Production delivery reads
    /// the original typed value directly and never consumes this Py object.
    #[getter]
    fn native_result(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let value=self.read(|entry| {
            if !matches!(entry.stage,Stage::Reply) {return Err(PyRuntimeError::new_err("embedding result requires confirmed physical close"))}
            Ok(serde_json::json!({"output_dict":entry.native_output.as_ref().ok_or_else(||PyRuntimeError::new_err("embedding native result absent"))?,
                "error":entry.completion_failure.as_deref().unwrap_or("")}))
        })?;
        crate::value::project(py,&value).map(Bound::unbind)
    }
    #[getter]
    fn response(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        self.read(|e|if matches!(e.stage,Stage::Reply) {Ok(e.response.as_ref().unwrap().clone_ref(py))}
            else {Err(PyRuntimeError::new_err("embedding response requires confirmed physical close"))})
    }
    fn retire(&self)->PyResult<()> {
        self.owner.check()?;
        let native_sender=self.owner.sender.lock().unwrap().is_some();
        let removed={let mut state=self.owner.state.lock().unwrap();
            if !state.entries.get(&self.id).is_some_and(|e|matches!(e.stage,Stage::Reply)
                && (!native_sender || e.delivery.accepted)) {
                return Err(PyRuntimeError::new_err("embedding retirement requires a confirmed reply"));
            }
            state.entries.remove(&self.id)};
        drop(removed);Ok(())
    }
}

impl NativeEmbeddingStep {
    fn complete_with_copy(&self,py:Python<'_>,response:Py<PyAny>,stream:u64,copy:Option<crate::grant::PreparedTensorCopy>,failure:Option<String>)->PyResult<()> {
        self.owner.check()?;
        let completion=self.owner.reserve()?;
        let observation=self.owner.observation()?;
        let progress=observation.clone();
        let prepared={let mut state=self.owner.state.lock().unwrap();
            let entry=state.entries.get_mut(&self.id).ok_or_else(||PyRuntimeError::new_err("embedding transaction absent"))?;
            if !matches!(entry.stage,Stage::Computing) {return Err(PyRuntimeError::new_err("embedding compute completion is not paired"));}
            entry.observation=observation;entry.response=Some(response);entry.completion_failure=failure;
            entry.stage=Stage::Closing;entry.prepared.as_ref().unwrap().clone()};
        let owner=self.owner.clone();let id=self.id;
        let ordinal=self.read(|entry|Ok(entry.ordinal))?;
        let frontier=py.without_gil(||match prepared.phase.as_ref() {
            Some(phase)=>phase.record_completion(stream),
            None=>serving_computation::record_numerical_completion(ordinal,stream),
        });
        // The original phase waits for the actual compute stream before its
        // MM completion, then the original grant closes. Unknown retains both
        // objects in the existing transaction and never yields a reply.
        let accepted=omni_native_runtime::task::Task::try_spawn_background(async move {
            let mut observation=AcceptedObservation {owner:owner.clone(),id,completed:false,progress:progress.clone()};
            let phase=async move {
                // Capture_planned has accepted no copy IO. A failed/unknown
                // numerical frontier must not start new reads of its sources.
                frontier.await?;
                let copied=match copy {Some(copy)=> {
                    let (result,physical)=copy.run_outcome().await;
                    if !physical {Err(omni_flow_data_flow_v2::DataFlowError::Quarantined(
                        "embedding output copy physical completion unconfirmed".into()))}
                    else {result.map_err(|error|omni_flow_data_flow_v2::DataFlowError::OperationFailed(error.diagnostic_owned()))}
                },None=>Ok(())};
                copied
            };
            let close=async move {match &prepared.output {Some(output)=>output.close_native_owned().await,None=>Ok(())}};
            let result=finish_io(phase,close).await;
            if let Err(failure)=completion.complete(Event::Closed(id,result)) {
                owner.notification_failed(failure);
            }
            owner.signal(id,progress.as_ref());
            observation.completed=true;
        });
        if let Err(error)=accepted {self.quarantine(format!("embedding close admission: {error}"))?;return Err(PyRuntimeError::new_err(error));}
        Ok(())
    }
}

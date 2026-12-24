//! Native publication receipt owner. Sources remain retained until physical ACK;
//! settlement never dispatches Python completion callbacks.
use omni_native_runtime::{io::retention::RetentionMap};
use omni_native_runtime::bindings::{python::PythonBoundary as _};
use pyo3::{prelude::*,exceptions::{PyRuntimeError,PyValueError}};
use std::{collections::{HashMap,HashSet,VecDeque},sync::{Arc,Mutex},time::{Duration,Instant}};
type Object=Arc<Py<PyAny>>;
use crate::sequence_cleanup::Failure;
use omni_flow_data_flow_v2::DataFlowError;
type Outcome=(u64,Option<Failure>);
fn state_error(error:impl ToString)->Failure {DataFlowError::Io(std::io::Error::other(error.to_string())).into()}
/// Only the original receipt's typed result can certify its physical fence.
/// A legacy Python payload is rejected by native consumers, so cannot release
/// its source merely because its submission promise resolved.
fn unconfirmed(error:&Failure)->bool {
    match error {
        Failure::Native(error)=>matches!(&**error,DataFlowError::Quarantined(_)|DataFlowError::Io(_)),
        Failure::Python(_)=>true,
        Failure::Group(_,errors)=>errors.iter().any(unconfirmed),
    }
}
fn merge_failure(previous:Option<Failure>,error:Failure)->Option<Failure> {
    match previous.and_then(Failure::publication) {
        // Preserve the original first diagnostic, but never conceal a later
        // unconfirmed fence behind a settled failure.
        Some(previous) if unconfirmed(&error) && !unconfirmed(&previous)=>Some(Failure::Group(
            "sequence publication and physical completion failed",vec![previous,error])),
        Some(previous)=>Some(previous),
        None=>Some(error),
    }
}
#[derive(Clone)]
struct Pending {
    completion:crate::publication::PublicationFuture,
    // Retain source tensors through the physical fence, including error paths.
    _source:Object,
    endpoints:Result<(String,String,Option<usize>,Option<usize>),Failure>,
}
impl Pending {
    fn capture(completion:crate::publication::PublicationFuture,source:Py<PyAny>,py:Python<'_>)->Self {
        let endpoints=Self::endpoints(source.bind(py));
        Self {completion,_source:Arc::new(source),endpoints}
    }
    fn endpoints(value:&Bound<'_,PyAny>)->Result<(String,String,Option<usize>,Option<usize>),Failure> {
        (|| -> PyResult<_> {
            let session=value.getattr("session_id")?.extract::<String>()?;
            let request=value.getattr("request_id")?.extract::<String>()?;
            let history=value.getattr("history")?;
            let mut rows=None;
            for item in history.call_method0("values")?.try_iter()? {
                let item=item?;
                let count=if item.is_instance_of::<pyo3::types::PyDict>() && item.contains("segments")? {
                    item.get_item("rows")?.extract::<usize>()?
                } else {item.len()?};
                if rows.is_some_and(|previous|previous!=count) {
                    return Err(PyRuntimeError::new_err("acknowledged history publication has inconsistent row counts"));
                }
                rows=Some(count);
            }
            let history=rows.map(|rows|value.getattr("history_start")?.extract::<usize>()?.checked_add(rows)
                .ok_or_else(||PyValueError::new_err("history endpoint overflow"))).transpose()?;
            let end=value.getattr("kv_end")?.extract::<usize>()?;
            let kv=if end!=0 || value.getattr("page_ids")?.is_truthy()? {Some(end)} else {None};
            Ok((session,request,history,kv))
        })().map_err(Failure::from)
    }
}
/// Captured Compute inputs, not a second publication or lifetime authority.
/// The original sequence IO queue retains the source through its physical ACK.
pub(crate) struct CapturedRequest {
    source:Object,
    endpoints:Result<(String,String,Option<usize>,Option<usize>),Failure>,
    session:String,
    request:String,
    operation:crate::publication::CapturedPublication,
}
impl CapturedRequest {
    pub(crate) fn capture(py:Python<'_>,source:Py<PyAny>,metadata:&str,types:&omni_native_runtime::bindings::errors::PhysicalFailureTypes)->PyResult<Self> {
        let value=source.bind(py);
        let session=value.getattr("session_id")?.extract()?;
        let request=value.getattr("request_id")?.extract()?;
        let endpoints=Pending::endpoints(value);
        let operation=crate::publication::CapturedPublication::capture(py,value,metadata,types)?;
        Ok(Self {source:Arc::new(source),endpoints,session,request,operation})
    }
    pub(crate) async fn discard(self)->Result<(),Failure> {self.operation.discard().await}
}

#[derive(Default)]
struct Session {
    pending:VecDeque<Arc<Pending>>,
    staged:HashMap<String,Object>,
    lengths:HashMap<String,(Option<usize>,Option<usize>)>,
    generation:u64,
}
#[derive(Default)]
struct State {sessions:HashMap<String,Session>,next:u64}
#[pyclass(name="NativeSequenceIOState")]
#[derive(Clone)]
pub struct SequenceIOState {pid:u32,state:Arc<Mutex<State>>,settlement:omni_native_runtime::bindings::keyed_gate::KeyedGate,outcomes:Arc<RetentionMap<String,Outcome>>,
    failure_types:Option<Arc<omni_native_runtime::bindings::errors::PhysicalFailureTypes>>}
impl Drop for SequenceIOState {
    fn drop(&mut self) {if self.pid!=std::process::id() {std::mem::forget(self.state.clone());}}
}
impl SequenceIOState {
    fn native()->Self {
        let state=Arc::new(Mutex::new(State::default()));let weak=Arc::downgrade(&state);
        let outcomes=RetentionMap::with_expiry(move |key:String,_,(generation,_):Outcome| {
            let Some(state)=weak.upgrade() else {return};
            let retired={let mut state=state.lock().unwrap();
                let Some(session)=state.sessions.get_mut(&key) else {return};
                if session.generation!=generation || !session.pending.is_empty() {return;}
                session.lengths.clear();
                if session.staged.is_empty() {state.sessions.remove(&key)} else {None}
            };
            drop(retired);
        });
        Self {pid:std::process::id(),state,settlement:Default::default(),outcomes:Arc::new(outcomes),failure_types:None}
    }
    fn submission_failure(&self,py:Python<'_>,error:&PyErr)->Failure {
        match &self.failure_types {
            Some(types)=>Failure::capture_submission(py,types,error),
            None=>DataFlowError::Quarantined("SDK publication error classification was not bound at startup".into()).into(),
        }
    }
    pub(crate) async fn publish_owned(&self,provider:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,captured:CapturedRequest)->Result<(),Failure> {
        self.check_owned()?;
        let CapturedRequest {source,endpoints,session,request,operation}=captured;
        let begin=(|| {
            let completed=self.outcomes.get(&session).map_err(state_error)?;
            if completed.is_none() {self.expired_metadata(&session);}
            if completed.is_some_and(|(_,(_,error))|error.is_none()) {self.outcomes.remove(&session).map_err(state_error)?;}
            self.outcomes.protect(session.clone(),true).map_err(state_error)?;
            self.state.lock().unwrap().sessions.entry(session.clone()).or_default().generation=0;
            Ok::<_,Failure>(())
        })();
        if let Err(error)=begin {
            let mut errors=vec![error];
            if let Err(error)=operation.discard().await {errors.push(error);}
            return Failure::combine("publication preparation and input drain failed",errors,false);
        }
        let result=operation.submit(publications,&request,&session).await;
        let completion=match &result {
            Ok(receipt)=>receipt.clone(),
            Err(error)=>crate::publication::PublicationFuture::failed_owned(error.clone()),
        };
        // Register before exposing submission. Even a provider registration
        // error must leave the physical receipt in this original drain queue.
        let tracked=provider.track_publication_owned((request,session.clone()),completion.clone());
        self.state.lock().unwrap().sessions.entry(session).or_default().pending.push_back(Arc::new(Pending {
            completion,_source:source,endpoints,
        }));
        result?;
        tracked
    }
    fn check(&self)->PyResult<()> {if self.pid==std::process::id() {Ok(())} else {Err(PyRuntimeError::new_err("sequence IO owner inherited across fork"))}}
    fn check_owned(&self)->Result<(),Failure> {
        if self.pid==std::process::id() {Ok(())} else {Err(state_error("sequence IO owner inherited across fork"))}
    }
    pub(crate) async fn release_owned(&self, session: String, request: String,
        provider: &crate::sequence_provider_state::ProviderState,
        publications: &crate::publication::PublicationRegistry,
        provider_owner: Option<u64>) -> Result<(),Failure> {
        let mut errors=self.sync_owned(session.clone(),provider,publications,provider_owner).await.err().into_iter().collect::<Vec<_>>();
        match provider.finish_owned((request.clone(),session.clone()),publications,false,provider_owner,true).await {
            Err(error)=>errors.push(error),
            Ok(())=>{
                self.release_native(&session,&request);
                errors=errors.into_iter().filter_map(Failure::publication).collect();
            }
        }
        Failure::combine("sequence drain and release failed",errors,false)
    }
    pub(crate) fn lengths_owned(&self,session:&str,request:&str)->Result<(Option<usize>,Option<usize>),Failure> {
        self.check_owned()?;
        Ok(self.state.lock().unwrap().sessions.get(session)
            .and_then(|entry|entry.lengths.get(request).copied()).unwrap_or_default())
    }
    pub(crate) fn lengths_native(&self,session:&str,request:&str)->PyResult<(Option<usize>,Option<usize>)> {
        self.lengths_owned(session,request).map_err(Failure::into_python)
    }
    async fn settle_owned(&self,session:String)->Result<(),Failure> {
        self.check_owned()?;
        let _settlement=self.settlement.lease_native(session.clone(),None).await.map_err(state_error)?;
        let mut failure:Option<Failure>=None;
        // This call-local set is only a drain cursor. The original queue keeps
        // every unconfirmed receipt and its source; no retry owner is created.
        let mut observed_unknown=HashSet::new();
        loop {
            let pending={
                let state=self.state.lock().unwrap();
                let queue=state.sessions.get(&session).map(|entry|&entry.pending);
                let pending=queue.and_then(|queue|queue.iter().find(|pending|
                    !observed_unknown.contains(&(Arc::as_ptr(pending) as usize))).cloned());
                if pending.is_none() && queue.is_none_or(|queue|queue.is_empty()) {
                    self.outcomes.protect(session.clone(),false).map_err(state_error)?;
                }
                pending
            };
            let Some(pending)=pending else {break;};
            let lengths=pending.completion.native_handle().lengths().await.map_err(|error| {
                let error=Failure::from(error);
                // Rejection of a Python-bearing framework receipt is itself
                // native Unknown, never a Python diagnostic claiming an ACK.
                let error=match error.native_only() {Ok(())=>error,Err(poison)=>poison.into()};
                // Receipt-observer IO errors (including a stopped producer)
                // contain no physical ACK. Preserve their original diagnostic
                // and expose a typed Unknown to downstream cleanup owners.
                fn observer_io(error:&Failure)->bool {match error {
                    Failure::Native(error)=>matches!(&**error,DataFlowError::Io(_)),
                    Failure::Group(_,errors)=>errors.iter().any(observer_io),
                    Failure::Python(_)=>false,
                }}
                if observer_io(&error) {
                    Failure::Group("publication physical completion unconfirmed",vec![error,
                        DataFlowError::Quarantined("original publication receipt has no confirmed physical completion".into()).into()])
                } else {error}
            });
            let physical_unknown=lengths.as_ref().err().is_some_and(unconfirmed);
            let result:Result<(),Failure>=async {
                let lengths=lengths?;
                let (target,request,history,kv)=pending.endpoints.as_ref().map_err(Clone::clone)?;
                let (history,kv)=lengths.map(|(h,k)|(Some(h),Some(k))).unwrap_or((*history,*kv));
                let mut state=self.state.lock().unwrap();
                let confirmed=state.sessions.entry(target.clone()).or_default().lengths.entry(request.clone()).or_default();
                if history.is_some() {confirmed.0=history;} if kv.is_some() {confirmed.1=kv;}
                Ok(())
            }.await;
            if let Err(error)=result {failure=merge_failure(failure,error);}
            if physical_unknown {
                // Poll each receipt at most once in this drain, then continue
                // to independent accepted work. A later explicit retry may
                // observe the same receipt again; it never spins here.
                observed_unknown.insert(Arc::as_ptr(&pending) as usize);
            } else {
                let retired={let mut state=self.state.lock().unwrap();
                    state.sessions.get_mut(&session).and_then(|entry|
                        entry.pending.iter().position(|current|Arc::ptr_eq(current,&pending))
                            .and_then(|index|entry.pending.remove(index)))};
                drop(retired);
            }
            drop(pending);
        }
        failure.map_or(Ok(()),Err)
    }
    #[cfg(test)]
    async fn settle_native(&self,session:String)->PyResult<()> {
        self.settle_owned(session).await.map_err(Failure::into_python)
    }
    pub(crate) async fn sync_owned(&self,session:String,provider:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,provider_owner:Option<u64>)->Result<(),Failure> {
        self.check_owned()?;
        let completed=self.outcomes.get(&session).map_err(state_error)?;
        if completed.is_none() {self.expired_metadata(&session);}
        let mut failure=provider.sync_owned(session.clone(),publications,provider_owner,true).await.err();
        if let Err(error)=self.settle_owned(session.clone()).await {
            failure=merge_failure(failure,error);
        }
        let previous=completed.as_ref().and_then(|(_,(_,error))|error.as_ref());
        let mut preserve_previous=false;
        if let Some(previous)=previous {
            failure=failure.and_then(Failure::publication)
                .or_else(||{preserve_previous=true;Some(previous.clone())});
        }
        if let Some(error)=failure {
            if let Some(real)=error.clone().publication() {
                let preserve=preserve_previous.then(||completed.as_ref().unwrap().0);
                self.complete_owned(session,Some(real),preserve,Duration::from_secs(3600))?;
            }
            return Err(error);
        }
        self.complete_owned(session,None,None,Duration::from_secs(3600))
    }
    pub(crate) async fn sync_native(&self,session:String,provider:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,provider_owner:Option<u64>)->PyResult<()> {
        self.sync_owned(session,provider,publications,provider_owner).await.map_err(Failure::into_python)
    }
    fn fold_native(&self,request:Py<PyAny>,session:String,key:String)->PyResult<(Py<PyAny>,Option<Py<PyAny>>)> {
            let staged=self.state.lock().unwrap().sessions.get(&session).and_then(|entry|entry.staged.get(&key).cloned());
            omni_native_runtime::bindings::python::with_python(|py| {
                let Some(staged)=staged else {return Ok((request,None));};
                let purpose=request.bind(py).getattr("purpose")?.extract::<String>()?;
                if !matches!(purpose.as_str(),"generate"|"allocation") {return Ok((request,Some(staged.clone_ref(py))));}
                let value=staged.bind(py);let history=value.getattr("history")?;let mut rows=None;
                for field in history.call_method0("values")?.try_iter()? {
                    let field=field?;
                    let count=if field.is_instance_of::<pyo3::types::PyDict>() && field.contains("segments")? {
                        field.get_item("rows")?.extract::<usize>()?
                    } else {field.len()?};
                    if rows.is_some_and(|prior|prior!=count) {return Err(PyValueError::new_err("staged history fields have inconsistent row counts"));}
                    rows=Some(count);
                }
                let rows=rows.ok_or_else(||PyValueError::new_err("staged history must contain input rows"))?;
                let fields=pyo3::types::PyDict::new(py);
                for (target,source) in [("parent_lease","lease"),("input_tensors","history"),("input_metadata","history_metadata"),("input_start","history_start")] {
                    fields.set_item(target,value.getattr(source)?)?;
                }
                fields.set_item("extend_len",rows)?;
                let prepared=py.import("dataclasses")?.getattr("replace")?.call((request,),Some(&fields))?.unbind();
                Ok((prepared,Some(staged.clone_ref(py))))
            })
    }
    fn complete_owned(&self,session:String,failure:Option<Failure>,preserve:Option<u64>,retention:Duration)->Result<(),Failure> {
        let generation={let mut state=self.state.lock().unwrap();
            state.next=state.next.checked_add(1).ok_or_else(||state_error("sequence outcome identity exhausted"))?;
            let generation=state.next;state.sessions.entry(session.clone()).or_default().generation=generation;generation};
        self.outcomes.replace(session,(generation,failure),retention,preserve).map(|_|()).map_err(state_error)
    }
    fn release_native(&self,session:&str,request:&str) {
        let retired={let mut state=self.state.lock().unwrap();state.sessions.get_mut(session).and_then(|entry| {
            entry.lengths.remove(request);entry.staged.remove(request)})};drop(retired);
    }
    fn expired_metadata(&self,session:&str) {
        // A deadline worker can remove the outcome before entering its expiry
        // callback. Readers that observed absence finish the same retirement.
        let retired={let mut state=self.state.lock().unwrap();
            let Some(entry)=state.sessions.get_mut(session) else {return};
            if entry.generation==0 || !entry.pending.is_empty() {return;}
            entry.lengths.clear();entry.generation=0;
            if entry.staged.is_empty() {state.sessions.remove(session)} else {None}
        };drop(retired);
    }
}
/// A view of the existing IO lane, not another registry or lifecycle owner.
#[pyclass(name="NativeSequencePrepareContext")]
#[derive(Clone)]
pub struct PrepareContext {
    state:SequenceIOState,provider:crate::sequence_provider_state::ProviderState,
    publications:crate::publication::PublicationRegistry,gate:omni_native_runtime::bindings::keyed_gate::KeyedGate,
    owner:Option<u64>,provider_owner:Option<u64>,
}
pub(crate) struct PreparedInput {
    pub request:Py<PyAny>,staged:Option<Py<PyAny>>,state:SequenceIOState,
    _lane:omni_native_runtime::bindings::keyed_gate::Guard,
}
impl PreparedInput {
    pub(crate) fn finish(self)->PyResult<()> {
        omni_native_runtime::bindings::python::with_python(|py|self.state.finish_prepare(py,self.request.bind(py),self.staged))
    }
}
impl PrepareContext {
    pub(crate) async fn enter_lane(&self,session:String)->PyResult<omni_native_runtime::bindings::keyed_gate::Guard> {
        self.state.check()?;
        let lane=self.gate.lease_native(session.clone(),self.owner).await.map_err(PyRuntimeError::new_err)?;
        self.state.sync_native(session,&self.provider,&self.publications,self.provider_owner).await?;
        Ok(lane)
    }
    pub(crate) fn check_provider(&self,provider:&crate::sequence_provider_state::ProviderState)->PyResult<()> {
        if self.provider.same_owner(provider) {Ok(())} else {Err(PyValueError::new_err("prepare context belongs to another provider"))}
    }
    pub(crate) async fn enter(&self,request:Py<PyAny>)->PyResult<PreparedInput> {
        self.state.check()?;
        let (session,key)=omni_native_runtime::bindings::python::with_python(|py|Ok::<_,PyErr>((
            request.bind(py).getattr("session_id")?.extract::<String>()?,request.bind(py).getattr("request_id")?.extract::<String>()?)))?;
        let lane=self.enter_lane(session.clone()).await?;
        let (request,staged)=self.state.fold_native(request,session,key)?;
        Ok(PreparedInput {request,staged,state:self.state.clone(),_lane:lane})
    }
}
#[pymethods]
impl PrepareContext {
    #[new]
    #[pyo3(signature=(state,provider,publications,gate,owner=None,provider_owner=None))]
    fn new(state:&SequenceIOState,provider:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,gate:&omni_native_runtime::bindings::keyed_gate::KeyedGate,
        owner:Option<u64>,provider_owner:Option<u64>)->Self {
        Self {state:state.clone(),provider:provider.clone(),publications:publications.clone(),gate:gate.clone(),owner,provider_owner}
    }
}
#[pymethods]
impl SequenceIOState {
    #[new]
    fn new(py:Python<'_>)->PyResult<Self> {
        let mut state=Self::native();
        state.failure_types=Some(Arc::new(crate::client::physical_failure_types(py)?));
        Ok(state)
    }

    fn completed(&self,py:Python<'_>,session:String)->PyResult<Option<(u64,Option<Py<PyAny>>)>> {
        self.check()?;
        let value=py.without_gil(|| -> Result<_, &'static str> {
            let value=self.outcomes.get(&session)?;
            if value.is_none() {self.expired_metadata(&session);}
            Ok(value)
        }).map_err(PyRuntimeError::new_err)?;
        Ok(value.map(|(token,(_,failure))|(token,failure.map(|value|value.into_python().into_value(py).into_any()))))
    }
    #[pyo3(signature=(session,failure=None,preserve=None,retention_seconds=3600.0))]
    fn complete(&self,py:Python<'_>,session:String,failure:Option<Py<PyAny>>,preserve:Option<u64>,retention_seconds:f64)->PyResult<()> {
        self.check()?;
        let retention=Duration::try_from_secs_f64(retention_seconds).map_err(|_|PyValueError::new_err("invalid outcome retention"))?;
        Instant::now().checked_add(retention).ok_or_else(||PyValueError::new_err("outcome retention deadline overflow"))?;
        if failure.as_ref().is_some_and(|value|!value.bind(py).is_instance_of::<pyo3::exceptions::PyBaseException>()) {return Err(PyValueError::new_err("outcome failure must be an exception"));}
        let failure=failure.map(|value|Failure::Python(Arc::new(
            omni_native_runtime::bindings::python::capture_error(PyErr::from_value(value.into_bound(py))))));
        py.without_gil(||self.complete_owned(session,failure,preserve,retention)).map_err(Failure::into_python)
    }

    fn begin_publish(&self,py:Python<'_>,session:String)->PyResult<()> {
        self.check()?;
        py.without_gil(|| -> Result<(), &'static str> {
            let completed=self.outcomes.get(&session)?;
            if completed.is_none() {self.expired_metadata(&session);}
            if completed.is_some_and(|(_,(_,error))|error.is_none()) {self.outcomes.remove(&session)?;}
            self.outcomes.protect(session.clone(),true)?;
            self.state.lock().unwrap().sessions.entry(session).or_default().generation=0;
            Ok(())
        }).map_err(PyRuntimeError::new_err)
    }
    pub(crate) fn publish(&self,py:Python<'_>,provider:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,request:Py<PyAny>,metadata_json:&str)->PyResult<Py<PyAny>> {
        self.check()?;
        let session=request.bind(py).getattr("session_id")?.extract::<String>()?;
        self.begin_publish(py,session.clone())?;
        match provider.publish(py,publications,request.bind(py),metadata_json) {
            Ok(object)=>{
                let receipt=object.bind(py).extract::<PyRef<'_,crate::publication::PublicationFuture>>()?.clone();
                self.enqueue(py,session,&receipt,request)?;Ok(object)
            }
            Err(error)=>{
                self.enqueue_failure(py,session,error.clone_ref(py).into_value(py).into_any(),request)?;
                Err(error)
            }
        }
    }
    fn enqueue(&self,py:Python<'_>,session:String,completion:&crate::publication::PublicationFuture,source:Py<PyAny>)->PyResult<()> {
        self.check()?;
        let pending=Arc::new(Pending::capture(completion.clone(),source,py));
        py.without_gil(|| -> Result<(), &'static str> {
            let mut state=self.state.lock().unwrap();
            self.outcomes.protect(session.clone(),true)?;
            state.sessions.entry(session).or_default().pending.push_back(pending);Ok(())
        }).map_err(PyRuntimeError::new_err)
    }
    fn enqueue_failure(&self,py:Python<'_>,session:String,failure:Py<PyAny>,source:Py<PyAny>)->PyResult<()> {
        if !failure.bind(py).is_instance_of::<pyo3::exceptions::PyBaseException>() {
            return Err(PyValueError::new_err("publication failure must be an exception"));
        }
        let error=PyErr::from_value(failure.into_bound(py));
        let completion=crate::publication::PublicationFuture::failed_owned(self.submission_failure(py,&error));
        self.enqueue(py,session,&completion,source)
    }
    #[pyo3(signature=(session,provider,publications,gate,event_loop,port,owner=None,provider_owner=None))]
    fn sync_async(&self,py:Python<'_>,session:String,provider:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,gate:&omni_native_runtime::bindings::keyed_gate::KeyedGate,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        owner:Option<u64>,provider_owner:Option<u64>)->PyResult<Py<PyAny>> {
        self.check()?;let state=self.clone();let provider=provider.clone();let publications=publications.clone();let gate=gate.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                let _lane=gate.lease_native(session.clone(),owner).await.map_err(PyRuntimeError::new_err)?;
                state.sync_native(session,&provider,&publications,provider_owner).await
            },|(),py|Ok(true.into_pyobject(py)?.to_owned().into_any().unbind()),|error|error,||Ok(()))
    }
    #[pyo3(signature=(session,request,provider,publications,gate,event_loop,port,owner=None,provider_owner=None))]
    fn release_async(&self,py:Python<'_>,session:String,request:String,provider:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,gate:&omni_native_runtime::bindings::keyed_gate::KeyedGate,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        owner:Option<u64>,provider_owner:Option<u64>)->PyResult<Py<PyAny>> {
        self.check()?;let state=self.clone();let provider=provider.clone();let publications=publications.clone();let gate=gate.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                let _lane=gate.lease_native(session.clone(),owner).await.map_err(PyRuntimeError::new_err)?;
                state.release_owned(session,request,&provider,&publications,provider_owner).await.map_err(Failure::into_python)
            },|(),py|Ok(py.None()),|error|error,||Ok(()))
    }
    #[pyo3(signature=(request,provider,publications,gate,event_loop,port,owner=None,provider_owner=None))]
    fn prepare_input_async(&self,py:Python<'_>,request:Py<PyAny>,provider:&crate::sequence_provider_state::ProviderState,
        publications:&crate::publication::PublicationRegistry,gate:&omni_native_runtime::bindings::keyed_gate::KeyedGate,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        owner:Option<u64>,provider_owner:Option<u64>)->PyResult<Py<PyAny>> {
        self.check()?;let state=self.clone();let provider=provider.clone();let publications=publications.clone();let gate=gate.clone();
        let session=request.bind(py).getattr("session_id")?.extract::<String>()?;
        let key=request.bind(py).getattr("request_id")?.extract::<String>()?;
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            let _lane=gate.lease_native(session.clone(),owner).await.map_err(PyRuntimeError::new_err)?;
            state.sync_native(session.clone(),&provider,&publications,provider_owner).await?;
            state.fold_native(request,session,key)
        },|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),|error|error,||Ok(()))
    }
    #[pyo3(signature=(request,staged))]
    pub(crate) fn finish_prepare(&self,py:Python<'_>,request:&Bound<'_,PyAny>,staged:Option<Py<PyAny>>)->PyResult<()> {
        self.check()?;let Some(staged)=staged else {return Ok(());};
        if !request.getattr("parent_lease")?.eq(staged.bind(py).getattr("lease")?)? {return Ok(());}
        let session=request.getattr("session_id")?.extract::<String>()?;
        let key=request.getattr("request_id")?.extract::<String>()?;let identity=staged.as_ptr() as usize;
        let retired=py.without_gil(|| {
            let mut state=self.state.lock().unwrap();let entry=state.sessions.get_mut(&session)?;
            if entry.staged.get(&key).is_some_and(|current|current.as_ptr() as usize==identity) {entry.staged.remove(&key)} else {None}
        });drop(retired);Ok(())
    }
    fn stage(&self,py:Python<'_>,session:String,request:String,value:Py<PyAny>)->PyResult<()> {
        self.check()?;
        py.without_gil(|| {let mut state=self.state.lock().unwrap();let staged=&mut state.sessions.entry(session).or_default().staged;
            if staged.contains_key(&request) {return Err("input rows already staged for this request");}
            staged.insert(request,Arc::new(value));Ok(())}).map_err(PyRuntimeError::new_err)
    }
    fn staged(&self,py:Python<'_>,session:String,request:String)->PyResult<Option<Py<PyAny>>> {
        self.check()?;
        Ok(py.without_gil(||self.state.lock().unwrap().sessions.get(&session).and_then(|entry|entry.staged.get(&request).cloned())).map(|value|value.clone_ref(py)))
    }
    fn unstage(&self,py:Python<'_>,session:String,request:String)->PyResult<()> {
        self.check()?;
        py.without_gil(|| {let retired=self.state.lock().unwrap().sessions.get_mut(&session).and_then(|entry|entry.staged.remove(&request));drop(retired);});Ok(())
    }
    fn lengths(&self,py:Python<'_>,session:String,request:String)->PyResult<(Option<usize>,Option<usize>)> {
        py.without_gil(||self.lengths_native(&session,&request))
    }
    #[pyo3(signature=(session,request,history=None,kv=None))]
    fn confirm(&self,py:Python<'_>,session:String,request:String,history:Option<usize>,kv:Option<usize>)->PyResult<()> {
        self.check()?;
        py.without_gil(|| {let mut state=self.state.lock().unwrap();let lengths=state.sessions.entry(session).or_default().lengths.entry(request).or_default();
            if history.is_some() {lengths.0=history;}if kv.is_some() {lengths.1=kv;}});Ok(())
    }
    fn release(&self,py:Python<'_>,session:String,request:String)->PyResult<()> {
        self.check()?;
        py.without_gil(||self.release_native(&session,&request));Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn native_settlement_preserves_failure_without_python() {
        use super::*;
        let state=SequenceIOState::native();
        let provider=crate::sequence_provider_state::ProviderState::default();
        let publications=crate::publication::PublicationRegistry::default();
        let original=Arc::new(DataFlowError::Invalid("publication failed".into()));
        publications.remember_errors_owned("s",vec![Failure::Native(original.clone())]).unwrap_err();
        omni_native_runtime::task::block_on(async {
            let failure=state.sync_owned("s".into(),&provider,&publications,None).await.unwrap_err();
            assert!(matches!(failure,Failure::Native(ref error) if Arc::ptr_eq(error,&original)));
            let token=state.outcomes.get(&"s".into()).unwrap().unwrap().0;
            // With no new failure, retain the original outcome and deadline.
            let empty=crate::publication::PublicationRegistry::default();
            let repeated=state.sync_owned("s".into(),&provider,&empty,None).await.unwrap_err();
            assert!(matches!(repeated,Failure::Native(ref error) if Arc::ptr_eq(error,&original)));
            assert!(state.outcomes.get(&"s".into()).unwrap().unwrap().0>token);
            state.sync_owned("clean".into(),&provider,&empty,None).await.unwrap();
            state.release_owned("clean".into(),"r".into(),&provider,&empty,None).await.unwrap();
        });
    }
    use super::*;
    use omni_native_runtime::{bindings::python::with_python,task::block_on};
    fn pending(completion:crate::publication::PublicationFuture,request:&str)->Arc<Pending> {
        Arc::new(Pending {completion,_source:with_python(|py|Arc::new(py.None())),
            endpoints:Ok(("session".into(),request.into(),Some(9),Some(8)))})
    }
    #[test]
    fn concurrent_settlers_keep_receipts_until_physical_ack() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        pyo3::prepare_freethreaded_python();
        let state=SequenceIOState::native();
        let (receipt,finish)=crate::publication::PublicationFuture::delayed_test_receipt();
        state.state.lock().unwrap().sessions.entry("session".into()).or_default().pending.push_back(pending(receipt,"request"));
        let mut first=Box::pin(state.settle_native("session".into()));
        let mut second=Box::pin(state.settle_native("session".into()));
        let mut context=Context::from_waker(Waker::noop());
        assert!(matches!(first.as_mut().poll(&mut context),Poll::Pending));
        assert!(matches!(second.as_mut().poll(&mut context),Poll::Pending));
        assert_eq!(state.state.lock().unwrap().sessions["session"].pending.len(),1);
        assert!(state.state.lock().unwrap().sessions["session"].lengths.is_empty());
        finish();block_on(first).unwrap();block_on(second).unwrap();
        let locked=state.state.lock().unwrap();
        assert!(locked.sessions["session"].pending.is_empty());
        assert_eq!(locked.sessions["session"].lengths["request"],(Some(9),Some(8)));
    }
    #[test]
    fn failed_receipt_cannot_skip_later_ack_or_claim_failed_lengths() {
        pyo3::prepare_freethreaded_python();
        let state=SequenceIOState::native();
        let (receipt,finish)=crate::publication::PublicationFuture::delayed_test_receipt();finish();
        let failed=crate::publication::PublicationFuture::failed_owned(DataFlowError::OperationFailed("failed IO".into()).into());
        {
            let mut locked=state.state.lock().unwrap();let session=locked.sessions.entry("session".into()).or_default();
            session.pending.push_back(pending(failed,"failed"));session.pending.push_back(pending(receipt,"success"));
        }
        assert!(block_on(state.settle_native("session".into())).unwrap_err().to_string().contains("failed IO"));
        let locked=state.state.lock().unwrap();let session=&locked.sessions["session"];
        assert!(session.pending.is_empty());assert!(!session.lengths.contains_key("failed"));
        assert_eq!(session.lengths["success"],(Some(9),Some(8)));
    }

    #[test]
    fn unknown_receipt_retains_original_source_and_drains_later_ack_once_per_call() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        pyo3::prepare_freethreaded_python();
        let state=SequenceIOState::native();
        let unknown=pending(crate::publication::PublicationFuture::failed_owned(
            DataFlowError::Quarantined("original fence unconfirmed".into()).into()),"unknown");
        let source=unknown._source.clone();
        let (receipt,finish)=crate::publication::PublicationFuture::delayed_test_receipt();
        {
            let mut locked=state.state.lock().unwrap();
            let session=locked.sessions.entry("session".into()).or_default();
            session.pending.push_back(unknown.clone());
            session.pending.push_back(pending(receipt,"success"));
        }
        state.outcomes.protect("session".into(),true).unwrap();
        let mut drain=Box::pin(state.settle_owned("session".into()));
        let mut context=Context::from_waker(Waker::noop());
        // The first Unknown does not return early or prevent the later real
        // receipt from being awaited. Neither source has been retired yet.
        assert!(matches!(drain.as_mut().poll(&mut context),Poll::Pending));
        assert_eq!(state.state.lock().unwrap().sessions["session"].pending.len(),2);
        finish();
        let failure=block_on(drain).unwrap_err();
        assert!(matches!(failure,Failure::Native(ref error) if matches!(&**error,DataFlowError::Quarantined(_))));
        {
            let locked=state.state.lock().unwrap();let session=&locked.sessions["session"];
            assert_eq!(session.pending.len(),1);
            assert!(Arc::ptr_eq(&session.pending[0],&unknown));
            assert!(Arc::ptr_eq(&session.pending[0]._source,&source));
            assert!(!session.lengths.contains_key("unknown"));
            assert_eq!(session.lengths["success"],(Some(9),Some(8)));
        }
        // A retry observes the same original failed receipt once and returns
        // immediately, with no busy loop, replacement receipt or source drop.
        let mut retry=Box::pin(state.settle_owned("session".into()));
        assert!(matches!(retry.as_mut().poll(&mut context),Poll::Ready(Err(ref error)) if unconfirmed(error)));
        assert!(Arc::ptr_eq(&state.state.lock().unwrap().sessions["session"].pending[0],&unknown));
        state.complete_owned("session".into(),None,None,Duration::ZERO).unwrap();
        assert!(state.outcomes.get(&"session".into()).unwrap().is_some());
    }
    #[test]
    fn stopped_observer_and_rejected_python_receipts_are_native_unknown() {
        pyo3::prepare_freethreaded_python();
        let python=with_python(|_|Failure::from(PyRuntimeError::new_err("legacy failure")));
        for failure in [DataFlowError::Io(std::io::Error::other("native receipt producer stopped")).into(),python] {
            let state=SequenceIOState::native();
            let original=pending(crate::publication::PublicationFuture::failed_owned(failure),"unknown");
            state.state.lock().unwrap().sessions.entry("session".into()).or_default().pending.push_back(original.clone());
            let failure=block_on(state.settle_owned("session".into())).unwrap_err();
            failure.native_only().unwrap();
            assert!(unconfirmed(&failure));
            assert!(with_python(|py|crate::client::physical_failure_types(py).unwrap().unconfirmed(py,&failure.into_python()).unwrap()));
            assert!(Arc::ptr_eq(&state.state.lock().unwrap().sessions["session"].pending[0],&original));
        }
    }
    #[test]
    fn prior_settled_provider_failure_cannot_hide_unconfirmed_io() {
        pyo3::prepare_freethreaded_python();
        let state=SequenceIOState::native();
        let provider=crate::sequence_provider_state::ProviderState::default();
        let publications=crate::publication::PublicationRegistry::default();
        publications.remember_errors_owned("session",vec![DataFlowError::OperationFailed("original failure".into()).into()]).unwrap_err();
        let original=pending(crate::publication::PublicationFuture::failed_owned(
            DataFlowError::Quarantined("physical fence unconfirmed".into()).into()),"unknown");
        state.state.lock().unwrap().sessions.entry("session".into()).or_default().pending.push_back(original.clone());
        let failure=block_on(state.sync_owned("session".into(),&provider,&publications,None)).unwrap_err();
        assert!(unconfirmed(&failure));
        assert!(failure.diagnostic_owned().contains("original failure"));
        assert!(failure.diagnostic_owned().contains("physical fence unconfirmed"));
        assert!(Arc::ptr_eq(&state.state.lock().unwrap().sessions["session"].pending[0],&original));
        assert!(unconfirmed(state.outcomes.get(&"session".into()).unwrap().unwrap().1.1.as_ref().unwrap()));
    }
    #[test]
    fn sdk_submission_capture_uses_real_types_and_preserves_unknown_graph() {
        pyo3::prepare_freethreaded_python();
        with_python(|py| {
            let state=SequenceIOState::new(py).unwrap();
            for (error,category) in [
                (crate::client::NativeCancelled::new_err("cancelled"),"cancelled"),
                (crate::client::NativeOperationFailed::new_err("settled"),"settled"),
                (PyValueError::new_err("invalid"),"invalid"),
                (pyo3::exceptions::PyTypeError::new_err("invalid type"),"invalid"),
                (PyRuntimeError::new_err("ambiguous submit"),"unknown"),
            ] {
                let failure=state.submission_failure(py,&error);
                failure.native_only().unwrap();
                match (&failure,category) {
                    (Failure::Native(error),"cancelled")=>assert!(matches!(&**error,DataFlowError::Cancelled)),
                    (Failure::Native(error),"settled")=>assert!(matches!(&**error,DataFlowError::OperationFailed(_))),
                    (Failure::Native(error),"invalid")=>assert!(matches!(&**error,DataFlowError::Invalid(_))),
                    (Failure::Native(error),"unknown")=>assert!(matches!(&**error,DataFlowError::Quarantined(_))),
                    _=>panic!("lost native submission category"),
                }
            }
            let original=crate::client::NativeQuarantined::new_err("original Unknown");
            let wrapper=PyRuntimeError::new_err("wrapped");
            wrapper.set_cause(py,Some(original.clone_ref(py)));
            let captured=state.submission_failure(py,&wrapper);
            assert!(unconfirmed(&captured));
            assert!(wrapper.cause(py).unwrap().value(py).is(original.value(py)));
            let members=pyo3::types::PyList::new(py,[
                crate::client::NativeCancelled::new_err("cancelled").into_value(py),
                crate::client::NativeOperationFailed::new_err("settled failure").into_value(py),
            ]).unwrap();
            let group=PyErr::from_value(py.get_type::<pyo3::exceptions::PyBaseExceptionGroup>().call1(("mixed",members)).unwrap());
            let captured=state.submission_failure(py,&group);
            captured.native_only().unwrap();
            let real=captured.publication().unwrap();
            assert!(!unconfirmed(&real));
            assert!(matches!(real,Failure::Group(_,ref errors) if errors.len()==1 &&
                matches!(&errors[0],Failure::Native(error) if matches!(&**error,DataFlowError::OperationFailed(message) if message=="settled failure"))));
            let settled=crate::client::NativeOperationFailed::new_err("settled with historical cause");
            settled.set_cause(py,Some(original.clone_ref(py)));
            assert!(!unconfirmed(&state.submission_failure(py,&settled)));
            let members=pyo3::types::PyList::new(py,[original.clone_ref(py).into_value(py),group.into_value(py)]).unwrap();
            let group=PyErr::from_value(py.get_type::<pyo3::exceptions::PyBaseExceptionGroup>().call1(("unknown group",members)).unwrap());
            let captured=state.submission_failure(py,&group);
            assert!(unconfirmed(&captured));
            assert!(matches!(&captured,Failure::Group(_,errors) if matches!(&errors[1],
                Failure::Native(error) if matches!(&**error,DataFlowError::Quarantined(message) if message=="original Unknown"))));
            assert!(captured.diagnostic_owned().contains("settled failure"));
            // A group whose children are all settled can still carry an
            // independent Unknown cause; preserve both the marker and leaf.
            let members=pyo3::types::PyList::new(py,[
                crate::client::NativeOperationFailed::new_err("own-group-cause leaf").into_value(py)]).unwrap();
            let group=PyErr::from_value(py.get_type::<pyo3::exceptions::PyBaseExceptionGroup>().call1(("own-group-cause",members)).unwrap());
            group.set_cause(py,Some(original.clone_ref(py)));
            let captured=state.submission_failure(py,&group);
            assert!(unconfirmed(&captured));
            assert!(matches!(&captured,Failure::Group(_,errors) if errors.len()==2 && matches!(&errors[1],
                Failure::Native(error) if matches!(&**error,DataFlowError::OperationFailed(message) if message=="own-group-cause leaf"))));
            assert!(group.cause(py).unwrap().value(py).is(original.value(py)));
            let fake=py.import("builtins").unwrap().getattr("type").unwrap().call1((
                "NativeCancelled",(py.get_type::<PyRuntimeError>(),),pyo3::types::PyDict::new(py))).unwrap();
            let error=PyErr::from_value(fake.call1(("same name, no native receipt",)).unwrap());
            assert!(unconfirmed(&state.submission_failure(py,&error)));
            assert!(state.submission_failure(py,&error).publication().is_some());
        });
    }
}

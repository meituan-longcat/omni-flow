//! Provider-local references only. MM remains the physical resource authority.
use omni_native_runtime::bindings::python::{PythonBoundary as _,with_native_lock};
use parking_lot::Mutex;
use pyo3::{prelude::*,exceptions::PyRuntimeError};
use std::{collections::{HashMap,HashSet},sync::Arc};
#[path="provider_state/prepared_groups.rs"] mod prepared_groups;
#[path="provider_state/publication_roster.rs"] pub(crate) mod publication_roster;
type Key=(String,String);
type Object=Arc<Py<PyAny>>;
#[derive(Clone)]
struct Receipt {object:Arc<std::sync::OnceLock<Object>>,native:crate::sequence_cleanup::Completion}
impl Receipt {
    fn identity(&self)->usize {Arc::as_ptr(&self.object) as usize}
    fn project(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        if let Some(object)=self.object.get() {return Ok(object.clone_ref(py));}
        use crate::sequence_cleanup::Completion;
        let object=Arc::new(match &self.native {
            Completion::Publication(value)=>Py::new(py,value.clone())?.into_any(),
            Completion::Kv(value)=>Py::new(py,value.clone())?.into_any(),
        });
        let _=self.object.set(object);
        Ok(self.object.get().expect("receipt projection installed").clone_ref(py))
    }
}
#[derive(Clone)]
struct Handle {object:HandleObject,native:crate::sequence_cleanup::Handle}
/// Native registrations do not construct a Python wrapper. The optional SDK
/// projection is cached only when a Python caller explicitly inspects handles.
#[derive(Clone)]
pub(crate) enum HandleObject { Python(Object), Native(Arc<NativeReference>) }
pub(crate) struct NativeReference {
    handle:crate::sequence_cleanup::Handle,
    projection:std::sync::OnceLock<Object>,
}
impl From<Object> for HandleObject {fn from(value:Object)->Self {Self::Python(value)}}
impl HandleObject {
    fn as_ptr(&self)->*const () {match self {
        Self::Python(value)=>value.as_ptr().cast(),
        Self::Native(value)=>Arc::as_ptr(value).cast(),
    }}
    fn matches(&self,identity:usize)->bool {match self {
        Self::Python(value)=>value.as_ptr() as usize==identity,
        Self::Native(value)=>value.projection.get().is_some_and(|object|object.as_ptr() as usize==identity),
    }}
    pub(crate) fn clone_ref(&self,py:Python<'_>)->PyResult<Py<PyAny>> {match self {
        Self::Python(value)=>Ok(value.clone_ref(py)),
        Self::Native(value)=> {
            if let Some(object)=value.projection.get() {return Ok(object.clone_ref(py));}
            let object=Arc::new(match &value.handle {
                crate::sequence_cleanup::Handle::Kv(inner)=>Py::new(py,crate::kv_sequence::KvLease {inner:inner.clone()})?.into_any(),
                crate::sequence_cleanup::Handle::Preload(handle)=>Py::new(py,handle.clone())?.into_any(),
                #[cfg(test)] _=>return Err(PyRuntimeError::new_err("test-only native handle has no SDK projection")),
            });
            let _=value.projection.set(object);
            Ok(value.projection.get().expect("projection installed").clone_ref(py))
        }
    }}
}

#[derive(Clone)]
pub(crate) struct HistoryClip {
    pub page_id:u64,pub page_index:usize,pub clip_len:usize,
    pub hashes:Vec<i128>,pub preceding:Vec<u64>,
}
#[derive(Clone)]
enum ClipObject {Python(Object), Native(Arc<HistoryClip>)}
impl From<Object> for ClipObject {fn from(value:Object)->Self {Self::Python(value)}}
impl ClipObject {
    fn project(&self,py:Python<'_>)->PyResult<Py<PyAny>> {match self {
        Self::Python(value)=>Ok(value.clone_ref(py)),
        Self::Native(value)=> {
            let result=pyo3::types::PyDict::new(py);
            result.set_item("page_id",value.page_id)?;result.set_item("page_index",value.page_index)?;
            result.set_item("clip_len",value.clip_len)?;
            result.set_item("hashes",pyo3::types::PyTuple::new(py,&value.hashes)?)?;
            result.set_item("preceding",pyo3::types::PyTuple::new(py,&value.preceding)?)?;
            Ok(result.into_any().unbind())
        }
    }}
}
#[derive(Default)]
struct State {handles:HashMap<Key,Vec<Handle>>,futures:HashMap<Key,Vec<Receipt>>,clips:HashMap<Key,ClipObject>,groups:prepared_groups::Groups}
#[pyclass(name="NativeSequenceProviderState")]
#[derive(Clone)]
pub struct ProviderState {publication_roster:Arc<Mutex<Option<Arc<std::sync::OnceLock<publication_roster::PublicationRoster>>>>>,sessions:Arc<Mutex<Option<crate::compute_sessions::Sessions>>>,pid:u32,state:Arc<Mutex<State>>,gate:omni_native_runtime::bindings::keyed_gate::KeyedGate}
impl Drop for ProviderState {fn drop(&mut self) {if self.pid!=std::process::id() {std::mem::forget(self.state.clone());}}}
impl Default for ProviderState {
    fn default()->Self {Self {publication_roster:Default::default(),sessions:Default::default(),pid:std::process::id(),state:Default::default(),gate:Default::default()}}
}
impl ProviderState {
    pub(crate) fn bind_publication_roster(&self,roster:Arc<std::sync::OnceLock<publication_roster::PublicationRoster>>)->omni_flow_data_flow_v2::Result<()> {
        let mut slot=self.publication_roster.lock();
        if slot.as_ref().is_some_and(|old|!Arc::ptr_eq(old,&roster)) {
            return Err(omni_flow_data_flow_v2::DataFlowError::Invalid("provider already belongs to another registered catalog".into()));
        }
        *slot=Some(roster);Ok(())
    }
    pub(crate) fn publication_owner_native(&self,key:&Key,request:u64,client:&Arc<omni_flow_data_flow_v2::sdk::RpcClient>)
        ->omni_flow_data_flow_v2::Result<Option<Arc<omni_flow_data_flow_v2::sdk::publication_owner::NativePublicationOwner>>> {
        let roster=self.publication_roster.lock().clone();
        roster.as_ref().and_then(|slot|slot.get()).map(|roster|roster.owner(key,request,client)).transpose()
    }
    pub(crate) async fn drain_publication_submissions(&self,key:&Key,cancel:bool)->Result<(),crate::sequence_cleanup::Failure> {
self.check_owned()?;
let (futures,handles)={
    let _registration=self.gate.lease_native_with_wait("provider".into(),None,true).await
        .map_err(|error|crate::sequence_cleanup::Failure::from(omni_flow_data_flow_v2::DataFlowError::Invalid(error)))?;
    let state=self.state.lock();
            (state.futures.get(key).cloned().unwrap_or_default(),state.handles.get(key).cloned().unwrap_or_default())};
        let mut errors=Vec::new();
        for receipt in futures {if let Err(error)=receipt.native.join_owned(cancel).await {errors.push(error);}}
        for handle in handles {if let Err(error)=handle.native.join_inputs_owned().await {errors.push(error);}}
        if let Some(sessions)=self.compute_sessions_native() {
            if let Err(error)=sessions.quiesce_activation(&key.1,&key.0).await {errors.push(error.into());}
        }
        crate::sequence_cleanup::Failure::combine("original provider submission drain failed",errors,false)
    }

    pub(crate) fn compute_sessions_native(&self)->Option<crate::compute_sessions::Sessions> {
        self.sessions.lock().clone()
    }
    pub(crate) fn bind_compute_sessions_native(&self,sessions:crate::compute_sessions::Sessions)->omni_flow_data_flow_v2::Result<()> {
        let mut current=self.sessions.lock();
        if current.as_ref().is_some_and(|owner|!owner.same_owner(&sessions)) {
            return Err(omni_flow_data_flow_v2::types::DataFlowError::Invalid("compute session owner already bound".into()));
        }
        *current=Some(sessions);Ok(())
    }
    pub(crate) async fn signal_request_native(&self,key:&Key)->omni_flow_data_flow_v2::Result<bool> {
        if self.pid != std::process::id() {
            return Err(omni_flow_data_flow_v2::types::DataFlowError::Invalid("sequence provider inherited across fork".into()));
        }
        let sessions=self.sessions.lock().clone();
        match sessions {
            Some(sessions)=>sessions.signal(&key.1,&key.0).await,
            None=>Ok(false),
        }
    }
    pub(crate) async fn signal_request(&self,key:&Key)->PyResult<bool> {
        self.signal_request_native(key).await.map_err(crate::client::error)
    }
    /// Caller holds the original provider registration gate across allocation
    /// and registration. No Python wrapper or independent lifetime is created.
    pub(crate) fn remember_native(&self,key:Key,native:crate::sequence_cleanup::Handle)->HandleObject {
        let object=HandleObject::Native(Arc::new(NativeReference {handle:native.clone(),projection:Default::default()}));
        self.state.lock().handles.entry(key).or_default().push(Handle {object:object.clone(),native});
        object
    }
    /// Local metadata only; the original registry retains the source lease.
    pub(crate) fn clip_native(&self,key:&Key)->omni_flow_data_flow_v2::types::Result<Option<HistoryClip>> {
        match self.state.lock().clips.get(key) {
            None=>Ok(None),Some(ClipObject::Native(value))=>Ok(Some((**value).clone())),
            Some(ClipObject::Python(_))=>Err(omni_flow_data_flow_v2::types::DataFlowError::Invalid(
                "native prefix preparation requires a native clip record".into())),
        }
    }
    pub(crate) fn set_clip_native(&self,key:Key,value:HistoryClip) {
        let retired=self.state.lock().clips.insert(key,ClipObject::Native(Arc::new(value)));
        drop(retired);
    }
    /// Register the original receipt without creating an SDK object. Snapshot
    /// projection is lazy; cleanup uses the same stable receipt identity.
    pub(crate) fn track_publication_owned(&self,key:Key,receipt:crate::publication::PublicationFuture)
        ->Result<(),crate::sequence_cleanup::Failure> {
        self.check_owned()?;
        self.state.lock().futures.entry(key).or_default().push(Receipt {
            object:Default::default(),
            native:crate::sequence_cleanup::Completion::Publication(receipt),
        });
        Ok(())
    }
    pub(crate) fn same_owner(&self,other:&Self)->bool {Arc::ptr_eq(&self.state,&other.state)}

    pub(crate) async fn sync_owned(&self,session:String,publications:&crate::publication::PublicationRegistry,owner:Option<u64>,blocking:bool)->Result<(),crate::sequence_cleanup::Failure> {
        self.check_owned()?;
        let mut errors=publications.failure_owned(&session)?.into_iter().collect::<Vec<_>>();
        let (futures,handles)={
            let _registration=self.gate.lease_native_with_wait("provider".into(),owner,blocking).await.map_err(|e|crate::sequence_cleanup::Failure::from(omni_flow_data_flow_v2::types::DataFlowError::Invalid(e)))?;
            let state=self.state.lock();
            (state.futures.iter().filter(|((_,s),_)|s==&session)
                .flat_map(|(_,rows)|rows.iter().map(|r|r.native.clone())).collect::<Vec<_>>(),
             state.handles.iter().filter(|((_,s),_)|s==&session)
                .flat_map(|(_,rows)|rows.iter().map(|r|r.native.clone())).collect::<Vec<_>>())
        };
        for receipt in futures {if let Err(error)=receipt.join_owned(false).await {errors.push(error);}}
        for handle in handles {if let Err(error)=handle.join_inputs_owned().await {errors.push(error);}}
        if errors.is_empty(){return Ok(());}
        // A genuine publication failure takes precedence over cancellation;
        // pure cancellation is reported without poisoning the session cache.
        let first=errors[0].clone();
        publications.remember_errors_owned(&session,errors)?;
        Err(first)
    }
    pub(crate) async fn sync_native(&self,session:String,publications:&crate::publication::PublicationRegistry,owner:Option<u64>,blocking:bool)->PyResult<()> {
        self.sync_owned(session,publications,owner,blocking).await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) async fn finish_native(&self,key:Key,publications:&crate::publication::PublicationRegistry,cancel:bool)->PyResult<()> {
        self.finish_native_owned(key,publications,cancel,None,true).await
    }
    pub(crate) async fn finish_native_owned(&self,key:Key,publications:&crate::publication::PublicationRegistry,cancel:bool,owner:Option<u64>,blocking:bool)->PyResult<()> {
        self.finish_owned(key,publications,cancel,owner,blocking).await.map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) async fn finish_owned(&self,key:Key,publications:&crate::publication::PublicationRegistry,cancel:bool,owner:Option<u64>,blocking:bool)->Result<(),crate::sequence_cleanup::Failure> {
        self.check_owned()?;
        let sessions=self.sessions.lock().clone();
        let mut errors=vec![];
        if cancel {if let Some(sessions)=&sessions {
            if let Err(error)=sessions.signal(&key.1,&key.0).await {errors.push(error.into());}
        }}
        let (futures,handles)={
            let _registration=self.gate.lease_native_with_wait("provider".into(),owner,blocking).await.map_err(|e|crate::sequence_cleanup::Failure::from(omni_flow_data_flow_v2::types::DataFlowError::Invalid(e)))?;
            let state=self.state.lock();(state.futures.get(&key).cloned().unwrap_or_default(),state.handles.get(&key).cloned().unwrap_or_default())
        };
        let mut publication_errors=vec![];let mut closed=HashSet::new();
        for receipt in &futures {if let Err(error)=receipt.native.join_owned(cancel).await {publication_errors.push(error);}}
        // A failed publication cannot skip independent handle closes. Failed
        // closes stay registered so the request owner can retry its real fence.
        let outcomes=crate::sequence_cleanup::close_handles_owned(handles.iter().map(|handle|handle.native.clone()).collect()).await;
        for (handle,outcome) in handles.iter().zip(outcomes) {match outcome {Ok(())=>{closed.insert(handle.object.as_ptr() as usize);},Err(error)=>errors.push(error)}}
        let observed=futures.iter().map(|r|r.identity()).collect::<HashSet<_>>();
        self.retire_native(&key,&observed,&closed);
        if let Err(error)=publications.release_owned(&key) {errors.push(error);}
        if let Some(sessions)=sessions {
            if !errors.is_empty() || !publication_errors.is_empty() {
                if let Err(error)=sessions.signal(&key.1,&key.0).await {errors.push(error.into());}
            }
            if let Err(error)=sessions.finish(&key.1,&key.0).await {errors.push(error.into());}
        }
        if let Err(error)=publications.remember_errors_owned(&key.1,publication_errors) {
            errors.insert(0,error);
            crate::sequence_cleanup::Failure::combine("publication and native cleanup failed",errors,false)
        } else {crate::sequence_cleanup::Failure::combine("native sequence cleanup failed",errors,true)}
    }
    fn retire_native(&self,key:&Key,observed:&HashSet<usize>,closed:&HashSet<usize>) {
        let retired={let mut state=self.state.lock();let mut retired=vec![];let mut receipts=vec![];
            if let Some(rows)=state.futures.remove(key) {
                let mut pending=vec![];
                for row in rows {if observed.contains(&row.identity()) {receipts.push(row);}else{pending.push(row);}}
                if !pending.is_empty(){state.futures.insert(key.clone(),pending);}
            }
            if let Some(rows)=state.handles.remove(key) {
                let mut pending=vec![];
                for row in rows {if closed.contains(&(row.object.as_ptr() as usize)){retired.push(row);}else{pending.push(row);}}
                if !pending.is_empty(){state.handles.insert(key.clone(),pending);}
            }
            let clip=if !state.futures.contains_key(key) && !state.handles.contains_key(key){state.clips.remove(key)}else{None};
            (retired,receipts,clip,state.groups.retire(key,closed))
        };drop(retired);
    }
    fn check_owned(&self)->Result<(),crate::sequence_cleanup::Failure> {
        if self.pid==std::process::id() {Ok(())} else {
            Err(omni_flow_data_flow_v2::types::DataFlowError::Invalid("sequence provider inherited across fork".into()).into())
        }
    }
    fn check(&self)->PyResult<()> {if self.pid==std::process::id() {Ok(())} else {Err(PyRuntimeError::new_err("sequence provider inherited across fork"))}}
}
#[pymethods]
impl ProviderState {
    /// Local projection of the canonical owner installed by the native factory.
    /// Cloning its handle does not create another session registry or perform IO.
    #[getter]
    fn compute_sessions(&self)->PyResult<Option<crate::compute_sessions::Sessions>> {
        self.check()?;
        Ok(self.compute_sessions_native())
    }
    fn remember_prepared(&self,py:Python<'_>,parent:Key,group:Key,prepared:Py<PyAny>)->PyResult<()> {
        self.register_prepared(py,parent,group,prepared)
    }
    fn prepared_forward_specs(&self,py:Python<'_>,groups:Vec<Key>)->PyResult<Vec<Py<PyAny>>> {
        self.group_forward_specs(py,groups)
    }
    fn release_prepared_async(&self,py:Python<'_>,group:Key,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        self.check()?;let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.release_group(group).await},|(),py|Ok(py.None()),|e|e,||Ok(()))
    }
    fn set_compute_sessions(&self,sessions:&crate::compute_sessions::Sessions) {*self.sessions.lock()=Some(sessions.clone());}
    #[new]
    #[pyo3(signature=(gate=None))]
    fn new(gate:Option<&omni_native_runtime::bindings::keyed_gate::KeyedGate>)->Self {
        let mut state=Self::default();
        if let Some(gate)=gate {state.gate=gate.clone();}
        state
    }
    pub(crate) fn remember(&self,py:Python<'_>,key:Key,handle:Py<PyAny>)->PyResult<()> {
        self.check()?;let native=crate::sequence_cleanup::Handle::capture(handle.bind(py))?;with_native_lock(&self.state,py,|state|state.handles.entry(key).or_default().push(Handle {object:Arc::new(handle).into(),native}));Ok(())
    }
    fn owns(&self,py:Python<'_>,key:Key,handle:&Bound<'_,PyAny>)->PyResult<bool> {
        self.check()?;let identity=handle.as_ptr() as usize;
        Ok(with_native_lock(&self.state,py,|state|state.handles.get(&key).is_some_and(|rows|rows.iter().any(|row|row.object.matches(identity)))))
    }
    #[pyo3(signature=(client,key,targets_json,event_loop,port,role=None,ipc=None,owner=None))]
    fn hold_session_async(&self,py:Python<'_>,client:&crate::client::Client,key:Key,targets_json:&str,
        event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
        role:Option<String>,ipc:Option<String>,owner:Option<u64>)->PyResult<Py<PyAny>> {
        use pyo3::exceptions::PyValueError;
        self.check()?;
        if role.is_some()!=ipc.is_some() {
            return Err(PyValueError::new_err("request-owned subscription requires role and local IPC route"));
        }
        let targets:Vec<omni_flow_data_flow_v2::global_param::transfers::PreloadTarget>=serde_json::from_str(targets_json)
            .map_err(|error|PyValueError::new_err(error.to_string()))?;
        let request=client.inner.resolve_named_request(&key.0,Some(&key.1)).map_err(crate::client::error)?;
        let client=client.inner.clone();let state=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {
                // Registration, rollback and concurrent request retirement share
                // the original provider gate and registry, including on cancel.
                let _registration=state.gate.lease_native("provider".into(),owner).await.map_err(PyRuntimeError::new_err)?;
                if let (Some(role),Some(ipc))=(role,ipc) {
                    client.hold_session_async(request,&key.1,&role,&ipc).await.map_err(crate::client::error)?;
                }
                let mut handles=vec![];
                let result:PyResult<()>=async {
                    for target in targets {
                        let inner=omni_flow_data_flow_v2::sdk::preload::NativePreload::new_async(
                            client.clone(),key.1.clone(),request,target).await.map_err(crate::client::error)?;
                        let handle=crate::sequence::PreloadHandle {inner:Arc::new(inner)};
                        handles.push(crate::sequence_cleanup::Handle::Preload(handle.clone()));
                        state.remember_native(key.clone(),crate::sequence_cleanup::Handle::Preload(handle));
                    }
                    Ok(())
                }.await;
                if let Err(primary)=result {
                    let mut errors=vec![primary];
                    errors.extend(crate::sequence_cleanup::close_handles(handles.into_iter().rev().collect()).await.into_iter().filter_map(Result::err));
                    crate::sequence_cleanup::combined("native session hold failed",errors)?;
                    unreachable!();
                }
                Ok(crate::sequence_cleanup::Hold {handles})
            },|hold,py|if hold.handles.is_empty() {Ok(py.None())} else {Ok(Py::new(py,hold)?.into_any())},|error|error,||Ok(()))
    }
    pub(crate) fn publish(&self,py:Python<'_>,publications:&crate::publication::PublicationRegistry,
        request:&Bound<'_,PyAny>,metadata_json:&str)->PyResult<Py<PyAny>> {
        self.check()?;
        let key=(request.getattr("request_id")?.extract()?,request.getattr("session_id")?.extract()?);
        let receipt=publications.publish_request(py,request,metadata_json)?;
        let object=Py::new(py,receipt)?.into_any();
        self.track(py,key,object.clone_ref(py))?;Ok(object)
    }
    pub(crate) fn track(&self,py:Python<'_>,key:Key,future:Py<PyAny>)->PyResult<()> {
        self.check()?;
        let native=crate::sequence_cleanup::Completion::capture(future.bind(py))?;
        py.without_gil(|| {
            let mut state=self.state.lock();
            state.futures.entry(key).or_default().push(Receipt {object:Arc::new(std::sync::OnceLock::from(Arc::new(future))),native});
        });Ok(())
    }
    fn has_session(&self,py:Python<'_>,session:String)->PyResult<bool> {
        self.check()?;Ok(with_native_lock(&self.state,py,|state|state.futures.keys().any(|(_,value)|value==&session)))
    }
    pub(crate) fn clip(&self,py:Python<'_>,key:Key)->PyResult<Option<Py<PyAny>>> {
        self.check()?;with_native_lock(&self.state,py,|state|state.clips.get(&key).cloned()).map(|value|value.project(py)).transpose()
    }
    pub(crate) fn set_clip(&self,py:Python<'_>,key:Key,value:Py<PyAny>)->PyResult<()> {
        self.check()?;py.without_gil(|| {let retired=self.state.lock().clips.insert(key,Arc::new(value).into());drop(retired);});Ok(())
    }
    #[pyo3(signature=(session,publications,event_loop,port,owner=None))]
    fn sync_async(&self,py:Python<'_>,session:String,publications:&crate::publication::PublicationRegistry,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,owner:Option<u64>)->PyResult<Py<PyAny>> {
        let state=self.clone();let publications=publications.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {state.sync_native(session,&publications,owner,true).await},|(),py|Ok(true.into_pyobject(py)?.to_owned().into_any().unbind()),|e|e,||Ok(()))
    }
    #[pyo3(signature=(key,publications,cancel,event_loop,port,owner=None))]
    fn finish_async(&self,py:Python<'_>,key:Key,publications:&crate::publication::PublicationRegistry,cancel:bool,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,owner:Option<u64>)->PyResult<Py<PyAny>> {
        let state=self.clone();let publications=publications.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {state.finish_native_owned(key,&publications,cancel,owner,true).await},|(),py|Ok(py.None()),|e|e,||Ok(()))
    }
    fn handles_snapshot(&self,py:Python<'_>)->PyResult<HashMap<Key,Vec<Py<PyAny>>>> {
        self.check()?;let values=with_native_lock(&self.state,py,|state|state.handles.clone());
        values.into_iter().map(|(key,values)|Ok((key,values.iter().map(|value|value.object.clone_ref(py)).collect::<PyResult<Vec<_>>>()?))).collect()
    }
    fn futures_snapshot(&self,py:Python<'_>)->PyResult<HashMap<Key,Vec<Py<PyAny>>>> {
        self.check()?;let values=with_native_lock(&self.state,py,|state|state.futures.clone());
        values.into_iter().map(|(key,values)|Ok((key,values.iter().map(|value|value.project(py)).collect::<PyResult<Vec<_>>>()?))).collect()
    }
    fn clips_snapshot(&self,py:Python<'_>)->PyResult<HashMap<Key,Py<PyAny>>> {
        self.check()?;let values=with_native_lock(&self.state,py,|state|state.clips.clone());
        values.into_iter().map(|(key,value)|Ok((key,value.project(py)?))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize,Ordering};
    fn object()->Object {
        omni_native_runtime::bindings::python::with_python(|py|Arc::new(pyo3::types::PyDict::new(py).into_any().unbind()))
    }
    #[test]
    fn publication_drain_waits_for_late_registration_without_releasing_handles() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        let owner=ProviderState::default();let key=("drain-request".into(),"drain-session".into());
        let gate=owner.gate.clone();
        let held=omni_native_runtime::task::block_on(gate.lease_native("provider".into(),Some(800))).unwrap();
        let mut drain=Box::pin(owner.drain_publication_submissions(&key,false));
        let mut context=Context::from_waker(Waker::noop());
        assert!(matches!(drain.as_mut().poll(&mut context),Poll::Pending));
        let (receipt,complete)=crate::publication::PublicationFuture::delayed_test_receipt();
        owner.track_publication_owned(key.clone(),receipt).unwrap();
        let closed=Arc::new(AtomicUsize::new(0));let observed=closed.clone();
        owner.remember_native(key.clone(),crate::sequence_cleanup::Handle::Test(Arc::new(move || {
            observed.fetch_add(1,Ordering::SeqCst);Ok(())
        })));
        drop(held);
        assert!(matches!(drain.as_mut().poll(&mut context),Poll::Pending));
        // Waiting on the real receipt must no longer hold the registration gate.
        let mut available=Box::pin(gate.lease_native("provider".into(),None));
        assert!(matches!(available.as_mut().poll(&mut context),Poll::Ready(Ok(_))));
        drop(available);complete();
        omni_native_runtime::task::block_on(drain).unwrap();
        assert_eq!(closed.load(Ordering::SeqCst),0,"MM final verification precedes allocation release");
        assert_eq!(owner.state.lock().handles[&key].len(),1);
        let publications=crate::publication::PublicationRegistry::default();
        omni_native_runtime::task::block_on(owner.finish_owned(key,&publications,false,None,true)).unwrap();
        assert_eq!(closed.load(Ordering::SeqCst),1);
    }
    #[test]
    fn native_receipt_retains_physical_fence_without_sdk_projection() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        let owner=ProviderState::default();
        let publications=crate::publication::PublicationRegistry::default();
        let key=("request".into(),"session".into());
        let (receipt,complete)=crate::publication::PublicationFuture::delayed_test_receipt();
        owner.track_publication_owned(key.clone(),receipt).unwrap();
        let mut finish=Box::pin(owner.finish_owned(key.clone(),&publications,true,None,true));
        assert!(matches!(finish.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Pending));
        {
            let state=owner.state.lock();
            assert_eq!(state.futures[&key].len(),1);
            assert!(state.futures[&key][0].object.get().is_none());
        }
        complete();
        omni_native_runtime::task::block_on(finish).unwrap();
        assert!(!owner.state.lock().futures.contains_key(&key));
    }
    #[test]
    fn native_receipt_sdk_projection_is_stable_and_does_not_change_retirement_identity() {
        pyo3::prepare_freethreaded_python();
        let owner=ProviderState::default();
        let key=("request".into(),"session".into());
        let (receipt,complete)=crate::publication::PublicationFuture::delayed_test_receipt();
        owner.track_publication_owned(key.clone(),receipt).unwrap();
        let identity=owner.state.lock().futures[&key][0].identity();
        omni_native_runtime::bindings::python::with_python(|py| {
            let first=owner.futures_snapshot(py).unwrap();
            let second=owner.futures_snapshot(py).unwrap();
            assert_eq!(first[&key][0].as_ptr(),second[&key][0].as_ptr());
        });
        assert_eq!(owner.state.lock().futures[&key][0].identity(),identity);
        complete();
        omni_native_runtime::task::block_on(owner.finish_owned(key.clone(),
            &crate::publication::PublicationRegistry::default(),false,None,true)).unwrap();
        assert!(!owner.state.lock().futures.contains_key(&key));
    }
    #[test]
    fn native_registration_uses_original_registry_without_python_projection() {
        let owner=ProviderState::new(None);
        let key=("request".into(),"session".into());
        let calls=Arc::new(AtomicUsize::new(0));
        let observed=calls.clone();
        owner.remember_native(key.clone(),crate::sequence_cleanup::Handle::Test(Arc::new(move || {
            observed.fetch_add(1,Ordering::SeqCst);Ok(())
        })));
        let identity={
            let state=owner.state.lock();
            let row=&state.handles[&key][0];
            let HandleObject::Native(reference)=&row.object else {panic!("native registration made a Python wrapper")};
            assert!(reference.projection.get().is_none());
            row.object.as_ptr() as usize
        };
        let native=owner.state.lock().handles[&key][0].native.clone();
        omni_native_runtime::task::block_on(native.close()).unwrap();
        owner.retire_native(&key,&HashSet::new(),&HashSet::from([identity]));
        assert!(owner.state.lock().handles.is_empty());
        assert_eq!(calls.load(Ordering::SeqCst),1);
    }
    #[test]
    fn cleanup_waits_for_registration_and_drops_gate_before_physical_fence() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        pyo3::prepare_freethreaded_python();
        let gate=omni_native_runtime::bindings::keyed_gate::KeyedGate::default();
        let owner=ProviderState::new(Some(&gate));
        let publications=crate::publication::PublicationRegistry::default();
        let key=("request".into(),"session".into());
        let held=omni_native_runtime::task::block_on(gate.lease_native("provider".into(),Some(1000))).unwrap();
        let mut finish=Box::pin(owner.finish_native(key.clone(),&publications,false));
        let mut context=Context::from_waker(Waker::noop());
        assert!(matches!(finish.as_mut().poll(&mut context),Poll::Pending));
        let receipt=Receipt {object:Arc::new(std::sync::OnceLock::from(object())),native:crate::sequence_cleanup::Completion::Publication(
            crate::publication::PublicationFuture::failed_owned(omni_flow_data_flow_v2::DataFlowError::OperationFailed("registered before cleanup".into()).into()))};
        owner.state.lock().futures.insert(key.clone(),vec![receipt]);
        let calls=Arc::new(AtomicUsize::new(0));let observed=calls.clone();
        owner.state.lock().handles.insert(key.clone(),vec![Handle {object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(move || {
            let mut lease=Box::pin(gate.lease_native("provider".into(),None));
            let mut context=Context::from_waker(Waker::noop());
            assert!(matches!(lease.as_mut().poll(&mut context),Poll::Ready(Ok(_))),"IO fence must not run under registration gate");
            observed.fetch_add(1,Ordering::SeqCst);Ok(())
        }))}]);
        assert!(matches!(finish.as_mut().poll(&mut context),Poll::Pending));
        assert_eq!(calls.load(Ordering::SeqCst),0);
        drop(held);
        let error=omni_native_runtime::task::block_on(finish).unwrap_err();
        assert!(error.to_string().contains("registered before cleanup"));
        assert_eq!(calls.load(Ordering::SeqCst),1);
        assert!(!owner.state.lock().handles.contains_key(&key));
    }
    #[test]
    fn contended_synchronous_loop_call_fails_without_waiting() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        pyo3::prepare_freethreaded_python();
        let owner=ProviderState::new(None);
        let publications=crate::publication::PublicationRegistry::default();
        let held=omni_native_runtime::task::block_on(owner.gate.lease_native("provider".into(),Some(1000))).unwrap();
        let mut finish=Box::pin(owner.finish_native_owned(("request".into(),"session".into()),&publications,false,None,false));
        let Poll::Ready(Err(error))=finish.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {panic!("synchronous event-loop contention must fail immediately")};
        assert!(error.to_string().contains("use async scope"));
        drop(held);
    }
    #[test]
    fn explicit_sdk_owner_preserves_snapshot_reentrancy() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        pyo3::prepare_freethreaded_python();
        let owner=ProviderState::new(None);
        let publications=crate::publication::PublicationRegistry::default();
        let held=omni_native_runtime::task::block_on(owner.gate.lease_native("provider".into(),Some(1000))).unwrap();
        let mut finish=Box::pin(owner.finish_native_owned(("request".into(),"session".into()),&publications,false,Some(1000),false));
        assert!(matches!(finish.as_mut().poll(&mut Context::from_waker(Waker::noop())),Poll::Ready(Ok(()))));
        drop(held);
    }
    #[test]
    fn cached_errors_release_observer_frames_and_keep_native_categories() {
        pyo3::prepare_freethreaded_python();
        for grouped in [false,true] {
            let owner=ProviderState::new(None);let publications=crate::publication::PublicationRegistry::default();
            let native=crate::sequence_cleanup::Failure::from(omni_flow_data_flow_v2::DataFlowError::OperationFailed("publication failed".into()));
            let failure=if grouped {crate::sequence_cleanup::Failure::Group("group",vec![native])}else{native};
            let receipt=Receipt {object:Arc::new(std::sync::OnceLock::from(object())),native:crate::sequence_cleanup::Completion::Publication(crate::publication::PublicationFuture::failed_owned(failure))};
            owner.state.lock().futures.insert(("request".into(),"session".into()),vec![receipt]);
            assert!(omni_native_runtime::task::block_on(owner.finish_native(("request".into(),"session".into()),&publications,false)).is_err());
            assert!(owner.state.lock().futures.is_empty());
            omni_native_runtime::bindings::python::with_python(|py| {
                let globals=pyo3::types::PyDict::new(py);
                globals.set_item("provider",Py::new(py,owner.clone()).unwrap()).unwrap();
                globals.set_item("registry",Py::new(py,publications.clone()).unwrap()).unwrap();
                globals.set_item("Port",py.get_type::<omni_native_runtime::bindings::future::NativeCompletionPort>()).unwrap();
                py.run(c"import asyncio, gc, weakref
from omni_flow.utils.native_runtime.asyncio import call_native
class Resource: pass
async def observe():
    resource = Resource()
    reference = weakref.ref(resource)
    try: await call_native(provider.sync_async, Port, session='session', publications=registry)
    except BaseException: pass
    return reference
for _ in range(4):
    reference = asyncio.run(observe())
    gc.collect()
    assert reference() is None
",Some(&globals),None).unwrap();
                let cached=publications.failure_native("session").unwrap().unwrap();
                assert!(cached.value(py).getattr("__traceback__").unwrap().is_none());
                if grouped {
                    let leaf=cached.value(py).getattr("exceptions").unwrap().get_item(0).unwrap();
                    assert!(leaf.is_instance_of::<crate::client::NativeOperationFailed>());
                    assert!(leaf.getattr("__traceback__").unwrap().is_none());
                }
                else {assert!(cached.is_instance_of::<crate::client::NativeOperationFailed>(py));}
            });
        }
    }
    #[test]
    fn cancellation_and_real_failure_matrix_preserves_session_reuse() {
        pyo3::prepare_freethreaded_python();
        for sync_first in [false,true] {for grouped in [false,true] {for real in [false,true] {for reverse in [false,true] {
            let owner=ProviderState::new(None);let publications=crate::publication::PublicationRegistry::default();
            let key=("request".into(),"session".into());
            let mut failures=vec![crate::sequence_cleanup::Failure::from(omni_flow_data_flow_v2::DataFlowError::Cancelled),
                crate::sequence_cleanup::Failure::from(omni_flow_data_flow_v2::DataFlowError::Cancelled)];
            if real {failures.push(omni_flow_data_flow_v2::DataFlowError::OperationFailed("CAS failed".into()).into());}
            if reverse {failures.reverse();}
            if grouped {failures=vec![crate::sequence_cleanup::Failure::Group("outer",vec![
                crate::sequence_cleanup::Failure::Group("inner",failures)])];}
            let receipts=failures.into_iter().map(|failure|Receipt {object:Arc::new(std::sync::OnceLock::from(object())),
                native:crate::sequence_cleanup::Completion::Publication(crate::publication::PublicationFuture::failed_owned(failure))}).collect();
            owner.state.lock().futures.insert(key.clone(),receipts);
            if sync_first {assert!(omni_native_runtime::task::block_on(owner.sync_native("session".into(),&publications,None,true)).is_err());}
            let result=omni_native_runtime::task::block_on(owner.finish_native(key,&publications,sync_first));
            assert_eq!(result.is_err(),real);
            assert!(owner.state.lock().futures.is_empty());
            let cached=publications.failure_native("session").unwrap();
            assert_eq!(cached.is_some(),real);
            if let Some(error)=cached {omni_native_runtime::bindings::python::with_python(|py| {
                let globals=pyo3::types::PyDict::new(py);
                globals.set_item("failure",error.value(py)).unwrap();
                globals.set_item("SettledFailure",py.get_type::<crate::client::NativeOperationFailed>()).unwrap();
                py.run(c"def leaves(error):
    if isinstance(error, BaseExceptionGroup):
        return [leaf for child in error.exceptions for leaf in leaves(child)]
    return [error]
assert [str(error) for error in leaves(failure)] == ['CAS failed']
assert all(isinstance(error, SettledFailure) for error in leaves(failure))
assert all(error.__traceback__ is None for error in leaves(failure))
",Some(&globals),None).unwrap();
            });}
            assert_eq!(omni_native_runtime::task::block_on(owner.sync_native("session".into(),&publications,None,true)).is_err(),real);
        }}}}
    }
    #[test]
    fn failed_close_retains_only_failed_handle_and_clip_for_retry() {
        pyo3::prepare_freethreaded_python();
        let owner=ProviderState::new(None);let publications=crate::publication::PublicationRegistry::default();
        let key=("request".into(),"session".into());
        let completed=Arc::new(AtomicUsize::new(0));let retried=Arc::new(AtomicUsize::new(0));
        let first=completed.clone();let second=retried.clone();
        owner.state.lock().handles.insert(key.clone(),vec![
            Handle {object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(move ||{first.fetch_add(1,Ordering::SeqCst);Ok(())}))},
            Handle {object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(move ||{
                if second.fetch_add(1,Ordering::SeqCst)==0 {Err(PyRuntimeError::new_err("physical fence pending"))}else{Ok(())}
            }))},
        ]);
        owner.state.lock().clips.insert(key.clone(),object().into());
        assert!(omni_native_runtime::task::block_on(owner.finish_native(key.clone(),&publications,true)).is_err());
        {let state=owner.state.lock();assert_eq!(state.handles[&key].len(),1);assert!(state.clips.contains_key(&key));}
        omni_native_runtime::task::block_on(owner.finish_native(key.clone(),&publications,true)).unwrap();
        assert_eq!(completed.load(Ordering::SeqCst),1);assert_eq!(retried.load(Ordering::SeqCst),2);
        let state=owner.state.lock();assert!(!state.handles.contains_key(&key));assert!(!state.clips.contains_key(&key));
    }
    #[test]
    fn identity_retirement_preserves_concurrent_registration() {
        pyo3::prepare_freethreaded_python();
        let owner=ProviderState::new(None);let publications=crate::publication::PublicationRegistry::default();
        let key=("request".into(),"session".into());let state=owner.state.clone();let nested_key=key.clone();
        let calls=Arc::new(AtomicUsize::new(0));let observed=calls.clone();
        let later=Handle {object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(move ||{observed.fetch_add(1,Ordering::SeqCst);Ok(())}))};
        let first=Handle {object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(move || {
            state.lock().handles.entry(nested_key.clone()).or_default().push(later.clone());Ok(())
        }))};
        owner.state.lock().handles.insert(key.clone(),vec![first]);
        omni_native_runtime::task::block_on(owner.finish_native(key.clone(),&publications,false)).unwrap();
        assert_eq!(owner.state.lock().handles[&key].len(),1);assert_eq!(calls.load(Ordering::SeqCst),0);
        omni_native_runtime::task::block_on(owner.finish_native(key.clone(),&publications,false)).unwrap();
        assert!(!owner.state.lock().handles.contains_key(&key));assert_eq!(calls.load(Ordering::SeqCst),1);
    }
    #[test]
    fn publication_failure_cannot_skip_handle_fences() {
        pyo3::prepare_freethreaded_python();
        for cancelled in [false,true] {
            let owner=ProviderState::new(None);let publications=crate::publication::PublicationRegistry::default();
            let key=("request".into(),"session".into());let calls=Arc::new(AtomicUsize::new(0));let observed=calls.clone();
            let error=crate::sequence_cleanup::Failure::from(if cancelled {omni_flow_data_flow_v2::DataFlowError::Cancelled}
                else{omni_flow_data_flow_v2::DataFlowError::OperationFailed("publication failed".into())});
            let receipt=Receipt {object:Arc::new(std::sync::OnceLock::from(object())),native:crate::sequence_cleanup::Completion::Publication(crate::publication::PublicationFuture::failed_owned(error))};
            owner.state.lock().futures.insert(key.clone(),vec![receipt]);
            let handle=Handle {object:object().into(),native:crate::sequence_cleanup::Handle::Test(Arc::new(move || {
                observed.fetch_add(1,Ordering::SeqCst);
                if cancelled {Err(PyRuntimeError::new_err("handle still live"))}else{Ok(())}
            }))};
            owner.state.lock().handles.insert(key.clone(),vec![handle]);
            let error=omni_native_runtime::task::block_on(owner.finish_native(key.clone(),&publications,false)).unwrap_err();
            assert_eq!(calls.load(Ordering::SeqCst),1);
            assert!(!owner.state.lock().futures.contains_key(&key));
            if cancelled {
                assert_eq!(owner.state.lock().handles[&key].len(),1);
                assert!(publications.failure_native("session").unwrap().is_none());
                omni_native_runtime::bindings::python::with_python(|py| {
                    assert_eq!(error.value(py).getattr("exceptions").unwrap().get_item(0).unwrap().str().unwrap().to_string(),"handle still live");
                });
            } else {
                assert!(!owner.state.lock().handles.contains_key(&key));
                assert!(publications.failure_native("session").unwrap().is_some());
                assert!(error.to_string().contains("publication failed"));
            }
        }
    }

}

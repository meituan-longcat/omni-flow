//! Typed native cleanup operations; Python objects are captured once at registration.
use crate::{client::NativeCancelled,sequence::PreloadHandle,kv_sequence::{KvLease,KvFuture},publication::PublicationFuture};
use pyo3::{prelude::*,exceptions::{PyTypeError,PyValueError}};
use pyo3::exceptions::PyRuntimeError;
use std::sync::Arc;
use omni_flow_data_flow_v2::DataFlowError;
#[cfg(test)]
type TestCloseFuture = std::pin::Pin<Box<dyn std::future::Future<Output=PyResult<()>>+Send>>;
/// Keep resource errors native until an explicit SDK boundary. Python errors
/// are retained only for already accepted business/legacy callback receipts.
#[derive(Clone,Debug)]
pub(crate) enum Failure {
    Native(Arc<omni_flow_data_flow_v2::DataFlowError>),
    Python(Arc<PyErr>),
    Group(&'static str,Vec<Failure>),
}
impl From<PyErr> for Failure {
    fn from(error:PyErr)->Self {
        Self::Python(Arc::new(omni_native_runtime::bindings::python::capture_error(error)))
    }
}
impl From<omni_flow_data_flow_v2::DataFlowError> for Failure {
    fn from(error:omni_flow_data_flow_v2::DataFlowError)->Self {Self::Native(Arc::new(error))}
}
impl From<serde_json::Error> for Failure {
    fn from(error:serde_json::Error)->Self {
        Self::from(omni_flow_data_flow_v2::DataFlowError::from(error))
    }
}
impl From<omni_flow_data_flow_v2::sdk::publication_completion::Failure<Failure>> for Failure {
    fn from(error:omni_flow_data_flow_v2::sdk::publication_completion::Failure<Failure>)->Self {
        use omni_flow_data_flow_v2::sdk::publication_completion::Failure as Completion;
        match error {Completion::Native(error)=>Self::Native(error),Completion::Submission(error)=>(*error).clone()}
    }
}
impl Failure {
    /// Capture a Python SDK/numerical adapter failure before entering a native
    /// framework receipt. Exception identities are bound once at startup.
    pub(crate) fn capture_submission(py:Python<'_>,types:&omni_native_runtime::bindings::errors::PhysicalFailureTypes,error:&PyErr)->Self {
        let mut pending=vec![error.clone_ref(py)];let mut failures=Vec::new();
        while let Some(error)=pending.pop() {
            let (diagnostic,classified)=match error.value(py).str() {
                Ok(message)=>(message.to_string_lossy().into_owned(),types.unconfirmed(py,&error)),
                Err(classifier)=>(error.to_string(),Err(classifier)),
            };
            if error.is_instance_of::<pyo3::exceptions::PyBaseExceptionGroup>(py) {
                // The group's own cause/context may be Unknown independently
                // of its children. Keep that native marker and still capture
                // all leaf diagnostics in their original order.
                match classified {
                    Ok(true)=>failures.push(DataFlowError::Quarantined(diagnostic.clone()).into()),
                    Err(classifier)=>failures.push(DataFlowError::Quarantined(format!(
                        "publication error classification unconfirmed: {diagnostic}; {classifier}")).into()),
                    Ok(false)=>{},
                }
                let children=error.value(py).getattr("exceptions").and_then(|values|
                    values.try_iter()?.map(|value|value.map(PyErr::from_value)).collect::<PyResult<Vec<_>>>());
                match children {
                    Ok(children)=>pending.extend(children.into_iter().rev()),
                    Err(classifier)=>failures.push(DataFlowError::Quarantined(format!(
                        "publication error group unreadable: {diagnostic}; {classifier}")).into()),
                }
                continue;
            }
            match classified {
                Ok(true)=>{failures.push(DataFlowError::Quarantined(diagnostic).into());continue;},
                Err(classifier)=> {
                    failures.push(DataFlowError::Quarantined(format!(
                        "publication error classification unconfirmed: {diagnostic}; {classifier}")).into());
                    continue;
                },
                Ok(false)=>{},
            }
            let native=if error.is_instance_of::<crate::client::NativeCancelled>(py) {DataFlowError::Cancelled}
                else if error.is_instance_of::<crate::client::NativeOperationFailed>(py) {DataFlowError::OperationFailed(diagnostic)}
                else if error.is_instance_of::<crate::client::NativeCapacity>(py) {DataFlowError::Capacity(diagnostic)}
                else if error.is_instance_of::<crate::client::NativeNotFound>(py) {DataFlowError::NotFound(diagnostic)}
                else if error.is_instance_of::<crate::client::NativeMetadata>(py) {DataFlowError::Metadata(diagnostic)}
                else if error.is_instance_of::<crate::client::NativeBusy>(py) {DataFlowError::Busy(diagnostic)}
                else if error.is_instance_of::<crate::client::NativeStale>(py) {DataFlowError::Stale(diagnostic)}
                else if error.is_instance_of::<PyValueError>(py) || error.is_instance_of::<pyo3::exceptions::PyTypeError>(py) {DataFlowError::Invalid(diagnostic)}
                // A generic SDK error may follow accepted publication work or
                // failed Python projection. Its text cannot certify completion.
                else {DataFlowError::Quarantined(diagnostic)};
            failures.push(native.into());
        }
        if failures.len()==1 {failures.pop().unwrap()}
        else {Failure::Group("SDK publication submission failures",failures)}
    }
    /// Guard a framework-owned receipt without inspecting a Python exception.
    /// Numeric adapters must capture a native diagnostic at their explicit
    /// boundary; a legacy Python error cannot authorize framework cleanup.
    pub(crate) fn native_only(&self)->omni_flow_data_flow_v2::types::Result<()> {
        match self {
            Self::Native(_)=>Ok(()),
            Self::Group(_,errors)=> {
                for error in errors {error.native_only()?;}
                Ok(())
            },
            Self::Python(_)=>Err(omni_flow_data_flow_v2::DataFlowError::Quarantined(
                "Python failure reached a native framework receipt; capture at the numerical ABI before submission".into())),
        }
    }

    /// Diagnostic text only. This never classifies a physical fence and never
    /// formats/normalizes a Python exception or obtains the GIL.
    pub(crate) fn diagnostic_owned(&self)->String {
        match self {
            Self::Native(error)=>error.to_string(),
            Self::Group(message,errors)=>format!("{message}: {}",errors.iter()
                .map(Self::diagnostic_owned).collect::<Vec<_>>().join("; ")),
            Self::Python(_)=>"non-native failure (diagnostic rejected outside numerical ABI)".into(),
        }
    }

    pub(crate) fn combine(message:&'static str,mut errors:Vec<Self>,group:bool)->Result<(),Self> {
        if errors.is_empty(){Ok(())}
        else if !group && errors.len()==1 {Err(errors.pop().unwrap())}
        else {Err(Self::Group(message,errors))}
    }
    /// True iff every leaf is a definite non-quarantined native failure whose
    /// physical work was already confirmed drained by the caller. Transport,
    /// IO, protocol, Python, and Quarantined failures always return false.
    pub(crate) fn is_settled_publication_failure(&self)->bool {
        match self {
            Self::Native(error)=>matches!(
                error.as_ref(),
                DataFlowError::Cancelled
                    | DataFlowError::Exhausted(_)
                    | DataFlowError::OperationFailed(_)
                    | DataFlowError::Invalid(_)
                    | DataFlowError::Stale(_)
                    | DataFlowError::NotFound(_)
                    | DataFlowError::Busy(_)
                    | DataFlowError::Capacity(_)
                    | DataFlowError::RemoteBusy(_)
                    | DataFlowError::MissingReplica
                    | DataFlowError::Stopping
            ) || matches!(
                error.as_ref(),
                DataFlowError::Metadata(msg)
                    if msg.contains("provider heartbeat is not confirmed")
                        || msg.contains("command not allowed when used memory > 'maxmemory'")
                        || msg.contains("OOM command not allowed")
                        || msg.contains("OOM: command not allowed")
                        || msg.contains("OOM_ROLLED_BACK:")
            ) || matches!(
                error.as_ref(),
                DataFlowError::Transfer(msg)
                    if msg.contains("command not allowed when used memory > 'maxmemory'")
                        || msg.contains("OOM command not allowed")
                        || msg.contains("OOM: command not allowed")
                        || msg.contains("OOM_ROLLED_BACK:")
            ),
            Self::Group(_,errors)=>!errors.is_empty() && errors.iter().all(Self::is_settled_publication_failure),
            Self::Python(_)=>false,
        }
    }
    pub(crate) fn into_python(self)->PyErr {
        match self {
            Self::Native(error)=>crate::client::error_ref(&error),
            Self::Python(error)=>omni_native_runtime::bindings::python::with_python(|py|
                omni_native_runtime::bindings::python::retained_error(py,&error).unwrap_or_else(|_|error.clone_ref(py))),
            Self::Group(message,errors)=>grouped(message,errors.into_iter().map(Self::into_python).collect()).unwrap_err(),
        }
    }
    pub(crate) fn into_native(self)->omni_flow_data_flow_v2::DataFlowError {
        use omni_flow_data_flow_v2::DataFlowError;
        match self {
            Self::Native(error)=>crate::sequence_common::PreparationFailure::from(error).into_native(),
            Self::Python(error)=>DataFlowError::Quarantined(error.to_string()),
            Self::Group(message,errors)=> {
                let errors=errors.into_iter().map(Self::into_native).collect::<Vec<_>>();
                if errors.iter().all(|error|matches!(error,DataFlowError::Cancelled)) {DataFlowError::Cancelled}
                else if errors.iter().all(|error|matches!(error,DataFlowError::Exhausted(_)|DataFlowError::Cancelled)) {
                    DataFlowError::Exhausted(format!("{message}: {}",errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))
                }
                else if errors.iter().all(|error|matches!(error,DataFlowError::Exhausted(_)|DataFlowError::OperationFailed(_)|DataFlowError::Cancelled)) {
                    DataFlowError::OperationFailed(format!("{message}: {}",errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))
                }
                else {DataFlowError::Quarantined(format!("{message}: {}",errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")))}
            },
        }
    }
    pub(crate) fn publication(self)->Option<Self> {
        match self {
            Self::Native(error) if matches!(&*error,omni_flow_data_flow_v2::DataFlowError::Cancelled)=>None,
            Self::Python(error)=> {
                let error=omni_native_runtime::bindings::python::with_python(|py|error.clone_ref(py));
                publication_error(vec![error]).map(|error|Self::Python(Arc::new(
                    omni_native_runtime::bindings::python::capture_error(error))))
            },
            Self::Group(message,errors)=> {
                let errors=errors.into_iter().filter_map(Self::publication).collect::<Vec<_>>();
                (!errors.is_empty()).then(||Self::Group(message,errors))
            },
            error=>Some(error),
        }
    }
}
#[derive(Clone)]
pub(crate) enum Handle {
    Kv(Arc<omni_flow_data_flow_v2::sdk::kv_sequence::KvLease>),Preload(PreloadHandle),
    #[cfg(test)] Test(Arc<dyn Fn()->PyResult<()>+Send+Sync>),
    #[cfg(test)] AsyncTest(Arc<dyn Fn()->TestCloseFuture+Send+Sync>),
}
impl Handle {
    pub(crate) fn capture(value:&Bound<'_,PyAny>)->PyResult<Self> {
        if let Ok(v)=value.extract::<PyRef<'_,KvLease>>() {return Ok(Self::Kv(v.inner.clone()));}
        if let Ok(v)=value.extract::<PyRef<'_,PreloadHandle>>() {return Ok(Self::Preload((*v).clone()));}
        Err(PyTypeError::new_err("sequence cleanup requires a native KV or preload handle"))
    }
    pub(crate) fn native(&self)->Option<omni_flow_data_flow_v2::sdk::sequence_cleanup::Handle> {
        use omni_flow_data_flow_v2::sdk::sequence_cleanup::Handle as Native;
        match self {
            Self::Kv(value)=>Some(Native::Kv(value.clone())),
            Self::Preload(value)=>Some(Native::Preload(value.inner.clone())),
            #[cfg(test)] Self::Test(_)|Self::AsyncTest(_)=>None,
        }
    }
    pub(crate) async fn join_inputs_owned(&self)->Result<(),Failure> {
        match self.native() {Some(handle)=>handle.join_inputs().await.map_err(Into::into),None=>Ok(())}
    }
    pub(crate) async fn join_inputs(&self)->PyResult<()> {
        self.join_inputs_owned().await.map_err(Failure::into_python)
    }
    pub(crate) async fn close_owned(&self)->Result<(),Failure> {
        if let Some(handle)=self.native() {return handle.close().await.map_err(Into::into);}
        #[cfg(test)] match self {
            Self::Test(close)=>return close().map_err(|e|Failure::Python(Arc::new(e))),
            Self::AsyncTest(close)=>return close().await.map_err(|e|Failure::Python(Arc::new(e))),
            _=>unreachable!("native handle projected above"),
        }
        #[cfg(not(test))] unreachable!("every production handle has a native projection")
    }
    pub(crate) async fn close(&self)->PyResult<()> {self.close_owned().await.map_err(Failure::into_python)}

}
#[derive(Clone)]
pub(crate) enum Completion {Publication(PublicationFuture),Kv(KvFuture)}
impl Completion {
    pub(crate) fn capture(value:&Bound<'_,PyAny>)->PyResult<Self> {
        if let Ok(v)=value.extract::<PyRef<'_,PublicationFuture>>() {return Ok(Self::Publication((*v).clone()));}
        if let Ok(v)=value.extract::<PyRef<'_,KvFuture>>() {return Ok(Self::Kv((*v).clone()));}
        Err(PyTypeError::new_err("sequence cleanup requires a native publication receipt"))
    }
    pub(crate) async fn join_owned(&self,cancel:bool)->Result<(),Failure> {
        use omni_flow_data_flow_v2::sdk::sequence_cleanup::Completion as Native;
        let native=match self {
            Self::Publication(value)=>Native::Publication(value.native_handle()),
            Self::Kv(value)=>Native::Kv(value.native.clone()),
        };
        native.join(cancel).await.map_err(Failure::from)
    }
    pub(crate) async fn join(&self,cancel:bool)->PyResult<()> {
        self.join_owned(cancel).await.map_err(Failure::into_python)
    }

}

pub(crate) fn combined(message:&str,mut errors:Vec<PyErr>)->PyResult<()> {
    if errors.is_empty(){return Ok(());}
    if errors.len()==1{return Err(errors.pop().unwrap());}
    grouped(message,errors)
}
pub(crate) fn grouped(message:&str,errors:Vec<PyErr>)->PyResult<()> {
    if errors.is_empty(){return Ok(());}
    Err(omni_native_runtime::bindings::python::with_python(|py| {
        let values=errors.into_iter().map(|e|e.into_value(py)).collect::<Vec<_>>();
        match py.import("builtins").and_then(|m|m.getattr("BaseExceptionGroup")).and_then(|t|t.call1((message,values))) {
            Ok(value)=>PyErr::from_value(value),Err(error)=>error,
        }
    }))
}
pub(crate) fn publication_error(errors:Vec<PyErr>)->Option<PyErr> {
    let failures=omni_native_runtime::bindings::python::with_python(|py|errors.into_iter().filter_map(|e| {
        if e.is_instance_of::<NativeCancelled>(py) {return None;}
        let value=e.value(py);
        let is_group=py.import("builtins").and_then(|m|m.getattr("BaseExceptionGroup")).and_then(|t|value.is_instance(&t)).unwrap_or(false);
        if is_group {
            match value.call_method1("split",(py.get_type::<NativeCancelled>(),)).and_then(|v|v.get_item(1)) {
                Ok(value) if value.is_none()=>None,Ok(value)=>Some(PyErr::from_value(value)),Err(error)=>Some(error),
            }
        } else {Some(e)}
    }).collect::<Vec<_>>());
    combined("publication failures",failures).err()
}

/// A collection of native handles, not a second lease authority. Closing all
/// members remains mandatory even if one member fails its physical fence.
pub(crate) async fn close_handles_owned(handles:Vec<Handle>)->Vec<Result<(),Failure>> {
    if let Some(native)=handles.iter().map(Handle::native).collect::<Option<Vec<_>>>() {
        return omni_flow_data_flow_v2::sdk::sequence_cleanup::close_handles(native).await
            .into_iter().map(|result|result.map_err(Into::into)).collect();
    }
    let Some(limit)=std::num::NonZeroUsize::new(handles.len()) else {return vec![];};
    omni_native_runtime::task::collect_bounded(handles.into_iter().map(|handle|async move {handle.close_owned().await}),limit).await
}
pub(crate) async fn close_handles(handles:Vec<Handle>)->Vec<PyResult<()>> {
    close_handles_owned(handles).await.into_iter().map(|result|result.map_err(Failure::into_python)).collect()
}

#[pyclass(name="NativeSequenceHold")]
#[derive(Clone)]
pub(crate) struct Hold {pub(crate) handles:Vec<Handle>}
impl Hold {
    async fn close_native(&self)->PyResult<String> {
        let errors=close_handles(self.handles.iter().rev().cloned().collect()).await.into_iter().filter_map(Result::err).collect();
        grouped("native session hold cleanup failed",errors)?;
        Ok("{\"released\":true}".into())
    }
}
#[pymethods]
impl Hold {
    #[new]
    fn new(handles:Vec<Bound<'_,PyAny>>)->PyResult<Self> {
        Ok(Self {handles:handles.iter().map(Handle::capture).collect::<PyResult<_>>()?})
    }
    fn close(&self,py:Python<'_>)->PyResult<String> {
        use omni_native_runtime::bindings::python::PythonBoundary as _;
        py.without_gil(||omni_native_runtime::task::block_on(self.close_native()))
    }
    fn close_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.close_native().await},|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),|e|e,||Ok(()))
    }
}

/// Retains each provider's existing native state. KV and history bindings use
/// the same registry; no request ownership or lifecycle is duplicated here.
#[pyclass(name="NativeSequenceCleanup")]
#[derive(Clone,Default)]
pub(crate) struct Providers {
    publication_roster:Arc<std::sync::OnceLock<crate::sequence_provider_state::publication_roster::PublicationRoster>>,
    entries:Arc<parking_lot::Mutex<Vec<(crate::sequence_provider_state::ProviderState,crate::publication::PublicationRegistry)>>>,
}
impl Providers {
    /// Request terminal only quiesces retained executions. Role shutdown must
    /// retire those original session owners while their compute workers and MM
    /// are still alive. Each Sessions owner seals admission and joins its own
    /// accepted IO; this registry does not create a second lifecycle authority.
    pub(crate) async fn close_owned(&self)->Result<(),Failure> {
        let providers=self.entries.lock().clone();
        let mut errors=vec![];
        for (state,_) in providers {
            if let Some(sessions)=state.compute_sessions_native() {
                if let Err(error)=sessions.core().close().await {errors.push(error.into());}
            }
        }
        Failure::combine("native session shutdown failed",errors,false)
    }
    /// Only graph terminal calls this; idle/branch release must not seal the
    /// shared request's still-open publication context.
    pub(crate) async fn finish_publications_owned(&self,name:&str,session:Option<&str>,cancel:bool)->Result<(),Failure> {
        let Some(roster)=self.publication_roster.get() else {return Ok(());};
        let Some(request)=roster.client.cleanup_named_request_id(name,session)? else {return Ok(());};
        let Some(owner)=roster.client.existing_publication_owner(name,session,request)? else {return Ok(());};
        owner.close_submissions_async().await;
        let providers=self.entries.lock().clone();let mut errors=Vec::new();
        if let Some(session)=session {
            let key=(name.to_owned(),session.to_owned());
            for (state,_) in providers {
                if let Err(error)=state.drain_publication_submissions(&key,cancel).await {errors.push(error);}
            }
        }
        if let Err(error)=owner.finish_async(!errors.is_empty(),cancel).await {errors.push(error.into());}
        Failure::combine("original request publication closure failed",errors,false)
    }

    /// Only the request's graph terminal may retire a resident execution.
    /// Idle/activation Prepare remains a separate, non-retiring operation.
    pub(crate) async fn terminal_owned(&self,request:&str,session:Option<&str>,cancel:bool)->Result<(),Failure> {
        let Some(session)=session else{return Ok(());};
        let providers=self.entries.lock().clone();
        let mut errors=vec![];
        for (state,_) in providers {
            if let Some(sessions)=state.compute_sessions_native() {
                let result=if cancel && !sessions.can_preserve_on_cancel(session,request).await {sessions.release(session,Some(request),true).await.map(|_|())}
                    else {sessions.graph_terminal(session,request).await};
                if let Err(error)=result {errors.push(error.into());}
            }
        }
        Failure::combine("native graph terminal cleanup failed",errors,false)
    }
    pub(crate) async fn prepare_owned(&self,request:String,session:Option<String>,cancel:bool)->Result<(),Failure> {
        let Some(session)=session else {return Ok(());};
        let providers=self.entries.lock().clone();
        let mut errors=vec![];
        for (state,publications) in providers {
            if let Err(error)=state.finish_owned((request.clone(),session.clone()),&publications,cancel,None,true).await {errors.push(error);}
            // Retained execution IO outlives provider handles removed above.
            // Drain its original native receipts before the caller releases
            // Tmp views, while keeping graph-terminal admission closed.
            if let Some(sessions)=state.compute_sessions_native() {
                if let Err(error)=sessions.quiesce_activation(&session,&request).await {errors.push(error.into());}
            }
        }
        Failure::combine("native request sequence cleanup failed",errors,false)
    }
    pub(crate) async fn prepare_native(&self,request:String,session:Option<String>,cancel:bool)->PyResult<()> {
        self.prepare_owned(request,session,cancel).await.map_err(Failure::into_python)
    }
}
#[pymethods]
impl Providers {
    fn close_service<'py>(&self,py:Python<'py>)->PyResult<Bound<'py,pyo3::types::PyCapsule>> {
        let owner=self.clone();
        let service=omni_native_runtime::close_service::export(Arc::new(move || {
            let owner=owner.clone();
            Box::pin(async move {owner.close_owned().await.map_err(|error|error.diagnostic_owned())})
        }));
        pyo3::types::PyCapsule::new_with_destructor(py,service,
            Some(omni_native_runtime::service_abi::CAPSULE_NAME.to_owned()),
            |service,_|omni_native_runtime::bindings::service_abi::drop_capsule_service(service))
    }
#[new] fn new()->Self {Self::default()}
/// Startup-only typed resource descriptions; no per-request lifecycle here.
/// Validate a consumer against the already frozen startup declaration. This
/// neither replaces history authority nor extends the original domain roster.
fn ensure_publication_roster(&self,py:Python<'_>,client:&crate::client::Client,configs_json:&str)->PyResult<()> {
    let configs:Vec<omni_flow_data_flow_v2::service::models::NativeKvConfig>=serde_json::from_str(configs_json)
        .map_err(|error|PyRuntimeError::new_err(error.to_string()))?;
    if configs.is_empty() {return Err(PyRuntimeError::new_err("publication consumer requires registered KV aliases"));}
    if let Some(roster)=self.publication_roster.get() {
        if !Arc::ptr_eq(&roster.client,&client.inner) {return Err(PyRuntimeError::new_err("publication consumer client differs"));}
        let registered=roster.kv.iter().map(serde_json::to_value).collect::<Result<Vec<_>,_>>()
            .map_err(|error|PyRuntimeError::new_err(error.to_string()))?;
        for config in configs {
            let value=serde_json::to_value(config).map_err(|error|PyRuntimeError::new_err(error.to_string()))?;
            if !registered.contains(&value) {return Err(PyRuntimeError::new_err("publication consumer differs from frozen registered KV roster"));}
        }
        return Ok(());
    }
    self.configure_publication_roster(py,client,configs_json)
}
#[pyo3(signature=(client,configs_json))]
fn configure_publication_roster(&self,py:Python<'_>,client:&crate::client::Client,configs_json:&str)->PyResult<()> {
    use omni_native_runtime::bindings::python::PythonBoundary as _;
    let kv:Vec<omni_flow_data_flow_v2::service::models::NativeKvConfig>=serde_json::from_str(configs_json).map_err(|e|PyRuntimeError::new_err(e.to_string()))?;
    if kv.is_empty() {return Err(PyRuntimeError::new_err("publication roster requires registered KV aliases"));}
    let roster=crate::sequence_provider_state::publication_roster::PublicationRoster {client:client.inner.clone(),kv};
    py.without_gil(|| {
        if let Some(old)=self.publication_roster.get() {
            if !old.same(&roster).map_err(crate::client::error)? {return Err(PyRuntimeError::new_err("registered publication roster changed"));}
            return Ok(());
        }
        if let Err(roster)=self.publication_roster.set(roster) {
            if !self.publication_roster.get().unwrap().same(&roster).map_err(crate::client::error)? {return Err(PyRuntimeError::new_err("concurrent publication roster changed"));}
        }
        Ok(())
    })
}
    fn register(&self,py:Python<'_>,state:&crate::sequence_provider_state::ProviderState,publications:&crate::publication::PublicationRegistry)->PyResult<()> {
        use omni_native_runtime::bindings::python::PythonBoundary as _;
        let state=state.clone();let publications=publications.clone();
        py.without_gil(|| {
            state.bind_publication_roster(self.publication_roster.clone()).map_err(crate::client::error)?;
            let mut entries=self.entries.lock();
            if !entries.iter().any(|(existing,_)|existing.same_owner(&state)) {entries.push((state,publications));}
            Ok(())
        })
    }
    #[pyo3(signature=(request,session=None,cancel=false))]
    fn prepare(&self,py:Python<'_>,request:String,session:Option<String>,cancel:bool)->PyResult<()> {
        use omni_native_runtime::bindings::python::PythonBoundary as _;
        py.without_gil(||omni_native_runtime::task::block_on(self.prepare_native(request,session,cancel)))
    }
    #[pyo3(signature=(request,event_loop,port,session=None,cancel=false))]
    fn prepare_async(&self,py:Python<'_>,request:String,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,session:Option<String>,cancel:bool)->PyResult<Py<PyAny>> {
        let owner=self.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
            async move {owner.prepare_native(request,session,cancel).await},|(),py|Ok(py.None()),|e|e,||Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn python() {pyo3::prepare_freethreaded_python();}
    #[test]
    fn native_error_retention_and_empty_cancel_need_no_python() {
        use omni_flow_data_flow_v2::DataFlowError;
        let registry=crate::publication::PublicationRegistry::default();
        registry.remember_errors_owned("cancelled",vec![DataFlowError::Cancelled.into()]).unwrap();
        assert!(registry.failure_owned("cancelled").unwrap().is_none());
        let original=Arc::new(DataFlowError::Invalid("publication rejected".into()));
        let failure=registry.remember_errors_owned("failed",vec![
            DataFlowError::Cancelled.into(),Failure::Native(original.clone()),
        ]).unwrap_err();
        assert!(matches!(failure,Failure::Native(ref value) if Arc::ptr_eq(value,&original)));
        assert!(matches!(registry.failure_owned("failed").unwrap(),Some(Failure::Native(ref value)) if Arc::ptr_eq(value,&original)));
        assert!(matches!(failure.into_native(),DataFlowError::Invalid(_)));
        omni_native_runtime::task::block_on(Providers::default().prepare_owned(
            "request".into(),Some("session".into()),true)).unwrap();
        // Run this filter in a fresh process: accidental error projection would
        // initialize Python (or panic), despite having no business callback.
    }

    #[test]
    fn hold_closes_every_member_before_waiting_for_a_delayed_fence() {
        use std::{future::Future,task::{Context,Poll,Waker},sync::atomic::{AtomicBool,Ordering}};
        python();
        let started=Arc::new(AtomicBool::new(false));
        let (resolve,pending)=omni_native_runtime::promise::promise::<PyResult<()>>();
        let pending=Arc::new(parking_lot::Mutex::new(Some(pending)));
        let hold=Hold {handles:vec![
            Handle::Test(Arc::new({let started=started.clone();move|| {
                started.store(true,Ordering::Release);
                Err(PyRuntimeError::new_err("sibling close failed"))
            }})),
            Handle::AsyncTest(Arc::new(move|| {
                let pending=pending.lock().take().unwrap();
                Box::pin(async move {pending.await.expect("original fence resolver")})
            })),
        ]};
        let mut join=Box::pin(hold.close_native());
        let mut context=Context::from_waker(Waker::noop());
        assert!(matches!(join.as_mut().poll(&mut context),Poll::Pending));
        assert!(started.load(Ordering::Acquire),"a delayed member prevented sibling close submission");
        // A known sibling error still cannot bypass another member's real fence.
        assert!(matches!(join.as_mut().poll(&mut context),Poll::Pending));
        resolve.resolve(Ok(()));
        let error=omni_native_runtime::task::block_on(join).unwrap_err();
        omni_native_runtime::bindings::python::with_python(|py| {
            let failures=error.value(py).getattr("exceptions").unwrap();
            assert_eq!(failures.len().unwrap(),1);
            assert_eq!(failures.get_item(0).unwrap().str().unwrap().to_string(),"sibling close failed");
        });
    }
    #[test]
    fn publication_ack_requires_native_completion() {
        use omni_flow_data_flow_v2::sdk::kv_receipt::validate_publication as confirm;
        for value in [serde_json::Value::Null,serde_json::json!(false),serde_json::json!({"state":"cancelled"}),serde_json::json!({"state":"native_produced","pages":[],"results":[]})] {
            assert!(confirm(&value).is_err());
        }
        for value in [serde_json::json!({"state":"native_produced","pages":[]}),serde_json::json!({"state":"native_produced","pages":[],"results":null}),serde_json::json!({"state":"native_produced","pages":[],"results":[{"state":"native_produced","pages":[]}]})] {
            confirm(&value).unwrap();
        }
    }
    #[test]
    fn cancellation_does_not_hide_or_poison_real_failures() {
        python();
        assert!(publication_error(vec![NativeCancelled::new_err("first"),NativeCancelled::new_err("second")]).is_none());
        for reverse in [false,true] {
            let mut errors=vec![NativeCancelled::new_err("cancelled"),PyRuntimeError::new_err("publication failed")];
            if reverse {errors.reverse();}
            let failure=publication_error(errors).unwrap();
            omni_native_runtime::bindings::python::with_python(|py| {
                assert!(failure.is_instance_of::<PyRuntimeError>(py));
                assert!(!failure.is_instance_of::<NativeCancelled>(py));
                assert_eq!(failure.value(py).str().unwrap().to_string(),"publication failed");
            });
        }
    }
    #[test]
    fn nested_groups_keep_only_real_errors() {
        python();
        let group=combined("inner",vec![NativeCancelled::new_err("cancelled"),PyRuntimeError::new_err("real")]).unwrap_err();
        let group=combined("outer",vec![NativeCancelled::new_err("outer cancelled"),group]).unwrap_err();
        let failure=publication_error(vec![group]).unwrap();
        omni_native_runtime::bindings::python::with_python(|py| {
            let outer=failure.value(py).getattr("exceptions").unwrap();assert_eq!(outer.len().unwrap(),1);
            let inner=outer.get_item(0).unwrap().getattr("exceptions").unwrap();assert_eq!(inner.len().unwrap(),1);
            assert_eq!(inner.get_item(0).unwrap().str().unwrap().to_string(),"real");
        });
    }
}

//! Pair synchronous numerical callbacks with their original native IO owners.
//! A returned value is visible to collective RPC only after this receipt joins
//! every actual checkpoint/close. No Python resource callback or new executor.
use crate::{grant::NativeGrant,retained_forward::{PreparedTensorAccess,RetainedForwardStep}};
use omni_flow_data_flow_v2::types::DataFlowError;
use omni_native_runtime::{bindings::{python::PythonBoundary as _,adapters::zmq_rpc::NativeRpcUnconfirmed},
    io::receipt::Receipt};
use pyo3::{prelude::*,exceptions::{PyBaseException,PyBaseExceptionGroup,PyRuntimeError,PyValueError},types::{PyDict,PyList}};
use std::{collections::HashSet,sync::Arc};

/// One explicit numerical region's original retained exclusions. This context
/// moves into the existing native completion Future; it owns no lease/registry
/// and cannot make a physical completion decision of its own.
#[pyclass(frozen)]
pub struct NativeEndpointScope {compute_thread:std::thread::ThreadId,forwards:omni_native_runtime::io::StateMutex<Option<Vec<ScopedForward>>>,active_numerical:std::sync::atomic::AtomicUsize}
struct RetainedCheckpoint {grant:NativeGrant,host:bool,stream:u64,record_error:Option<DataFlowError>}
struct ScopedForward {step:RetainedForwardStep,checkpoints:Vec<RetainedCheckpoint>}
impl NativeEndpointScope {
    fn check_compute_thread(&self)->PyResult<()> {
        if self.compute_thread!=std::thread::current().id() {return Err(PyValueError::new_err("endpoint claims must remain on their original numerical thread"));}
        Ok(())
    }
    fn take(&self)->PyResult<Vec<ScopedForward>> {
        self.check_compute_thread()?;
        let mut forwards=self.forwards.lock();
        if self.active_numerical.load(std::sync::atomic::Ordering::Acquire)!=0 {return Err(PyValueError::new_err("native compute scope still has an active numerical call"));}
        forwards.take().ok_or_else(||PyValueError::new_err("native compute scope was already submitted"))
    }
}
impl Drop for NativeEndpointScope {
    fn drop(&mut self) {
        if let Some(steps)=self.forwards.get_mut() {
            for forward in steps {forward.step.seal_endpoint_failure();}
        }
    }
}

/// A bounded numerical call borrows the endpoint's original claims. Unlike a
/// token-generation driver it neither admits requests nor publishes token rows.
#[pyclass(frozen)]
pub struct NativeBoundedNumericalDriver {numerical:Py<PyAny>}
#[pymethods]
impl NativeBoundedNumericalDriver {
    #[new]
    fn new(py:Python<'_>,numerical:Py<PyAny>)->PyResult<Self> {
        if !numerical.bind(py).is_callable() {return Err(PyValueError::new_err("bounded numerical implementation must be callable"));}
        Ok(Self {numerical})
    }
    fn forward(&self,py:Python<'_>,batch:Py<PyAny>,args:&Bound<'_,pyo3::types::PyTuple>,kwargs:&Bound<'_,PyDict>)->PyResult<Py<PyAny>> {
        let scope=batch.bind(py).getattr("_omni_native_endpoint_scope")?;
        let scope=scope.extract::<PyRef<'_,NativeEndpointScope>>()?;
        scope.check_compute_thread()?;
        {
            let claims=scope.forwards.lock();
            if claims.as_ref().is_none_or(Vec::is_empty) {
                return Err(PyValueError::new_err("bounded numerical call requires active original endpoint claims"));
            }
            scope.active_numerical.fetch_add(1,std::sync::atomic::Ordering::AcqRel);
        }
        struct ActiveCall<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for ActiveCall<'_> {fn drop(&mut self) {self.0.fetch_sub(1,std::sync::atomic::Ordering::AcqRel);}}
        let _active=ActiveCall(&scope.active_numerical);
        // Numerical execution stays on the caller's compute worker, preserving
        // its CUDA stream. Only the outer endpoint records and joins completion.
        let values=std::iter::once(batch.bind(py).clone()).chain(args.iter()).collect::<Vec<_>>();
        Ok(self.numerical.bind(py).call(pyo3::types::PyTuple::new(py,values)?,Some(kwargs))?.unbind())
    }
}
#[pymethods]
impl NativeEndpointScope {
    #[new]
    pub(crate) fn new()->Self {Self {compute_thread:std::thread::current().id(),forwards:omni_native_runtime::io::StateMutex::new(Some(vec![])),active_numerical:std::sync::atomic::AtomicUsize::new(0)}}
    #[pyo3(signature=(client,capabilities,rank,ordinal,host,stream,prepared=None))]
    fn claim_forward(&self,py:Python<'_>,client:&crate::client::Client,capabilities:&str,
        rank:u32,ordinal:u32,host:bool,stream:u64,prepared:Option<&str>)->PyResult<()> {
        self.claim_forward_owned(py,client,capabilities,rank,ordinal,host,stream,prepared)
    }
}

impl NativeEndpointScope {
    pub(crate) fn claim_forward_owned(&self,py:Python<'_>,client:&crate::client::Client,
        capabilities:&str,rank:u32,ordinal:u32,host:bool,stream:u64,prepared:Option<&str>)->PyResult<()> {
        self.check_compute_thread()?;
        let mut steps=Vec::new();
        if let Some(prepared)=prepared {
            let anchors:Vec<omni_flow_data_flow_v2::service::protocol::ProducerAttach>=serde_json::from_str(prepared)
                .map_err(|error|PyValueError::new_err(error.to_string()))?;
            let anchors=anchors.into_iter().map(|anchor|serde_json::to_string(&anchor)
                .map_err(|error|PyValueError::new_err(error.to_string()))).collect::<PyResult<Vec<_>>>()?;
            if anchors.iter().collect::<HashSet<_>>().len()!=anchors.len() {
                return Err(PyValueError::new_err("duplicate workspace completion anchor"));
            }
            for anchor in anchors {
                // These are the original local Registry reservations. Failure
                // before compute drops only unstarted claims, as the scalar API.
                steps.push(client.claim_workspace_forward_impl(py,&anchor,ordinal,host,stream)?);
            }
        } else {
            let values:Vec<serde_json::Value>=serde_json::from_str(capabilities)
                .map_err(|error|PyValueError::new_err(error.to_string()))?;
            if !values.is_empty() {
                steps.push(client.claim_retained_forward_impl(py,capabilities,rank,ordinal,host,stream)?);
            }
        }
        let steps=steps.into_iter().map(|step| {
            let grants=py.without_gil(||step.completion_grants())?;
            Ok(ScopedForward {step,checkpoints:grants.into_iter().map(|(grant,host,stream)|
                RetainedCheckpoint {grant,host,stream,record_error:None}).collect()})
        }).collect::<PyResult<Vec<_>>>()?;
        let mut forwards=self.forwards.lock();
        let destination=forwards.as_mut().ok_or_else(||PyValueError::new_err("native compute scope was already submitted"))?;
        destination.extend(steps);
        Ok(())
    }
}

struct ForwardClaims {steps:Vec<ScopedForward>,complete:bool}
impl ForwardClaims {
    fn complete(&mut self) {
        for forward in &mut self.steps {forward.step.release_endpoint_completion();}
        self.complete=true;
    }
}
impl Drop for ForwardClaims {
    fn drop(&mut self) {
        if !self.complete {for forward in &self.steps {forward.step.seal_endpoint_failure();}}
    }
}

struct Claim {step:RetainedForwardStep,host:bool,complete:bool}
impl Claim {
    fn complete(&mut self) {self.step.release_endpoint_completion();self.complete=true;}
}
impl Drop for Claim {
    fn drop(&mut self) {
        if !self.complete {self.step.seal_endpoint_failure();}
        // RetainedForwardStep drops only local exclusion. On uncertainty the
        // original entry is already retiring, so another claim cannot reuse it.
        // Original Registry::finish still owns physical retirement of the grant.
    }
}
struct Entry {grant:NativeGrant,claim:Option<Claim>,record_error:Option<DataFlowError>}
pub(crate) struct Outcome {
    value:Option<Py<PyAny>>,error:Option<PyErr>,cleanup:Vec<PyErr>,
    // Captured at the numerical ABI; native observers never inspect PyErr.
    native_failure:Option<String>, native_unconfirmed:bool,
    io_cleanup:Vec<crate::sequence_cleanup::Failure>,
    // Management IO completes without acquiring the GIL. Only explicit Python
    // SDK observation projects its error; the original receipt keeps truth.
    management:Option<Result<(),crate::sequence_cleanup::Failure>>,
    // Failed original claims/grants remain retained by the same RPC receipt.
    // Dropping an Unknown receipt seals its original registry entries first.
    _failed:Vec<Entry>,
    _forwards:ForwardClaims,
}

/// Strong same-extension return protocol, version 1. This is never selected by
/// method name, model identity, or the duck-typed presence of done/result.
#[pyclass(frozen)]
pub struct NativeEndpointCompletion {receipt:Receipt<Arc<Outcome>>}
impl NativeEndpointCompletion {
    /// Only for pure validation that rejected BEFORE any claim or IO
    /// submission. This is not a physical fence and must never consume an
    /// accepted operation's failure. Preserve the original error classification.
    pub(crate) fn rejected_before_submission(py:Python<'_>,error:PyErr)->Self {
        let (producer,pending)=omni_native_runtime::promise::promise();
        let native_unconfirmed=numerical_error_unconfirmed(py,Some(&error)).unwrap_or(true);
        let native_failure=Some(omni_native_runtime::bindings::python::error_diagnostic(py,&error,&[]));
        producer.resolve(Arc::new(Outcome {value:None,error:Some(error),cleanup:vec![],management:None,
            native_failure,native_unconfirmed,io_cleanup:vec![],
            _failed:vec![],_forwards:ForwardClaims {steps:vec![],complete:true}}));
        Self {receipt:Receipt::new(pending)}
    }
    /// Native management IO joins the same receipt protocol as numerical
    /// endpoints. No Python task or coroutine owns its progress.
    pub(crate) fn submit_owned<F>(future:F)->PyResult<Self>
    where F:std::future::Future<Output=Result<(),crate::sequence_cleanup::Failure>>+Send+'static {
        let pending=omni_native_runtime::task::submit_owned(async move {
            let result=future.await;
            Arc::new(Outcome {value:None,error:None,cleanup:vec![],management:Some(result),
                native_failure:None,native_unconfirmed:false,io_cleanup:vec![],
                _failed:vec![],_forwards:ForwardClaims {steps:vec![],complete:true}})
        }).map_err(|error|NativeRpcUnconfirmed::new_err(format!("native management submission failed: {error}")))?;
        Ok(Self {receipt:Receipt::new(pending)})
    }
    pub(crate) async fn observe_owned(&self)->Result<Arc<Outcome>,crate::sequence_cleanup::Failure> {
        self.receipt.observe(true).await
            .map_err(|error|crate::sequence_cleanup::Failure::from(DataFlowError::Quarantined(format!("native endpoint completion unavailable: {error}"))))?
            .ok_or_else(||DataFlowError::Quarantined("native endpoint completion absent after join".into()).into())
    }
    pub(crate) fn ready(&self)->PyResult<Option<Arc<Outcome>>> {
        // Receipt.observe(false) uses try_lock and a short Promise readiness
        // mutex. It never observes a remote endpoint or waits for actual IO.
        omni_native_runtime::task::block_on(self.receipt.observe(false))
            .map_err(|error|NativeRpcUnconfirmed::new_err(format!("native endpoint completion unavailable: {error}")))
    }
}

impl Outcome {
    pub(crate) fn value(&self,py:Python<'_>)->Py<PyAny> {
        self.value.as_ref().map(|value|value.clone_ref(py)).unwrap_or_else(||py.None())
    }
    pub(crate) fn failure(&self)->Option<String> {
        match &self.management {
            Some(Err(failure))=>Some(format!("native management drain unconfirmed: {}",failure.diagnostic_owned())),
            Some(Ok(()))=>None,
            None=>{
                let mut diagnostics=self.native_failure.iter().cloned().collect::<Vec<_>>();
                diagnostics.extend(self.io_cleanup.iter().map(crate::sequence_cleanup::Failure::diagnostic_owned));
                (!diagnostics.is_empty()).then(||diagnostics.join("; "))
            },
        }
    }
    fn result_python(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        if let Some(Err(failure))=&self.management {
            let error=NativeRpcUnconfirmed::new_err("native management drain unconfirmed");
            error.set_cause(py,Some(failure.clone().into_python()));
            return Err(error);
        }
        let mut cleanup=self.cleanup.iter().map(|error|error.clone_ref(py)).collect::<Vec<_>>();
        cleanup.extend(self.io_cleanup.iter().cloned().map(crate::sequence_cleanup::Failure::into_python));
        match finish_error(py,self.error.as_ref().map(|error|error.clone_ref(py)),&cleanup,self.native_unconfirmed) {
            Some(error)=>Err(error),None=>Ok(self.value(py)),
        }
    }
    /// Numeric callbacks may return nested errors. Inspect the concrete
    /// exception hierarchy once at this ABI; text never classifies a fence.
    pub(crate) fn unconfirmed(&self,_py:Python<'_>)->PyResult<bool> {
        // A failed accepted management drain remains Unknown. Do not inspect
        // Python exception graphs or let a callback reclassify its receipt.
        Ok(self.unconfirmed_owned())
    }
    pub(crate) fn unconfirmed_owned(&self)->bool {
        self.management.as_ref().map_or(self.native_unconfirmed,Result::is_err)
    }
    pub(crate) fn result_owned(&self)->Result<(),crate::sequence_cleanup::Failure> {
        use crate::sequence_cleanup::Failure;
        // Preserve the original typed failure tree. Accepted management errors
        // still mean an unconfirmed drain, regardless of the leaf error kind.
        if let Some(result)=&self.management {
            return result.as_ref().map(|_|()).map_err(|failure|Failure::Group(
                "native management drain unconfirmed",vec![
                    DataFlowError::Quarantined("native management drain unconfirmed".into()).into(),
                    failure.clone(),
                ]));
        }
        let mut failures=Vec::new();
        if let Some(message)=&self.native_failure {
            failures.push(if self.native_unconfirmed {DataFlowError::Quarantined(message.clone())}
                else {DataFlowError::OperationFailed(message.clone())}.into());
        } else if self.native_unconfirmed {
            failures.push(DataFlowError::Quarantined("native endpoint completion unconfirmed".into()).into());
        }
        failures.extend(self.io_cleanup.iter().cloned());
        Failure::combine("native endpoint completion failed",failures,false)
    }
}
/// One concrete-type graph predicate for admission isolation and SDK/RPC
/// observation. No string classification and no second failure authority.
pub(crate) fn numerical_error_unconfirmed(py:Python<'_>,error:Option<&PyErr>)->PyResult<bool> {
    let Some(error)=error else{return Ok(false)};
    omni_native_runtime::bindings::errors::PhysicalFailureTypes::new(py,
        vec![py.get_type::<NativeRpcUnconfirmed>().into_any().unbind(),
             py.get_type::<crate::client::NativeQuarantined>().into_any().unbind()],
        vec![py.get_type::<crate::client::NativeCancelled>().into_any().unbind(),
             py.get_type::<crate::client::NativeOperationFailed>().into_any().unbind()])?.unconfirmed(py,error)
}

#[pyfunction]
pub(crate) fn physical_completion_unconfirmed(py:Python<'_>,error:Py<PyBaseException>)->PyResult<bool> {
    numerical_error_unconfirmed(py,Some(&PyErr::from_value(error.into_bound(py).into_any())))
}

#[pymethods]
impl NativeEndpointCompletion {
    #[getter] fn version(&self)->u32 {1}
    fn done(&self,py:Python<'_>)->PyResult<bool> {py.without_gil(||self.ready().map(|outcome|outcome.is_some()))}
    fn result(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let outcome=py.without_gil(||self.ready())?.ok_or_else(||PyRuntimeError::new_err("native endpoint completion is not ready"))?;
        outcome.result_python(py)
    }
    fn wait_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
        let receipt=self.receipt.clone();
        omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
            receipt.observe(true).await.map_err(|error|NativeRpcUnconfirmed::new_err(format!("native endpoint completion unavailable: {error}")))?
                .ok_or_else(||NativeRpcUnconfirmed::new_err("native endpoint completion is absent"))
        },|outcome,py|outcome.result_python(py),
            |error:PyErr|error,||Ok(()))
    }
    #[getter]
    fn cleanup_failures(&self,py:Python<'_>)->PyResult<Vec<Py<PyAny>>> {
        let outcome=py.without_gil(||self.ready())?.ok_or_else(||PyRuntimeError::new_err("native endpoint completion is not ready"))?;
        let mut failures=outcome.cleanup.iter().map(|error|error.clone_ref(py).into_value(py).into_any()).collect::<Vec<_>>();
        failures.extend(outcome.io_cleanup.iter().cloned().map(|failure|failure.into_python().into_value(py).into_any()));
        Ok(failures)
    }
}

fn seal_claims(claims:&Bound<'_,PyDict>) {
    for (_,value) in claims.iter() {
        if let Ok(claim)=value.extract::<PyRef<'_,PreparedTensorAccess>>() {claim.seal_endpoint_failure();}
    }
}

fn capture(grants:&Bound<'_,PyDict>,claims:&Bound<'_,PyDict>)->PyResult<Vec<Entry>> {
    // Validate the whole parameter projection before moving the first active
    // step. No Python callback or GIL release occurs between validation/move.
    let mut identities=HashSet::new();
    let mut prepared=Vec::new();
    for (key,value) in grants.iter() {
        let grant=value.extract::<PyRef<'_,NativeGrant>>()?.clone();
        let claim=match claims.get_item(&key)? {
            Some(value)=>{
                if !identities.insert(value.as_ptr() as usize) {return Err(PyValueError::new_err("duplicate workspace completion claim"));}
                value.extract::<PyRef<'_,PreparedTensorAccess>>()?.check_endpoint_completion(&grant)?;
                Some(value.extract::<Py<PreparedTensorAccess>>()?)
            },None=>None,
        };
        prepared.push((grant,claim));
    }
    if identities.len()!=claims.len() {return Err(PyValueError::new_err("workspace completion claims differ from grants"));}
    let py=grants.py();
    prepared.into_iter().map(|(grant,claim)| {
        let claim=match claim {
            Some(claim)=>{let (step,original,host)=claim.borrow_mut(py).take_endpoint_completion()?;
                debug_assert!(grant.endpoint_same_owner(&original));Some(Claim {step,host,complete:false})},
            None=>None,
        };
        Ok(Entry {grant,claim,record_error:None})
    }).collect()
}

fn finish_error(py:Python<'_>,primary:Option<PyErr>,cleanup:&[PyErr],uncertain:bool)->Option<PyErr> {
    if cleanup.is_empty() {return primary;}
    let errors=PyList::empty(py);
    for error in cleanup {let _=errors.append(error.value(py));}
    let group=PyBaseExceptionGroup::new_err(("native endpoint grants did not drain",errors.unbind()));
    if uncertain {
        // Do not turn failure of a physical fence into an application ACK.
        // Keep the original business error and every cleanup failure in cause.
        if let Some(primary)=primary {group.set_cause(py,Some(primary));}
        let error=NativeRpcUnconfirmed::new_err("native endpoint physical completion unconfirmed");
        error.set_cause(py,Some(group));Some(error)
    } else if let Some(primary)=primary {
        let _=primary.value(py).call_method1("add_note",(format!("native tensor fence failed: {group}"),));
        Some(primary)
    } else {Some(group)}
}

#[pyfunction]
pub(crate) fn endpoint_has_live_views(grants:&Bound<'_,PyDict>)->PyResult<bool> {
    let mut live=false;
    for (_,value) in grants.iter() {live |= value.extract::<PyRef<'_,NativeGrant>>()?.endpoint_live_views()!=0;}
    Ok(live)
}

#[pyfunction]
#[pyo3(signature=(grants,claims,scope,stream,value,primary=None,flush_error=None))]
pub(crate) fn submit_endpoint_completion(py:Python<'_>,grants:&Bound<'_,PyDict>,claims:&Bound<'_,PyDict>,
    scope:&NativeEndpointScope,stream:Option<u64>,value:Py<PyAny>,primary:Option<Py<PyBaseException>>,flush_error:Option<Py<PyBaseException>>)
    ->PyResult<NativeEndpointCompletion> {
    let primary=primary.map(|error|PyErr::from_value(error.into_bound(py).into_any()));
    let cleanup=flush_error.into_iter().map(|error|PyErr::from_value(error.into_bound(py).into_any())).collect::<Vec<_>>();
    let mut forwards=match scope.take() {
        Ok(steps)=>ForwardClaims {steps,complete:false},
        Err(error)=>{
            seal_claims(claims);
            let mut cleanup=cleanup;cleanup.push(error);
            return Err(finish_error(py,primary,&cleanup,true).expect("scope failure is retained"));
        },
    };
    let mut entries=match capture(grants,claims) {Ok(entries)=>entries,Err(error)=>{
        seal_claims(claims);
        let mut cleanup=cleanup;
        cleanup.push(error);
        return Err(finish_error(py,primary,&cleanup,true).expect("capture failure is retained"));
    }};
    let completion=complete_entries(py,entries,forwards,stream,value,primary,cleanup)?;
    // Only after native acceptance may Python drop its now-inactive projection.
    grants.clear();claims.clear();
    Ok(completion)
}

/// Transfer the native tensor index directly into the existing physical fence.
#[pyfunction]
#[pyo3(signature=(index,scope,stream,value,primary=None,flush_error=None))]
pub(crate) fn submit_indexed_endpoint_completion(py:Python<'_>,
    mut index:PyRefMut<'_,crate::tensor_index::NativeTensorIndex>,
    scope:&NativeEndpointScope,stream:Option<u64>,value:Py<PyAny>,
    primary:Option<Py<PyBaseException>>,flush_error:Option<Py<PyBaseException>>)
    ->PyResult<NativeEndpointCompletion> {
    index.active()?;
    let primary=primary.map(|error|PyErr::from_value(error.into_bound(py).into_any()));
    let mut cleanup=flush_error.into_iter().map(|error|PyErr::from_value(error.into_bound(py).into_any())).collect::<Vec<_>>();
    let validation=index.entries.values().try_for_each(|entry| {
        entry.claim.as_ref().map_or(Ok(()),|claim|claim.check_endpoint_completion(&entry.grant))
    });
    if let Err(error)=validation {
        index.seal();cleanup.push(error);
        return Err(finish_error(py,primary,&cleanup,true).expect("index validation failure"));
    }
    let forwards=match scope.take() {
        Ok(steps)=>ForwardClaims {steps,complete:false},
        Err(error)=>{
            index.seal();cleanup.push(error);
            return Err(finish_error(py,primary,&cleanup,true).expect("scope capture failure"));
        }
    };
    let mut entries=Vec::with_capacity(index.entries.len());
    for entry in index.entries.values_mut() {
        let claim=match entry.claim.as_mut() {
            Some(claim)=>match claim.take_endpoint_completion() {
                Ok((step,_,host))=>Some(Claim {step,host,complete:false}),
                Err(error)=>{
                    index.seal();cleanup.push(error);
                    return Err(finish_error(py,primary,&cleanup,true).expect("index capture failure"));
                }
            },
            None=>None,
        };
        entries.push(Entry {grant:entry.grant.clone(),claim,record_error:None});
    }
    // Reject reentrant numerical access while record_completion releases GIL.
    index.submitted=true;
    let completion=complete_entries(py,entries,forwards,stream,value,primary,cleanup)?;
    index.entries.clear();
    Ok(completion)
}

/// Same original checkpoint/close algorithm, accepting Rust-owned claims.
/// Validation occurs before the first move. Errors after claim remain paired
/// with the original retained exclusion and cannot become a settled rejection.
pub(crate) fn submit_typed_endpoint_completion(py:Python<'_>,mut claims:Vec<PreparedTensorAccess>,
    scope:&NativeEndpointScope,stream:Option<u64>,value:Py<PyAny>,primary:Option<PyErr>,cleanup:Vec<PyErr>)
    ->PyResult<NativeEndpointCompletion> {
    for claim in &claims {
        if let Err(error)=claim.grant().and_then(|grant|claim.check_endpoint_completion(&grant)) {
            for claim in &claims {claim.seal_endpoint_failure();}
            let mut cleanup=cleanup;cleanup.push(error);
            return Err(finish_error(py,primary,&cleanup,true).expect("claim validation failure"));
        }
    }
    let forwards=match scope.take() {
        Ok(steps)=>ForwardClaims {steps,complete:false},
        Err(error)=>{
            for claim in &claims {claim.seal_endpoint_failure();}
            let mut cleanup=cleanup;cleanup.push(error);
            return Err(finish_error(py,primary,&cleanup,true).expect("scope capture failure"));
        },
    };
    let mut entries=Vec::with_capacity(claims.len());
    for index in 0..claims.len() {
        // End the single-slot borrow before an error seals the whole original
        // batch; no iterator retains &mut claims across that failure branch.
        let captured=claims[index].take_endpoint_completion();
        match captured {
            Ok((step,grant,host))=>entries.push(Entry {grant,claim:Some(Claim {step,host,complete:false}),record_error:None}),
            Err(error)=>{
                for claim in &claims {claim.seal_endpoint_failure();}
                let mut cleanup=cleanup;cleanup.push(error);
                return Err(finish_error(py,primary,&cleanup,true).expect("typed capture failure"));
            },
        }
    }
    complete_entries(py,entries,forwards,stream,value,primary,cleanup)
}

fn complete_entries(py:Python<'_>,mut entries:Vec<Entry>,mut forwards:ForwardClaims,
    stream:Option<u64>,value:Py<PyAny>,primary:Option<PyErr>,cleanup:Vec<PyErr>)->PyResult<NativeEndpointCompletion> {
    let mut cleanup=cleanup;
    // A local checkpoint cannot settle other physical work identified by an
    // actual Unknown cause. Keep original claims sealed through this receipt.
    // Failure of classification itself is conservative Unknown, never reuse.
    let classification=std::iter::once(primary.as_ref()).chain(cleanup.iter().map(Some))
        .try_fold(false,|unknown,error|numerical_error_unconfirmed(py,error).map(|value|unknown||value));
    let primary_unknown=match classification {Ok(value)=>value,Err(error)=>{cleanup.push(error);true}};
    if primary_unknown {for forward in &forwards.steps {forward.step.seal_endpoint_failure();}}
    // This nonblocking record phase stays on the actual numerical thread and
    // uses its projected CUDA stream. No default stream is recaptured on IO or
    // continuation workers. All siblings are retained, including failed ones.
    py.without_gil(|| {
        for entry in &mut entries {
            let host=entry.claim.as_ref().map_or_else(||entry.grant.endpoint_is_host(),|claim|claim.host);
            if !host {
                entry.record_error=match stream {
                    Some(stream)=>(if entry.claim.is_some() {entry.grant.record_checkpoint_owned(stream)}else{entry.grant.record_owned(stream)}).err(),
                    None=>Some(DataFlowError::Invalid("native endpoint CUDA completion requires a compute stream".into())),
                };
            }
        }
        for forward in &mut forwards.steps {
            for checkpoint in &mut forward.checkpoints {
                if !checkpoint.host {
                    checkpoint.record_error=match stream {
                        Some(actual) if actual==checkpoint.stream=>checkpoint.grant.record_checkpoint_owned(actual).err(),
                        _=>Some(DataFlowError::Invalid("retained completion stream differs from prepared compute stream".into())),
                    };
                }
            }
        }
    });
    // Native task admission can reject and drop the Future. Keep exception
    // projections for that branch before moving the original resource owners;
    // their existing Drop isolation is Unknown, not a successful physical join.
    let admission_primary=primary.as_ref().map(|error|error.clone_ref(py));
    let mut admission_cleanup=cleanup.iter().map(|error|error.clone_ref(py)).collect::<Vec<_>>();
    // One graph traversal preserves shared exception identity and cause order.
    let numerical_diagnostic=if let Some(error)=primary.as_ref() {
        omni_native_runtime::bindings::python::error_diagnostic(py,error,&cleanup)
    } else if let Some((error,related))=cleanup.split_first() {
        omni_native_runtime::bindings::python::error_diagnostic(py,error,related)
    } else {String::new()};
    let pending=omni_native_runtime::task::submit_owned(async move {
        let mut io_cleanup:Vec<crate::sequence_cleanup::Failure>=Vec::new();
        let mut failed=Vec::new();
        let mut uncertain=primary_unknown;
        for mut entry in entries {
            let result=match entry.record_error.take() {Some(error)=>Err(error),None=>{
                match &entry.claim {
                    Some(claim) if claim.host=>entry.grant.seal_host_compute_borrow_and_wait_owned().await,
                    Some(_)=>entry.grant.wait_checkpoint_owned(false).await,
                    None=>entry.grant.complete_recorded_owned(entry.grant.endpoint_is_host()).await,
                }
            }};
            match result {
                Ok(())=>{
                    if primary_unknown {
                        if let Some(claim)=&entry.claim {claim.step.seal_endpoint_failure();}
                        failed.push(entry);
                    } else if let Some(claim)=&mut entry.claim {claim.complete();}
                },
                Err(error)=>{
                    uncertain=true;
                    if let Some(claim)=&entry.claim {claim.step.seal_endpoint_failure();}
                    io_cleanup.push(error.into());failed.push(entry);
                },
            }
        }
        for forward in &mut forwards.steps {
            for checkpoint in &mut forward.checkpoints {
                let result=match checkpoint.record_error.take() {
                    Some(error)=>Err(error),
                    None if checkpoint.host=>checkpoint.grant.seal_host_compute_borrow_and_wait_owned().await,
                    None=>checkpoint.grant.wait_checkpoint_owned(false).await,
                };
                if let Err(error)=result {
                    uncertain=true;
                    forward.step.seal_endpoint_failure();
                    io_cleanup.push(error.into());
                }
            }
        }
        // KV exclusion spans the entire numerical region and every actual
        // workspace checkpoint. A failed sibling must not release these claims
        // merely because another workspace drained successfully.
        if !uncertain {forwards.complete();}
        let native_failure=(!numerical_diagnostic.is_empty()).then_some(numerical_diagnostic);
        Arc::new(Outcome {value:Some(value),error:primary,cleanup,management:None,
            native_failure,native_unconfirmed:uncertain,io_cleanup,_failed:failed,_forwards:forwards})
    }).map_err(|error| {
        admission_cleanup.push(PyRuntimeError::new_err(format!("native endpoint completion admission failed: {error}")));
        finish_error(py,admission_primary,&admission_cleanup,true).expect("admission failure is retained")
    })?;
    Ok(NativeEndpointCompletion {receipt:Receipt::new(pending)})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cleanup_projection_preserves_numerical_and_native_io_failures() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let cleanup=PyValueError::new_err("numerical cleanup failed");
            let original=cleanup.value(py).clone().unbind();
            let (producer,pending)=omni_native_runtime::promise::promise();
            producer.resolve(Arc::new(Outcome {value:None,error:None,cleanup:vec![cleanup],
                native_failure:Some("native IO failed".into()),native_unconfirmed:true,
                io_cleanup:vec![DataFlowError::Quarantined("native IO failed".into()).into()],
                management:None,_failed:vec![],_forwards:ForwardClaims {steps:vec![],complete:true}}));
            let completion=NativeEndpointCompletion {receipt:Receipt::new(pending)};
            let failures=completion.cleanup_failures(py).unwrap();
            assert_eq!(failures.len(),2);
            assert!(failures[0].bind(py).is(original.bind(py)));
            assert!(failures[1].bind(py).is_instance_of::<crate::client::NativeQuarantined>());
        });
    }
    #[test]
    fn owned_result_preserves_original_management_and_cleanup_error_trees() {
        use crate::sequence_cleanup::Failure;
        let leaf=Arc::new(DataFlowError::Invalid("original failure".into()));
        let original=Failure::Group("original cleanup",vec![Failure::Native(leaf.clone())]);
        let mut outcome=Outcome {value:None,error:None,cleanup:vec![],native_failure:None,
            native_unconfirmed:false,io_cleanup:vec![],management:Some(Err(original.clone())),
            _failed:vec![],_forwards:ForwardClaims {steps:vec![],complete:true}};
        let Failure::Group(_,errors)=outcome.result_owned().unwrap_err() else {panic!("lost management tree")};
        assert!(matches!(&errors[0],Failure::Native(e) if matches!(&**e,DataFlowError::Quarantined(_))));
        let Failure::Group(label,children)=&errors[1] else {panic!("lost original group")};
        assert_eq!(*label,"original cleanup");
        assert!(matches!(&children[0],Failure::Native(e) if Arc::ptr_eq(e,&leaf)));
        outcome.management=None;
        outcome.io_cleanup.push(original);
        let Failure::Group(label,children)=outcome.result_owned().unwrap_err() else {panic!("lost IO tree")};
        assert_eq!(label,"original cleanup");
        assert!(matches!(&children[0],Failure::Native(e) if Arc::ptr_eq(e,&leaf)));
        assert!(outcome.failure().unwrap().contains("original failure"));
    }
    #[test]
    fn management_receipts_complete_while_observer_holds_gil() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            // No without_gil: native IO success/failure must settle even when
            // a numerical Python thread holds the interpreter throughout.
            for fail in [false,true] {
                let completion=NativeEndpointCompletion::submit_owned(async move {
                    if fail {Err(omni_flow_data_flow_v2::DataFlowError::Invalid("original drain failed".into()).into())}
                    else {Ok(())}
                }).unwrap();
                let deadline=std::time::Instant::now()+std::time::Duration::from_secs(2);
                let outcome=loop {
                    if let Some(outcome)=completion.ready().unwrap() {break outcome;}
                    assert!(std::time::Instant::now()<deadline,"native management receipt waited on observer GIL");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                };
                assert_eq!(outcome.unconfirmed(py).unwrap(),fail);
                assert_eq!(outcome.failure().is_some(),fail);
                if fail {
                    let error=outcome.result_python(py).unwrap_err();
                    assert!(error.is_instance_of::<NativeRpcUnconfirmed>(py));
                    assert!(error.value(py).getattr("__cause__").unwrap().is_instance_of::<PyValueError>());
                } else {assert!(outcome.result_python(py).unwrap().is_none(py));}
            }
        });
    }
    #[test]
    fn numerical_receipt_settles_without_gil_and_keeps_typed_unknown() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            for unknown in [false,true] {
                let primary=PyValueError::new_err("original numerical failure");
                if unknown {primary.set_cause(py,Some(NativeRpcUnconfirmed::new_err("original remote fence unknown")));}
                let completion=complete_entries(py,vec![],ForwardClaims {steps:vec![],complete:false},
                    None,py.None(),Some(primary),vec![]).unwrap();
                let deadline=std::time::Instant::now()+std::time::Duration::from_secs(2);
                let outcome=loop {
                    if let Some(outcome)=completion.ready().unwrap() {break outcome;}
                    assert!(std::time::Instant::now()<deadline,"numerical receipt completion acquired observer GIL");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                };
                assert_eq!(outcome.unconfirmed(py).unwrap(),unknown);
                let native=outcome.result_owned().unwrap_err().into_native();
                assert_eq!(matches!(native,DataFlowError::Quarantined(_)),unknown);
                assert!(native.to_string().contains("original numerical failure"));
                if unknown {assert!(native.to_string().contains("original remote fence unknown"));}
                let error=outcome.result_python(py).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py));
                assert_eq!(numerical_error_unconfirmed(py,Some(&error)).unwrap(),unknown);
                let second=omni_native_runtime::task::block_on(completion.observe_owned()).unwrap();
                assert!(Arc::ptr_eq(&outcome,&second));
            }
        });
    }
    #[test]
    fn capture_rejection_keeps_business_flush_and_capture_errors_structured() {
        pyo3::prepare_freethreaded_python();
        Python::with_gil(|py| {
            let grants=PyDict::new(py);grants.set_item("invalid",17).unwrap();
            let claims=PyDict::new(py);
            let primary=PyValueError::new_err("original numerical failure").into_value(py);
            let flush=PyRuntimeError::new_err("original output scatter failure").into_value(py);
            let expected_primary=primary.clone_ref(py);let expected_flush=flush.clone_ref(py);
            let error=match submit_endpoint_completion(py,&grants,&claims,&NativeEndpointScope::new(),
                None,py.None(),Some(primary),Some(flush)) {
                Err(error)=>error,Ok(_)=>panic!("invalid grant unexpectedly accepted"),
            };
            assert!(error.is_instance_of::<NativeRpcUnconfirmed>(py));
            let group=error.value(py).getattr("__cause__").unwrap();
            assert!(group.is_instance_of::<PyBaseExceptionGroup>());
            assert!(group.getattr("__cause__").unwrap().is(expected_primary.bind(py)));
            let errors=group.getattr("exceptions").unwrap();
            assert_eq!(errors.len().unwrap(),2);
            assert!(errors.get_item(0).unwrap().is(expected_flush.bind(py)));
            assert!(errors.get_item(1).unwrap().is_instance_of::<pyo3::exceptions::PyTypeError>());
        });
    }
}

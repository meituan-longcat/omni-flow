//! Ordered provider publication. Python only adapts framework tensors; native
//! submission and physical receipt observation use separate completion states.
use crate::sequence_cleanup::Failure as PublicationError;
use crate::{client::error,kv_sequence::{KvLease,KvProducer}};
use omni_flow_data_flow_v2::{sdk::publication::PublicationWriters,types::DataFlowError};
use omni_native_runtime::promise::Promise;
use omni_flow_data_flow_v2::sdk::publication_completion::{Completion, Failure, Published, Value};
type Receipt = Published;
use omni_native_runtime::bindings::{python::PythonBoundary as _};
use pyo3::{prelude::*,exceptions::{PyRuntimeError,PyTimeoutError,PyValueError}};
use std::{collections::HashMap,sync::Arc,time::Duration};

type FailureTypes=omni_native_runtime::bindings::errors::PhysicalFailureTypes;
fn value_into_python(value:Value,py:Python<'_>)->PyResult<Py<PyAny>> {match value {
    Value::Json(value)=>Ok(value.into_pyobject(py)?.into_any().unbind()),
    Value::Boolean(value)=>Ok(value.into_pyobject(py)?.to_owned().into_any().unbind()),
}}
pub(crate) fn completion_error(failure:Failure<PublicationError>)->PyErr {
    PublicationError::from(failure).into_python()
}
/// Tensor adaptation happens once on the Compute boundary. Submission owns
/// native inputs and preserves their physical fence even if its lane rejects.
pub(crate) enum CapturedPublication {
    Kv(Result<KvPublicationInput,PublicationError>),
}
pub(crate) struct KvPublicationInput {
    lease:Arc<omni_flow_data_flow_v2::sdk::kv_sequence::KvLease>,
    producers:Vec<omni_flow_data_flow_v2::sdk::kv_sequence::KvProducer>,
    slots:Vec<u32>,pages:Vec<u64>,actual_range:Option<(usize,usize)>,
}
impl CapturedPublication {

    pub(crate) fn capture(py:Python<'_>,request:&Bound<'_,PyAny>,metadata:&str,types:&FailureTypes)->PyResult<Self> {
        let _ = metadata;
        let lease=request.getattr("lease")?;
        let history=request.getattr("history")?;
        let has_history=history.is_truthy()?;
        let proof=request.getattr("proof")?;
        let proofs=if proof.is_instance_of::<pyo3::types::PyTuple>() || proof.is_instance_of::<pyo3::types::PyList>() {proof}
            else {pyo3::types::PyTuple::new(py,[proof])?.into_any()};
        let slots=request.getattr("slots")?;
        Ok(Self::capture_kv(&lease,&proofs,&slots,&request.getattr("page_ids")?,has_history,Some((request.getattr("kv_start")?.extract()?,request.getattr("kv_end")?.extract()?)),types))
    }
    fn capture_kv(lease:&Bound<'_,PyAny>,producers:&Bound<'_,PyAny>,slots:&Bound<'_,PyAny>,pages:&Bound<'_,PyAny>,has_history:bool,range:Option<(usize,usize)>,types:&FailureTypes)->Self {
        Self::Kv((|| -> PyResult<_> {
            let lease=lease.extract::<PyRef<'_,KvLease>>()
                .map_err(|_|error(DataFlowError::Invalid("publication requires its native prepared lease".into())))?.inner.clone();
            if has_history {return Err(error(DataFlowError::Invalid("KV-only lease cannot publish history".into())));}
            let producers=if lease.publication_context().is_some() {Vec::new()} else {producers.extract::<Vec<PyRef<'_,KvProducer>>>()
                .map_err(|primary| {
                    let failure=error(DataFlowError::Invalid("KV publication requires a before-forward native producer proof".into()));
                    failure.set_cause(producers.py(),Some(primary));failure
                })?
                .iter().map(|producer|producer.inner.clone()).collect()};
            Ok(KvPublicationInput {lease,producers,slots:slots.extract()?,pages:pages.extract()?,actual_range:range})
        })().map_err(|error|PublicationError::capture_submission(lease.py(),types,&error)))
    }
    pub(crate) async fn discard(self)->Result<(),PublicationError> {
        Ok(())
    }
    pub(crate) async fn submit(self,registry:&PublicationRegistry,request:&str,session:&str)->Result<PublicationFuture,PublicationError> {
        let writer=match registry.inner.writer(request,session) {
            Ok(writer)=>writer,
            Err(error)=>{
                let mut errors=vec![error.into()];
                if let Err(error)=self.discard().await {errors.push(error);}
                PublicationError::combine("publication admission and input drain failed",errors,false)?;
                unreachable!()
            }
        };
        // OrderedLane rejects synchronously at capacity. Keep the captured
        // source outside its disposable job so rejection still joins real IO.
        let retained=Arc::new(std::sync::Mutex::new(Some(self)));
        let pending=writer.submit_with_discard(retained.clone(),
            |input| async move {
                let input=input.lock().unwrap().take().expect("publication input owned once");
                input.run().await
            },
            |input| async move {
                let input=input.lock().unwrap().take().expect("publication input owned once");
                input.discard().await
            });
        match pending {
            Ok(pending)=>Ok(PublicationFuture::new(pending)),
            Err(error)=>{
                let input=retained.lock().unwrap().take().expect("rejected publication retains input");
                let mut errors=vec![error.into()];
                if let Err(error)=input.discard().await {errors.push(error);}
                PublicationError::combine("publication queue and input drain failed",errors,false)?;
                unreachable!()
            }
        }
    }
    async fn run(self)->Result<Arc<Receipt>,PublicationError> {
        match self {
            Self::Kv(arguments)=>{
                let KvPublicationInput {lease,producers,slots,pages,actual_range}=arguments?;
                let operations=if let Some(context)=lease.publication_context() {
    let (start,end)=actual_range.ok_or_else(||DataFlowError::Invalid("context publication requires actual logical range".into()))?;
    lease.publish_token_context_async(context,slots,pages,start,end).await?
}else {lease.publish_token_complete_async(producers,slots,pages).await?};
                Ok(Arc::new(Receipt::Kv(omni_flow_data_flow_v2::sdk::kv_receipt::KvReceipt::from_publication(lease,operations,false))))
            }
        }
    }
}

type Submission=Result<Arc<Receipt>,Arc<PublicationError>>;
#[pyclass(name="NativePublicationFuture")]
#[derive(Clone)]
pub struct PublicationFuture {native:Completion<PublicationError>}
impl PublicationFuture {
    pub(crate) fn native_handle(&self)->Completion<PublicationError> {self.native.clone()}
    pub(crate) fn failed_owned(error:PublicationError)->Self {
        let (resolve,pending)=omni_native_runtime::promise::promise();
        resolve.resolve(Err(Arc::new(error)));
        Self::new(pending)
    }
    #[cfg(test)]
    pub(crate) fn delayed_test_receipt()->(Self,impl FnOnce()+Send) {
        let (resolve,pending)=omni_native_runtime::promise::promise();
        (Self::new(pending),move || {resolve.resolve(Ok(Arc::new(Receipt::Checkpoint("{}".into()))));})
    }
    fn new(pending:Promise<Submission>)->Self {Self {native:Completion::new(pending)}}
    async fn submitted(&self,wait:bool)->PyResult<Option<Arc<Receipt>>> {
        self.native.submitted(wait).await.map_err(completion_error)
    }
    async fn observe(&self,wait:bool)->PyResult<Option<Value>> {
        self.native.observe(wait).await.map_err(completion_error)
    }
    async fn wait_result(self,duration:Option<Duration>)->PyResult<Value> {
        omni_native_runtime::io::observe(async move {self.observe(true).await},duration).await
            .map_err(|failure|error(DataFlowError::Io(failure)))?
            .ok_or_else(||PyTimeoutError::new_err("publication pending; physical ownership retained"))??
            .ok_or_else(||PyRuntimeError::new_err("publication receipt absent"))
    }
    pub(crate) async fn wait_lengths(self,duration:Option<Duration>)->PyResult<Option<(usize,usize)>> {
        omni_native_runtime::io::observe(async move {self.native.lengths().await},duration).await
            .map_err(|failure|error(DataFlowError::Io(failure)))?
            .ok_or_else(||PyTimeoutError::new_err("publication pending; physical ownership retained"))?
            .map_err(completion_error)
    }
    async fn wait_submission(self,duration:Option<Duration>)->PyResult<()> {
        omni_native_runtime::io::observe(async move {self.submitted(true).await},duration).await
            .map_err(|failure|error(DataFlowError::Io(failure)))?
            .ok_or_else(||PyTimeoutError::new_err("publication submission pending"))??;
        Ok(())
    }
}
fn duration(timeout:Option<f64>)->PyResult<Option<Duration>> {
    timeout.map(Duration::try_from_secs_f64).transpose().map_err(|_|PyValueError::new_err("invalid publication timeout"))
}
#[pymethods]
impl PublicationFuture {
    #[getter] fn operation(&self)->PyResult<u64> {self.native.operation().ok_or_else(||PyValueError::new_err("publication has no delegated operation"))}
    fn done(&self,py:Python<'_>)->PyResult<bool> {
        py.without_gil(||omni_native_runtime::task::block_on(self.observe(false))).map(|value|value.is_some())
    }
    #[pyo3(signature=(timeout=None))]
    fn result(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        let duration=duration(timeout)?;let observer=self.clone();
        value_into_python(py.without_gil(||omni_native_runtime::task::block_on(observer.wait_result(duration)))?,py)
    }
    #[pyo3(signature=(timeout=None))]
    fn result_lengths(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<Option<(usize,usize)>> {
        let duration=duration(timeout)?;let observer=self.clone();
        py.without_gil(||omni_native_runtime::task::block_on(observer.wait_lengths(duration)))
    }
    #[pyo3(signature=(event_loop,port,timeout=None))]
    fn result_lengths_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        let duration=duration(timeout)?;let observer=self.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,
            observer.wait_lengths(duration),|value,py|Ok(value.into_pyobject(py)?.into_any().unbind()),|error|error,||Ok(()))
    }
    #[pyo3(signature=(timeout=None))]
    fn wait_submitted(&self,py:Python<'_>,timeout:Option<f64>)->PyResult<()> {
        let duration=duration(timeout)?;let observer=self.clone();
        py.without_gil(||omni_native_runtime::task::block_on(observer.wait_submission(duration)))
    }
    #[pyo3(signature=(event_loop,port,timeout=None))]
    fn result_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        let duration=duration(timeout)?;let observer=self.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,
            observer.wait_result(duration),|value,py|value_into_python(value,py),|error|error,||Ok(()))
    }
    #[pyo3(signature=(event_loop,port,timeout=None))]
    fn wait_submitted_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,timeout:Option<f64>)->PyResult<Py<PyAny>> {
        let duration=duration(timeout)?;let observer=self.clone();
        omni_native_runtime::bindings::future::bound_future_to_python(py,event_loop,port,
            observer.wait_submission(duration),|(),py|Ok(py.None()),|error|error,||Ok(()))
    }
}
#[pyclass(name="NativePublicationRegistry")]
#[derive(Clone)]
pub struct PublicationRegistry {
    inner:Arc<PublicationWriters<PublicationError>>,
    pid:u32,
    failure_types:Option<Arc<FailureTypes>>,
    failures:Arc<omni_native_runtime::io::retention::RetentionMap<String,Arc<crate::sequence_cleanup::Failure>>>,
}
impl Default for PublicationRegistry {
    fn default()->Self {Self {inner:Arc::new(PublicationWriters::default()),pid:std::process::id(),failure_types:None,failures:Default::default()}}
}
impl Drop for PublicationRegistry {
    fn drop(&mut self) {
        if self.pid!=std::process::id() {std::mem::forget(self.inner.clone());}
    }
}
#[pymethods]
impl PublicationRegistry {
    #[new] fn new(py:Python<'_>)->PyResult<Self> {
        let mut registry=Self::default();
        registry.failure_types=Some(Arc::new(crate::client::physical_failure_types(py)?));
        Ok(registry)
    }
    #[pyo3(signature=(session,failure,retention_seconds=3600.0))]
    fn remember_failure(&self,py:Python<'_>,session:String,failure:Py<PyAny>,retention_seconds:f64)->PyResult<()> {
        let retention=Duration::try_from_secs_f64(retention_seconds)
            .map_err(|_|PyValueError::new_err("invalid publication failure retention"))?;
        if !failure.bind(py).is_instance_of::<pyo3::exceptions::PyBaseException>() {
            return Err(PyValueError::new_err("publication failure must be an exception"));
        }
        let failure=PublicationError::capture_submission(py,self.python_failure_types()?,&PyErr::from_value(failure.into_bound(py)));
        py.without_gil(||self.failures.insert_first(session,Arc::new(failure),retention))
            .map(|_|()).map_err(PyRuntimeError::new_err)
    }
    fn cached_failure(&self,py:Python<'_>,session:String)->PyResult<Option<Py<PyAny>>> {
        py.without_gil(||self.failures.get(&session)).map_err(PyRuntimeError::new_err)
            .map(|value|value.map(|(_,value)|(*value).clone().into_python().into_value(py).into_any()))
    }
    fn failure_snapshot(&self,py:Python<'_>)->PyResult<HashMap<String,Py<PyAny>>> {
        let values=py.without_gil(||self.failures.snapshot()).map_err(PyRuntimeError::new_err)?;
        Ok(values.into_iter().map(|(key,_,value)|(key,(*value).clone().into_python().into_value(py).into_any())).collect())
    }
    fn publish_kv(&self,request:&str,session:&str,lease:&Bound<'_,PyAny>,producers:&Bound<'_,PyAny>,slots:&Bound<'_,PyAny>,page_ids:&Bound<'_,PyAny>,has_history:bool)->PyResult<PublicationFuture> {
        let writer=self.inner.writer(request,session).map_err(error)?;
        let captured=CapturedPublication::capture_kv(lease,producers,slots,page_ids,has_history,None,self.python_failure_types()?);
        let pending=writer.submit(captured.run()).map_err(error)?;
        Ok(PublicationFuture::new(pending))
    }

    #[pyo3(signature=(request,session,client,numeric_request,fields_json,publication_json,sources,staging_stream=None))]
    fn publish_checkpoint(&self,py:Python<'_>,request:&str,session:&str,client:&crate::client::Client,
        numeric_request:u64,fields_json:&str,publication_json:&str,sources:Vec<(Py<PyAny>,Option<u64>)>,staging_stream:Option<u64>)->PyResult<PublicationFuture> {
        let writer=self.inner.writer(request,session).map_err(error)?;
        let types=self.python_failure_types()?;
        let operation=crate::checkpoint::capture_publication(client.inner.clone(),py,numeric_request,session,
            fields_json,publication_json,sources,staging_stream).map_err(|error|PublicationError::capture_submission(py,types,&error));
        let pending=writer.submit_with_discard(operation,
            |operation| async move {Ok(Arc::new(Receipt::Checkpoint(operation?.submit_owned().await?)))},
            |operation| async move {
                if let Ok(operation)=operation {operation.discard_owned().await?;}
                Ok(())
            }).map_err(error)?;
        Ok(PublicationFuture::new(pending))
    }
    /// Owned native event consumer, outside the publication lane while waiting
    /// for worker notifications. Only framework row projection enters Python.
    fn start_checkpoint_staging(&self,request:&str,session:&str,client:&crate::client::Client,
        numeric_request:u64,fields_json:String,publication_json:String,capture_callback:Py<PyAny>,stream:u64)->PyResult<PublicationFuture> {
        if fields_json.len()>1024*1024 || publication_json.len()>8*1024*1024 {
            return Err(PyValueError::new_err("checkpoint staging consumer declaration bound"));
        }
        let mut template:serde_json::Value=serde_json::from_str(&publication_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        if template["name"].as_str()!=Some(session) || template["writes"]!=serde_json::json!([]) {
            return Err(PyValueError::new_err("checkpoint staging publication template"));
        }
        let writer=self.inner.writer(request,session).map_err(error)?;
        let client=client.inner.clone();let owner=client.owner().map_err(error)?;
        let worker=omni_native_runtime::bindings::business::PinnedWorker::new()?;
        let types=self.failure_types.clone().ok_or_else(||PyRuntimeError::new_err("publication capture requires startup-bound failure types"))?;
        let callback=Arc::new(capture_callback);let session=session.to_owned();
        let (resolve,pending)=omni_native_runtime::promise::promise();
        omni_native_runtime::task::Task::try_spawn_background(async move {
            let mut result:Result<Arc<Receipt>,PublicationError>=async {
                let mut through=0u64;let mut count=0u64;let mut last=serde_json::Value::Null;
                loop {
                    let event=client.call_async(serde_json::json!({"method":"transfer","request":{
                        "operation":"next_checkpoint_staging","owner":owner,"request":numeric_request,"stream":stream}})).await?;
                    if event.is_null() {break;}
                    let end=event["end"].as_u64().ok_or_else(||DataFlowError::Invalid("checkpoint staging endpoint".into()))?;
                    let row=event["row"].as_u64().ok_or_else(||DataFlowError::Invalid("checkpoint staging row".into()))?;
                    if end<=through {return Err(DataFlowError::Invalid("checkpoint staging publication order".into()).into());}
                    template["accepted_end"]=end.into();template["hash_ids"]=event["hash_ids"].clone();
                    let publication=template.to_string();let fields=fields_json.clone();
                    let callback=callback.clone();let capture_client=client.clone();let session=session.clone();
                    let capture_types=types.clone();
                    // Only this actual tensor adapter enters Python. Capture
                    // its exception once on the business worker; native IO
                    // errors below never make a PyErr roundtrip.
                    let scheduled=worker.call(move |py| {
                        let captured=(|| -> PyResult<_> {
                            let kwargs=pyo3::types::PyDict::new(py);kwargs.set_item("end",end)?;kwargs.set_item("row",row)?;
                            let sources=callback.call(py,(),Some(&kwargs))?.extract::<Vec<(Py<PyAny>,Option<u64>)>>(py)?;
                            crate::checkpoint::capture_publication(capture_client,py,numeric_request,&session,&fields,&publication,sources,Some(stream))
                        })();
                        Ok(captured.map_err(|error|PublicationError::capture_submission(py,&capture_types,&error)))
                    }).map_err(|error|omni_native_runtime::bindings::python::with_python(|py|
                        PublicationError::capture_submission(py,&types,&error)))?;
                    let operation=scheduled.await.ok_or_else(||DataFlowError::Quarantined("checkpoint tensor adapter worker stopped".into()))?
                        .map_err(|error|omni_native_runtime::bindings::python::with_python(|py|
                            PublicationError::capture_submission(py,&types,&error)))??;
                    let pending=writer.submit_with_discard(operation,
                        |operation| async move {Ok(Arc::new(Receipt::Checkpoint(operation.submit_owned().await?)))},
                        |operation| async move {operation.discard_owned().await})?;
                    let submitted=PublicationFuture::new(pending).native_handle().submitted(true).await.map_err(PublicationError::from)?
                        .ok_or_else(||DataFlowError::Quarantined("checkpoint staging publication receipt missing".into()))?;
                    let Receipt::Checkpoint(receipt)=submitted.as_ref() else {
                        return Err(DataFlowError::Quarantined("checkpoint staging receipt kind".into()).into());};
                    last=serde_json::from_str(receipt).map_err(|error|DataFlowError::Invalid(error.to_string()))?;
                    through=end;count+=1;
                }
                Ok(Arc::new(Receipt::Checkpoint(serde_json::json!({"published_through":through,"count":count,"last_receipt":last}).to_string())))
            }.await;
            if result.is_err() {
                // Admission shutdown does not release a grant or manufacture an
                // IO fence. Existing producer/request cleanup drains all copies.
                if let Err(cleanup)=client.call_async(serde_json::json!({"method":"transfer","request":{
                    "operation":"close_checkpoint_staging","owner":owner,"request":numeric_request,"stream":stream,
                    "accepted_end":null,"abort":true}})).await {
                    let primary=match result {Err(primary)=>primary,Ok(_)=>unreachable!("failed staging result")};
                    result=Err(PublicationError::Group("checkpoint staging and abort submission failed",
                        vec![primary,cleanup.into()]));
                }
            }
            resolve.resolve(result.map_err(Arc::new));
        }).map_err(PyRuntimeError::new_err)?;
        Ok(PublicationFuture::new(pending))
    }
    fn release(&self,py:Python<'_>,key:(String,String))->PyResult<()> {py.without_gil(||self.inner.release(&key.0,&key.1)).map_err(error)}
}

impl PublicationRegistry {
    fn python_failure_types(&self)->PyResult<&FailureTypes> {
        self.failure_types.as_deref().ok_or_else(||PyRuntimeError::new_err("publication capture requires startup-bound failure types"))
    }
    pub(crate) fn publish_request(&self,py:Python<'_>,request:&Bound<'_,PyAny>,metadata:&str)->PyResult<PublicationFuture> {
        let session=request.getattr("session_id")?.extract::<String>()?;
        let id=request.getattr("request_id")?.extract::<String>()?;
        let writer=self.inner.writer(&id,&session).map_err(error)?;
        let captured=CapturedPublication::capture(py,request,metadata,self.python_failure_types()?)?;
        let pending=writer.submit(captured.run()).map_err(error)?;
        Ok(PublicationFuture::new(pending))
    }
    pub(crate) fn release_owned(&self,key:&(String,String))->Result<(),crate::sequence_cleanup::Failure> {
        self.inner.release(&key.0,&key.1).map_err(Into::into)
    }
    pub(crate) fn failure_owned(&self,session:&str)->Result<Option<crate::sequence_cleanup::Failure>,crate::sequence_cleanup::Failure> {
        let value=self.failures.get(&session.to_owned())
            .map_err(|error|PublicationError::from(DataFlowError::Invalid(error.into())))?;
        match value {
            Some((_,value))=>{
                // An SDK-injected exception must not be formatted or classified
                // through Python by a native request cleanup observer.
                value.native_only()?;
                Ok(Some((*value).clone()))
            },
            None=>Ok(None),
        }
    }
    pub(crate) fn remember_errors_owned(&self,session:&str,errors:Vec<crate::sequence_cleanup::Failure>)
        ->Result<(),crate::sequence_cleanup::Failure> {
        use crate::sequence_cleanup::Failure;
        // Reject legacy error payloads before publication() can enter Python.
        // Keep a native poison in the same retention map: retry cannot turn a
        // rejected receipt into success merely because its observer went away.
        let errors=errors.into_iter().map(|failure|match failure.native_only() {
            Ok(())=>failure,
            Err(error)=>Failure::Group("non-native publication receipt",vec![
                error.into(),DataFlowError::Quarantined(failure.diagnostic_owned()).into()]),
        }).filter_map(Failure::publication).collect();
        if let Err(failure)=Failure::combine("publication failures",errors,false) {
            self.failures.insert_first(session.into(),Arc::new(failure.clone()),Duration::from_secs(3600))
                .map_err(|error|Failure::from(DataFlowError::Invalid(error.into())))?;
            return Err(failure);
        }
        Ok(())
    }
    pub(crate) fn release_native(&self,key:&(String,String))->PyResult<()> {
        self.release_owned(key).map_err(crate::sequence_cleanup::Failure::into_python)
    }
    pub(crate) fn failure_native(&self,session:&str)->PyResult<Option<PyErr>> {
        self.failure_owned(session).map(|value|value.map(crate::sequence_cleanup::Failure::into_python))
            .map_err(crate::sequence_cleanup::Failure::into_python)
    }


}

#[cfg(test)]
mod native_publication_tests {
    use super::*;
    #[test]
    fn native_submission_failure_keeps_original_error_without_python() {
        // Other SDK tests initialize CPython concurrently. Isolate this check
        // so the assertion proves our path and remains valid under cargo test.
        const CHILD:&str="OMNI_TEST_NATIVE_PUBLICATION_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let result=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","publication::native_publication_tests::native_submission_failure_keeps_original_error_without_python","--nocapture"])
                .env(CHILD,"1").output().unwrap();
            assert!(result.status.success(),"{}\n{}",String::from_utf8_lossy(&result.stdout),String::from_utf8_lossy(&result.stderr));
            return;
        }
        assert_eq!(unsafe {pyo3::ffi::Py_IsInitialized()},0);
        let registry=PublicationRegistry::default();
        let original=Arc::new(DataFlowError::OperationFailed("copy completed, publication rejected".into()));
        omni_native_runtime::task::block_on(async {
            let receipt=CapturedPublication::Kv(Err(PublicationError::Native(original.clone())))
                .submit(&registry,"request","session").await.unwrap();
            for cancelled in [false,true,false] {
                let completion=crate::sequence_cleanup::Completion::Publication(receipt.clone());
                let PublicationError::Native(error)=completion.join_owned(cancelled).await.unwrap_err()
                    else {panic!("native failure entered Python conversion")};
                assert!(Arc::ptr_eq(&error,&original));
                assert!(matches!(&*error,DataFlowError::OperationFailed(_)));
            }
            // The same poisoned lane must preserve the first failure for later
            // submissions, not manufacture a new success/exception owner.
            let later=CapturedPublication::Kv(Err(DataFlowError::Cancelled.into()))
                .submit(&registry,"request","session").await.unwrap();
            let PublicationError::Native(error)=PublicationError::from(later.native_handle().lengths().await.unwrap_err())
                else {panic!("native queued failure entered Python conversion")};
            assert!(Arc::ptr_eq(&error,&original));
        });
        omni_native_runtime::task::block_on(async {
            let request="native-kv";
            let captured=CapturedPublication::Kv(Err(PublicationError::Native(original.clone())));
            let receipt=captured.submit(&registry,request,"session").await.unwrap();
            let provider=crate::sequence_provider_state::ProviderState::default();
            provider.track_publication_owned((request.into(),"session".into()),receipt).unwrap();
            let failure=provider.finish_owned((request.into(),"session".into()),&registry,true,None,true).await.unwrap_err();
            let PublicationError::Native(error)=failure else {panic!("native cleanup created Python failure")};
            assert!(Arc::ptr_eq(&error,&original));
        });
        assert_eq!(unsafe {pyo3::ffi::Py_IsInitialized()},0);
    }
    #[test]
    fn cancel_observation_still_waits_for_native_submission() {
        use std::{future::Future,task::{Context,Poll,Waker}};
        pyo3::prepare_freethreaded_python();
        let (resolve,pending)=omni_native_runtime::promise::promise();
        let receipt=PublicationFuture::new(pending);
        let completion=omni_flow_data_flow_v2::sdk::sequence_cleanup::Completion::Publication(receipt.native_handle());
        let mut join=Box::pin(completion.join(true));
        let mut context=Context::from_waker(Waker::noop());
        assert!(matches!(join.as_mut().poll(&mut context),Poll::Pending));
        resolve.resolve(Err(Arc::new(PublicationError::from(DataFlowError::Cancelled))));
        let error=match omni_native_runtime::task::block_on(join) {Err(error)=>completion_error(error),Ok(())=>panic!("lost cancellation failure")};
        omni_native_runtime::bindings::python::with_python(|py|assert!(error.is_instance_of::<crate::client::NativeCancelled>(py)));
    }
}

#[cfg(test)]
mod native_receipt_boundary_tests {
    use super::*;
    #[test]
    fn rejected_python_failure_poison_is_retained_without_exception_projection() {
        let registry=PublicationRegistry::default();
        // PyErr::new_err creates a lazy error. This test never initializes or
        // acquires Python; normalizing/formatting this legacy payload is banned.
        let legacy=PublicationError::Python(Arc::new(PyRuntimeError::new_err("legacy callback")));
        let failure=registry.remember_errors_owned("session",vec![
            DataFlowError::Invalid("native sibling".into()).into(),legacy,
        ]).unwrap_err();
        failure.native_only().unwrap();
        assert!(failure.diagnostic_owned().contains("native sibling"));
        assert!(failure.diagnostic_owned().contains("non-native publication receipt"));
        for _ in 0..2 {
            let cached=registry.failure_owned("session").unwrap().unwrap();
            cached.native_only().unwrap();
            assert_eq!(cached.diagnostic_owned(),failure.diagnostic_owned());
        }
    }
}

#[cfg(test)]
mod sdk_capture_boundary_tests {
    use super::*;
    use omni_native_runtime::{bindings::python::PythonBoundary as _,task::block_on};
    #[test]
    fn actual_sdk_capture_failure_is_native_invalid_without_poison() {
        pyo3::prepare_freethreaded_python();
        omni_native_runtime::bindings::python::with_python(|py| {
            let registry=PublicationRegistry::new(py).unwrap();
            let provider=crate::sequence_provider_state::ProviderState::default();
            let state=py.get_type::<crate::sequence_io_state::SequenceIOState>().call0().unwrap();
            let state=state.extract::<PyRef<'_,crate::sequence_io_state::SequenceIOState>>().unwrap().clone();
            let fields=pyo3::types::PyDict::new(py);
            fields.set_item("session_id","session").unwrap();fields.set_item("request_id","request").unwrap();
            fields.set_item("lease",py.None()).unwrap();fields.set_item("proof",py.None()).unwrap();
            fields.set_item("history",pyo3::types::PyDict::new(py)).unwrap();
            fields.set_item("history_start",0).unwrap();fields.set_item("kv_end",0).unwrap();
            fields.set_item("kv_start",0).unwrap(); // Explicit empty content interval; only the lease is intentionally invalid.
            fields.set_item("slots",pyo3::types::PyTuple::empty(py)).unwrap();fields.set_item("page_ids",pyo3::types::PyTuple::empty(py)).unwrap();
            let request=py.import("types").unwrap().getattr("SimpleNamespace").unwrap().call((),Some(&fields)).unwrap();
            let receipt=state.publish(py,&provider,&registry,request.unbind(),"{}").unwrap();
            assert!(receipt.bind(py).is_instance_of::<PublicationFuture>());
            let failure=py.without_gil(||block_on(state.sync_owned("session".into(),&provider,&registry,None))).unwrap_err();
            failure.native_only().unwrap();
            assert!(matches!(&failure,PublicationError::Native(error) if matches!(&**error,
                DataFlowError::Invalid(message) if message=="publication requires its native prepared lease")));
            let projected=failure.into_python();
            assert!(projected.is_instance_of::<PyValueError>(py));
            assert_eq!(projected.value(py).str().unwrap().to_str().unwrap(),"publication requires its native prepared lease");
            assert!(!registry.python_failure_types().unwrap().unconfirmed(py,&projected).unwrap());
            let cached=registry.failure_native("session").unwrap().unwrap();
            assert!(cached.is_instance_of::<PyValueError>(py));
            assert_eq!(cached.value(py).str().unwrap().to_str().unwrap(),"publication requires its native prepared lease");
            py.without_gil(||block_on(state.sync_owned("healthy".into(),&provider,&registry,None))).unwrap();
        });
    }
}

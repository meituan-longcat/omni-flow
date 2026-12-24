//! Framework tensor capture only. Allocation, copies, publication and cleanup
//! are native SDK/daemon operations on the original request owner.
use crate::client::{Client,error};
use omni_flow_data_flow_v2::sdk::checkpoint::{write_checkpoint,CheckpointWriteField};
use omni_native_runtime::bindings::future::{bound_owned_future_to_python,NativeCompletionPort};
use pyo3::{prelude::*,IntoPyObjectExt,exceptions::PyValueError};

pub(crate) fn write(client:&Client,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    request:u64,end:u64,fields_json:&str,sources:Vec<(Py<PyAny>,Option<u64>)>)->PyResult<Py<PyAny>> {
    if fields_json.len()>1024*1024 {return Err(PyValueError::new_err("checkpoint declaration exceeds 1 MiB"));}
    let fields:Vec<CheckpointWriteField>=serde_json::from_str(fields_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    if fields.len()!=sources.len() {return Err(PyValueError::new_err("checkpoint source field coverage"));}
    let mut copies=sources.into_iter().map(|(tensor,stream)|crate::grant::TensorCopy::capture(py,tensor,stream,false))
        .collect::<PyResult<Vec<_>>>()?;
    let client=client.inner.clone();
    bound_owned_future_to_python(py,event_loop,port,async move {
        let result=async {
            // Initialize readers before capacity waits: a delayed copy retains
            // the exact submitting stream frontier and original tensor owners.
            for copy in &mut copies {copy.reader()?;}
            let sources=copies.iter_mut().map(|copy|copy.reader()).collect::<PyResult<Vec<_>>>()?;
            write_checkpoint(client,request,end,fields,sources).await.map_err(error)
        }.await;
        let mut failure=None;
        for copy in &mut copies {if let Err(error)=copy.drain().await {failure.get_or_insert(error);}}
        // TensorCopy's Drop quarantines an owner whose physical source fence
        // cannot be proved. Observer cancellation cannot shorten this Future.
        match failure {Some(error)=>Err(error),None=>result}
    },|value,py|value.to_string().into_py_any(py),|error|error,||Ok(()))
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadQuery {
    parameter:String,name:String,chain:String,max_end:u64,hash_ids:Vec<String>,
    members:Vec<omni_flow_data_flow_v2::global_param::checkpoint::restore::RestoreMember>,
    other:Vec<omni_flow_data_flow_v2::global_param::checkpoint::restore::RestoreEvidence>,
}
pub(crate) fn read(client:&Client,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    request:u64,query_json:&str)->PyResult<Py<PyAny>> {
    if query_json.len()>1024*1024 {return Err(PyValueError::new_err("checkpoint read query exceeds 1 MiB"));}
    let query:ReadQuery=serde_json::from_str(query_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let client=client.inner.clone();
    bound_owned_future_to_python(py,event_loop,port,async move {
        omni_flow_data_flow_v2::sdk::checkpoint::read_checkpoint(&client,request,&query.parameter,&query.name,
            &query.chain,query.max_end,query.members,query.other,query.hash_ids).await
    },|value,py|value.to_string().into_py_any(py),error,||Ok(()))
}

pub(crate) fn publish(client:&Client,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    request:u64,publication_json:&str)->PyResult<Py<PyAny>> {
    if publication_json.len()>8*1024*1024 {return Err(PyValueError::new_err("checkpoint publication exceeds 8 MiB"));}
    let publication=serde_json::from_str(publication_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let client=client.inner.clone();
    bound_owned_future_to_python(py,event_loop,port,async move {
        omni_flow_data_flow_v2::sdk::checkpoint::submit_publication(&client,request,publication).await
    },|value,py|value.to_string().into_py_any(py),error,||Ok(()))
}
pub(crate) fn wait_publication(client:&Client,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    request:u64,operation:u64)->PyResult<Py<PyAny>> {
    let client=client.inner.clone();
    bound_owned_future_to_python(py,event_loop,port,async move {
        omni_flow_data_flow_v2::sdk::checkpoint::wait_publication(&client,request,operation).await
    },|value,py|value.to_string().into_py_any(py),error,||Ok(()))
}

pub(crate) fn prepare_restore(client:&Client,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    request:u64,query_json:&str,fields_json:&str)->PyResult<Py<PyAny>> {
    if query_json.len()>8*1024*1024 || fields_json.len()>1024*1024 {
        return Err(PyValueError::new_err("checkpoint restore declaration bound"));
    }
    let query:ReadQuery=serde_json::from_str(query_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let fields:Vec<CheckpointWriteField>=serde_json::from_str(fields_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let client=client.inner.clone();
    bound_owned_future_to_python(py,event_loop,port,async move {
        let members=omni_flow_data_flow_v2::sdk::checkpoint::canonical_restore_members(&fields,query.members)?;
        let selected=omni_flow_data_flow_v2::sdk::checkpoint::read_checkpoint(&client,request,&query.parameter,&query.name,
            &query.chain,query.max_end,members,query.other,query.hash_ids).await?;
        omni_flow_data_flow_v2::sdk::checkpoint::load_checkpoint(&client,request,selected,fields).await
    },|value,py|value.to_string().into_py_any(py),error,||Ok(()))
}

/// Queueable capture retains source tensors through the real copy and publication
/// receipt. Callers may submit only immutable completed rows (not a live ring).
pub(crate) fn capture_publication(client:std::sync::Arc<omni_flow_data_flow_v2::sdk::RpcClient>,py:Python<'_>,request:u64,
    session:&str,fields_json:&str,publication_json:&str,sources:Vec<(Py<PyAny>,Option<u64>)>,staging:Option<u64>)
    ->PyResult<CapturedPublication> {
    if fields_json.len()>1024*1024 || publication_json.len()>8*1024*1024 {
        return Err(PyValueError::new_err("checkpoint queued declaration bound"));
    }
    let fields:Vec<CheckpointWriteField>=serde_json::from_str(fields_json)
        .map_err(|e|PyValueError::new_err(e.to_string()))?;
    let publication:omni_flow_data_flow_v2::sdk::checkpoint::CheckpointPublication=
        serde_json::from_str(publication_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    if fields.is_empty() || fields.len()!=sources.len() || publication.name!=session || !publication.writes.is_empty() {
        return Err(PyValueError::new_err("queued checkpoint source/session coverage"));
    }
    let lookahead=fields.iter().map(|field|field.lookahead).max().unwrap_or(0);
    if lookahead>1_048_576 || publication.accepted_end.checked_add(lookahead)
        .is_none_or(|end|end>publication.hash_ids.len() as u64) {
        return Err(PyValueError::new_err("checkpoint capture lacks successor content evidence"));
    }
    let copies=sources.into_iter().map(|(tensor,stream)|crate::grant::TensorCopy::capture(py,tensor,stream,false))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(CapturedPublication {client,request,fields,publication,copies,staging})
}

/// Captured tensor owners have a separate discard operation: a poisoned
/// publication queue must drain them without starting a new checkpoint write.
pub(crate) struct CapturedPublication {
    client:std::sync::Arc<omni_flow_data_flow_v2::sdk::RpcClient>,
    request:u64,
    fields:Vec<CheckpointWriteField>,
    publication:omni_flow_data_flow_v2::sdk::checkpoint::CheckpointPublication,
    copies:Vec<crate::grant::TensorCopy>,
    staging:Option<u64>,
}
impl CapturedPublication {
    pub(crate) async fn discard_owned(mut self)->Result<(),crate::sequence_cleanup::Failure> {
        let mut errors=Vec::new();
        for copy in &mut self.copies {
            if let Err(error)=copy.drain_owned().await {errors.push(error.into());}
        }
        // Original request cleanup still owns staging rows and their ring.
        crate::sequence_cleanup::Failure::combine("checkpoint source discard failed",errors,false)
    }
    pub(crate) async fn submit_owned(self)->Result<String,crate::sequence_cleanup::Failure> {
        use omni_flow_data_flow_v2::DataFlowError;
        use crate::sequence_cleanup::Failure;
        let Self {client,request,fields,mut publication,mut copies,staging}=self;
        let endpoint=publication.accepted_end;
        let result:Result<String,Failure>=async {
            for copy in &mut copies {copy.reader_owned()?;}
            let sources=copies.iter_mut().map(|copy|copy.reader_owned())
                .collect::<omni_flow_data_flow_v2::Result<Vec<_>>>()?;
            let written=write_checkpoint(client.clone(),request,publication.accepted_end,fields,sources).await?;
            publication.writes.push(serde_json::from_value(written).map_err(|error|DataFlowError::Invalid(error.to_string()))?);
            let submitted=omni_flow_data_flow_v2::sdk::checkpoint::submit_publication(&client,request,publication).await?;
            let operation=submitted["operation"].as_u64()
                .ok_or_else(||DataFlowError::Invalid("checkpoint publication operation".into()))?;
            let receipt=omni_flow_data_flow_v2::sdk::checkpoint::wait_publication(&client,request,operation).await?;
            Ok(receipt.to_string())
        }.await;
        let mut errors=result.as_ref().err().cloned().into_iter().collect::<Vec<_>>();
        for copy in &mut copies {if let Err(error)=copy.drain_owned().await {errors.push(error.into());}}
        if errors.is_empty() && staging.is_some() {
            client.call_async(serde_json::json!({"method":"transfer","request":{
                "operation":"release_checkpoint_staging","owner":client.owner()?,
                "request":request,"stream":staging.unwrap(),"end":endpoint}})).await?;
        }
        // Keep the original operation and every cleanup failure. In particular
        // a later unconfirmed source fence must not be hidden by a known error.
        Failure::combine("checkpoint publication and source drain failed",errors,false)?;
        result
    }
}


pub(crate) fn finish_writer(client:&Client,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    request:u64,parameter:String,name:String,chain:String)->PyResult<Py<PyAny>> {
    let client=client.inner.clone();
    bound_owned_future_to_python(py,event_loop,port,async move {
        client.call_async(serde_json::json!({"method":"transfer","request":{
            "operation":"finish_checkpoint_writer","owner":client.owner()?,"request":request,
            "parameter":parameter,"name":name,"chain":chain}})).await
    },|value,py|value.to_string().into_py_any(py),error,||Ok(()))
}

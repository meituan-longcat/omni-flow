//! Thin owned-Future adapter. Request row ownership and notifications are MM-native.
use omni_native_runtime::bindings::python::PythonBoundary as _;
use crate::client::{Client,error};
use omni_native_runtime::bindings::future::{bound_owned_future_to_python,NativeCompletionPort};
use pyo3::{prelude::*,IntoPyObjectExt,exceptions::PyValueError};
use serde_json::{json,Value};
use omni_flow_data_flow_v2::types::DataFlowError;
use crate::{forward_handoff::request_batch::{CopyOutcome,CopyPhysical},sequence_cleanup::Failure};


    /// The same narrow command protocol is available to workers holding the
    /// original request descriptor; no Python polling or per-row owner exists.
    pub(crate) fn command(client:&Client,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,command_json:&str)->PyResult<Py<PyAny>> {
        let command=parse(client,command_json)?;
        let client=client.inner.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {
            client.call_async(json!({"method":"transfer","request":command})).await
        },|value,py|value.to_string().into_py_any(py),error,||Ok(()))
    }

fn parse(client:&Client,command_json:&str)->PyResult<Value> {
        if command_json.len()>8*1024*1024 {return Err(PyValueError::new_err("checkpoint staging command bound"));}
        let mut command:Value=serde_json::from_str(command_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
        let operation=command["operation"].as_str().ok_or_else(||PyValueError::new_err("checkpoint staging operation"))?;
        if !matches!(operation,"register_checkpoint_staging"|"acquire_checkpoint_staging"|"complete_checkpoint_staging"|"authorize_checkpoint_staging"|"next_checkpoint_staging"|"close_checkpoint_staging") {
            return Err(PyValueError::new_err("checkpoint staging command is not an adapter operation"));
        }
        if command.get("owner").is_none() {command["owner"]=serde_json::to_value(client.inner.owner().map_err(error)?).map_err(|e|PyValueError::new_err(e.to_string()))?;}
        Ok(command)
}

/// SGLang's synchronous compute worker joins the original Rust IO future.
/// The GIL is released for the entire wait; no Python owner loop participates.
pub(crate) fn join(client:&Client,py:Python<'_>,command_json:&str)->PyResult<String> {
    let command=parse(client,command_json)?;
    let client=client.inner.clone();
    py.without_gil(||omni_native_runtime::task::block_on(async move {
        client.call_async(json!({"method":"transfer","request":command})).await
    })).map(|value|value.to_string()).map_err(error)
}

/// Capture actual numerical identity storage before accepting native IO. All
/// frontier/authorization and cleanup are the original shared native algorithm;
/// no Python publication cursor or second checkpoint owner is created.
pub(crate) type Authorization=std::pin::Pin<Box<dyn std::future::Future<Output=CopyOutcome>+Send>>;
pub(crate) fn prepare_authorization(client:std::sync::Arc<omni_flow_data_flow_v2::sdk::RpcClient>,py:Python<'_>,
    descriptor:Value,prompt:usize,tokens:Vec<i64>,captured:usize,ready:usize,
    has_hash:bool,source:Option<Py<PyAny>>,stream:Option<u64>)->PyResult<Option<Authorization>> {
    if descriptor["identity_prefix_len"].as_u64()!=u64::try_from(prompt).ok() {
        return Err(PyValueError::new_err("checkpoint admission lacks complete prefix identities"));
    }
    let lookahead=descriptor["declaration"].get("lookahead").map(|value|value.as_u64()
        .and_then(|n|usize::try_from(n).ok()).ok_or_else(||PyValueError::new_err("invalid checkpoint lookahead")))
        .transpose()?.unwrap_or(0);
    let Some((end,count))=omni_flow_llm_engine::bookkeeping::checkpoint_frontier(prompt,tokens.len(),captured,lookahead)
        .map_err(|e|PyValueError::new_err(e.to_string()))? else {return Ok(None);};
    let mut copy=if has_hash && count>0 {
        if ready<count {return Err(PyValueError::new_err("checkpoint identities are not physically available"));}
        Some(crate::grant::TensorCopy::capture_prefix(py,source.ok_or_else(||PyValueError::new_err("checkpoint identity output tensor absent"))?,stream,count)?)
    }else{None};
    Ok(Some(Box::pin(async move {
        let mut rpc_confirmed=true;
        let result=async {
            let hashes=if let Some(copy)=&mut copy {
                let reader=copy.reader_owned()?;
                if reader.spec().shape.iter().skip(1).any(|dimension|*dimension!=1) {
                    return Err(DataFlowError::Invalid("checkpoint identity requires one scalar per row".into()));
                }
                let dtype=reader.spec().dtype;
                let bytes=unsafe {reader.read().await}?;
                crate::resources::prepared_output::decode_integer_rows(dtype,&bytes)?
                    .into_iter().map(|value|value.to_string()).collect::<Vec<_>>()
            }else{tokens.into_iter().take(count).map(|token|(token & 0x7fff_ffff).to_string()).collect()};
            let outcome=client.call_observed_async(json!({"method":"transfer","request":{
                "operation":"authorize_checkpoint_staging","owner":descriptor["owner"],
                "request":descriptor["request"],"stream":descriptor["stream"],
                "accepted_end":end,"hashes_start":prompt,"hashes":hashes}})).await;
            rpc_confirmed=outcome.progress!=omni_flow_data_flow_v2::sdk::RpcCallProgress::Submitted;
            // This server operation only updates accepted identity metadata;
            // physical hash-source completion is checked independently below.
            outcome.result?;
            Ok(Value::Null)
        }.await;
        let mut errors=Vec::new();
        let value=match result {Ok(value)=>value,Err(error)=>{errors.push(Failure::from(error));Value::Null}};
        let mut source_confirmed=true;
        if let Some(copy)=&mut copy {
            if let Err(error)=copy.drain_owned().await {errors.push(Failure::from(error));}
            source_confirmed=copy.physical_joined();
        }
        let result=Failure::combine("checkpoint identity authorization failed",errors,false).map(|_|value);
        CopyOutcome{result,physical:if rpc_confirmed && source_confirmed {CopyPhysical::Confirmed}else{CopyPhysical::Unconfirmed}}
    })))

}

/// Legacy SDK surface only; the generation/native batch never calls this
/// blocking wrapper. Its callers are removed by the shared SDK migration.
pub(crate) fn authorize(client:&Client,py:Python<'_>,descriptor_json:&str,prompt:usize,
    tokens:Vec<i64>,captured:usize,ready:usize,has_hash:bool,
    source:Option<Py<PyAny>>,stream:Option<u64>)->PyResult<()> {
    if descriptor_json.len()>1024*1024 {return Err(PyValueError::new_err("checkpoint descriptor bound"));}
    let descriptor:Value=serde_json::from_str(descriptor_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let pending=prepare_authorization(client.inner.clone(),py,descriptor,prompt,tokens,captured,ready,
        has_hash,source,stream)?;
    if let Some(pending)=pending {
        let outcome=py.without_gil(||omni_native_runtime::task::block_on(pending));
        if outcome.physical==CopyPhysical::Unconfirmed {return Err(crate::client::NativeQuarantined::new_err("checkpoint authorization physical completion unconfirmed"));}
        outcome.result.map_err(Failure::into_python)?;
    }
    Ok(())
}

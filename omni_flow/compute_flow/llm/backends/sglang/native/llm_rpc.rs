//! Thin SDK boundary for native control exchange and business result projection.
//! Runtime encoding, IO and envelope validation live in the Rust engine.
use omni_native_runtime::bindings::{
    adapters::zmq_rpc::NativeRpcUnconfirmed,
};
use pyo3::{prelude::*, types::PyBytes};

#[pyfunction]
#[pyo3(signature=(rpc,operation,parameters,event_loop,port,participants=None,tp_size=1))]
fn exchange_llm_control_async(
    py: Python<'_>,
    rpc: &omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc,
    operation: String,
    parameters: &Bound<'_,PyAny>,
    event_loop: Py<PyAny>,
    port: &omni_native_runtime::bindings::future::NativeCompletionPort,
    participants: Option<Vec<u64>>,
    tp_size: usize,
) -> PyResult<Py<PyAny>> {
    let rpc=rpc.handle();
    let parameters=crate::value::capture(parameters)?.as_object().cloned()
        .ok_or_else(||pyo3::exceptions::PyValueError::new_err("control parameters must be an object"))?;
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let stage_local=participants.is_some();
            let client=omni_flow_llm_engine::control::ControlClient::new(rpc,participants,tp_size)?;
            let outcome=client.exchange_outcome(&operation,parameters).await?;
            if !stage_local {
                if let Some(message)=&outcome.failure {
                    return Err(omni_flow_data_flow_v2::DataFlowError::OperationFailed(message.clone()));
                }
            }
            Ok(outcome)
        }, |outcome,py| {
            let rows=outcome.results.into_iter().map(|(stage,values)|
                (stage,values.map(|values|values.into_iter().map(|bytes|
                    PyBytes::new(py,&bytes).unbind()).collect::<Vec<_>>())))
                .collect::<Vec<_>>();
            Ok((rows,outcome.failure).into_pyobject(py)?.into_any().unbind())
        },
        |error|match error {
            omni_flow_data_flow_v2::DataFlowError::Quarantined(message)=>NativeRpcUnconfirmed::new_err(message),
            error=>crate::client::error(error),
        }, ||Ok(()))
}
/// Python callers adapt arguments here; Rust generate uses ControlClient
/// directly. Preparation and its failure rollback remain one owned Future.
#[pyfunction]
#[pyo3(signature=(rpc,parameters,event_loop,port,participants=None,tp_size=1,workspaces=None))]
fn prepare_llm_workspace_async(
    py:Python<'_>,rpc:&omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc,
    parameters:&Bound<'_,PyAny>,event_loop:Py<PyAny>,
    port:&omni_native_runtime::bindings::future::NativeCompletionPort,
    participants:Option<Vec<u64>>,tp_size:usize,
    workspaces:Option<Vec<(crate::resources::workspace::NativeWorkspace,Option<u64>)>>,
)->PyResult<Py<PyAny>> {
    let rpc=rpc.handle();
    let parameters=crate::value::capture(parameters)?.as_object().cloned()
        .ok_or_else(||pyo3::exceptions::PyValueError::new_err("control parameters must be an object"))?;
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let client=omni_flow_llm_engine::control::ControlClient::new(rpc,participants,tp_size)?;
            match workspaces {
                Some(workspaces)=>crate::compute_generate_production::prepare_external_workspace(
                    client,parameters,workspaces).await,
                // Raw control clients can prepare externally-owned capabilities;
                // they retain responsibility for their original parent owners.
                None=>client.prepare_external_workspace(parameters).await,
            }
        },|(),py|Ok(py.None()),
        |error|match error {
            omni_flow_data_flow_v2::DataFlowError::Quarantined(message)=>NativeRpcUnconfirmed::new_err(message),
            error=>crate::client::error(error),
        },||Ok(()))
}
#[pyfunction]
#[pyo3(signature=(rpc,capabilities,workspaces,event_loop,port))]
fn release_llm_workspace_async(
    py:Python<'_>,rpc:&omni_native_runtime::bindings::adapters::zmq_rpc::NativeZmqRpc,
    capabilities:&Bound<'_,PyAny>,
    workspaces:Vec<(crate::resources::workspace::NativeWorkspace,Option<u64>)>,
    event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort,
)->PyResult<Py<PyAny>> {
    let rpc=rpc.handle();
    let capabilities:Vec<Vec<serde_json::Value>>=serde_json::from_value(crate::value::capture(capabilities)?)
        .map_err(|e|pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,
        async move {
            let client=omni_flow_llm_engine::control::ControlClient::new(rpc,None,1)?;
            crate::compute_generate_production::release_external_workspace(
                client,capabilities,workspaces).await
        },|(),py|Ok(py.None()),
        |error|match error {
            omni_flow_data_flow_v2::DataFlowError::Quarantined(message)=>NativeRpcUnconfirmed::new_err(message),
            error=>crate::client::error(error),
        },||Ok(()))
}
fn decode_resident_control(command:&str,args:&serde_json::Value,replies:Vec<Vec<u8>>,expected:usize)
    ->omni_flow_data_flow_v2::types::Result<serde_json::Value> {
    use omni_flow_data_flow_v2::DataFlowError;
        if replies.len()!=expected {return Err(DataFlowError::Quarantined("resident control rank coverage differs".into()));}
        let mut results=Vec::with_capacity(replies.len());let mut failures=Vec::new();let mut unknown=Vec::new();
        for (rank,reply) in replies.into_iter().enumerate() {
            let value=match serde_json::from_slice::<serde_json::Value>(&reply) {Ok(v)=>v,Err(e)=>{unknown.push(e.to_string());continue;}};
            if value["version"]!=1||value["completed"]!=true||value.get("unconfirmed").is_some_and(|value|value!=&serde_json::Value::Bool(false)) {
                unknown.push(value.to_string());continue;
            }
            if value["success"]!=true {failures.push(format!("rank {rank}: {value}"));continue;}
            let result=value.get("result").cloned().ok_or_else(||DataFlowError::Quarantined("resident result projection absent".into()))?;
            if command=="profiler_control"&&(result["success"]!=true||(args["body"]["action"]=="stop"&&result["running"]==true)) {
                failures.push(format!("rank {rank}: {result}"));
            }
            results.push(result);
        }
        if !unknown.is_empty(){return Err(DataFlowError::Quarantined(unknown.join("; ")));}
        if !failures.is_empty(){return Err(DataFlowError::OperationFailed(failures.join("; ")));}
        Ok(serde_json::Value::Array(results))

}

/// Plain SDK values enter once; native serde/framing and the original group
/// own every control exchange. No Python JSON or per-rank response loop.
#[pyfunction]
fn exchange_resident_control_async(py:Python<'_>,group:&omni_native_runtime::bindings::adapters::subprocess::NativeComputeGroup,
    command:String,arguments:&Bound<'_,PyAny>,event_loop:Py<PyAny>,
    port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    let group=group.handle();let args=crate::value::capture(arguments)?;
    if !matches!(command.as_str(),"release_native_kv"|"profiler_control"|"shutdown") || !args.is_object() {
        return Err(pyo3::exceptions::PyValueError::new_err("unsupported resident control operation or arguments"));
    }
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
        use omni_flow_data_flow_v2::DataFlowError;
        let payload=serde_json::to_vec(&serde_json::json!({"version":1,"command":command,"arguments":args}))?;
        let replies=group.exchange_wait(vec![payload;group.size()]).await
            .map_err(|e|DataFlowError::Quarantined(e.to_string()))?.await
            .ok_or_else(||DataFlowError::Quarantined("resident control completion lost".into()))?
            .map_err(|e|DataFlowError::Quarantined(e.to_string()))?;
        decode_resident_control(&command,&args,replies,group.size())
    },|result,py|crate::value::project(py,&result).map(Bound::unbind),crate::client::error,||Ok(()))
}

/// Domain shutdown remains one owned Rust future after Python observer loss.
/// The worker first seals its original Registry, awaits actual resource IO and
/// all-rank Completed; only that success permits transport EOF and OS reaping.
#[pyfunction]
fn shutdown_resident_group_async(py:Python<'_>,group:&omni_native_runtime::bindings::adapters::subprocess::NativeComputeGroup,
    event_loop:Py<PyAny>,port:&omni_native_runtime::bindings::future::NativeCompletionPort)->PyResult<Py<PyAny>> {
    let group=group.handle();
    group.require_close_exchange().map_err(|error|pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
    omni_native_runtime::bindings::future::bound_owned_future_to_python(py,event_loop,port,async move {
        use omni_flow_data_flow_v2::DataFlowError;
        let codes=group.close().map_err(|error|DataFlowError::Quarantined(error.to_string()))?.await
            .ok_or_else(||DataFlowError::Quarantined("resident shutdown close receipt absent".into()))?
            .map_err(|error|DataFlowError::Quarantined(error.to_string()))?;
        if codes.iter().any(|code|*code!=0) {
            return Err(DataFlowError::OperationFailed(format!("resident exited after drain with {codes:?}")));
        }
        Ok(())
    },|(),py|Ok(py.None()),crate::client::error,||Ok(()))
}

#[path="resident_service.rs"]
mod resident_service;
#[path="engine_shutdown.rs"]
mod engine_shutdown;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    resident_service::register(module)?;
    engine_shutdown::register(module)?;
    module.add_function(wrap_pyfunction!(shutdown_resident_group_async,module)?)?;
    module.add_function(wrap_pyfunction!(exchange_resident_control_async,module)?)?;
    module.add_function(wrap_pyfunction!(release_llm_workspace_async, module)?)?;
    module.add_function(wrap_pyfunction!(prepare_llm_workspace_async, module)?)?;
    module.add_function(wrap_pyfunction!(exchange_llm_control_async, module)?)
}

#[cfg(test)]
mod resident_control_tests {
    use super::*;
    use serde_json::json;
    fn reply(result:serde_json::Value)->Vec<u8> {
        serde_json::to_vec(&json!({"version":1,"completed":true,"success":true,"result":result})).unwrap()
    }
    #[test]
    fn profiler_partial_start_and_stop_running_keep_actual_rank_diagnostics() {
        let rows=vec![reply(json!({"success":true,"running":true})),reply(json!({"success":false,"running":false,"error":"failed"}))];
        let error=decode_resident_control("profiler_control",&json!({"body":{"action":"start"}}),rows,2).unwrap_err();
        assert!(matches!(error,omni_flow_data_flow_v2::DataFlowError::OperationFailed(ref text) if text.contains("rank 1")));
        let rows=vec![reply(json!({"success":true,"running":true})),reply(json!({"success":true,"running":false}))];
        let error=decode_resident_control("profiler_control",&json!({"body":{"action":"stop"}}),rows,2).unwrap_err();
        assert!(matches!(error,omni_flow_data_flow_v2::DataFlowError::OperationFailed(ref text) if text.contains("rank 0")));
    }
    #[test]
    fn missing_or_unconfirmed_rank_precedes_settled_business_failure() {
        let rows=vec![reply(json!({"success":false}))];
        assert!(matches!(decode_resident_control("profiler_control",&json!({}),rows,2),Err(omni_flow_data_flow_v2::DataFlowError::Quarantined(_))));
        let rows=vec![reply(json!({"success":false})),serde_json::to_vec(&json!({"version":1,"completed":false,"success":false,"unconfirmed":true})).unwrap()];
        assert!(matches!(decode_resident_control("profiler_control",&json!({}),rows,2),Err(omni_flow_data_flow_v2::DataFlowError::Quarantined(_))));
    }
}

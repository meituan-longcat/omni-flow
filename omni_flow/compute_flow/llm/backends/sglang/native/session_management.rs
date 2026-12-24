//! Startup-bound management endpoints. Per-call IO is an owned Rust Future
//! over the original retained worker/registry, never a Python coroutine.
use crate::{client::Client, endpoint_completion::NativeEndpointCompletion};
use omni_native_runtime::bindings::python::PythonBoundary as _;
use pyo3::{prelude::*, exceptions::PyRuntimeError, types::PyDict};
use serde::Deserialize;

#[derive(Clone, Copy)]
enum Operation { Drain, ReleaseWriter, ReleaseBuffers }

#[pyclass(frozen)]
pub(crate) struct NativeSessionManagementEndpoint {
    pid: u32,
    client: Client,
    rank: u32,
    dp_rank: u32,
    operation: Operation,
    stage_scope: Py<PyAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Drain {
    ticket:String,
    #[serde(default)] quiesce:bool,
    #[serde(default)] close:bool,
    #[serde(default)] final_publication:Option<FinalPublication>,
    #[serde(default)] dp_rank:Option<u32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FinalPublication {
    context:omni_flow_data_flow_v2::global_param::transfers::PublicationContextLane,
    plan:omni_flow_data_flow_v2::sdk::publication::PublicationPlan,
}
impl Drain {
    fn validate(&self)->omni_flow_data_flow_v2::types::Result<()> {
        use omni_flow_data_flow_v2::DataFlowError;
        if self.quiesce && self.close {
            return Err(DataFlowError::Invalid("quiesce cannot close a retained writer".into()));
        }
        if let Some(final_publication)=&self.final_publication {
            final_publication.plan.check()?;
            if !self.quiesce || final_publication.context.owner!=final_publication.plan.owner {
                return Err(DataFlowError::Invalid("final publication must quiesce its original owner".into()));
            }
        }
        Ok(())
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Writer {ticket:String}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Buffers {capabilities_by_rank:Vec<serde_json::Value>}

pub(crate) enum PreparedSession {
    Worker {ticket:String,quiesce:bool,close:bool,final_publication:Option<FinalPublication>,dp_rank:Option<u32>},
    // Parsed once before all-rank agreement; constructing this Future does
    // not access Registry state or start a physical operation.
    Buffers {future:std::pin::Pin<Box<dyn std::future::Future<Output=Result<(),crate::sequence_cleanup::Failure>>+Send>>},
}
impl NativeSessionManagementEndpoint {
    fn check_process(&self)->PyResult<()> {
        if self.pid!=std::process::id() {
            return Err(PyRuntimeError::new_err("session endpoint inherited across fork"));
        }
        Ok(())
    }
    pub(crate) fn operation_contract(&self)->&'static str {
        match self.operation {
            Operation::Drain=>"session.drain",Operation::ReleaseWriter=>"session.release_writer",
            Operation::ReleaseBuffers=>"session.release_buffers",
        }
    }
    pub(crate) fn stage_scope_owned(&self,py:Python<'_>)->Py<PyAny> {self.stage_scope.clone_ref(py)}
    /// Complete pure protocol validation before any peer accesses resources.
    pub(crate) fn validate_native(&self,parameters:&serde_json::Value)->omni_flow_data_flow_v2::types::Result<PreparedSession> {
        if self.pid!=std::process::id() {
            return Err(omni_flow_data_flow_v2::DataFlowError::Quarantined("session endpoint inherited across fork".into()));
        }
        match self.operation {
            Operation::Drain=> {
                let value:Drain=serde_json::from_value(parameters.clone())?;value.validate()?;
                Ok(PreparedSession::Worker {ticket:value.ticket,quiesce:value.quiesce,close:value.close,final_publication:value.final_publication,dp_rank:value.dp_rank})
            },
            Operation::ReleaseWriter=> {
                let value:Writer=serde_json::from_value(parameters.clone())?;
                Ok(PreparedSession::Worker {ticket:value.ticket,quiesce:false,close:true,final_publication:None,dp_rank:None})
            },
            Operation::ReleaseBuffers=> {
                let value:Buffers=serde_json::from_value(parameters.clone())?;
                let capabilities=value.capabilities_by_rank.get(self.rank as usize)
                    .ok_or_else(||omni_flow_data_flow_v2::DataFlowError::Invalid("session buffer capabilities do not cover worker rank".into()))?;
                let encoded=serde_json::to_string(capabilities)?;
                let future=self.client.finish_workspace_grants_owned(&encoded)?;
                Ok(PreparedSession::Buffers {future})
            },
        }
    }
    pub(crate) fn invoke_native(&self,_py:Python<'_>,prepared:PreparedSession)->PyResult<NativeEndpointCompletion> {
        self.check_process()?;
        NativeEndpointCompletion::submit_owned(invoke_prepared_owned(&self.client,self.rank,self.dp_rank,prepared).map_err(crate::client::error)?)
    }

}
/// Local native transports reuse the same session operation and real worker
/// drain as the remote endpoint, without constructing an RPC completion shell.
type SessionFuture=std::pin::Pin<Box<dyn std::future::Future<Output=Result<(),crate::sequence_cleanup::Failure>>+Send>>;
fn invoke_prepared_owned(client:&Client,rank:u32,worker_dp_rank:u32,prepared:PreparedSession)
    ->omni_flow_data_flow_v2::types::Result<SessionFuture> {
    match prepared {
        PreparedSession::Worker {ticket,quiesce,close,final_publication,dp_rank}=> {
            if let Some(target_dp_rank)=dp_rank {
                if target_dp_rank!=worker_dp_rank {
                    if client.worker_factory_owned(None)?.accepted_owned(&ticket,rank)?.is_some() {
                        return Err(omni_flow_data_flow_v2::DataFlowError::Invalid(
                            "session writer unexpectedly present on non-target DP rank".into(),
                        ));
                    }
                    return Ok(Box::pin(async { Ok(()) }));
                }
            }
            let guard=client.worker_factory_owned(None)?.accepted_owned(&ticket,rank)?;
if let Some(publication)=final_publication {
    if !quiesce || close {return Err(omni_flow_data_flow_v2::DataFlowError::Invalid("final publication requires quiescence".into()));}
    let guard=guard.ok_or_else(||omni_flow_data_flow_v2::DataFlowError::Stale("final publication original writer absent".into()))?;
    return guard.final_publication_owned(publication.context,publication.plan);
}

            let quiescence=if quiesce {guard.as_ref().map(|guard|guard.quiescence_owned()).transpose()?}else{None};
            let defer_record=!quiesce && guard.as_ref().is_some_and(|guard|guard.has_request_mount_owned());
            if !quiesce && !defer_record {if let Some(guard)=&guard {guard.record_completion_owned()?;}}
            Ok(Box::pin(async move {
                if let Some(wait)=quiescence {return wait.await;}
                if let Some(guard)=guard {
                    if defer_record {
                        guard.wait_unmounted_and_drain_native(close).await?;
                    } else {
                        guard.drain_native(close).await?;
                    }
                }
                Ok(())
            }))
        },
        PreparedSession::Buffers {future}=>Ok(future),
    }
}
pub(crate) fn local_session_owned(client:&Client,rank:u32,method:&str,parameters:serde_json::Value)
    ->omni_flow_data_flow_v2::types::Result<SessionFuture> {
    use omni_flow_data_flow_v2::types::DataFlowError;
    let prepared=match method {
        "drain_session_writer"=> {
            let value:Drain=serde_json::from_value(parameters)?;value.validate()?;
            PreparedSession::Worker{ticket:value.ticket,quiesce:value.quiesce,close:value.close,final_publication:value.final_publication,dp_rank:value.dp_rank}
        },
        "release_session_writer"=> {
            let value:Writer=serde_json::from_value(parameters)?;
            PreparedSession::Worker{ticket:value.ticket,quiesce:false,close:true,final_publication:None,dp_rank:None}
        },
        "release_session_buffers"=> {
            let value:Buffers=serde_json::from_value(parameters)?;
            let caps=value.capabilities_by_rank.get(rank as usize).ok_or_else(||DataFlowError::Invalid("session buffer capabilities omit actual rank".into()))?;
            PreparedSession::Buffers{future:client.finish_workspace_grants_owned(&serde_json::to_string(caps)?)?}
        },
        _=>return Err(DataFlowError::Invalid("unsupported local session operation".into())),
    };
    invoke_prepared_owned(client,rank,0,prepared)
}

#[pymethods]
impl NativeSessionManagementEndpoint {
    #[getter] fn _sglang_rpc_node_local(&self)->bool {true}
    #[getter] fn _sglang_native_completion_version(&self)->u32 {1}
    #[getter] fn _sglang_rpc_scope(&self,py:Python<'_>)->Py<PyAny> {self.stage_scope_owned(py)}
    #[pyo3(signature=(**kwargs))]
    fn __call__(&self,py:Python<'_>,kwargs:Option<&Bound<'_,PyDict>>)->PyResult<NativeEndpointCompletion> {
        let parameters=match kwargs {Some(value)=>crate::value::capture(value.as_any())?,None=>serde_json::json!({})};
        self.invoke_native(py,self.validate_native(&parameters).map_err(crate::client::error)?)
    }
}

/// Startup factory. The scope is the exact SGLang protocol enum, retained as
/// binding metadata only; it is never evaluated by a resource Future.
#[pyfunction]
#[pyo3(signature=(client,rank,stage_scope,dp_rank=0))]
pub(crate) fn bind_session_management(py:Python<'_>,client:Py<Client>,rank:u32,stage_scope:Py<PyAny>,dp_rank:u32)
    ->PyResult<(NativeSessionManagementEndpoint,NativeSessionManagementEndpoint,NativeSessionManagementEndpoint)> {
    client.borrow(py).inner.owner().map_err(crate::client::error)?;
    let make=|operation|NativeSessionManagementEndpoint {
        pid:std::process::id(),
        client:{let original=client.borrow(py);Client {
            retained_forwards:original.retained_forwards.clone(),inner:original.inner.clone(),
            completions:original.completions.clone(),streams:original.streams.clone(),
        }},
        rank,dp_rank,operation,stage_scope:stage_scope.clone_ref(py),
    };
    Ok((make(Operation::Drain),make(Operation::ReleaseWriter),make(Operation::ReleaseBuffers)))
}

#[cfg(test)]
mod tests {
    use super::*;
#[test]
fn final_publication_preserves_original_plan_and_requires_quiescence() {
    let value=serde_json::json!({"ticket":"original","quiesce":true,"final_publication":{
        "context":{"owner":{"epoch":1,"id":2},"request":3,"context":9,"lane":0},
        "plan":{"owner":{"epoch":1,"id":2},"request":3,"producer_operation":7,
            "allocation_operation":4,"parent_operation":5,"request_staging":false,
            "ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[2]}]}}});
    let parsed:Drain=serde_json::from_value(value.clone()).unwrap();parsed.validate().unwrap();
    assert_eq!(parsed.final_publication.unwrap().plan.producer_operation,7);
    assert_eq!(parsed.dp_rank,None);
    let mut with_dp=value.clone();with_dp["dp_rank"]=1.into();
    let parsed_dp:Drain=serde_json::from_value(with_dp).unwrap();parsed_dp.validate().unwrap();
    assert_eq!(parsed_dp.dp_rank,Some(1));
    let mut bad=value.clone();bad["quiesce"]=false.into();
    assert!(serde_json::from_value::<Drain>(bad).unwrap().validate().is_err());
    let mut bad=value.clone();bad["final_publication"]["context"]["owner"]["id"]=8.into();
    assert!(serde_json::from_value::<Drain>(bad).unwrap().validate().is_err());
    let mut bad=value.clone();bad["final_publication"]["plan"]["ranks"][0]["indices"]=serde_json::json!([2,2]);
    assert!(serde_json::from_value::<Drain>(bad).unwrap().validate().is_err());
    let mut bad=value;bad["final_publication"]["restored"]=true.into();
    assert!(serde_json::from_value::<Drain>(bad).is_err());
}
    #[test]
    fn management_protocol_rejects_cross_operation_parameters() {
        assert!(serde_json::from_value::<Writer>(serde_json::json!({"ticket":"t","quiesce":true})).is_err());
        assert!(serde_json::from_value::<Drain>(serde_json::json!({"ticket":"t","quiesce":1})).is_err());
        assert!(serde_json::from_value::<Buffers>(serde_json::json!({"capabilities_by_rank":{},"ticket":"t"})).is_err());
        assert!(!serde_json::from_value::<Drain>(serde_json::json!({"ticket":"t"})).unwrap().quiesce);
        assert!(serde_json::from_value::<Buffers>(serde_json::json!({"capabilities_by_rank":[[],[]]})).is_ok());
    }
}

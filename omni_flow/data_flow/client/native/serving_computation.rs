use omni_native_runtime::bindings::python::PythonBoundary as _;
// Storage-free serving work. Only a real worker stream fence completes a phase.
use crate::client::{Client,error};
use omni_flow_data_flow_v2::{sdk::RpcClient,lifecycle::OwnerToken,types::{Result,DataFlowError}};
use omni_native_runtime::bindings::future::{bound_owned_future_to_python,NativeCompletionPort};
use pyo3::{prelude::*,exceptions::PyValueError};
use serde::{Serialize,Deserialize};
use std::sync::Arc;

#[derive(Clone,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Ticket {owner:OwnerToken,request:u64,operation:u64}
#[pyclass]
#[derive(Clone)]
pub struct NativeServingComputation {client:Arc<RpcClient>,ticket:Ticket}
#[pymethods]
impl NativeServingComputation {
    #[getter]
    fn ticket_json(&self)->String {serde_json::to_string(&self.ticket).expect("scalar ticket")}
    fn finish_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,cancel:bool)->PyResult<Py<PyAny>> {
        let this=self.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {
            this.client.finish_serving_computation_async(this.ticket.request,this.ticket.operation,cancel).await
        },|(),py|Ok(py.None()),error,||Ok(()))
    }
}
#[pyclass]
#[derive(Clone)]
pub struct NativeServingComputationPhase {client:Arc<RpcClient>,ticket:Ticket,participant:u32,phase:u32,ordinal:Option<u32>}
impl NativeServingComputationPhase {
    /// Capture the original compute thread's actual stream frontier before
    /// returning to SGLang; only its completion/MM acknowledgement are async.
    pub(crate) fn record_completion(&self,stream:u64)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<()>>+Send>> {
        let frontier=record_numerical_completion(self.ordinal,stream);
        let phase=self.clone();
        Box::pin(async move {phase.complete_proof(frontier.await).await})
    }
    async fn finish_owned(&self,stream:u64)->Result<()> {
        let proof=match self.ordinal {
            Some(ordinal)=>omni_flow_data_flow_v2::memory::wait_compute_stream(ordinal,stream).await,
            None if stream==0=>Ok(()),
            None=>Err(DataFlowError::Invalid("host computation cannot complete a CUDA stream".into())),
        };
        self.complete_proof(proof).await
    }
    async fn complete_proof(&self,proof:Result<()>)->Result<()> {
        let unknown=proof.as_ref().err().map(ToString::to_string);
        self.client.serving_computation_phase_async(self.ticket.owner,self.ticket.request,self.ticket.operation,
            self.participant,self.phase,true,unknown).await?;
        proof
    }
}
/// Capture on the numerical worker before restoring its CUDA context. This
/// also fences description-only work without inventing an MM phase ticket.
pub(crate) fn record_numerical_completion(ordinal:Option<u32>,stream:u64)
    ->std::pin::Pin<Box<dyn std::future::Future<Output=Result<()>>+Send>> {
    let captured=ordinal.map(|ordinal|omni_flow_data_flow_v2::memory::record_compute_stream(ordinal,stream));
    Box::pin(async move {match captured {
        Some(Ok(completion))=>completion.await.map(|_|()),
        Some(Err(error))=>Err(error),
        None if stream==0=>Ok(()),
        None=>Err(DataFlowError::Invalid("host computation cannot complete a CUDA stream".into())),
    }})
}
#[pymethods]
impl NativeServingComputationPhase {
    fn finish(&self,py:Python<'_>,stream:u64)->PyResult<()> {
        py.without_gil(||omni_native_runtime::task::block_on(self.finish_owned(stream))).map_err(error)
    }
    fn finish_async(&self,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,stream:u64)->PyResult<Py<PyAny>> {
        let this=self.clone();
        bound_owned_future_to_python(py,event_loop,port,async move {this.finish_owned(stream).await},
            |(),py|Ok(py.None()),error,||Ok(()))
    }
}

pub fn begin(client:&Client,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    request:u64,serving_request:u64,epoch:u64,phases:u32)->PyResult<Py<PyAny>> {
    let client=client.inner.clone();
    bound_owned_future_to_python(py,event_loop,port,async move {
        let ticket=Ticket {owner:client.owner()?,request,operation:client.next_operation_id(request)?};
        client.submit_serving_computation_async(request,ticket.operation,serving_request,epoch,phases).await?;
        Ok(NativeServingComputation {client,ticket})
    },|value,py|Ok(Py::new(py,value)?.into_any()),error,||Ok(()))
}
pub fn claim(client:&Client,py:Python<'_>,event_loop:Py<PyAny>,port:&NativeCompletionPort,
    ticket_json:&str,participant:u32,phase:u32,ordinal:Option<u32>)->PyResult<Py<PyAny>> {
    let ticket:Ticket=serde_json::from_str(ticket_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let client=client.inner.clone();
    bound_owned_future_to_python(py,event_loop,port,async move {
        client.serving_computation_phase_async(ticket.owner,ticket.request,ticket.operation,participant,phase,false,None).await?;
        Ok(NativeServingComputationPhase {client,ticket,participant,phase,ordinal})
    },|value,py|Ok(Py::new(py,value)?.into_any()),error,||Ok(()))
}


pub fn submit_claim(client:&Client,py:Python<'_>,ticket_json:&str,participant:u32,phase:u32,ordinal:Option<u32>)->PyResult<Py<PyAny>> {
    let ticket:Ticket=serde_json::from_str(ticket_json).map_err(|e|PyValueError::new_err(e.to_string()))?;
    let client=client.inner.clone();
    omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
        client.serving_computation_phase_async(ticket.owner,ticket.request,ticket.operation,participant,phase,false,None).await?;
        Ok(NativeServingComputationPhase {client,ticket,participant,phase,ordinal})
    },|value,py|Ok(Py::new(py,value)?.into_any()),error)
}

/// Keep every successfully claimed owner even when later output attachment fails.
#[pyclass]
#[derive(Clone)]
pub struct NativeEmbeddingPreparation {
    pub(crate) phase:Option<NativeServingComputationPhase>,
    pub(crate) output:Option<crate::grant::NativeGrant>,
    pub(crate) failure:Option<String>,
    pub(crate) uncertain:bool,
}
#[pymethods]
impl NativeEmbeddingPreparation {
    #[getter]
    fn phase(&self)->Option<NativeServingComputationPhase> {self.phase.clone()}
    #[getter]
    fn output_grant(&self)->Option<crate::grant::NativeGrant> {self.output.clone()}
    #[getter]
    fn failure(&self)->Option<String> {self.failure.clone()}
    fn submit_close(&self,py:Python<'_>)->PyResult<Py<PyAny>> {
        let output=self.output.clone();
        omni_native_runtime::bindings::future::owned_future_to_python(py,async move {
            if let Some(output)=output {output.close_owned().await?;}
            Ok(())
        },|(),py|Ok(py.None()),|e:PyErr|e)
    }
}
pub fn submit_embedding(client:&Client,py:Python<'_>,ticket_json:Option<&str>,participant:u32,
    phase:u32,ordinal:Option<u32>,output_capability_json:Option<&str>)->PyResult<Py<PyAny>> {
    let ticket:Option<Ticket>=ticket_json.map(serde_json::from_str).transpose()
        .map_err(|e|PyValueError::new_err(e.to_string()))?;
    let capability:Option<omni_flow_data_flow_v2::service::protocol::ProducerAttach>=
        output_capability_json.map(serde_json::from_str).transpose().map_err(|e|PyValueError::new_err(e.to_string()))?;
    let inner=client.inner.clone();let completions=client.completions.clone();
    omni_native_runtime::bindings::future::owned_future_to_python(py,
        prepare_embedding_owned(inner,completions,ticket,participant,phase,ordinal,capability),
        |value,py|Ok(Py::new(py,value)?.into_any()),error)
}

pub(crate) fn embedding_arguments(ticket_json:Option<&str>,output_capability_json:Option<&str>)
    ->PyResult<(Option<Ticket>,Option<omni_flow_data_flow_v2::service::protocol::ProducerAttach>)> {
    Ok((ticket_json.map(serde_json::from_str).transpose().map_err(|e|PyValueError::new_err(e.to_string()))?,
        output_capability_json.map(serde_json::from_str).transpose().map_err(|e|PyValueError::new_err(e.to_string()))?))
}
pub(crate) async fn prepare_embedding_owned(inner:Arc<RpcClient>,completions:Arc<crate::completion::Worker>,
    ticket:Option<Ticket>,participant:u32,phase:u32,ordinal:Option<u32>,
    capability:Option<omni_flow_data_flow_v2::service::protocol::ProducerAttach>)->Result<NativeEmbeddingPreparation> {
    let mut prepared=NativeEmbeddingPreparation {phase:None,output:None,failure:None,uncertain:false};
    if let Some(ticket)=ticket {
        match inner.serving_computation_phase_async(ticket.owner,ticket.request,ticket.operation,participant,phase,false,None).await {
            Ok(_)=>prepared.phase=Some(NativeServingComputationPhase {client:inner.clone(),ticket,participant,phase,ordinal}),
            Err(error)=>{prepared.uncertain=embedding_uncertain(&error);prepared.failure=Some(error.to_string());return Ok(prepared);},
        }
    }
    if let Some(capability)=capability {
        match crate::grant::attach_backend_with_client_async(&inner,&capability,0,true,false).await {
            Ok(backend)=>prepared.output=Some(crate::grant::from_backend_owned(inner,completions,backend,0,true,false)),
            Err(error)=>{prepared.uncertain=embedding_uncertain(&error);prepared.failure=Some(error.to_string());},
        }
    }
    Ok(prepared)
}
fn embedding_uncertain(error:&DataFlowError)->bool {
    matches!(error,DataFlowError::Quarantined(_)|DataFlowError::Io(_)|DataFlowError::Protocol(_)|DataFlowError::Stopping|DataFlowError::Transfer(_))
}

#[cfg(test)]
mod embedding_error_tests {
    use super::*;
    #[test]
    fn embedding_prepare_preserves_transport_uncertainty_before_python_projection() {
        for error in [DataFlowError::Quarantined("DMA unknown".into()),
            DataFlowError::Transfer("attachment response lost".into()),
            DataFlowError::Io(std::io::Error::other("socket EOF")),DataFlowError::Stopping] {
            assert!(embedding_uncertain(&error));
        }
        for error in [DataFlowError::Cancelled,DataFlowError::OperationFailed("physical failure receipt".into()),
            DataFlowError::Invalid("refused before accept".into()),DataFlowError::Busy("admission busy".into())] {
            assert!(!embedding_uncertain(&error));
        }
    }
}

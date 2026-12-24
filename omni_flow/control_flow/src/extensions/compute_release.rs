//! Native before/after fence around existing Control resource retirement.
use crate::{Error,Result,protocol::RequestKey};
use omni_native_runtime::lifecycle_protocol::{Command,Envelope,Response,PROTOCOL};
use omni_native_runtime::service_abi::NativeService;
use std::sync::Arc;
#[derive(Clone)]
pub struct ComputeRelease {service:Arc<NativeService>}
pub struct ReleaseTicket {owner:ComputeRelease,ticket:Option<u64>}
fn encode(body:Command)->Result<Vec<u8>> {
    serde_json::to_vec(&Envelope {protocol:PROTOCOL.into(),body}).map_err(|e|Error::Protocol(e.to_string()))
}
fn decode(bytes:Vec<u8>)->Result<Response> {
    match serde_json::from_slice(&bytes).map_err(|e|Error::Protocol(e.to_string()))? {
        Response::Rejected {error}=>Err(Error::Runtime(error)),response=>Ok(response),
    }
}
impl ComputeRelease {
    pub fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        self.service.execution_contract()
    }
    pub fn bind(service:Arc<NativeService>)->Result<Self> {
        let response=service.call(&encode(Command::Describe)?).blocking_wait()
            .ok_or_else(||Error::Runtime("compute release negotiation stopped".into()))?.map_err(Error::Runtime)?;
        match decode(response)? {
            Response::Capabilities {protocol} if protocol==PROTOCOL=>Ok(Self {service}),
            _=>Err(Error::Protocol("native compute release capability missing".into())),
        }
    }
    async fn call(&self,command:Command)->Result<Response> {
        decode(self.service.call(&encode(command)?).await
            .ok_or_else(||Error::Runtime("compute release completion stopped".into()))?.map_err(Error::Runtime)?)
    }
    pub async fn begin(&self,request:&RequestKey)->Result<ReleaseTicket> {
        match self.call(Command::Begin {session:request.session_id().into(),request:request.gc_id().into()}).await? {
            Response::Ready {ticket}=>Ok(ReleaseTicket {owner:self.clone(),ticket}),
            _=>Err(Error::Protocol("compute release admission response mismatch".into())),
        }
    }
}
impl ReleaseTicket {
    /// Call only after real Control/MM cleanup succeeds. Drop intentionally
    /// leaves admission closed; a failed or cancelled observer proves nothing.
    pub async fn complete(self)->Result<()> {
        if let Some(ticket)=self.ticket {match self.owner.call(Command::Complete {ticket}).await? {
            Response::Completed=>{},_=>return Err(Error::Protocol("compute release ACK mismatch".into())),
        }}
        Ok(())
    }
}

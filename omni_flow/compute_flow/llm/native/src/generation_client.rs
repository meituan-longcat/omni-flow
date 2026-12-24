//! Byte-only consumer of the original worker's resource-use receipts.
//!
//! No request map, resource allocation, retry loop or cleanup-on-drop lives
//! here. IDs and receipts belong exclusively to the retained service provider.
use crate::generation_protocol::{Command, Envelope, Failure, Identity, Response, PROTOCOL};
use omni_native_runtime::service_abi::NativeService;
use serde_json::{Map, Value};
use std::{future::Future, sync::Arc};

#[derive(Debug)]
pub enum Error {
    /// Local validation failed before submitting this command.
    Binding(String),
    /// The provider explicitly rejected this command. For an existing request
    /// this says nothing about whether its physical work has stopped.
    Rejected(Failure),
    /// Transport loss or an invalid reply cannot authorize slot reuse.
    Unconfirmed(String),
    Preparation(Failure),
    Terminal(Failure),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {
        match self {
            Self::Binding(message)|Self::Unconfirmed(message)=>f.write_str(message),
            Self::Rejected(failure)=>write!(f,"generation command rejected: {failure:?}"),
            Self::Preparation(failure)=>write!(f,"generation preparation failed: {failure:?}"),
            Self::Terminal(failure)=>write!(f,"generation terminal unconfirmed: {failure:?}"),
        }
    }
}
impl std::error::Error for Error {}

#[derive(Clone)]
pub struct GenerationClient {service:Arc<NativeService>}

/// A successfully drained local worker may still have a failed request.
/// Primary failures are deliberately not converted into an unconfirmed fence.
pub struct Terminal {
    client:GenerationClient,
    id:u64,
    pub primary:Vec<Failure>,
    pub cancelled:bool,
    pub publication_errors:Vec<String>,
    pub output_metadata:Value,
}

impl GenerationClient {
    pub async fn bind(service:Arc<NativeService>)->Result<Self,Error> {
        // Preparation/cleanup are framework IO, never a numerical exception.
        let service=service.native_only("generation resource consumer",false).map_err(Error::Binding)?;
        let client=Self {service};
        match client.call(Command::Describe {}).await? {
            Response::Capabilities {protocol,owned_admission:true,ready_is_observation:true,
                physical_terminal:true,explicit_retirement:true} if protocol==PROTOCOL=>Ok(client),
            _=>Err(Error::Binding("generation provider lacks original-owner receipt protocol".into())),
        }
    }
    async fn call(&self,command:Command)->Result<Response,Error> {
        let request=serde_json::to_vec(&Envelope {protocol:PROTOCOL.into(),body:command})
            .map_err(|error|Error::Binding(error.to_string()))?;
        let bytes=self.service.call(&request).await
            .ok_or_else(||Error::Unconfirmed("generation service lost its reply".into()))?
            .map_err(Error::Unconfirmed)?;
        match serde_json::from_slice(&bytes).map_err(|error|Error::Unconfirmed(format!("invalid generation reply: {error}")))? {
            Response::Rejected {failure}=>Err(Error::Rejected(failure)),
            response=>Ok(response),
        }
    }
    /// Return the original ID before waiting for preparation. Even a failed
    /// preparation retains this ID so its actual partial work can be drained.
    pub async fn admit(&self,identity:Identity,metadata:Map<String,Value>)->Result<u64,Error> {
        if identity.rid.is_empty() || identity.group.as_ref().is_some_and(|(session,call)|session.is_empty()||call.is_empty()) {
            return Err(Error::Binding("generation transport identity is empty".into()));
        }
        match self.call(Command::Admit {identity,metadata}).await? {
            Response::Admitted {id}=>Ok(id),
            _=>Err(Error::Unconfirmed("generation admission reply mismatch; do not retry admission".into())),
        }
    }
    pub async fn ready(&self,id:u64)->Result<(),Error> {
        match self.call(Command::Ready {id}).await? {
            Response::Ready {id:actual} if actual==id=>Ok(()),
            Response::PreparationFailed {id:actual,failure} if actual==id=>Err(Error::Preparation(failure)),
            _=>Err(Error::Unconfirmed("generation readiness reply identity mismatch".into())),
        }
    }
    pub async fn terminal(&self,id:u64,cancelled:bool)->Result<Terminal,Error> {
        match self.call(Command::Terminal {id,cancelled}).await? {
            Response::Terminal {id:actual,primary,cancelled,publication_errors,output_metadata} if actual==id=>
                Ok(Terminal {client:self.clone(),id,primary,cancelled,publication_errors,output_metadata}),
            Response::TerminalUnconfirmed {id:actual,failure} if actual==id=>Err(Error::Terminal(failure)),
            _=>Err(Error::Unconfirmed("generation terminal reply identity mismatch".into())),
        }
    }
}
impl Terminal {
    pub fn id(&self)->u64 {self.id}
    /// Await the caller's existing TP/transport agreement before sending the
    /// explicit retirement. Drop and failed agreement intentionally do nothing.
    /// The original provider remains the owner if either observer disappears.
    pub async fn retire_after_agreement<F>(&self,agreement:F)->Result<(),Error>
    where F:Future<Output=Result<(),Error>> {
        agreement.await?;
        match self.client.call(Command::Retire {id:self.id}).await? {
            Response::Retired {id} if id==self.id=>Ok(()),
            _=>Err(Error::Unconfirmed("generation retirement reply identity mismatch".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_native_runtime::service_abi::{ExecutionContract,ExportedService,Service,ServiceFuture};
    use std::sync::Mutex;

    struct Provider {calls:Arc<Mutex<Vec<&'static str>>>,wrong_id:bool,unknown:bool}
    impl Service for Provider {
        fn execution_contract(&self)->ExecutionContract {ExecutionContract::NATIVE}
        fn call(&self,bytes:Vec<u8>)->ServiceFuture {
            let command:Envelope=serde_json::from_slice(&bytes).unwrap();
            assert_eq!(command.protocol,PROTOCOL);
            let mut calls=self.calls.lock().unwrap();
            let reply=match command.body {
                Command::Describe {}=>{
                    calls.push("describe");
                    Response::Capabilities {protocol:PROTOCOL.into(),owned_admission:true,ready_is_observation:true,
                        physical_terminal:true,explicit_retirement:true}
                },
                Command::Admit {..}=>{calls.push("admit");Response::Admitted {id:7}},
                Command::Ready {id}=>{calls.push("ready");Response::Ready {id:if self.wrong_id {id+1}else{id}}},
                Command::Terminal {id,cancelled}=>{
                    calls.push("terminal");
                    let failure=Failure::Native {kind:crate::generation_protocol::ErrorKind::Invalid,message:"primary failure".into()};
                    if self.unknown {Response::TerminalUnconfirmed {id,failure}}
                    else {Response::Terminal {id,primary:vec![failure],cancelled,publication_errors:vec![],output_metadata:Value::Null}}
                },
                Command::Retire {id}=>{calls.push("retire");Response::Retired {id}},
            };
            Box::pin(async move {serde_json::to_vec(&reply).unwrap()})
        }
    }
    fn provider(wrong_id:bool,unknown:bool)->(Arc<NativeService>,Arc<Mutex<Vec<&'static str>>>) {
        let calls=Arc::new(Mutex::new(vec![]));
        let exported=Arc::new(ExportedService::new(Arc::new(Provider {calls:calls.clone(),wrong_id,unknown})));
        // Same published C ABI used by production consumers; the retained
        // library token owns the original fixture table, not a shadow owner.
        let service=unsafe {NativeService::import(exported.table(),exported.clone()).unwrap()};
        (service,calls)
    }
    #[test]
    fn local_drain_preserves_primary_error_and_waits_for_actual_agreement() {
        omni_native_runtime::task::block_on(async {
            let (service,calls)=provider(false,false);
            let client=GenerationClient::bind(service).await.unwrap();
            let id=client.admit(Identity {rid:"request".into(),group:None},Map::new()).await.unwrap();
            client.ready(id).await.unwrap();
            let terminal=client.terminal(id,false).await.unwrap();
            assert_eq!(terminal.primary.len(),1,"physical completion cannot hide the failed request");
            let (resolve,wait)=omni_native_runtime::promise::promise();
            let mut retiring=Box::pin(terminal.retire_after_agreement(async {wait.await.unwrap()}));
            let mut context=std::task::Context::from_waker(std::task::Waker::noop());
            assert!(matches!(retiring.as_mut().poll(&mut context),std::task::Poll::Pending));
            assert!(!calls.lock().unwrap().contains(&"retire"));
            resolve.resolve(Ok(()));
            retiring.await.unwrap();
            assert_eq!(*calls.lock().unwrap(),vec!["describe","admit","ready","terminal","retire"]);
        });
    }
    #[test]
    fn failed_agreement_or_unknown_terminal_never_retires() {
        omni_native_runtime::task::block_on(async {
            let (service,calls)=provider(false,false);
            let client=GenerationClient::bind(service).await.unwrap();
            let terminal=client.terminal(7,true).await.unwrap();
            assert!(terminal.retire_after_agreement(async {Err(Error::Unconfirmed("peer missing".into()))}).await.is_err());
            drop(terminal);
            assert!(!calls.lock().unwrap().contains(&"retire"));
            let (service,calls)=provider(false,true);
            let client=GenerationClient::bind(service).await.unwrap();
            assert!(matches!(client.terminal(7,true).await,Err(Error::Terminal(_))));
            assert!(!calls.lock().unwrap().contains(&"retire"));
        });
    }
    #[test]
    fn readiness_requires_exact_original_identity() {
        omni_native_runtime::task::block_on(async {
            let (service,calls)=provider(true,false);
            let client=GenerationClient::bind(service).await.unwrap();
            assert!(matches!(client.ready(7).await,Err(Error::Unconfirmed(_))));
            assert_eq!(*calls.lock().unwrap(),vec!["describe","ready"]);
        });
    }
}

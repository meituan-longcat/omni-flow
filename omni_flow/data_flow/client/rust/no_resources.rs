//! A native provider which explicitly owns no physical MM resources.
//! It has no request registry, allocation identity, pool or lifecycle ledger.
//! Successful replies concern only this provider; graph/transport completion
//! continues to belong to the original Control owner and its real fences.
use super::{ClientCapabilities,ClientCommand,CleanupCommand};
use crate::{protocol::Response,types::{DataFlowError,Result}};
use omni_native_runtime::service_abi::{ExportedService,Service,ServiceFuture,ExecutionContract};
use serde_json::{json,Value};
use std::sync::Arc;

#[derive(Default)]
pub struct NoPhysicalResources;
fn identity(name:&str,session:Option<&str>)->Result<()> {
    if name.is_empty() || name.len()>1024 || name.contains('\0')
        || session.is_some_and(|s|s.is_empty() || s.len()>1024 || s.contains('\0')) {
        return Err(DataFlowError::Invalid("external request identity".into()));
    }
    Ok(())
}
fn unsupported()->DataFlowError {DataFlowError::Invalid("provider owns no physical MM resources".into())}
fn reply(result:Result<Value>)->Vec<u8> {
    let response=match result {Ok(value)=>Response::ok(value),Err(error)=>Response::error(&error)};
    serde_json::to_vec(&response).expect("native resource capability response")
}
impl NoPhysicalResources {
    pub fn request_service()->ExportedService {ExportedService::new(Arc::new(Self))}
    pub fn cleanup_service()->ExportedService {ExportedService::new(Arc::new(NoPhysicalCleanup))}
    fn command(command:ClientCommand)->Result<Value> {
        match command {
            ClientCommand::Capabilities=>Ok(serde_json::to_value(ClientCapabilities::no_physical_resources())?),
            ClientCommand::Begin {name,session}=>{identity(&name,session.as_deref())?;Ok(json!(0))},
            ClientCommand::Cancel {name,session}|ClientCommand::InterruptCapacityWaits {name,session}
                |ClientCommand::End {name,session,..}=>{identity(&name,session.as_deref())?;Ok(Value::Null)},
            ClientCommand::Load {dp_size}=>super::super::admission::group_load_by_dp(dp_size,json!({"pools":{}})),
            ClientCommand::CheckAdmission {..}=>Ok(Value::Null),
            // A generation-qualified MM identity, raw command or subscriber
            // intent cannot be accepted by a provider that owns no MM work.
            ClientCommand::DisconnectCapabilities|ClientCommand::WaitDisconnectV1
                |ClientCommand::InterruptGenerationCapacityWaits {..}|ClientCommand::Call {..}
                |ClientCommand::PreloadSubscribers {..}
                |ClientCommand::EarlyKvPrefetch {..}=>Err(unsupported()),
        }
    }
}
impl Service for NoPhysicalResources {
    fn execution_contract(&self)->ExecutionContract {ExecutionContract::NATIVE}
    fn nonblocking_future(&self)->bool {true}
    fn call(&self,bytes:Vec<u8>)->ServiceFuture {
        Box::pin(async move {reply(serde_json::from_slice(&bytes).map_err(Into::into).and_then(Self::command))})
    }
}
struct NoPhysicalCleanup;
impl NoPhysicalCleanup {
    fn command(command:CleanupCommand)->Result<Value> {
        match command {
            CleanupCommand::Prepare {name,session,..}=>identity(&name,session.as_deref())?,
            CleanupCommand::Release {name,session,streams}|CleanupCommand::Finish {name,session,streams,..}=> {
                identity(&name,session.as_deref())?;
                if !streams.is_empty() {return Err(unsupported());}
            },
        }
        Ok(Value::Null)
    }
}
impl Service for NoPhysicalCleanup {
    fn execution_contract(&self)->ExecutionContract {ExecutionContract::NATIVE}
    fn nonblocking_future(&self)->bool {true}
    fn call(&self,bytes:Vec<u8>)->ServiceFuture {
        Box::pin(async move {reply(serde_json::from_slice(&bytes).map_err(Into::into).and_then(Self::command))})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_service_abi_retains_resource_free_scope_and_cleanup() {
        use super::super::{ClientBridge,CleanupBridge,RequestScopeKind};
        use omni_native_runtime::service_abi::NativeService;
        let exported=NoPhysicalResources::request_service();
        let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
        let client=ClientBridge::new(imported);
        let cleanup_export=NoPhysicalResources::cleanup_service();
        let cleanup=CleanupBridge::new(unsafe {NativeService::import(cleanup_export.table(),Arc::new(()))}.unwrap());
        drop(exported);drop(cleanup_export);
        omni_native_runtime::task::block_on(async {
            assert!(client.require_disconnect_observation().await.is_err());
            assert!(client.wait_disconnect().await.is_err());
            let binding=client.request_binding().await.unwrap();
            assert_eq!(binding.scope_kind(),RequestScopeKind::NoPhysicalResourcesV1);
            for cancel in [false,true] {
                let scope=binding.begin("request",Some("session")).await.unwrap();
                assert_eq!(scope.generation(),None);
                scope.interrupt_capacity_waits().await.unwrap();
                cleanup.call(CleanupCommand::Prepare {name:"request".into(),session:Some("session".into()),cancel}).await.unwrap();
                cleanup.call(CleanupCommand::Release {name:"request".into(),session:Some("session".into()),streams:Default::default()}).await.unwrap();
                cleanup.call(CleanupCommand::Finish {name:"request".into(),session:Some("session".into()),cancel,streams:Default::default()}).await.unwrap();
            }
            assert!(client.call(ClientCommand::Call {request:json!({"method":"allocate"})}).await.is_err());
        });
    }
    #[test]
    fn explicit_scope_has_no_counter_or_mm_generation_and_rejects_physical_commands() {
        let c=NoPhysicalResources::command(ClientCommand::Capabilities).unwrap();
        assert_eq!(c,serde_json::to_value(ClientCapabilities::no_physical_resources()).unwrap());
        for _ in 0..2 {assert_eq!(NoPhysicalResources::command(ClientCommand::Begin {name:"request".into(),session:Some("session".into())}).unwrap(),json!(0));}
        assert!(NoPhysicalResources::command(ClientCommand::Call {request:json!({"method":"allocate"})}).is_err());
        assert!(NoPhysicalResources::command(ClientCommand::PreloadSubscribers {name:"request".into(),session:"session".into(),model:"m".into(),revision:"r".into(),local_endpoint:"".into(),subscribers:json!({}),enable_preload:true}).is_err());
        assert!(NoPhysicalResources::command(ClientCommand::InterruptGenerationCapacityWaits {name:"request".into(),session:None,generation:1}).is_err());
        assert!(NoPhysicalResources::command(ClientCommand::Begin {name:"".into(),session:None}).is_err());
    }
    #[test]
    fn empty_cleanup_is_local_and_never_accepts_cuda_fence_claims() {
        assert!(NoPhysicalCleanup::command(CleanupCommand::Prepare {name:"r".into(),session:None,cancel:true}).is_ok());
        assert!(NoPhysicalCleanup::command(CleanupCommand::Finish {name:"r".into(),session:None,cancel:true,streams:Default::default()}).is_ok());
        assert!(NoPhysicalCleanup::command(CleanupCommand::Release {name:"r".into(),session:None,streams:[(0,0)].into()}).is_err());
        assert!(NoPhysicalResources::command(ClientCommand::Load {dp_size:0}).is_err());
        assert_eq!(NoPhysicalResources::command(ClientCommand::Load {dp_size:2}).unwrap()["dp"],json!({"0":{"pools":{}},"1":{"pools":{}}}));
    }
}

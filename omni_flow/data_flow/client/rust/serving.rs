//! Serving epoch admission borrows the original MM request/operation ledger.
use super::RpcClient;
use crate::{types::Result,global_param::transfers::{ServingDeclaration,ServingBorrow,ServingParticipant}};
use serde_json::{json,Value};
impl RpcClient {
    pub async fn submit_serving_computation_async(&self,request:u64,operation:u64,serving_request:u64,epoch:u64,phases:u32)->Result<Value> {
        let owner=self.owner()?;
        self.call_async(json!({"method":"transfer","request":{"operation":"submit_serving_computation","owner":owner,"request":request,"operation_id":operation,"plan":{"binding":{"serving_owner":owner,"serving_request":serving_request,"epoch":epoch},"phases":phases}}})).await
    }
    pub async fn finish_serving_computation_async(&self,request:u64,operation:u64,cancel:bool)->Result<()> {
        let owner=self.owner()?;
        if cancel {self.cancel_serving_computation_async(request,operation).await?;}
        let cancelled=match super::operations::wait_async(self,owner,request,operation).await {
            Ok(_) => false,
            Err(crate::types::DataFlowError::Cancelled) => true,
            Err(error)=>return Err(error),
        };
        self.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
            "owner":owner,"request":request,"operations":[operation]}})).await?;
        if cancelled && !cancel {return Err(crate::types::DataFlowError::Cancelled);}
        Ok(())
    }
    pub async fn cancel_serving_computation_async(&self,request:u64,operation:u64)->Result<Value> {
        self.call_async(json!({"method":"transfer","request":{"operation":"cancel_serving_computation","owner":self.owner()?,"request":request,"operation_id":operation}})).await
    }
    pub async fn serving_computation_phase_async(&self,owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,participant:u32,phase:u32,complete:bool,unknown:Option<String>)->Result<Value> {
        self.call_async(json!({"method":"transfer","request":{"operation":"serving_computation_phase","worker":self.owner()?,"owner":owner,"request":request,"operation_id":operation,"participant":participant,"phase":phase,"complete":complete,"unknown":unknown}})).await
    }

    pub async fn register_serving_async(&self,request:u64,declaration:ServingDeclaration)->Result<Value> {
        self.call_async(json!({"method":"transfer","request":{"operation":"register_serving","owner":self.owner()?,"request":request,"declaration":declaration}})).await
    }
    pub async fn admit_serving_operation_async(&self,request:u64,operation:u64,serving_request:u64,epoch:u64)->Result<Value> {
        self.admit_owned_serving_operation_async(self.owner()?,request,operation,serving_request,epoch).await
    }
    /// Imported native leases retain their original request/controller owner.
    pub(crate) async fn admit_owned_serving_operation_async(&self,owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,serving_request:u64,epoch:u64)->Result<Value> {
        let binding=ServingBorrow {serving_owner:owner,serving_request,epoch};
        self.call_async(json!({"method":"transfer","request":{"operation":"admit_serving_operation","owner":owner,"request":request,"operation_id":operation,"binding":binding}})).await
    }
    pub async fn wait_serving_drained_async(&self,request:u64,epoch:u64,update_operation:u64)->Result<Value> {
        self.call_async(json!({"method":"transfer","request":{"operation":"wait_serving_drained","owner":self.owner()?,"request":request,"epoch":epoch,"update_operation":update_operation}})).await
    }
    pub async fn bind_serving_participants_async(&self,request:u64,workers:Vec<ServingParticipant>)->Result<Value> {
        self.call_async(json!({"method":"transfer","request":{"operation":"bind_serving_participants","owner":self.owner()?,"request":request,"workers":workers}})).await
    }
    pub async fn abort_unsubmitted_serving_operation_async(&self,request:u64,operation:u64,serving_request:u64,epoch:u64)->Result<Value> {
        self.abort_owned_unsubmitted_serving_operation_async(self.owner()?,request,operation,serving_request,epoch).await
    }
    pub(crate) async fn abort_owned_unsubmitted_serving_operation_async(&self,owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,serving_request:u64,epoch:u64)->Result<Value> {
        let binding=ServingBorrow {serving_owner:owner,serving_request,epoch};
        self.call_async(json!({"method":"transfer","request":{"operation":"abort_unsubmitted_serving_operation","owner":owner,"request":request,"operation_id":operation,"binding":binding}})).await
    }
    pub async fn serving_status_async(&self,request:u64)->Result<Value> {
        self.call_async(json!({"method":"transfer","request":{"operation":"serving_status","owner":self.owner()?,"request":request}})).await
    }
    pub async fn begin_serving_drain_async(&self,request:u64,epoch:u64,update_operation:u64)->Result<Value> {
        self.call_async(json!({"method":"transfer","request":{"operation":"begin_serving_drain","owner":self.owner()?,"request":request,"epoch":epoch,"update_operation":update_operation}})).await
    }
    pub async fn abort_serving_drain_async(&self,request:u64,epoch:u64,update_operation:u64)->Result<Value> {
        self.call_async(json!({"method":"transfer","request":{"operation":"abort_serving_drain","owner":self.owner()?,"request":request,"epoch":epoch,"update_operation":update_operation}})).await
    }
}

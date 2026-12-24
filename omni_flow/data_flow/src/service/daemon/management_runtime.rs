//! Startup rendezvous only. Request forwarding/allocation shares a frozen
//! native admission fence, never a repeated Redis/topology validation.
use super::*;
use crate::global_param::metadata::redis::ManagementPhase;
impl ServiceRuntime {
    pub(super) fn bind_management_allocation(&self,owner:crate::lifecycle::OwnerToken,request:u64,pools:&[String])->Result<()> {
        if let Some(fence)=self.registry.management_admission(pools)? {
            self.transfers.request_scopes(&[(owner,request)])?.remove(0).bind_admission(fence)?;
        }
        Ok(())
    }
    pub(super) async fn freeze_management_deployment(&self,id:&str)->Result<Value> {
        let (members,proof,phase)=self.registry.management_startup(id)?;
        let layouts=self.registry.management_layouts(id)?;
        if phase==ManagementPhase::Active {return self.registry.management_deployment(id);}
        let status=self.metadata.management_barrier(id,&members,&layouts,Some((&self.config.endpoint,self.epoch,&proof))).await?;
        self.registry.management_set_phase(id,&status)?;
        let mut result=self.registry.management_deployment(id)?;
        result["registered_machines"]=json!(status.registered_members);
        Ok(result)
    }
}

//! Admission of dependent native work with replay checked before source lookup.
use super::*;
impl PhysicalTransfers {
    pub(crate) fn submit_preparation_completion(&self,owner:OwnerToken,request:u64,
        receipt:u64,seal:u64,complete:u64,
        build:impl FnOnce()->Result<[Arc<dyn NativeRequestOperation>;2]>) ->Result<Vec<OperationReport>> {
        if receipt==0 || seal==0 || complete==0 || receipt==seal || receipt==complete || seal==complete {
            return Err(DataFlowError::Invalid("preparation completion operation identities".into()));
        }
        let identity=json!({"receipt":receipt,"seal":seal,"complete":complete});
        self.submit_request_work(owner,request,"preparation_completion",vec![(seal,identity.clone()),(complete,identity)],move |operations| {
            if operations.len()!=2 {return Err(DataFlowError::Invalid("partial preparation completion replay".into()));}
            build()?.into_iter().map(|work| {
                if work.scope().owner()!=owner || work.scope().request()!=request || work.active_bytes()!=0 {
                    return Err(DataFlowError::Stale("preparation completion scope".into()));
                }
                Ok(Pending {after:work.dependencies(),bytes:0,waiting_for:None,frontier:vec![],
                    plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {operation:work}))})
            }).collect()
        })
    }
}

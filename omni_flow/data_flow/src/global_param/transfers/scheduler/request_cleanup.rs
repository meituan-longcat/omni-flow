//! Mandatory cleanup is original request work, selected only after physical IO.
use super::*;
use crate::lifecycle::RequestScope;
use std::{future::Future,pin::Pin};

/// In-process native resource retirement. Never exported across a cdylib ABI.
pub trait RequestCleanup:Send+Sync {
    fn scope(&self)->&Arc<RequestScope>;
    fn identity(&self)->Result<serde_json::Value>;
    fn close(&self)->Pin<Box<dyn Future<Output=Result<()>>+Send+'_>>;
}
impl PhysicalTransfers {
    pub fn submit_request_cleanup(&self,owner:OwnerToken,request:u64,operation:u64,
        cleanup:Arc<dyn RequestCleanup>)->Result<Vec<OperationReport>> {
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        if !Arc::ptr_eq(&scope,cleanup.scope()) {return Err(DataFlowError::Stale("cleanup request authority".into()));}
        self.submit_request_work(owner,request,"resource_cleanup",vec![(operation,cleanup.identity()?)],move |_| {
            Ok(vec![Pending {plan:WorkPlan::Cleanup(cleanup),bytes:0,waiting_for:None,after:vec![],frontier:vec![]}])
        })
    }
}
pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,pending)=wave.pop().unwrap();
    let WorkPlan::Cleanup(cleanup)=&pending.plan else {unreachable!()};
    // Cleanup cannot be cancelled. Admission was fenced at registration, and
    // readiness observes every earlier/later request job's physical completion.
    shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication();
    let result=omni_native_runtime::task::catch_unwind(cleanup.close()).await
        .unwrap_or_else(|_|Err(DataFlowError::Quarantined("request cleanup unwound".into())));
    let (event,outcome)=match result {
        Ok(())=>(Event::CommitConfirmed,Outcome::ResourcesReleased),
        Err(error)=>(Event::CompletionUnknown,Outcome::from_error(error)),
    };
    vec![(id,pending,event,Some(outcome))]
}


//! Request admission, copy submission and family cleanup share original ownership.
use super::*;
use crate::service::transfers::RequestCopy;
use crate::global_param::transfers::RequestChildRelease;

impl ServiceRuntime {
    /// The selected master dispatches using the original target writer's grant.
    /// A transport error is uncertainty, never permission to release its slots.
    pub(super) async fn dispatch_request_copy(self:&Arc<Self>,provider:String,
        request:crate::service::remote::AuthorizedRequestCopy)->Result<Value> {
        if request.grant.master_endpoint!=self.config.endpoint || request.grant.master_epoch!=self.epoch {
            return Err(DataFlowError::Invalid("copy dispatch requires the original master incarnation".into()));
        }
        if request.operation_id==0 {return Err(DataFlowError::Invalid("copy operation identity".into()));}
        if provider==self.config.endpoint {
            return self.authorized_request_copy(request).await;
        }
        self.copy_client.as_ref().ok_or_else(||DataFlowError::Invalid("remote copy dispatch is not configured".into()))?
            .dispatch(provider,request).await
    }

    pub(super) fn validate_copy_master(&self,owner:crate::lifecycle::OwnerToken,request:u64,
        allocation:u64,writer:u64,endpoint:&str,epoch:u64)->Result<()> {
        let pools=self.transfers.request_copy_pools(owner,request,allocation,writer,self.global_refs.clone())?;
        if self.registry.management_copy_master(&pools)?.is_some_and(|master|master.0!=endpoint || master.1!=epoch) {
            return Err(DataFlowError::Invalid("copy delegate differs from registered management master".into()));
        }
        Ok(())
    }

    pub(super) async fn authorized_request_copy(self:&Arc<Self>,request:crate::service::remote::AuthorizedRequestCopy)->Result<Value> {
        use crate::service::remote::RequestCopyAction;
        let grant=request.grant;
        match request.action {
            RequestCopyAction::Submit {copy}=>{
                let (allocation,writer)=match &copy {
                    RequestCopy::Published(plan)=>(plan.allocation_operation,plan.writer_operation),
                    RequestCopy::Frozen(plan)=>(plan.allocation_operation,plan.writer_operation),
                };
                if allocation!=grant.allocation_operation || writer!=grant.writer_operation {
                    return Err(DataFlowError::Invalid("copy plan exceeds delegated writer".into()));
                }
                self.transfers.validate_request_copy_grant(&grant)?;
                *self.foreground_quiet_until.lock()=Instant::now()+crate::global_param::limits::TIER_RPC_ACTIVITY_QUIET_WINDOW;
                self.copy_into_request(grant.owner,grant.request,request.operation_id,copy)
            },
            RequestCopyAction::Observe {wait_ms}=>{
                self.transfers.authorize_copy_operation(&grant,request.operation_id,false)?;
                let runtime=self.clone();
                // Remote handlers run on the native task executor. Attach the
                // timer/observation to the shared IO reactor, as the local
                // observation listener does; never block a task or add a worker.
                omni_native_runtime::io::observe(async move {
                    let reports=runtime.observe_operations(grant.owner,grant.request,vec![request.operation_id],Some(wait_ms),true).await?;
                    omni_native_runtime::task::submit_cpu(move ||serde_json::to_value(reports))
                        .map_err(|_|DataFlowError::Stopping)?.await.ok_or(DataFlowError::Stopping)?
                        .map_err(DataFlowError::Protocol)
                },None).await?.ok_or(DataFlowError::Stopping)?
            },
            RequestCopyAction::Cancel=>{
                self.transfers.authorize_copy_operation(&grant,request.operation_id,true)?;
                // This is a cancellation submission, never a physical fence.
                Ok(json!({"cancel_requested":true}))
            },
        }
    }
    pub(super) fn copy_into_request(&self,owner:crate::lifecycle::OwnerToken,request:u64,
        operation_id:u64,copy:RequestCopy)->Result<Value> {
        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
        match copy {
            RequestCopy::Frozen(plan)=> {
                if plan.sources.is_empty() || plan.sources.len()>256 || plan.targets.is_empty() || plan.targets.len()>65536 {
                    return Err(DataFlowError::Invalid("frozen landing sources/targets bound".into()));
                }
                let slots=plan.targets.iter().map(|target|target.slot.clone()).collect::<Vec<_>>();
                let rows=self.transfers.describe_request_landing_targets(owner,request,plan.allocation_operation,
                    plan.writer_operation,&slots,self.global_refs.clone())?;
                let mut targets=Vec::with_capacity(rows.len());let mut edges=0usize;
                for (target,row) in plan.targets.into_iter().zip(rows) {
                    let registered=self.registry.frozen_component(&target.binding,&row)?;
                    if target.sources.is_empty() || target.sources.len()>256 {return Err(DataFlowError::Invalid("frozen target source bound".into()));}
                    for index in &target.sources {
                        edges+=1;if edges>65536 {return Err(DataFlowError::Invalid("frozen landing edge bound".into()));}
                        let selector=plan.sources.get(index.source).ok_or_else(||DataFlowError::Invalid("frozen source index".into()))?;
                        let source_range=selector.ranges.get(index.range).ok_or_else(||DataFlowError::Invalid("frozen source range".into()))?;
                        let source=selector.components.as_ref().filter(|components|components.len()==selector.ranges.len())
                            .and_then(|components|components.get(index.range)).ok_or_else(||DataFlowError::Invalid("frozen landing registered component coverage absent".into()))?;
                        if source_range.canonical_position!=row.canonical_position {
                            return Err(DataFlowError::Invalid("frozen landing original sequence positions differ".into()));
                        }
                        if let Some(identity)=&row.immutable_identity {
                            if source_range.immutable_identity.as_ref()!=Some(identity) || source_range.canonical_position.is_none() {
                                return Err(DataFlowError::Invalid("frozen landing readonly content/position differs".into()));
                            }
                        }
                        if registered.parameter!=source.parameter || registered.revision!=source.revision
                            || registered.schema!=source.schema || registered.component!=source.component {
                            return Err(DataFlowError::Invalid("frozen landing source/target registered semantics differ".into()));
                        }
                    }
                    targets.push(crate::global_param::transfers::FrozenLandingTarget {slot:target.slot,sources:target.sources,layout:registered.layout});
                }
                let plan=crate::global_param::transfers::FrozenLandingPlan {allocation_operation:plan.allocation_operation,
                    writer_operation:plan.writer_operation,sources:plan.sources,targets};
                let materializer=self.materializer.as_ref().ok_or_else(||DataFlowError::Invalid("frozen landing requires native materializer".into()))?;
                Ok(json!({"operations":self.transfers.submit_frozen_request_landing(owner,request,operation_id,plan,self.global_refs.clone(),materializer.clone())?}))
            },
            RequestCopy::Published(plan)=> {
                let copies=plan.copies.into_iter().map(|copy|self.registry.landing_copy(copy)).collect::<Result<Vec<_>>>()?;
                let plan=crate::global_param::transfers::LandingPlan {allocation_operation:plan.allocation_operation,
                    writer_operation:plan.writer_operation,copies};
                let materializer=self.materializer.as_ref().ok_or_else(||DataFlowError::Invalid("request landing requires the configured native materializer".into()))?;
                Ok(json!({"operations":self.transfers.submit_request_landing(owner,request,operation_id,plan,self.global_refs.clone(),materializer.clone())?}))
            },
        }
    }

    pub(super) fn end_native_request(&self,owner:crate::lifecycle::OwnerToken,request:u64,
        release:bool,child:Option<RequestChildRelease>)->Result<Value> {
        let released=if release {self.transfers.release_request_checked(owner,request,child)?}
            else {self.transfers.cancel_request(owner,request)?;false};
        Ok(if release {json!({"released":released})} else {json!({"cancelled":true})})
    }
}

/// One existing owner guard serves owner teardown and request-reference cleanup.
pub(super) struct OwnerResources {
    pub(super) _scopes:(Box<dyn Send+Sync>,Box<dyn Send+Sync>,Box<dyn Send+Sync>),
    pub(super) tmp:std::sync::Arc<crate::tmp_param::TmpParams>,
    pub(super) global:std::sync::Arc<crate::global_param::request_refs::GlobalRequestRefs>,
    pub(super) owner:crate::lifecycle::OwnerToken,
}
impl crate::global_param::transfers::OwnerResources for OwnerResources {
    fn release_request(&self,request:u64)->Result<()> {
        let tmp=self.tmp.release_request(self.owner,request).map(|_|());
        let global=self.global.release_request(self.owner,request);
        tmp.and(global)
    }
}

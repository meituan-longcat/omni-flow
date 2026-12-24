//! Target-side authenticated preload admission against immutable registrations.
//! This module is nested under runtime to share its real lifecycle authority.
use super::*;
use crate::global_param::transfers::PreloadBinding;
use crate::service::remote::{PreloadRequest,PreloadAdmission,RemoteConnectionPermit};
use std::net::TcpStream;

impl ServiceRuntime {
    pub(super) fn preload_bindings(&self,target:&crate::global_param::transfers::PreloadTarget)->Result<Vec<PreloadBinding>> {
        target.validate()?;
        if target.endpoint!=self.config.endpoint {return Err(DataFlowError::Invalid("preload target is not this provider".into()));}
        let mut bindings=Vec::new();
        for parameter in &target.parameters {
            let models=self.registry.models(parameter,&target.revision);
            if models.is_empty() {return Err(DataFlowError::Capacity("preload target model is not registered yet".into()));}
            for model in &models {
                model.resource.layout_coverage.as_ref().ok_or_else(||DataFlowError::Invalid("preload model coverage absent".into()))?;
                // TP may span MMs. This receiver prepares its locally
                // registered rank coverage; source exact-cover matching
                // and the shared publication barrier fence readiness.
                for component in &model.components {
                    let pool=self.registry.pool(&component.pool)?;
                    bindings.push(PreloadBinding {fallback:None,parameter:model.resource.parameter.clone(),revision:model.resource.revision.clone(),schema:model.resource.schema.clone(),
                        component:component.component.clone(),bytes:pool.config.page_bytes,target:self.replica(&component.pool,&model.resource.layout)?,
                        page_stripe:component.page_stripe});
                }
            }
        }
        if target.placement==crate::global_param::transfers::PreloadPlacement::BelowL1 {
            let file=self.config.preload_feedback_tier==crate::service::config::PreloadFeedbackTier::L3;
            let tiers=self.tiers.lock();
            let mut filtered=Vec::with_capacity(bindings.len());
            for mut binding in bindings {
                let already=!self.replicas.is_primary_l1_location(&binding.target.location)
                    && matches!((&binding.target.location.storage,file),(StorageMedium::Host {..},false)|(StorageMedium::File {..},true));
                if !already {
                    let Some(feedback_target)=tiers.as_ref().and_then(|t|t.preload_feedback_with_store(&binding.target,&binding.component,file,&self.replicas)) else {
                        continue;
                    };
                    binding.target=feedback_target;
                }
                binding.fallback=None;
                binding.bytes=self.replicas.pool_usage(&binding.target.location)?.page_bytes;
                filtered.push(binding);
            }
            drop(tiers);
            if filtered.is_empty() {
                return Err(DataFlowError::NotFound("configured feedback preload tier is not registered".into()));
            }
            bindings=filtered;
        } else {
            let tiers=self.tiers.lock();
            for binding in &mut bindings {
                binding.fallback=tiers.as_ref().and_then(|t|t.preload_fallback_with_store(&binding.target,&binding.component,&self.replicas));
            }
        }
        let mut seen=std::collections::HashSet::new();
        bindings.retain(|b|seen.insert((b.parameter.clone(),b.revision.clone(),b.schema.clone(),b.component.clone(),b.target.clone())));
        Ok(bindings)
    }
    pub(super) fn install_preload_batch(&self,owner:crate::lifecycle::OwnerToken,request:u64,operation:u64,session:String,
        target:crate::global_param::transfers::PreloadTarget,members:Vec<crate::global_param::transfers::PreloadSourceAssignment>)->Result<Value> {
        if !self.healthy() {return Err(DataFlowError::Metadata("preload target heartbeat unconfirmed".into()));}
        if session.is_empty() || session.len()>256 {return Err(DataFlowError::Invalid("preload session identity".into()));}
        let config=self.config.remote.as_ref().ok_or_else(||DataFlowError::Invalid("preload remote disabled".into()))?;
        if config.preload_max_metadata_bytes==0 {return Err(DataFlowError::Invalid("preload ingress disabled".into()));}
        let materializer=self.materializer.clone().ok_or_else(||DataFlowError::Invalid("preload materializer disabled".into()))?;
        let bindings=self.preload_bindings(&target)?;
        let reports=self.transfers.install_preload_batch_receiver(owner,request,operation,bindings,self.metadata.clone(),materializer,members,
            self.config.sessions.max_retained_pages,config.preload_max_metadata_bytes,Box::new(||{}),Some(session),Duration::from_millis(config.preload_collection_timeout_ms),Some(target))?;
        Ok(json!({"operations":reports,"receiver":PreloadAdmission {owner,request,operation}}))
    }
    pub(super) async fn serve_preload(self:&Arc<Self>,request:&PreloadRequest,channel:TcpStream,
        permit:Arc<RemoteConnectionPermit>)->Result<PreloadAdmission> {
        let _admission=self.admission.read().await;
        if self.stopping() {return Err(DataFlowError::Stopping);}
        if !self.healthy() {return Err(DataFlowError::Metadata("preload target heartbeat unconfirmed".into()));}
        let config=self.config.remote.as_ref().ok_or_else(||DataFlowError::Invalid("preload remote disabled".into()))?;
        let budget=config.preload_max_metadata_bytes;
        if budget==0 {return Err(DataFlowError::Invalid("preload ingress disabled".into()));}
        let materializer=self.materializer.clone().ok_or_else(||DataFlowError::Invalid("preload materializer disabled".into()))?;
        if let Some(batch)=&request.preload.batch {
            self.transfers.attach_preload_batch_source_owned(batch.receiver.owner,batch.receiver.request,batch.receiver.operation,
                &batch.member,channel,Some(&request.preload.session),Some(&request.preload.target),Box::new(move||{let _=&permit;}))?;
            return Ok(batch.receiver.clone());
        }
        if let Some(install)=&request.preload.install {install.validate()?;}
        let bindings=self.preload_bindings(&request.preload.target)?;
        let owner=self.open_owner()?;
        let runtime=Arc::downgrade(self);
        let close=Box::new(move||{
            // Keep the listener's actual connection permit until this job
            // is drained/dropped, including a quarantined native outcome.
            let _=&permit;
            if let Some(runtime)=runtime.upgrade() {let _=runtime.close_owner(owner);}
        });
        let result=if let Some(install)=&request.preload.install {
            self.transfers.install_preload_batch_receiver(owner,1,1,bindings,self.metadata.clone(),materializer,
                install.members.clone(),self.config.sessions.max_retained_pages,budget,close,
                Some(request.preload.session.clone()),Duration::from_millis(config.preload_collection_timeout_ms),
                Some(request.preload.target.clone())).and_then(|reports| {
                self.transfers.attach_preload_batch_source_owned(owner,1,1,&install.member,channel,
                    Some(&request.preload.session),Some(&request.preload.target),Box::new(||{}))?;
                Ok(reports)
            })
        } else {
            self.transfers.submit_preload_receiver_session_timeout(owner,1,1,bindings,self.metadata.clone(),materializer,channel,
                self.config.sessions.max_retained_pages,budget,close,Some(request.preload.session.clone()),
                Duration::from_millis(config.preload_collection_timeout_ms))
        };
        match result {Ok(_)=>Ok(PreloadAdmission {owner,request:1,operation:1}),Err(error)=>{let _=self.close_owner(owner);Err(error)}}
    }
}

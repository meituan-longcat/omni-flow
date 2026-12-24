use super::*;
impl ServiceRuntime {
    /// Startup only: derive physical/logical pools from complete coverage. This does
    /// not allocate slots, publish pages, or authorize a copy.
    pub(super) async fn register_management_pools(&self,owner:crate::lifecycle::OwnerToken,request:u64,
        deployment:crate::service::models::ModelDeploymentDeclaration)->Result<Value> {
        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
        let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);scope.check()?;
        let compiled=deployment.compile()?;
        self.registry.check_management_backing(&compiled.id)?;
        let pools=compiled.registration_pools_with_device_kind(&self.config.endpoint,self.epoch,self.config.device_kind)?;
        // Registration already owns budgets, replay and retirement. Partial
        // physical setup stays tracked and retryable; it never activates IO.
        for batch in pools.chunks(64) {
            self.registry.register(&self.config,scope.clone(),vec![],batch.to_vec(),vec![],
                |_|async {Ok(())},|pool,location| {
                    scope.check()?;
                    use crate::service::registry::PoolOwnership;
                    let is_primary_l1 = !matches!(pool.load_scope, Some(crate::memory::PoolLoadScope::Shared))
                        && !matches!(pool.ownership, PoolOwnership::Member { .. });
                    match &pool.ownership {
                        PoolOwnership::MasterRemote {binding,..}=>{
                            self.transport.register_remote_slots(location.clone(),pool.config.slots,pool.config.page_bytes,binding.clone())?;
                            if pool.config.reserved_prefix_slots!=0 {self.transport.reserve_pool_prefix(&location,pool.config.reserved_prefix_slots)?;}
                            if is_primary_l1 { self.replicas.register_primary_l1_location(&location); }
                            Ok(())
                        },
                        PoolOwnership::MasterLocal {binding}=>{
                            self.transport.register_master_backing(location.clone(),pool.config.slots,pool.config.page_bytes,pool.physical_config(),binding.clone())?;
                            if pool.config.reserved_prefix_slots!=0 {self.transport.reserve_pool_prefix(&location,pool.config.reserved_prefix_slots)?;}
                            if is_primary_l1 { self.replicas.register_primary_l1_location(&location); }
                            Ok(())
                        },
                        PoolOwnership::Member {binding}=>self.transport.register_copy_backing(location,pool.config.slots,pool.config.page_bytes,
                            pool.physical_config(),binding.clone()),
                        PoolOwnership::Local=>Err(DataFlowError::Invalid("management startup requires declared ownership".into())),
                    }
                }).await?;
        }
        self.registry.bind_management_pools(&scope,&pools,|locations| {
            scope.check()?;
            self.transport.bind_aligned_group(locations)?;
            self.metadata.register_aligned_pool_group(locations);
            Ok(())
        })?;
        let id=compiled.id.clone();
        let registration=self.registry.register_management_startup(scope,compiled,deployment.master_endpoint,&pools)?;
        Ok(json!({"deployment_id":id,"pools":pools,"registration":registration}))
    }
    pub(super) async fn retire_registration(self:&Arc<Self>,owner:crate::lifecycle::OwnerToken,request:u64)->Result<Value> {
        let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);
        let plan=self.registry.begin_retirement(&scope)?;
        let locations=plan.pools.iter().map(|p|self.registry.registered_location(p)).collect::<Vec<_>>();
        // The existing tier monitor is the only scheduling authority. Remove
        // future routes, then require original jobs to reach actual completion.
        {let tiers=self.tiers.lock();
        if let Some(tiers)=tiers.as_ref() {tiers.remove_pools(&locations);}}
        // Tear down any PeerSessions holding allocations on the retiring pools
        // (and notify remote peers) so role conversion / pool retirement is never
        // blocked behind 60s+ idle PeerSession TTLs.
        if !locations.is_empty() {
            self.teardown_peer_sessions_for_locations(&locations, "pool registration retired").await?;
        }
        if !locations.is_empty() {
            if let Some(blockers)=self.transfers.pool_retirement_blockers(&locations) {
                return Err(DataFlowError::Busy(format!("registration retirement awaits original scheduler drain: {blockers}")));
            }
        }
        // Exact Redis withdrawals precede physical reclamation. Unknown or
        // active readers or unfinished IO retain the registration budget.
        self.replicas.retire_pool_replicas(&locations).await?;
        self.replicas.unregister_primary_l1_locations(&locations);
        let _=self.replicas.reap_publications().await;
        // Flush queued relaxed directory withdrawals to Redis before confirming
        // pool retirement so peers never observe retired descriptors.
        while self.metadata.sync_directory_updates().await? {}
        for (pool,location) in plan.pools.iter().zip(&locations) {
            self.transport.retire_pool(location)?;
            self.registry.retired_pool(pool);
        }
        self.capacity.retire_registration(&plan.capacity_groups);
        self.registry.finish_retirement(&scope,&plan);
        Ok(json!({"retired":true,"released_pools":locations.len()}))
    }
    pub(super) async fn reconcile_model_registrations(self:&Arc<Self>,spec:crate::service::models::ModelReconcileSpec)->Result<Value> {
        let reconciled=self.registry.begin_incompatible_model_retirement(&spec)?;
        let plan=reconciled.plan;
        if plan.pools.is_empty() && plan.resources.is_empty() {
            return Ok(json!({
                "retired_pools":0,
                "kept_compatible":reconciled.kept_compatible,
                "active_incompatible_pools":reconciled.active_incompatible_pools,
            }));
        }
        let locations=plan.pools.iter().map(|p|self.registry.registered_location(p)).collect::<Vec<_>>();
        {
            let tiers=self.tiers.lock();
            if let Some(tiers)=tiers.as_ref() {tiers.remove_pools(&locations);}
        }
        if !locations.is_empty() {
            if let Err(err)=self.teardown_peer_sessions_for_locations(&locations,"incompatible model registration retired").await {
                self.registry.abort_orphan_retirement(&plan);
                return Err(err);
            }
        }
        if !locations.is_empty() {
            if let Some(blockers)=self.transfers.pool_retirement_blockers(&locations) {
                self.registry.abort_orphan_retirement(&plan);
                return Err(DataFlowError::Busy(format!("incompatible model retirement awaits original scheduler drain: {blockers}")));
            }
        }
        self.replicas.retire_pool_replicas(&locations).await?;
        self.replicas.unregister_primary_l1_locations(&locations);
        let _=self.replicas.reap_publications().await;
        while self.metadata.sync_directory_updates().await? {}
        for (pool,location) in plan.pools.iter().zip(&locations) {
            self.transport.retire_pool(location)?;
            self.registry.retired_pool(pool);
        }
        self.capacity.retire_registration(&plan.capacity_groups);
        let pruned_deployments=self.registry.finish_orphan_retirement(&plan);
        for deployment_id in pruned_deployments {
            self.metadata.retire_management_deployment(&deployment_id,&self.config.endpoint,self.epoch).await?;
        }
        Ok(json!({
            "retired_pools":locations.len(),
            "kept_compatible":reconciled.kept_compatible,
            "active_incompatible_pools":reconciled.active_incompatible_pools,
        }))
    }
}

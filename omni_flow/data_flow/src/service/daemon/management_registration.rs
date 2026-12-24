//! Immutable placement registrations borrow original resource registration scopes.
//! Local completeness is not distributed activation or allocation permission.
use super::*;
use crate::service::models::{ModelDeploymentDeclaration,ModelManagementGroup,ModelRegistrationDeclaration,CompiledManagementDeployment,CompiledManagementGroup,SharedLayoutRegistration};
use crate::lifecycle::{RequestScope,ManagementMember};
use std::{collections::BTreeMap,sync::Arc};
use serde_json::{json,Value};

use crate::global_param::metadata::redis::{ManagementPhase,ManagementStatus};

pub(super) struct Deployment {
    master_endpoint:String,groups:Vec<CompiledManagementGroup>,
    shared_layouts:Vec<SharedLayoutRegistration>,
    layouts:Arc<BTreeMap<String,String>>,
    members:Vec<ManagementMember>,local_groups:Vec<String>,proof:Option<String>,
    phase:ManagementPhase,fence:Arc<crate::lifecycle::AdmissionFence>,
}
pub(super) struct Registration {
    deployment_id:String,
    group:Arc<ModelManagementGroup>,
    claims:BTreeMap<Vec<String>,Vec<Arc<RequestScope>>>,
}
impl Registration {
    pub(super) fn has_local_backing(&self,endpoint:&str,existing:&std::collections::HashSet<String>)->bool {
        self.group.machines.iter().filter(|node|node.endpoint==endpoint).flat_map(|node|&node.members)
            .flat_map(backing_pools).any(|pool|existing.contains(&pool))
    }
    pub(super) fn has_local_components(&self,endpoint:&str,existing:&std::collections::HashSet<String>)->bool {
        self.group.machines.iter().filter(|node|node.endpoint==endpoint).flat_map(|node|&node.members)
            .flat_map(|member|member.components.iter().map(|c|&c.pool)).any(|pool|existing.contains(pool))
    }
}
fn pools(member:&ModelRegistrationDeclaration)->Vec<String> {
    let mut result=member.components.iter().map(|component|component.pool.clone()).collect::<Vec<_>>();
    result.sort();result
}
fn backing_pools(member:&ModelRegistrationDeclaration)->impl Iterator<Item=String> + '_ {
    member.components.iter().chain(member.cold_tiers.iter().flat_map(|tier|&tier.components))
        .map(|component|component.pool.clone())
}
impl Registry {
    pub fn register_management_member(&self,scope:Arc<RequestScope>,member:ModelRegistrationDeclaration,
        declaration:ModelDeploymentDeclaration)->Result<Value> {
        scope.check()?;
        if member.mm_endpoint!=self.endpoint || member.mm_epoch!=self.epoch {
            return Err(invalid("management member differs from local MM incarnation"));
        }
        let compiled=declaration.compile()?;
        // Local model owners may register independent DP domains on distinct
        // MMs. Each complete slot domain must still have a single physical MM;
        // cross-MM domains require the explicit managed-backing protocol.
        if compiled.groups.iter().any(|group|group.placement.machines.len()!=1) {
            return Err(invalid("management member registration requires one MM per DP domain"));
        }
        let registered=compiled.groups.iter().find(|registered|registered.placement.machines.iter().any(|node|
            node.endpoint==self.endpoint && node.members.contains(&member)))
            .ok_or_else(||invalid("management declaration omits original local member"))?;
        let group_id=registered.id.clone();
        let key=pools(&member);
        let mut state=self.state.lock();
        if state.management.get(&group_id).is_some_and(|entry|entry.deployment_id!=compiled.id) {
            return Err(invalid("management subgroup cannot change its entire deployment membership"));
        }
        // Reattaching a compute owner keeps the immutable placement.
        // Original backing checks below require its own registered pool usage;
        // an expired compute registration must not retire surviving MM pools.
        // Ownership and backing are checked by the destination, never inferred
        // from another node's self-reported declaration or socket pathname.
        state.retirement.validate_workspace_member(&scope,&key)?;
        // Freeze only original sealed manifests. Otherwise startup could publish
        // a GPU-only catalog and subsequently acquire undeclared cold tiers.
        let manifest=state.models.get(&key)
            .ok_or_else(||invalid("management registration requires sealed model membership"))?;
        if manifest.components!=member.components || manifest.data_parallel_rank!=member.data_parallel_rank
            || manifest.pipeline!=member.pipeline || manifest.replica!=member.replica
            || manifest.local_rank()?!=member.coverage.rank
            || manifest.resource.layout_coverage.as_ref().and_then(|coverage|
                coverage.declarations.iter().find(|declaration|declaration.rank==member.coverage.rank))!=Some(&member.coverage) {
            return Err(invalid("management declaration differs from sealed model membership"));
        }
        if manifest.cold_tiers!=member.cold_tiers.iter().map(|tier|tier.policy()).collect::<Vec<_>>() {
            return Err(invalid("cold backing differs from sealed policy"));
        }
        for tier in &member.cold_tiers {for c in &tier.components {
            let pool=&state.pools.get(&c.pool).filter(|entry|entry.ready && !entry.busy
                && !state.retirement.pools.contains(&c.pool))
                .ok_or_else(||invalid("shared cold backing is unavailable"))?.value;
            if pool.domain!=PoolDomain::Global || pool.config.storage!=tier.storage
                || pool.config.slots!=c.slots || pool.aligned_group!=c.slot_group
                || pool.load_scope!=Some(crate::memory::PoolLoadScope::Shared)
                || c.layout.compile(super::super::models::layout_limits()).map_err(|e|invalid(&e.to_string()))?.bytes()!=pool.config.page_bytes as u64 {
                return Err(invalid("cold declaration differs from local backing"));
            }
        }}
        for component in &member.components {
            if state.retirement.pools.contains(&component.pool) {return Err(DataFlowError::Busy("management pool retiring".into()));}
            let pool=&state.pools.get(&component.pool).filter(|entry|entry.ready && !entry.busy)
                .ok_or_else(||invalid("management backing is not registered"))?.value;
            let device=match pool.config.storage {PoolStorage::Device {ordinal,..}=>Some(ordinal),_=>None};
            let tensor=&component.layout.tensor;
            if pool.domain!=PoolDomain::Global || pool.config.slots!=component.slots
                || pool.aligned_group!=component.slot_group || device!=component.device
                || pool.load_scope!=member.data_parallel_rank.map(|index|crate::memory::PoolLoadScope::DataParallel {index})
                || pool.config.reserved_prefix_slots as u64!=tensor.dummy_prefix_rows/tensor.page_size
                || component.layout.compile(super::super::models::layout_limits()).map_err(|error|invalid(&error.to_string()))?.bytes()!=pool.config.page_bytes as u64 {
                return Err(invalid("management declaration differs from local backing"));
            }
        }
        self.install_management_registration(&mut state,compiled,declaration.master_endpoint,group_id,BTreeMap::from([(key,scope)]))
    }
    /// The complete managed registration owns all local backing plus the master's
    /// remote logical pools. Reuse the original registry scope and startup table.
    pub(in crate::service) fn register_management_startup(&self,scope:Arc<RequestScope>,
        compiled:CompiledManagementDeployment,master_endpoint:String,expected:&[RegisteredPool])->Result<Value> {
        let group=compiled.groups.iter().find(|group|group.placement.machines.iter().any(|node|node.endpoint==self.endpoint))
            .ok_or_else(||invalid("management MM absent from roster"))?;
        let node=group.placement.machines.iter().find(|node|node.endpoint==self.endpoint).unwrap();
        if node.epoch!=self.epoch {return Err(invalid("management MM incarnation differs"));}
        let group_id=group.id.clone();
        let claims=node.members.iter().map(|member|(pools(member),scope.clone())).collect();
        let mut state=self.state.lock();
        let keys=expected.iter().map(RegisteredPool::key).collect::<Vec<_>>();
        state.retirement.validate_workspace_member(&scope,&keys)?;
        if expected.is_empty() {return Err(invalid("management startup has no backing"));}
        for pool in expected {
            let key=pool.key();
            if state.retirement.pools.contains(&key) || state.pools.get(&key).is_none_or(|entry|
                !entry.ready || entry.busy || entry.value!=*pool) {
                return Err(DataFlowError::Busy("management startup backing is unavailable".into()));
            }
            if let Some(group)=&pool.aligned_group {
                if state.groups.get(group).is_none_or(|entry|!entry.ready || entry.busy || !entry.value.contains(&key)) {
                    return Err(DataFlowError::Busy("management startup slot group is not bound".into()));
                }
            }
        }
        self.install_management_registration(&mut state,compiled,master_endpoint,group_id,claims)
    }
    fn install_management_registration(&self,state:&mut State,compiled:CompiledManagementDeployment,
        master_endpoint:String,group_id:String,claims:BTreeMap<Vec<String>,Arc<RequestScope>>)->Result<Value> {
        if state.deployments.get(&compiled.id).is_some_and(|entry|entry.fence.offline()) {
            return Err(DataFlowError::Stale("management backing was retired; restart the MM before reusing this deployment".into()));
        }
        let deployment_id=compiled.id;let groups=compiled.groups;
        let layouts=compiled.layouts;let shared_layouts=compiled.shared_layouts;
        let group=groups.iter().find(|registered|registered.id==group_id).expect("validated local group").placement.clone();
        if state.management.get(&group_id).is_some_and(|entry|entry.deployment_id!=deployment_id) {
            return Err(invalid("management subgroup cannot change its entire deployment membership"));
        }
        let mut members=BTreeMap::new();let mut local_groups=Vec::new();
        for registered in &groups {
            for node in &registered.placement.machines {
                members.insert(node.endpoint.clone(),ManagementMember {endpoint:node.endpoint.clone(),epoch:node.epoch,master_endpoint:registered.placement.master_endpoint.clone()});
                if node.endpoint==self.endpoint {local_groups.push(registered.id.clone());}
            }
        }
        local_groups.sort();
        let local_pools=group.machines.iter().find(|node|node.endpoint==self.endpoint).unwrap()
            .members.iter().flat_map(backing_pools).collect::<std::collections::BTreeSet<_>>();
        for (old_id,old) in &state.management {
            if old_id==&group_id {continue;}
            if old.group.machines.iter().filter(|node|node.endpoint==self.endpoint).flat_map(|node|&node.members)
                .flat_map(backing_pools).any(|pool|local_pools.contains(&pool) && state.pools.contains_key(&pool)) {
                return Err(invalid("registered management membership is immutable until backing retirement"));
            }
        }
        // Closing a registration invalidates its readiness, not its physical
        // placement. Keep membership immutable until actual backing retirement.
        let dead=state.management.iter().filter(|(_,entry)|entry.group.machines.iter()
            .filter(|node|node.endpoint==self.endpoint).flat_map(|node|&node.members).flat_map(backing_pools)
            .all(|pool|!state.pools.contains_key(&pool))).map(|(id,_)|id.clone()).collect::<Vec<_>>();
        for id in dead {
            state.management.remove(&id);
            state.management_pools.retain(|_,group|group!=&id);
        }
        if !state.management.contains_key(&group_id) && state.management.len()>=4096 {
            return Err(DataFlowError::Exhausted("management registrations".into()));
        }
        if !state.deployments.contains_key(&deployment_id) && state.deployments.len()>=4096 {
            return Err(DataFlowError::Exhausted("management deployment incarnations".into()));
        }
        let deployment=state.deployments.entry(deployment_id.clone()).or_insert_with(||Deployment {
            master_endpoint,groups,shared_layouts,layouts,
            members:members.into_values().collect(),local_groups,proof:None,phase:ManagementPhase::Collecting,
            fence:Arc::new(crate::lifecycle::AdmissionFence::new(deployment_id.clone())),
        });
        let group=deployment.groups.iter().find(|registered|registered.id==group_id)
            .expect("validated deployment contains the registering group").placement.clone();
        for pool in &local_pools {state.management_pools.insert(pool.clone(),group_id.clone());}
        // Shared backing can have several original registration users (e.g.
        // independent numerical runtimes). Retain every live claim rather than
        // replacing its owner. Pool retirement remains the registry's authority.
        let registration=state.management.entry(group_id.clone())
            .or_insert_with(||Registration {deployment_id,group,claims:BTreeMap::new()});
        for (key,scope) in claims {
            let owners=registration.claims.entry(key.clone()).or_default();
            owners.retain(|previous|state.retirement.validate_workspace_member(previous,&key).is_ok());
            if !owners.iter().any(|previous|Arc::ptr_eq(previous,&scope)) {owners.push(scope);}
        }
        self.management_registration_locked(state,&group_id)
    }
    /// Once backing joins a management placement, only its declared master
    /// may receive new copy authority. Generic ungrouped resources remain
    /// explicitly delegated by their owner; this is not a schema fallback.
    pub fn management_copy_master(&self,pools:&[String])->Result<Option<(String,u64)>> {
        if pools.is_empty() {return Err(invalid("empty management copy coverage"));}
        let state=self.state.lock();let mut selected=None;
        for pool in pools {
            let Some(group)=state.management_pools.get(pool) else {
                if selected.is_some() {return Err(invalid("copy writer mixes managed and ungrouped pools"));}
                continue;
            };
            if selected.as_ref().is_some_and(|previous|previous!=group) {return Err(invalid("copy writer crosses management groups"));}
            selected=Some(group.clone());
        }
        let Some(id)=selected else {return Ok(None);};
        if pools.iter().any(|pool|state.management_pools.get(pool)!=Some(&id)) {return Err(invalid("copy writer crosses management groups"));}
        let entry=&state.management[&id];
        let deployment=&state.deployments[&entry.deployment_id];
        Self::require_frozen(deployment)?;
        let master=entry.group.machines.iter().find(|node|node.endpoint==entry.group.master_endpoint).unwrap();
        Ok(Some((master.endpoint.clone(),master.epoch)))
    }
    /// Startup physical mapping is distinct from request slot allocation.
    /// Managed backing is mapped only by its original registration scope; the
    /// mapping still uses the common native import and physical retirement fence.
    pub fn mapping_location(&self,scope:&RequestScope,name:&str)->Result<crate::memory::Location> {
        let state=self.state.lock();
        if state.retirement.pools.contains(name) {return Err(DataFlowError::Busy("pool retiring".into()));}
        let entry=state.pools.get(name).filter(|entry|entry.ready && !entry.busy)
            .ok_or_else(||DataFlowError::NotFound("registered pool".into()))?;
        let pool=&entry.value;
        if let Some(binding)=pool.ownership.binding() {
            if pool.ownership.is_remote() {return Err(invalid("remote logical pool has no local mapping"));}
            state.retirement.validate_workspace_member(scope,&[name.to_owned()])?;
            let deployment=state.deployments.get(&binding.deployment_id)
                .ok_or_else(||DataFlowError::Busy("management backing startup is incomplete".into()))?;
            Self::require_live_backing(deployment)?;
        }
        Ok(self.registered_location(pool))
    }
    fn require_live_backing(deployment:&Deployment)->Result<()> {
        if deployment.fence.offline() {return Err(DataFlowError::Stale("management backing was retired".into()));}
        Ok(())
    }
    pub(in crate::service) fn check_management_backing(&self,id:&str)->Result<()> {
        if let Some(deployment)=self.state.lock().deployments.get(id) {Self::require_live_backing(deployment)?;}
        Ok(())
    }
    /// Explicit physical retirement closes the original execution fence. Merely
    /// releasing a compute registration retains backing and never calls this.
    pub(super) fn retire_management_backing(state:&State,pools:&[RegisteredPool]) {
        for pool in pools {
            let deployment=if let Some(binding)=pool.ownership.binding() {Some(binding.deployment_id.as_str())}
                else {state.management_pools.get(&pool.config.name)
                    .and_then(|group|state.management.get(group)).map(|entry|entry.deployment_id.as_str())};
            if let Some(entry)=deployment.and_then(|id|state.deployments.get(id)) {entry.fence.close();}
        }
    }
    pub(super) fn prune_retired_deployments(&self,state:&mut State,existing_local:&std::collections::HashSet<String>)->Vec<String> {
        let offline_deployments:std::collections::HashSet<String>=state
            .deployments
            .iter()
            .filter(|(_,entry)|entry.fence.offline())
            .map(|(id,_)|id.clone())
            .collect();
        if !offline_deployments.is_empty() {
            state.management.retain(|_,group| {
                !offline_deployments.contains(&group.deployment_id)
                    || group.has_local_components(&self.endpoint,existing_local)
            });
            let live_groups:std::collections::HashSet<String>=state.management.keys().cloned().collect();
            state
                .management_pools
                .retain(|pool,group|existing_local.contains(pool) && live_groups.contains(group));
        }
        let active_deployments:std::collections::HashSet<String>=state
            .management
            .values()
            .map(|entry|entry.deployment_id.clone())
            .collect();
        let mut pruned:Vec<String>=state
            .deployments
            .iter()
            .filter(|(id,entry)|entry.fence.offline() && !active_deployments.contains(*id))
            .map(|(id,_)|id.clone())
            .collect();
        pruned.sort();
        state
            .deployments
            .retain(|id,entry|!entry.fence.offline() || active_deployments.contains(id));
        pruned
    }
    fn require_frozen(deployment:&Deployment)->Result<()> {
        Self::require_live_backing(deployment)?;
        match deployment.phase {
            ManagementPhase::Active=>Ok(()),
            _=>Err(DataFlowError::Busy("entire management deployment startup is incomplete".into())),
        }
    }
    pub fn management_admission(&self,pools:&[String])->Result<Option<Arc<crate::lifecycle::AdmissionFence>>> {
        let state=self.state.lock();let mut selected=None;
        for pool in pools {
            let Some(group)=state.management_pools.get(pool) else {continue;};
            let entry=&state.management[group];let deployment=&state.deployments[&entry.deployment_id];
            Self::require_frozen(deployment)?;

            if selected.as_ref().is_some_and(|fence|!Arc::ptr_eq(fence,&deployment.fence)) {return Err(invalid("request crosses management deployments"));}
            selected=Some(deployment.fence.clone());
        }
        Ok(selected)
    }
    pub fn management_startup(&self,id:&str)->Result<(Vec<ManagementMember>,String,ManagementPhase)> {
        self.management_startup_locked(&mut self.state.lock(),id)
    }
    fn management_startup_locked(&self,state:&mut State,id:&str)->Result<(Vec<ManagementMember>,String,ManagementPhase)> {
        let deployment=state.deployments.get(id).ok_or_else(||DataFlowError::NotFound("management deployment".into()))?;
        Self::require_live_backing(deployment)?;
        let proof=if deployment.phase==ManagementPhase::Active {deployment.proof.clone().ok_or_else(||invalid("active deployment lacks startup proof"))?}else{
            let mut receipts=Vec::new();
            for group in &deployment.local_groups {
                let receipt=self.management_registration_locked(&state,group)?;
                if receipt["local_complete"]!=true {return Err(DataFlowError::Busy("management awaits local registrations".into()));}
                receipts.push(receipt["registered_members"].clone());
            }
            blake3::hash(&serde_json::to_vec(&receipts)?).to_hex().to_string()
        };
        let deployment=state.deployments.get_mut(id).unwrap();
        if deployment.proof.as_ref().is_some_and(|previous|previous!=&proof) {return Err(invalid("startup registration lifetime changed"));}
        deployment.proof=Some(proof.clone());
        Ok((deployment.members.clone(),proof,deployment.phase))
    }
    pub fn management_set_phase(&self,id:&str,status:&ManagementStatus)->Result<()> {
        let mut state=self.state.lock();
        // Recheck original registration after metadata IO under the same lock
        // that accepts readiness: retirement cannot slip between these steps.
        self.management_startup_locked(&mut state,id)?;
        let entry=state.deployments.get_mut(id).expect("validated startup deployment");
        // This is a one-time backing readiness barrier, not compute liveness.
        if entry.phase!=ManagementPhase::Active {entry.phase=status.phase;}
        Ok(())
    }
    pub fn management_fence(&self,id:&str)->Result<Arc<crate::lifecycle::AdmissionFence>> {
        let state=self.state.lock();let deployment=state.deployments.get(id)
            .ok_or_else(||DataFlowError::NotFound("management deployment".into()))?;
        Self::require_frozen(deployment)?;Ok(deployment.fence.clone())
    }
    pub fn management_deployment(&self,id:&str)->Result<Value> {
        let state=self.state.lock();let deployment=state.deployments.get(id)
            .ok_or_else(||DataFlowError::NotFound("management deployment".into()))?;
        Self::require_live_backing(deployment)?;
        Ok(json!({"deployment_id":id,"phase":deployment.phase,"expected_machines":deployment.members.len(),
            "master_endpoint":deployment.master_endpoint,
            "dp_groups":deployment.groups.iter().map(|registered| {let group=&registered.placement;json!({"group_id":registered.id,"dp_ids":group.data_parallel_ranks,
                "slot_master_endpoint":group.master_endpoint,"layouts":registered.layouts,
                "shared_layouts":deployment.shared_layouts.iter().filter(|layout|layout.group_id==registered.id).collect::<Vec<_>>(),"machines":group.machines,"machine_refs":group.machines.iter().map(|node|&node.endpoint).collect::<Vec<_>>()})}).collect::<Vec<_>>(),
            "members":deployment.members.iter().map(|member|json!({"endpoint":member.endpoint,"epoch":member.epoch,
                "slot_master_endpoint":member.master_endpoint,"master":member.endpoint==deployment.master_endpoint})).collect::<Vec<_>>()}))
    }
    /// Startup catalog, derived from the same validated complete deployment.
    /// Meta stores immutable descriptors; it does not gain allocation authority.
    pub fn management_layouts(&self,id:&str)->Result<Arc<BTreeMap<String,String>>> {
        self.state.lock().deployments.get(id).map(|deployment|deployment.layouts.clone())
            .ok_or_else(||DataFlowError::NotFound("management deployment".into()))
    }
    pub fn management_registration(&self,group_id:&str)->Result<Value> {
        self.management_registration_locked(&self.state.lock(),group_id)
    }
    fn management_registration_locked(&self,state:&State,group_id:&str)->Result<Value> {
        let registration=state.management.get(group_id).ok_or_else(||DataFlowError::NotFound("management registration".into()))?;
        let node=registration.group.machines.iter().find(|node|node.endpoint==self.endpoint).unwrap();
        let mut registered=Vec::new();
        for member in &node.members {
            let key=pools(member);
            if let Some(scope)=registration.claims.get(&key).and_then(|owners|owners.iter()
                .find(|scope|state.retirement.validate_workspace_member(scope,&key).is_ok())) {
                if backing_pools(member).all(|pool|!state.retirement.pools.contains(&pool)
                    && state.pools.get(&pool).is_some_and(|entry|entry.ready && !entry.busy)) {
                    registered.push(json!({"pools":key,"owner":scope.owner(),"request":scope.request()}));
                }
            }
        }
        let deployment=&state.deployments[&registration.deployment_id];
        Self::require_live_backing(deployment)?;
        let layouts=&deployment.groups.iter().find(|group|group.id==group_id).expect("registered group").layouts;
        let master=registration.group.machines.iter().find(|node|node.endpoint==registration.group.master_endpoint).unwrap();
        Ok(json!({"deployment_phase":state.deployments[&registration.deployment_id].phase,"deployment_id":registration.deployment_id,"group_id":group_id,"endpoint":self.endpoint,"epoch":self.epoch,
            "master_endpoint":master.endpoint,"master_epoch":master.epoch,
            "local_complete":registered.len()==node.members.len(),"registered_members":registered,
            "data_parallel_ranks":registration.group.data_parallel_ranks,"layouts":layouts,
            "shared_layouts":deployment.shared_layouts.iter().filter(|layout|layout.group_id==group_id).collect::<Vec<_>>(),
            "machine_count":registration.group.machines.len(),"expected_members":node.members.len()}))
    }
}

#[cfg(test)]
mod retirement_tests {
    use super::*;
    fn scope(id:u64)->Arc<RequestScope> {
        Arc::new(RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id},1,
            Arc::new(std::sync::atomic::AtomicBool::new(false))))
    }
    #[test]
    fn only_last_backing_user_retirement_closes_original_deployment_fence() {
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.pools.retain(|pool|matches!(pool.storage,PoolStorage::Host));
        config.registration=Some(RegistrationLimits {max_resources:64,max_pools:64,max_slots:1_048_576,max_device_bytes:0,max_file_bytes:0});
        let registry=Registry::new(&config,1);
        let first=scope(1);let second=scope(2);
        let pool=RegisteredPool {ownership:PoolOwnership::MasterRemote {
            endpoint:"member".into(),epoch:2,binding:crate::memory::CopyBackingBinding {
                deployment_id:"deployment".into(),group_id:"group".into(),layout_id:"layout".into(),
                master_endpoint:config.endpoint.clone(),master_epoch:1,
            }},load_scope:None,domain:PoolDomain::Global,aligned_group:None,
            config:PoolConfig {name:"remote-backing".into(),slots:2,page_bytes:8,reserved_prefix_slots:0,storage:PoolStorage::Host}};
        for owner in [&first,&second] {
            omni_native_runtime::task::block_on(registry.register(&config,owner.clone(),vec![],vec![pool.clone()],vec![],
                |_|async {Ok(())},|_,_|Ok(()))).unwrap();
        }
        let fence=Arc::new(crate::lifecycle::AdmissionFence::new("deployment".into()));
        registry.state.lock().deployments.insert("deployment".into(),Deployment {
            master_endpoint:config.endpoint.clone(),groups:vec![],shared_layouts:vec![],layouts:Arc::new(BTreeMap::new()),
            members:vec![],local_groups:vec![],proof:Some("proof".into()),phase:ManagementPhase::Active,fence:fence.clone(),
        });
        let request=scope(3);request.bind_admission(fence.clone()).unwrap();
        let first_plan=registry.begin_retirement(&first).unwrap();
        assert!(first_plan.pools.is_empty());assert!(request.check().is_ok());
        registry.finish_retirement(&first,&first_plan);
        assert!(registry.management_startup("deployment").is_ok());
        let final_plan=registry.begin_retirement(&second).unwrap();
        assert_eq!(final_plan.pools.len(),1);
        assert!(fence.offline());assert!(request.check().is_err());
        assert!(registry.management_startup("deployment").is_err());
        assert!(registry.management_deployment("deployment").is_err());
        // A metadata completion racing retirement cannot reopen the old fence.
        assert!(registry.management_set_phase("deployment",&ManagementStatus {
            phase:ManagementPhase::Active,expected_members:0,registered_members:0,
        }).is_err());
        registry.retired_pool(&pool);registry.finish_retirement(&second,&final_plan);
        assert!(registry.check_management_backing("deployment").is_err());
    }
}

//! Explicit registration lifetime inside the existing registry. Closed scopes
//! stop being users; they never trigger backing removal on their own.
use super::*;
use crate::service::models;
use std::{collections::HashSet,sync::Arc};
type Key=(crate::lifecycle::OwnerToken,u64);
struct Use {scope:Arc<crate::lifecycle::RequestScope>,resources:HashSet<String>,pools:IndexSet<PoolKey>,capacity_groups:HashSet<String>,retiring:bool,done:bool}
pub(super) struct State {
    uses:HashMap<Key,Use>,pub(super) resources:HashSet<String>,pub(super) pools:IndexSet<PoolKey>,
    permanent_resources:HashSet<String>,permanent_pools:IndexSet<PoolKey>,
    pool_capacity_groups:HashMap<PoolKey,HashSet<String>>,
}
impl State {
    pub fn new(config:&ServiceConfig)->Self {Self {uses:HashMap::new(),resources:HashSet::new(),pools:IndexSet::new(),
        permanent_resources:config.resources.iter().map(|r|r.name.clone()).collect(),permanent_pools:config.pools.iter().map(|p|PoolKey::Local(p.name.clone())).collect(),
        pool_capacity_groups:HashMap::new()}}
    pub fn register(&mut self,scope:Arc<crate::lifecycle::RequestScope>,resources:impl Iterator<Item=String>,pools:impl Iterator<Item=PoolKey>,capacity_groups:Vec<String>)->Result<()> {
        // This only prunes registration users, never pools/configuration.
        self.uses.retain(|_,u|(!u.scope.released() && u.scope.check().is_ok()) || (u.retiring && !u.done));
        let entry=self.uses.entry((scope.owner(),scope.request())).or_insert(Use {scope,resources:HashSet::new(),pools:IndexSet::new(),capacity_groups:HashSet::new(),retiring:false,done:false});
        if entry.retiring {return Err(DataFlowError::Stale("registration already retired".into()));}
        let pool_list:Vec<PoolKey>=pools.collect();
        if !capacity_groups.is_empty() {
            for pool in &pool_list {
                self.pool_capacity_groups.entry(pool.clone()).or_default().extend(capacity_groups.iter().cloned());
            }
        }
        entry.resources.extend(resources);entry.pools.extend(pool_list);entry.capacity_groups.extend(capacity_groups);Ok(())
    }
    pub(super) fn validate_workspace_member<Q:std::hash::Hash+indexmap::Equivalent<PoolKey>>(&self,scope:&crate::lifecycle::RequestScope,pools:&[Q])->Result<()> {
        scope.check()?;
        if scope.released() {return Err(DataFlowError::Stale("registration scope released".into()));}
        let usage=self.uses.get(&(scope.owner(),scope.request()))
            .filter(|usage|!usage.retiring && pools.iter().all(|pool|usage.pools.contains(pool)))
            .ok_or_else(||DataFlowError::Invalid("workspace member must own its original model registration".into()))?;
        usage.scope.check()
    }
    fn used_pool<Q:std::hash::Hash+indexmap::Equivalent<PoolKey>+?Sized>(&self,name:&Q)->bool {self.permanent_pools.contains(name) || self.uses.values().any(|u|!u.retiring && !u.scope.released() && u.scope.check().is_ok() && u.pools.contains(name))}
    fn used_resource(&self,name:&str)->bool {self.permanent_resources.contains(name) || self.uses.values().any(|u|!u.retiring && !u.scope.released() && u.scope.check().is_ok() && u.resources.contains(name))}
}
pub(in crate::service) struct RetirementPlan {pub pools:Vec<RegisteredPool>,pub resources:Vec<ResourceConfig>,pub capacity_groups:Vec<String>}
pub(in crate::service) struct ReconcilePlan {
    pub plan:RetirementPlan,
    pub kept_compatible:usize,
    pub active_incompatible_pools:Vec<String>,
}

fn manifest_overlaps_spec(manifest:&models::ModelManifest,device_set:&HashSet<u32>,include_host:bool)->bool {
    manifest.components.iter().any(|component| match component.device {
        Some(ordinal)=>device_set.contains(&ordinal),
        None=>include_host,
    })
}

fn manifest_strictly_compatible(manifest:&models::ModelManifest,spec:&models::ModelReconcileSpec,device_set:&HashSet<u32>)->bool {
    if manifest.resource.parameter!=spec.parameter || manifest.resource.revision!=spec.revision {
        return false;
    }
    if manifest.rank!=spec.rank || manifest.data_parallel_rank!=spec.data_parallel_rank
        || manifest.pipeline!=spec.pipeline || manifest.replica!=spec.replica {
        return false;
    }
    if manifest.slot_domain!=spec.slot_domain || manifest.parallel_strategy!=spec.parallel_strategy {
        return false;
    }
    let Some(coverage)=manifest.resource.layout_coverage.as_ref() else {return false;};
    if coverage.declarations.is_empty() || coverage.declarations.iter().any(|decl|decl.tp_size!=spec.tp_size) {
        return false;
    }
    let mut saw_token_page=false;
    let mut saw_state_slot=false;
    for component in &manifest.components {
        let on_target=match component.device {
            Some(ordinal)=>device_set.contains(&ordinal),
            None=>spec.include_host,
        };
        if !on_target {
            continue;
        }
        let tensor=&component.layout.tensor;
        if tensor.page_size==0 || tensor.dummy_prefix_rows%tensor.page_size!=0 {
            return false;
        }
        let usable_slots=component.slots.saturating_sub((tensor.dummy_prefix_rows/tensor.page_size) as usize);
        if usable_slots==0 {
            return false;
        }
        if models::is_token_page_group(&component.resource_group) {
            saw_token_page=true;
            if tensor.page_size!=spec.page_size {
                return false;
            }
            if spec.max_token_slots.is_some_and(|limit|usable_slots>limit) {
                return false;
            }
            if spec.expected_token_slots.is_some_and(|expected|usable_slots!=expected) {
                return false;
            }
        } else if component.resource_group.kind==models::ResourceGroupKind::StateSlots {
            saw_state_slot=true;
            if spec.expected_state_slots.is_some_and(|expected|usable_slots!=expected) {
                return false;
            }
        }
    }
    if spec.has_state_slots.is_some_and(|expected|saw_state_slot!=expected) {
        return false;
    }
    saw_token_page
}

impl Registry {
    pub fn begin_retirement(&self,scope:&Arc<crate::lifecycle::RequestScope>)->Result<RetirementPlan> {
        scope.check()?;let mut state=self.state.lock();let key=(scope.owner(),scope.request());
        let Some(usage)=state.retirement.uses.get_mut(&key) else {return Ok(RetirementPlan {pools:vec![],resources:vec![],capacity_groups:vec![]});};
        usage.retiring=true;
        let (mut pools,resources,groups)=(usage.pools.clone(),usage.resources.clone(),usage.capacity_groups.clone());
        let shared=pools.iter().any(|p|state.retirement.used_pool(p));
        let capacity_groups=groups.into_iter().filter(|g|!shared && !state.retirement.uses.values().any(|u|!u.retiring && !u.scope.released() && u.scope.check().is_ok() && u.capacity_groups.contains(g))).collect();
        if state.groups.values().any(|group|group.busy && group.value.iter().any(|key|pools.contains(key))) {
            return Err(DataFlowError::Busy("slot group binding is still active".into()));
        }
        // A shared aligned group retires together, after its last user leaves.
        for group in state.groups.values() {if group.value.iter().any(|p|pools.contains(p)) {
            if group.value.iter().any(|p|state.retirement.used_pool(p)) {for pool in &group.value {pools.shift_remove(pool);}}
            else {pools.extend(group.value.iter().cloned());}
        }}
        pools.retain(|p|!state.retirement.used_pool(p));
        let pools=pools.into_iter().filter_map(|p|state.pools.get(&p).map(|e|e.value.clone())).collect::<Vec<_>>();
        let resources=resources.into_iter().filter(|r|!state.retirement.used_resource(r))
            .filter_map(|r|state.resources.get(&r).map(|e|e.value.clone())).collect::<Vec<_>>();
        if pools.iter().any(|p|state.pools[&p.key()].busy) || resources.iter().any(|r|state.resources[&r.name].busy) {
            return Err(DataFlowError::Busy("registration IO still active".into()));
        }
        Self::retire_management_backing(&state,&pools);
        state.retirement.pools.extend(pools.iter().map(RegisteredPool::key));
        state.retirement.resources.extend(resources.iter().map(|r|r.name.clone()));
        Ok(RetirementPlan {pools,resources,capacity_groups})
    }
    pub fn retired_pool(&self,pool:&RegisteredPool) {
        let mut state=self.state.lock();state.pools.swap_remove(&pool.key());
        state.retirement.pool_capacity_groups.remove(&pool.key());
        // Remote logical teardown must not erase a same-name local model.
        if pool.ownership.is_remote() {
            let existing=state.pools.keys().cloned().collect::<HashSet<_>>();
            state.groups.retain(|_,group|group.value.iter().any(|key|existing.contains(key)));
            return;
        }
        let name=&pool.config.name;
        state.model_pool_domains.remove(name);
        state.models.retain(|_,m|m.components.iter().all(|c|&c.pool!=name));
        let members=state.models.keys().cloned().collect::<HashSet<_>>();
        state.model_domains.retain(|key,_|members.contains(key));
        state.model_activations.retain(|key,_|members.contains(key));
        let existing=state.pools.keys().filter_map(|key|key.local_name().map(str::to_owned)).collect::<HashSet<_>>();
        state.management.retain(|_,group|group.has_local_backing(&self.endpoint,&existing));
        let groups=state.management.keys().cloned().collect::<HashSet<_>>();
        state.management_pools.retain(|pool,group|existing.contains(pool) && groups.contains(group));
        // Deployment fences remain immutable for this MM incarnation. Existing
        // requests can still hold them while their physical IO drains.
        let existing_keys=state.pools.keys().cloned().collect::<HashSet<_>>();
        state.groups.retain(|_,g|g.value.iter().any(|p|existing_keys.contains(p)));
    }
    pub fn finish_retirement(&self,scope:&Arc<crate::lifecycle::RequestScope>,plan:&RetirementPlan) {
        let mut state=self.state.lock();
        let mut completed=plan.pools.iter().map(RegisteredPool::key).collect::<HashSet<_>>();
        for resource in &plan.resources {state.resources.remove(&resource.name);state.retirement.resources.remove(&resource.name);state.models.retain(|_,m|m.resource.name!=resource.name);}
        let members=state.models.keys().cloned().collect::<HashSet<_>>();
        state.model_domains.retain(|key,_|members.contains(key));
        state.model_activations.retain(|key,_|members.contains(key));
        if let Some(usage)=state.retirement.uses.get_mut(&(scope.owner(),scope.request())) {completed.extend(usage.pools.drain(..));usage.done=true;usage.resources.clear();usage.capacity_groups.clear();}
        // Keep successfully removed names fenced through a partially failed
        // multi-pool retirement; only the complete retirement opens reuse.
        let existing=state.pools.keys().cloned().collect::<HashSet<_>>();state.retirement.pools.retain(|p|!completed.contains(p) || existing.contains(p));
    }
    /// Read-only fast-path inspection when no orphaned incompatible domains exist.
    /// Returns `None` if an orphaned incompatible domain is present and requires
    /// exclusive admission write lock for physical retirement.
    pub fn inspect_model_reconciliation(&self,spec:&models::ModelReconcileSpec)->Option<(usize,Vec<String>)> {
        if spec.devices.is_empty() && !spec.include_host {return Some((0,vec![]));}
        let device_set:HashSet<u32>=spec.devices.iter().copied().collect();
        let state=self.state.lock();
        let mut seen_domains:HashSet<usize>=HashSet::new();
        let mut kept_compatible=0usize;
        let mut active_incompatible_pools:Vec<String>=Vec::new();
        for (member_key,manifest) in &state.models {
            if !manifest_overlaps_spec(manifest,&device_set,spec.include_host) {continue;}
            let Some(domain)=state.model_domains.get(member_key) else {continue;};
            if !seen_domains.insert(domain.as_ptr() as usize) {continue;}
            let members:Vec<&models::ModelManifest>=domain.iter().filter_map(|k|state.models.get(k)).collect();
            if members.is_empty() {continue;}
            let same_param=members.iter().any(|m|m.resource.parameter==spec.parameter);
            if !same_param && !spec.retire_other_parameters {continue;}
            let any_retiring=members.iter().any(|m|
                state.retirement.resources.contains(&m.resource.name)
                || m.components.iter().any(|c|state.retirement.pools.contains(c.pool.as_str()))
            );
            let compatible=!any_retiring
                && same_param
                && members.iter().any(|m|manifest_overlaps_spec(m,&device_set,spec.include_host) && manifest_strictly_compatible(m,spec,&device_set));
            if compatible {
                kept_compatible+=1;
                continue;
            }
            let active=members.iter().flat_map(|m|m.components.iter())
                .any(|c|state.retirement.used_pool(c.pool.as_str()));
            if active {
                for m in &members {
                    for c in &m.components {
                        if !active_incompatible_pools.contains(&c.pool) {
                            active_incompatible_pools.push(c.pool.clone());
                        }
                    }
                }
                continue;
            }
            return None;
        }
        Some((kept_compatible,active_incompatible_pools))
    }
    /// Strictly reconcile existing sealed model registrations overlapping `spec.devices`:
    /// - Exact distributed + per-component parallel-strategy matches are retained for reuse.
    /// - Incompatible registrations still held by live owners (e.g. co-located single-node PD)
    ///   are preserved and reported in `active_incompatible_pools`.
    /// - Incompatible orphaned registrations (exited via role conversion or dead via crash)
    ///   are atomically collected into a `RetirementPlan` for immediate teardown.
    pub fn begin_incompatible_model_retirement(&self,spec:&models::ModelReconcileSpec)->Result<ReconcilePlan> {
        if spec.devices.is_empty() && !spec.include_host {
            return Ok(ReconcilePlan {
                plan:RetirementPlan {pools:vec![],resources:vec![],capacity_groups:vec![]},
                kept_compatible:0,
                active_incompatible_pools:vec![],
            });
        }
        let device_set:HashSet<u32>=spec.devices.iter().copied().collect();
        let mut state=self.state.lock();
        state.retirement.uses.retain(|_,u|(!u.scope.released() && u.scope.check().is_ok()) || (u.retiring && !u.done));
        let mut seen_domains:HashSet<usize>=HashSet::new();
        let mut kept_compatible=0usize;
        let mut active_incompatible_pools:Vec<String>=Vec::new();
        let mut candidate_pools:IndexSet<PoolKey>=IndexSet::new();
        let mut candidate_resources:HashSet<String>=HashSet::new();
        let mut candidate_capacity_groups:HashSet<String>=HashSet::new();
        for (member_key,manifest) in &state.models {
            if !manifest_overlaps_spec(manifest,&device_set,spec.include_host) {continue;}
            let Some(domain)=state.model_domains.get(member_key) else {continue;};
            if !seen_domains.insert(domain.as_ptr() as usize) {continue;}
            let members:Vec<&models::ModelManifest>=domain.iter().filter_map(|k|state.models.get(k)).collect();
            if members.is_empty() {continue;}
            let same_param=members.iter().any(|m|m.resource.parameter==spec.parameter);
            if !same_param && !spec.retire_other_parameters {continue;}
            let any_retiring=members.iter().any(|m|
                state.retirement.resources.contains(&m.resource.name)
                || m.components.iter().any(|c|state.retirement.pools.contains(c.pool.as_str()))
            );
            let compatible=!any_retiring
                && same_param
                && members.iter().any(|m|manifest_overlaps_spec(m,&device_set,spec.include_host) && manifest_strictly_compatible(m,spec,&device_set));
            if compatible {
                kept_compatible+=1;
                continue;
            }
            let active=members.iter().flat_map(|m|m.components.iter())
                .any(|c|state.retirement.used_pool(c.pool.as_str()));
            if active {
                for m in &members {
                    for c in &m.components {
                        if !active_incompatible_pools.contains(&c.pool) {
                            active_incompatible_pools.push(c.pool.clone());
                        }
                    }
                }
                continue;
            }
            if any_retiring {
                return Err(DataFlowError::Busy("incompatible model registration already retiring".into()));
            }
            for m in &members {
                candidate_resources.insert(m.resource.name.clone());
                for c in &m.components {
                    let pk=PoolKey::Local(c.pool.clone());
                    if let Some(groups)=state.retirement.pool_capacity_groups.get(&pk) {
                        candidate_capacity_groups.extend(groups.iter().cloned());
                    }
                    candidate_pools.insert(pk);
                }
                for tier in &m.cold_tiers {
                    for cold_pool in tier.targets.values() {
                        let pk=PoolKey::Local(cold_pool.clone());
                        if let Some(groups)=state.retirement.pool_capacity_groups.get(&pk) {
                            candidate_capacity_groups.extend(groups.iter().cloned());
                        }
                        candidate_pools.insert(pk);
                    }
                }
            }
        }
        if candidate_pools.is_empty() && candidate_resources.is_empty() {
            return Ok(ReconcilePlan {
                plan:RetirementPlan {pools:vec![],resources:vec![],capacity_groups:vec![]},
                kept_compatible,
                active_incompatible_pools,
            });
        }
        if state.groups.values().any(|group|group.busy && group.value.iter().any(|key|candidate_pools.contains(key))) {
            return Err(DataFlowError::Busy("slot group binding is still active".into()));
        }
        for group in state.groups.values() {
            if group.value.iter().any(|p|candidate_pools.contains(p)) {
                if group.value.iter().any(|p|state.retirement.used_pool(p)) {
                    for pool in &group.value {candidate_pools.shift_remove(pool);}
                } else {
                    candidate_pools.extend(group.value.iter().cloned());
                }
            }
        }
        candidate_pools.retain(|p|!state.retirement.used_pool(p));
        let surviving_resources:HashSet<String>=state
            .models
            .values()
            .filter(|m|m.components.iter().all(|c|!candidate_pools.contains(&PoolKey::Local(c.pool.clone()))))
            .map(|m|m.resource.name.clone())
            .collect();
        let pools:Vec<RegisteredPool>=candidate_pools.into_iter().filter_map(|p|state.pools.get(&p).map(|e|e.value.clone())).collect();
        let resources:Vec<ResourceConfig>=candidate_resources.into_iter()
            .filter(|r|!surviving_resources.contains(r) && !state.retirement.used_resource(r))
            .filter_map(|r|state.resources.get(&r).map(|e|e.value.clone())).collect();
        let capacity_groups:Vec<String>=candidate_capacity_groups.into_iter()
            .filter(|g|!state.retirement.uses.values().any(|u|!u.retiring && !u.scope.released() && u.scope.check().is_ok() && u.capacity_groups.contains(g)))
            .collect();
        if pools.iter().any(|p|state.pools[&p.key()].busy) || resources.iter().any(|r|state.resources[&r.name].busy) {
            return Err(DataFlowError::Busy("registration IO still active".into()));
        }
        Self::retire_management_backing(&state,&pools);
        state.retirement.pools.extend(pools.iter().map(RegisteredPool::key));
        state.retirement.resources.extend(resources.iter().map(|r|r.name.clone()));
        Ok(ReconcilePlan {
            plan:RetirementPlan {pools,resources,capacity_groups},
            kept_compatible,
            active_incompatible_pools,
        })
    }
    pub fn abort_orphan_retirement(&self,plan:&RetirementPlan) {
        let mut state=self.state.lock();
        for pool in &plan.pools {state.retirement.pools.shift_remove(&pool.key());}
        for resource in &plan.resources {state.retirement.resources.remove(&resource.name);}
    }
    pub fn finish_orphan_retirement(&self,plan:&RetirementPlan)->Vec<String> {
        let mut state=self.state.lock();
        let completed:HashSet<PoolKey>=plan.pools.iter().map(RegisteredPool::key).collect();
        for resource in &plan.resources {
            state.retirement.resources.remove(&resource.name);
            if !state.models.values().any(|m|m.resource.name==resource.name) {
                state.resources.remove(&resource.name);
            }
        }
        let members:HashSet<Vec<String>>=state.models.keys().cloned().collect();
        state.model_domains.retain(|key,_|members.contains(key));
        state.model_activations.retain(|key,_|members.contains(key));
        let existing:HashSet<PoolKey>=state.pools.keys().cloned().collect();
        state.retirement.pools.retain(|p|!completed.contains(p) || existing.contains(p));
        let existing_local:HashSet<String>=state
            .pools
            .keys()
            .filter_map(|key|key.local_name().map(str::to_owned))
            .collect();
        self.prune_retired_deployments(&mut state,&existing_local)
    }
}

#[cfg(test)]mod tests {
    use super::*;
    fn scope(id:u64)->Arc<crate::lifecycle::RequestScope> {Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id},1,Arc::new(std::sync::atomic::AtomicBool::new(false))))}
    fn fixture()->(ServiceConfig,Registry) {
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.pools.retain(|p|matches!(p.storage,PoolStorage::Host));
        config.max_host_bytes=1<<30;
        config.registration=Some(RegistrationLimits {max_resources:64,max_pools:config.pools.len()+2,max_slots:1_048_576,max_device_bytes:0,max_file_bytes:0});
        let registry=Registry::new(&config,1);(config,registry)
    }
    fn pool(name:&str)->RegisteredPool {RegisteredPool {ownership:PoolOwnership::Local,load_scope:None,config:PoolConfig {name:name.into(),slots:2,page_bytes:8,reserved_prefix_slots:0,storage:PoolStorage::Host},domain:PoolDomain::Global,aligned_group:None}}
    #[test]
    fn partial_teardown_keeps_failed_budget_and_blocks_old_name_until_its_full_retirement() {
        let (config,registry)=fixture();let owner=scope(1);
        omni_native_runtime::task::block_on(registry.register(&config,owner.clone(),vec![],vec![pool("x"),pool("y")],vec![],|_|async {Ok(())},|_,_|Ok(()))).unwrap();
        let plan=registry.begin_retirement(&owner).unwrap();assert_eq!(plan.pools.len(),2);
        let other=scope(2);
        assert!(omni_native_runtime::task::block_on(registry.register(&config,other.clone(),vec![],vec![pool("z")],vec![],|_|async {Ok(())},|_,_|Ok(()))).is_err(),"unconfirmed teardown keeps capacity charged");
        registry.retired_pool(&pool("x"));
        assert!(matches!(omni_native_runtime::task::block_on(registry.register(&config,other.clone(),vec![],vec![pool("x")],vec![],|_|async {Ok(())},|_,_|Ok(()))),Err(DataFlowError::Busy(_))));
        omni_native_runtime::task::block_on(registry.register(&config,other.clone(),vec![],vec![pool("z")],vec![],|_|async {Ok(())},|_,_|Ok(()))).unwrap();
        let unrelated=registry.begin_retirement(&other).unwrap();registry.retired_pool(&pool("z"));registry.finish_retirement(&other,&unrelated);
        assert!(matches!(registry.pool("x"),Err(DataFlowError::Busy(_))),"unrelated retirement cannot unblock a partial group");
        registry.retired_pool(&pool("y"));registry.finish_retirement(&owner,&plan);
        omni_native_runtime::task::block_on(registry.register(&config,scope(3),vec![],vec![pool("x"),pool("y")],vec![],|_|async {Ok(())},|_,_|Ok(()))).unwrap();
    }
    #[test]
    fn reconcile_keeps_strict_hybrid_match_retires_mismatched_orphan_and_protects_live_colocated() {
        use crate::service::models::*;
        use crate::core::layout::{Codec,DType,LayoutSpec,TensorSchema};
        use std::collections::BTreeMap;
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.pools.retain(|p|matches!(p.storage,PoolStorage::Host));
        config.max_host_bytes=1<<30;
        config.registration=Some(RegistrationLimits {max_resources:64,max_pools:config.pools.len()+16,max_slots:1_048_576,max_device_bytes:1<<30,max_file_bytes:0});
        let registry=Registry::new(&config,1);
        let layout=LayoutSpec {
            version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec!["0".into()]],
            tensor:TensorSchema {page_size:16,mid_shape:vec![1],post_shape:vec![2],dtype:DType::U8,dummy_prefix_rows:16,sliding_window:None},
            codec:Codec::L1Block {},
        };
        let page_bytes=layout.compile(layout_limits()).unwrap().bytes() as usize;
        let slot_domain=ModelSlotDomain(vec![ModelSlotMember {rank:0,mm_endpoint:config.endpoint.clone(),mm_epoch:1,device:Some(0)}]);
        let strategy_a=ModelParallelStrategy {
            tp_size:1,tp_rank:0,attn_tp_size:1,attn_tp_rank:0,attn_cp_size:1,attn_cp_rank:0,
            attn_dcp_size:1,attn_dcp_rank:0,pp_size:1,pp_rank:0,dp_size:1,dp_rank:0,
            component_domains:BTreeMap::from([
                ("full_attention".into(),ComponentParallelDomain {pp_stage:0,pp_size:1,head_tp_rank:0,head_tp_size:1,token_shard:ComponentTokenShard::Full,publish_owner:true}),
                ("linear_state".into(),ComponentParallelDomain {pp_stage:0,pp_size:1,head_tp_rank:0,head_tp_size:1,token_shard:ComponentTokenShard::Full,publish_owner:true}),
            ]),
        };
        let mut component_layouts=BTreeMap::new();
        component_layouts.insert("[\"kv\"]".into(),layout.clone());
        let coverage=ModelCoverage {declarations:vec![ModelDeclaration {
            rank:0,tp_size:1,parameter:"m:kv".into(),revision:"r1".into(),schema:"native-paged-v2".into(),
            family:"m:native-global".into(),layout:layout_id("m:native-global",&component_layouts).unwrap(),
            component_layouts:component_layouts.clone(),canonical_component_layouts:component_layouts.clone(),
        }]};
        let resource=ResourceConfig {
            name:"m:kv".into(),parameter:"m:kv".into(),revision:"r1".into(),schema:"native-paged-v2".into(),
            layout:coverage.declarations[0].layout.clone(),components:vec!["[\"kv\"]".into()],
            component_layouts:component_layouts.clone(),layout_coverage:Some(coverage.clone()),
        };
        let reg_pool=RegisteredPool {
            ownership:PoolOwnership::Local,load_scope:None,domain:PoolDomain::Global,aligned_group:Some("g0".into()),
            config:PoolConfig {name:"p0".into(),slots:8,page_bytes,reserved_prefix_slots:1,storage:PoolStorage::device(0,crate::memory::DeviceKind::Cuda)},
        };
        let owner1=scope(10);
        omni_native_runtime::task::block_on(registry.register(
            &config,owner1.clone(),vec![resource.clone()],vec![reg_pool.clone()],vec!["cap-g0".into()],
            |_|async {Ok(())},|_,_|Ok(()),
        )).unwrap();
        registry.bind_aligned("g0".into(),vec!["p0".into()],|_|Ok(())).unwrap();
        let component=ModelComponent {
            component:"[\"kv\"]".into(),pool:"p0".into(),device:Some(0),layout:layout.clone(),slots:8,
            slot_group:Some("g0".into()),resource_group:ModelResourceGroup {group_id:"full".into(),kind:ResourceGroupKind::TokenPages,same_slots:true},
            page_stripe:None,
        };
        let manifest=ModelManifest {
            slot_domain:Some(slot_domain.clone()),parallel_strategy:Some(strategy_a.clone()),
            data_parallel_rank:None,pipeline:None,replica:None,resource:resource.clone(),
            components:vec![component.clone()],rank:0,cold_tiers:vec![],
        };
        let decl=ModelRegistrationDeclaration {
            coverage:coverage.declarations[0].clone(),slot_domain:Some(slot_domain.clone()),
            parallel_strategy:Some(strategy_a.clone()),mm_socket:"/tmp/mm.sock".into(),
            mm_endpoint:config.endpoint.clone(),mm_epoch:1,data_parallel_rank:None,pipeline:None,replica:None,
            components:vec![component],cold_tiers:vec![],
        };
        registry.register_model(manifest,&[decl]).unwrap();

        // 1. Live owner + different strategy (co-located PD): preserved and flagged active_incompatible.
        let mut strategy_b=strategy_a.clone();
        strategy_b.component_domains.get_mut("linear_state").unwrap().head_tp_size=2;
        let spec_b=ModelReconcileSpec {
            parameter:"m:kv".into(),revision:"r1".into(),devices:vec![0],include_host:false,
            slot_domain:Some(slot_domain.clone()),data_parallel_rank:None,pipeline:None,replica:None,
            parallel_strategy:Some(strategy_b),tp_size:1,page_size:16,rank:0,retire_other_parameters:false,
            max_token_slots:None,expected_token_slots:None,has_state_slots:None,expected_state_slots:None,
        };
        let live_res=registry.begin_incompatible_model_retirement(&spec_b).unwrap();
        assert!(live_res.plan.pools.is_empty());
        assert_eq!(live_res.active_incompatible_pools,vec!["p0".to_string()]);

        // 2. Owner dies (crash or role conversion): exact same strategy keeps KV pool for reuse.
        owner1.cancel();
        let spec_a=ModelReconcileSpec {
            parameter:"m:kv".into(),revision:"r1".into(),devices:vec![0],include_host:false,
            slot_domain:Some(slot_domain),data_parallel_rank:None,pipeline:None,replica:None,
            parallel_strategy:Some(strategy_a),tp_size:1,page_size:16,rank:0,retire_other_parameters:false,
            max_token_slots:Some(7),expected_token_slots:Some(7),has_state_slots:Some(false),expected_state_slots:None,
        };
        let keep_res=registry.begin_incompatible_model_retirement(&spec_a).unwrap();
        assert!(keep_res.plan.pools.is_empty());
        assert_eq!(keep_res.kept_compatible,1);

        // 2b. Same strategy but tighter max_token_slots -> strictly incompatible!
        let mut spec_smaller=spec_a.clone();
        spec_smaller.max_token_slots=Some(4);
        spec_smaller.expected_token_slots=None;
        let shrink_res=registry.begin_incompatible_model_retirement(&spec_smaller).unwrap();
        assert_eq!(shrink_res.plan.pools.len(),1);
        registry.abort_orphan_retirement(&shrink_res.plan);

        // 3. Owner dead + linear_state parallel strategy differs -> strict mismatch retires p0 & cap-g0.
        let retire_res=registry.begin_incompatible_model_retirement(&spec_b).unwrap();
        assert_eq!(retire_res.plan.pools.len(),1);
        assert_eq!(retire_res.plan.pools[0].config.name,"p0");
        assert_eq!(retire_res.plan.capacity_groups,vec!["cap-g0".to_string()]);
        registry.retired_pool(&retire_res.plan.pools[0]);
        registry.finish_orphan_retirement(&retire_res.plan);
        assert!(registry.model_registrations("m:kv","r1").is_empty());
    }
    #[test]
    fn reconcile_preserves_sibling_device_model_and_allows_roundtrip_deployment_reregistration() {
        use crate::service::models::*;
        use crate::core::layout::{Codec,DType,LayoutSpec,TensorSchema};
        use std::collections::BTreeMap;
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.pools.retain(|p|matches!(p.storage,PoolStorage::Host));
        config.max_host_bytes=1<<30;
        config.registration=Some(RegistrationLimits {max_resources:64,max_pools:config.pools.len()+16,max_slots:1_048_576,max_device_bytes:1<<30,max_file_bytes:0});
        let registry=Registry::new(&config,1);
        let layout=LayoutSpec {
            version:2,sub_axes:vec![vec!["kv".into()]],slice_axes:vec![vec!["0".into()]],
            tensor:TensorSchema {page_size:16,mid_shape:vec![1],post_shape:vec![2],dtype:DType::U8,dummy_prefix_rows:16,sliding_window:None},
            codec:Codec::L1Block {},
        };
        let page_bytes=layout.compile(layout_limits()).unwrap().bytes() as usize;
        let strategy_tp1=ModelParallelStrategy {
            tp_size:1,tp_rank:0,attn_tp_size:1,attn_tp_rank:0,attn_cp_size:1,attn_cp_rank:0,
            attn_dcp_size:1,attn_dcp_rank:0,pp_size:1,pp_rank:0,dp_size:1,dp_rank:0,
            component_domains:BTreeMap::from([
                ("full_attention".into(),ComponentParallelDomain {pp_stage:0,pp_size:1,head_tp_rank:0,head_tp_size:1,token_shard:ComponentTokenShard::Full,publish_owner:true}),
            ]),
        };
        let mut component_layouts=BTreeMap::new();
        component_layouts.insert("[\"kv\"]".into(),layout.clone());
        let coverage=ModelCoverage {declarations:vec![ModelDeclaration {
            rank:0,tp_size:1,parameter:"m:kv".into(),revision:"r1".into(),schema:"native-paged-v2".into(),
            family:"m:native-global".into(),layout:layout_id("m:native-global",&component_layouts).unwrap(),
            component_layouts:component_layouts.clone(),canonical_component_layouts:component_layouts.clone(),
        }]};
        let resource=ResourceConfig {
            name:"m:kv".into(),parameter:"m:kv".into(),revision:"r1".into(),schema:"native-paged-v2".into(),
            layout:coverage.declarations[0].layout.clone(),components:vec!["[\"kv\"]".into()],
            component_layouts:component_layouts.clone(),layout_coverage:Some(coverage.clone()),
        };
        let register_tp1=|owner:Arc<crate::lifecycle::RequestScope>,dev:u32,pool_name:&str,group_name:&str| {
            let slot_domain=ModelSlotDomain(vec![ModelSlotMember {rank:0,mm_endpoint:config.endpoint.clone(),mm_epoch:1,device:Some(dev)}]);
            let reg_pool=RegisteredPool {
                ownership:PoolOwnership::Local,load_scope:None,domain:PoolDomain::Global,aligned_group:Some(group_name.into()),
                config:PoolConfig {name:pool_name.into(),slots:8,page_bytes,reserved_prefix_slots:1,storage:PoolStorage::device(dev,crate::memory::DeviceKind::Cuda)},
            };
            omni_native_runtime::task::block_on(registry.register(
                &config,owner.clone(),vec![resource.clone()],vec![reg_pool],vec![format!("cap-{group_name}")],
                |_|async {Ok(())},|_,_|Ok(()),
            )).unwrap();
            registry.bind_aligned(group_name.into(),vec![pool_name.into()],|_|Ok(())).unwrap();
            let component=ModelComponent {
                component:"[\"kv\"]".into(),pool:pool_name.into(),device:Some(dev),layout:layout.clone(),slots:8,
                slot_group:Some(group_name.into()),resource_group:ModelResourceGroup {group_id:"full".into(),kind:ResourceGroupKind::TokenPages,same_slots:true},
                page_stripe:None,
            };
            let manifest=ModelManifest {
                slot_domain:Some(slot_domain.clone()),parallel_strategy:Some(strategy_tp1.clone()),
                data_parallel_rank:None,pipeline:None,replica:None,resource:resource.clone(),
                components:vec![component.clone()],rank:0,cold_tiers:vec![],
            };
            let decl=ModelRegistrationDeclaration {
                coverage:coverage.declarations[0].clone(),slot_domain:Some(slot_domain),
                parallel_strategy:Some(strategy_tp1.clone()),mm_socket:"/tmp/mm.sock".into(),
                mm_endpoint:config.endpoint.clone(),mm_epoch:1,data_parallel_rank:None,pipeline:None,replica:None,
                components:vec![component],cold_tiers:vec![],
            };
            registry.register_model(manifest,&[decl.clone()]).unwrap();
            let deployment=ModelDeploymentDeclaration::from_local_members(vec![decl.clone()]).unwrap();
            registry.register_management_member(owner,decl,deployment).unwrap()
        };

        // Initial 2x TP=1 replicas on GPU 0 and GPU 1 sharing resource.name="m:kv".
        let owner_gpu0=scope(100);
        let owner_gpu1=scope(101);
        let reg0=register_tp1(owner_gpu0.clone(),0,"p-dev0","g-dev0");
        let _reg1=register_tp1(owner_gpu1.clone(),1,"p-dev1","g-dev1");
        let dep0_id=reg0["deployment_id"].as_str().unwrap().to_owned();
        assert!(registry.check_management_backing(&dep0_id).is_ok());
        owner_gpu0.release();
        owner_gpu1.release();

        // Conv #1 (2x TP=1 -> 1x TP=2): TP0 reconciles GPU 0 first; GPU 1's sibling
        // manifest and shared resource must survive so TP1 can retire GPU 1 cleanly.
        let mut strategy_tp2=strategy_tp1.clone();
        strategy_tp2.tp_size=2;
        let spec_gpu0=ModelReconcileSpec {
            parameter:"m:kv".into(),revision:"r1".into(),devices:vec![0],include_host:false,
            slot_domain:Some(ModelSlotDomain(vec![
                ModelSlotMember {rank:0,mm_endpoint:config.endpoint.clone(),mm_epoch:1,device:Some(0)},
                ModelSlotMember {rank:1,mm_endpoint:config.endpoint.clone(),mm_epoch:1,device:Some(1)},
            ])),
            data_parallel_rank:None,pipeline:None,replica:None,parallel_strategy:Some(strategy_tp2.clone()),
            tp_size:2,page_size:16,rank:0,retire_other_parameters:false,
            max_token_slots:None,expected_token_slots:None,has_state_slots:None,expected_state_slots:None,
        };
        let r0=registry.begin_incompatible_model_retirement(&spec_gpu0).unwrap();
        assert_eq!(r0.plan.pools.len(),1);
        assert_eq!(r0.plan.pools[0].config.name,"p-dev0");
        assert!(r0.plan.resources.is_empty(),"shared resource must remain while GPU 1 sibling still exists");
        registry.retired_pool(&r0.plan.pools[0]);
        registry.finish_orphan_retirement(&r0.plan);
        assert!(!registry.state.lock().deployments.contains_key(&dep0_id),"offline deployment must be pruned after orphan retirement completes");
        assert_eq!(registry.model_registrations("m:kv","r1").len(),1,"GPU 1 sibling manifest must still be tracked");

        let mut spec_gpu1=spec_gpu0.clone();
        spec_gpu1.devices=vec![1];
        spec_gpu1.rank=1;
        let r1=registry.begin_incompatible_model_retirement(&spec_gpu1).unwrap();
        assert_eq!(r1.plan.pools.len(),1);
        assert_eq!(r1.plan.pools[0].config.name,"p-dev1");
        assert_eq!(r1.plan.resources.len(),1,"final orphan retirement must reclaim shared resource");
        registry.retired_pool(&r1.plan.pools[0]);
        registry.finish_orphan_retirement(&r1.plan);
        assert!(registry.model_registrations("m:kv","r1").is_empty());

        // Conv #2 (1x TP=2 -> 2x TP=1 round-trip on the SAME MM epoch): re-registering
        // GPU 0 with the exact same deployment_id must succeed with a brand-new open fence.
        let owner_gpu0_round2=scope(102);
        let reg0_round2=register_tp1(owner_gpu0_round2,0,"p-dev0","g-dev0");
        assert_eq!(reg0_round2["deployment_id"].as_str().unwrap(),dep0_id);
        assert!(registry.check_management_backing(&dep0_id).is_ok());
    }
    #[test]
    fn ordinary_cancel_keeps_registered_backing_and_restart_replays_without_reallocation() {
        let (config,registry)=fixture();let first=scope(1);
        omni_native_runtime::task::block_on(registry.register(&config,first.clone(),vec![],vec![pool("model")],vec![],|_|async {Ok(())},|_,_|Ok(()))).unwrap();
        first.cancel();assert!(registry.pool("model").is_ok());
        omni_native_runtime::task::block_on(registry.register(&config,scope(2),vec![],vec![pool("model")],vec![],|_|async {panic!("resource replay")},|_,_|panic!("backing must be reused"))).unwrap();
    }
}

#[cfg(test)]mod node_tests {
    use super::*;
    fn scope(id:u64)->Arc<crate::lifecycle::RequestScope> {Arc::new(crate::lifecycle::RequestScope::new(crate::lifecycle::OwnerToken {epoch:1,id},1,Arc::new(std::sync::atomic::AtomicBool::new(false))))}
    fn fixture()->(ServiceConfig,Registry) {
        let mut config:ServiceConfig=serde_json::from_str(include_str!("../../../config/service.example.json")).unwrap();
        config.pools.retain(|p|matches!(p.storage,PoolStorage::Host));
        config.max_host_bytes=1<<30;
        config.registration=Some(RegistrationLimits {max_resources:64,max_pools:config.pools.len()+2,max_slots:1_048_576,max_device_bytes:0,max_file_bytes:0});
        let registry=Registry::new(&config,1);(config,registry)
    }
    fn remote(config:&ServiceConfig,node:&str,name:&str)->RegisteredPool {
        RegisteredPool {ownership:PoolOwnership::MasterRemote {endpoint:node.into(),epoch:2,binding:crate::memory::CopyBackingBinding {
            deployment_id:"deployment".into(),group_id:"group".into(),layout_id:"layout".into(),master_endpoint:config.endpoint.clone(),master_epoch:1,
        }},load_scope:None,config:PoolConfig {name:name.into(),slots:2,page_bytes:8,reserved_prefix_slots:0,storage:PoolStorage::device(0,crate::memory::DeviceKind::Cuda)},domain:PoolDomain::Global,aligned_group:None}
    }
    #[test]
    fn remote_nodes_share_local_pool_name_without_sharing_retirement_or_physical_budget() {
        let (config,registry)=fixture();let owner=scope(1);let name=config.pools[0].name.clone();
        let a=remote(&config,"member-a",&name);let mut b=remote(&config,"member-b",&name);
        b.config.storage=PoolStorage::File {directory:"/unmounted-remote-only-directory".into(),volume:"ssd".into(),durability:crate::memory::FileDurability::SyncData};
        let mut called=Vec::new();
        omni_native_runtime::task::block_on(registry.register(&config,owner.clone(),vec![],vec![a.clone(),b.clone()],vec![],
            |_|async {Ok(())},|pool,location| {called.push(location);assert!(pool.ownership.is_remote());Ok(())})).unwrap();
        assert_eq!(called.iter().map(|location|location.endpoint.as_str()).collect::<Vec<_>>(),vec!["member-a","member-b"]);
        assert!(registry.pool(&name).unwrap().ownership.is_local());
        let plan=registry.begin_retirement(&owner).unwrap();assert_eq!(plan.pools.len(),2);
        registry.retired_pool(&a);
        assert!(registry.pool(&name).is_ok());
        assert!(registry.state.lock().pools.contains_key(&b.key()));
        registry.retired_pool(&b);registry.finish_retirement(&owner,&plan);
        assert!(registry.pool(&name).is_ok());assert_eq!(registry.state.lock().pools.len(),config.pools.len());
    }
    #[test]
    fn remote_failed_registration_keeps_budget_identity_and_original_scope_until_retirement() {
        let (config,registry)=fixture();let owner=scope(1);let a=remote(&config,"member-a","same");let b=remote(&config,"member-b","same");
        let error=omni_native_runtime::task::block_on(registry.register(&config,owner.clone(),vec![],vec![a.clone(),b.clone()],vec![],
            |_|async {Ok(())},|_,location|if location.endpoint=="member-a" {Err(invalid("injected registration failure"))}else{Ok(())}));
        assert!(error.is_err());
        let extra=remote(&config,"member-c","same");
        assert!(omni_native_runtime::task::block_on(registry.register(&config,scope(2),vec![],vec![extra],vec![],|_|async {Ok(())},|_,_|panic!("budget must reject before IO"))).is_err());
        let mut changed=a.clone();changed.config.page_bytes=16;
        assert!(omni_native_runtime::task::block_on(registry.register(&config,owner.clone(),vec![],vec![changed],vec![],|_|async {Ok(())},|_,_|panic!("identity must reject before IO"))).is_err());
        let mut retried=Vec::new();
        omni_native_runtime::task::block_on(registry.register(&config,owner.clone(),vec![],vec![a.clone(),b.clone()],vec![],|_|async {Ok(())},|_,location|{retried.push(location.endpoint);Ok(())})).unwrap();
        assert_eq!(retried,vec!["member-a"]);
        let second=scope(3);
        omni_native_runtime::task::block_on(registry.register(&config,second.clone(),vec![],vec![b.clone()],vec![],|_|async {Ok(())},|_,_|panic!("ready replay must not re-register"))).unwrap();
        let plan=registry.begin_retirement(&owner).unwrap();assert_eq!(plan.pools.len(),1);assert_eq!(plan.pools[0].key(),a.key());
        registry.retired_pool(&a);registry.finish_retirement(&owner,&plan);
        let plan=registry.begin_retirement(&second).unwrap();assert_eq!(plan.pools.len(),1);assert_eq!(plan.pools[0].key(),b.key());
        registry.retired_pool(&b);registry.finish_retirement(&second,&plan);
    }
}

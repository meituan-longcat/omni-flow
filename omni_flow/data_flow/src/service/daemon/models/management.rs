//! Immutable startup placement, not a second allocation or request authority.
//! Compute supplies complete DP declarations and explicit masters. Compilation
//! proves coverage and partitions identical/disjoint physical MM memberships.
use super::*;

/// Complete startup declaration shared by MM admission and service routing.
/// The deployment master coordinates the full roster; domain masters own slots.
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDeploymentDeclaration {
    pub expected_machines:usize,
    pub master_endpoint:String,
    pub domains:Vec<ModelDomainDeclaration>}

impl ModelDeploymentDeclaration {
    /// Each independent DP domain has one local MM owner. Different domains
    /// may live on different machines; this grants no cross-MM slot ownership.
    pub fn from_local_members(members:Vec<ModelRegistrationDeclaration>)->Result<Self> {
        let mut domains=BTreeMap::<Option<u32>,BTreeSet<String>>::new();
        for member in &members {domains.entry(member.data_parallel_rank).or_default().insert(member.mm_endpoint.clone());}
        if domains.is_empty() || domains.values().any(|endpoints|endpoints.len()!=1) {
            return Err(DataFlowError::Invalid("cross-MM DP domain requires distributed slot ownership".into()));
        }
        let masters=domains.into_iter().map(|(dp,endpoints)|(dp,endpoints.into_iter().next().unwrap())).collect::<Vec<_>>();
        let endpoint=masters[0].1.clone();
        let machines=masters.iter().map(|(_,endpoint)|endpoint).collect::<BTreeSet<_>>().len();
        Self::from_members(members,masters,machines,endpoint)
    }
    /// Assemble complete startup coverage without Python topology ownership.
    /// Masters are explicit deployment inputs, never chosen by request data.
    pub fn from_members(members:Vec<ModelRegistrationDeclaration>,
        masters:Vec<(Option<u32>,String)>,expected_machines:usize,master_endpoint:String)->Result<Self> {
        let invalid=|reason:&str|DataFlowError::Invalid(format!("management placement {reason}"));
        if members.is_empty() || members.len()>4096 {return Err(invalid("member bound"));}
        let mut domains=BTreeMap::<Option<u32>,Vec<ModelRegistrationDeclaration>>::new();
        for member in members {domains.entry(member.data_parallel_rank).or_default().push(member);}
        let mut selected=BTreeMap::new();
        for (dp,master) in masters {
            if selected.insert(dp,master).is_some() {return Err(invalid("duplicate DP master"));}
        }
        if selected.len()!=domains.len() || domains.keys().any(|dp|!selected.contains_key(dp)) {
            return Err(invalid("masters must cover exactly the declared DP domains"));
        }
        let domains=domains.into_iter().map(|(dp,members)|ModelDomainDeclaration {
            master_endpoint:selected.remove(&dp).unwrap(),members}).collect::<Vec<_>>();
        let declaration=Self {expected_machines,master_endpoint,domains};
        declaration.compile()?;
        Ok(declaration)
    }
    /// Validate wire declarations through the same path as local assembly.
    /// IDs identify immutable placement, never page content or IO permission.
    pub(crate) fn compile(&self)->Result<CompiledManagementDeployment> {
        let groups=compile_management_groups(&self.domains)?;
        let machines=groups.iter().flat_map(|group|group.machines.iter().map(|node|node.endpoint.as_str()))
            .collect::<BTreeSet<_>>();
        if self.expected_machines==0 || self.expected_machines!=machines.len() {
            return Err(DataFlowError::Invalid("management placement expected machine count differs from complete roster".into()));
        }
        if !machines.contains(self.master_endpoint.as_str()) {
            return Err(DataFlowError::Invalid("management placement deployment master is not in machine roster".into()));
        }
        let id=blake3::hash(&serde_json::to_vec(&(self.expected_machines,&self.master_endpoint,&groups))?).to_hex().to_string();
        let deployment_id=&id;
        let groups=groups.into_iter().map(|group| {
            let id=blake3::hash(&serde_json::to_vec(&group)?).to_hex().to_string();
            let layouts=group.data_parallel_ranks.iter().map(|dp|RegisteredManagementLayout {
                // Placement IDs are unrelated to caller-provided content hashes.
                id:format!("{deployment_id}:{id}:{}",dp.map_or_else(||"single".into(),|rank|format!("dp{rank}"))),
                data_parallel_rank:*dp}).collect();
            Ok(CompiledManagementGroup {id,placement:std::sync::Arc::new(group),layouts})
        }).collect::<Result<Vec<_>>>()?;
        let shared=shared_layout_descriptors(&id,&groups)?;
        let shared_layouts=shared.iter().map(|layout|SharedLayoutRegistration {
            id:layout.layout_id.clone(),group_id:layout.group_id.clone(),
            tier_index:layout.tier_index.expect("shared catalog has a tier")}).collect();
        let mut layouts=BTreeMap::new();
        for group in &groups {for layout in &group.layouts {
            layouts.insert(layout.id.clone(),serde_json::to_string(&group.layout_descriptor(&layout.id)?)?);
        }}
        for layout in shared {layouts.insert(layout.layout_id.clone(),serde_json::to_string(&layout)?);}
        Ok(CompiledManagementDeployment {id,groups,shared_layouts,layouts:std::sync::Arc::new(layouts)})
    }
}

/// Compiled values are not deserializable: remote inputs must pass coverage,
/// roster and incarnation checks before receiving a registration identity.
#[derive(Clone,Debug)]
pub(crate) struct CompiledManagementGroup {
    pub id:String,
    pub placement:std::sync::Arc<ModelManagementGroup>,
    pub layouts:Vec<RegisteredManagementLayout>}
/// One complete GPU replica domain. Shared cold tiers do not inherit this DP
/// identity; their complete layout registration belongs to the shared group.
#[derive(Clone,Debug,Serialize)]
pub(crate) struct RegisteredManagementLayout {
    pub id:String,
    pub data_parallel_rank:Option<u32>}
/// One immutable wire contract for registration and transfer resolution.
/// Physical bindings describe geometry, never allocation or IO permission.
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ManagementLayoutDescriptor {
    pub layout_id:String,pub group_id:String,pub master_endpoint:String,
    pub parameter:String,pub revision:String,pub schema:String,pub family:String,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub data_parallel_rank:Option<u32>,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub tier_index:Option<usize>,
    pub canonical_components:BTreeMap<String,LayoutSpec>,
    pub machines:Vec<ManagementMachineProjection>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ManagementMachineProjection {
    pub endpoint:String,pub epoch:u64,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub members:Vec<ManagementMemberProjection>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub components:Vec<ModelComponent>}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ManagementMemberProjection {
    pub rank:u32,pub pipeline_stage:Option<u32>,pub layout_id:String,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub parallel_strategy:Option<ModelParallelStrategy>,
    pub components:Vec<ModelComponent>}
impl CompiledManagementGroup {
    pub(crate) fn layout_descriptor(&self,id:&str)->Result<ManagementLayoutDescriptor> {
        let layout=self.layouts.iter().find(|layout|layout.id==id)
            .ok_or_else(||DataFlowError::NotFound("complete management layout".into()))?;
        let mut canonical_components=BTreeMap::new();
        let mut machines=Vec::new();let mut identity=None;
        for node in &self.placement.machines {
            let mut members=Vec::new();
            for member in node.members.iter().filter(|member|member.data_parallel_rank==layout.data_parallel_rank) {
                identity.get_or_insert(&member.coverage);
                canonical_components.extend(member.coverage.canonical_component_layouts.clone());
                members.push(ManagementMemberProjection {rank:member.coverage.rank,
                    pipeline_stage:member.pipeline.as_ref().map(|pipeline|pipeline.stage),
                    layout_id:member.coverage.layout.clone(),
                    parallel_strategy:member.parallel_strategy.clone(),
                    components:member.components.clone()});
            }
            machines.push(ManagementMachineProjection {endpoint:node.endpoint.clone(),epoch:node.epoch,members,components:Vec::new()});
        }
        let identity=identity.expect("compiled DP domain has complete members");
        Ok(ManagementLayoutDescriptor {layout_id:layout.id.clone(),group_id:self.id.clone(),tier_index:None,
            data_parallel_rank:layout.data_parallel_rank,master_endpoint:self.placement.master_endpoint.clone(),
            parameter:identity.parameter.clone(),revision:identity.revision.clone(),schema:identity.schema.clone(),
            family:identity.family.clone(),canonical_components,machines})
    }
}

pub(crate) struct CompiledManagementDeployment {
    pub id:String,
    pub groups:Vec<CompiledManagementGroup>,
    pub shared_layouts:Vec<SharedLayoutRegistration>,
    pub layouts:std::sync::Arc<BTreeMap<String,String>>}
#[derive(Clone,PartialEq,Serialize)]
pub(crate) struct SharedLayoutRegistration {pub id:String,pub group_id:String,pub tier_index:usize}


#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDomainDeclaration {
    pub master_endpoint:String,
    pub members:Vec<ModelRegistrationDeclaration>}
#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelManagementNode {
    pub endpoint:String,
    pub epoch:u64,
    pub local_socket:String,
    pub members:Vec<ModelRegistrationDeclaration>}
#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelManagementGroup {
    pub data_parallel_ranks:Vec<Option<u32>>,
    pub master_endpoint:String,
    pub machines:Vec<ModelManagementNode>}

/// None means the single non-attention-DP domain, not an alias for DP zero.
/// Endpoint identifies one resource service, whose physical pools are already
/// accounted by that MM. No free capacity is summed or copied by this plan.
pub fn compile_management_groups(domains:&[ModelDomainDeclaration])->Result<Vec<ModelManagementGroup>> {
    let invalid=|reason:&str|DataFlowError::Invalid(format!("management placement {reason}"));
    if domains.is_empty() || domains.len()>64 {return Err(invalid("domain bound"));}
    let mut ranks=BTreeSet::new();
    let mut content=None;
    let mut canonical=None;
    let mut machines=BTreeMap::<String,(u64,String)>::new();
    let mut physical=BTreeSet::new();
    let mut groups=BTreeMap::<Vec<String>,ModelManagementGroup>::new();
    for domain in domains {
        let first=domain.members.first().ok_or_else(||invalid("empty DP domain"))?;
        if !ranks.insert(first.data_parallel_rank) || (domains.len()>1 && first.data_parallel_rank.is_none()) {
            return Err(invalid("duplicate or implicit DP identity"));
        }
        // This validates every pipeline stage, canonical tensor coverage, rank,
        // geometry and slot alignment before topology can enter a registration.
        first.validate_coverage(&domain.members)?;
        let identity=(&first.coverage.parameter,&first.coverage.revision,&first.coverage.schema,
            &first.coverage.family);
        if content.replace(identity).is_some_and(|previous|previous!=identity) {
            return Err(invalid("DP domains disagree on content identity"));
        }
        let mut full=BTreeMap::new();
        for member in &domain.members {
            for (name,layout) in &member.coverage.canonical_component_layouts {
                if full.insert(name.clone(),layout.clone()).is_some_and(|previous|previous!=*layout) {
                    return Err(invalid("DP canonical layout is inconsistent"));
                }
            }
        }
        if canonical.replace(full.clone()).is_some_and(|previous|previous!=full) {
            return Err(invalid("DP domains disagree on canonical layout"));
        }
        let mut nodes=BTreeMap::<String,ModelManagementNode>::new();
        for member in &domain.members {
            let identity=(member.mm_epoch,member.mm_socket.clone());
            if machines.insert(member.mm_endpoint.clone(),identity.clone()).is_some_and(|previous|previous!=identity) {
                return Err(invalid("one endpoint has conflicting incarnations or local sockets"));
            }
            for component in &member.components {
                if !physical.insert((member.mm_endpoint.clone(),component.pool.clone())) {
                    return Err(invalid("DP domains alias writable physical backing"));
                }
            }
            nodes.entry(member.mm_endpoint.clone()).or_insert_with(||ModelManagementNode {
                endpoint:member.mm_endpoint.clone(),epoch:member.mm_epoch,local_socket:member.mm_socket.clone(),members:Vec::new()}).members.push(member.clone());
        }
        if !nodes.contains_key(&domain.master_endpoint) {return Err(invalid("master is not a member"));}
        let endpoints=nodes.keys().cloned().collect::<Vec<_>>();
        for previous in groups.keys() {
            if *previous!=endpoints && previous.iter().any(|endpoint|nodes.contains_key(endpoint)) {
                return Err(invalid("partially overlapping machine sets are unsupported"));
            }
        }
        let group=groups.entry(endpoints).or_insert_with(||ModelManagementGroup {
            data_parallel_ranks:Vec::new(),master_endpoint:domain.master_endpoint.clone(),machines:Vec::new()});
        if group.master_endpoint!=domain.master_endpoint {return Err(invalid("shared machine set has conflicting masters"));}
        group.data_parallel_ranks.push(first.data_parallel_rank);
        for (_,node) in nodes {
            if let Some(existing)=group.machines.iter_mut().find(|existing|existing.endpoint==node.endpoint) {
                existing.members.extend(node.members);
            } else {group.machines.push(node);}
        }
    }
    // Cold pools may be shared across DP replicas, but never alias a GPU
    // allocation or a different physical component/tier on the same member.
    let mut cold=BTreeMap::new();
    for domain in domains {for member in &domain.members {
        for (tier_index,tier) in member.cold_tiers.iter().enumerate() {for component in &tier.components {
            let key=(member.mm_endpoint.clone(),component.pool.clone());
            if physical.contains(&key) {return Err(invalid("cold and primary backing alias"));}
            let identity=(tier_index,member.pipeline.as_ref().map(|p|p.stage),&tier.storage,component);
            if cold.insert(key,identity).is_some_and(|old|old!=identity) {
                return Err(invalid("shared cold physical backing has conflicting geometry or tier"));
            }
        }}
    }}
    let mut result=groups.into_values().collect::<Vec<_>>();
    for group in &mut result {
        group.data_parallel_ranks.sort();group.machines.sort_by(|a,b|a.endpoint.cmp(&b.endpoint));
        for node in &mut group.machines {node.members.sort_by_key(|member|(
            member.data_parallel_rank,member.pipeline.as_ref().map_or(0,|pipeline|pipeline.stage),member.coverage.rank));}
    }
    Ok(result)
}

    /// Cold backing already belongs to immutable sealed manifests. Compare DP
    /// declarations and project each physical pool once, without summing copies
    /// of the same capacity or creating another slot/lifetime owner.
fn shared_layout_descriptors(id:&str,groups:&[CompiledManagementGroup])->Result<Vec<ManagementLayoutDescriptor>> {
        let invalid=|reason:&str|DataFlowError::Invalid(format!("management placement {reason}"));
        let mut result=Vec::new();
        for registered in groups {
            let group=&registered.placement;
            let mut domains=BTreeMap::new();
            for node in &group.machines {for member in &node.members {
                if member.coverage.rank!=0 {continue;}
                domains.entry(member.data_parallel_rank).or_insert_with(BTreeMap::new)
                    .insert((node.endpoint.as_str(),member.pipeline.as_ref().map(|pipeline|pipeline.stage)),member);
            }}
            if domains.values().all(|domain|domain.values().all(|member|member.cold_tiers.is_empty())) {continue;}
            let first=domains.values().next().ok_or_else(||invalid("shared layout lacks canonical rank"))?;
            for domain in domains.values().skip(1) {
                if domain.len()!=first.len() || domain.iter().any(|(key,member)|
                    first.get(key).is_none_or(|original|original.cold_tiers!=member.cold_tiers
                        || original.coverage.canonical_component_layouts!=member.coverage.canonical_component_layouts)) {
                    return Err(invalid("shared cold layout differs between DP domains"));
                }
            }
            let tier_count=first.values().next().unwrap().cold_tiers.len();
            if first.values().any(|member|member.cold_tiers.len()!=tier_count) {
                return Err(invalid("shared cold layout requires every pipeline stage"));
            }
            let identity=&first.values().next().unwrap().coverage;
            for tier_index in 0..tier_count {
                let mut canonical_components=BTreeMap::new();let mut machines=Vec::new();
                for node in &group.machines {
                    let mut components=Vec::new();
                    for ((endpoint,_),member) in first {
                        if *endpoint!=node.endpoint {continue;}
                        for c in &member.cold_tiers[tier_index].components {
                            if canonical_components.insert(c.component.clone(),member.coverage.canonical_component_layouts[&c.component].clone()).is_some() {
                                return Err(invalid("shared cold layout repeats a canonical component"));
                            }
                            components.push(c.clone());
                        }
                    }
                    if !components.is_empty() {machines.push(ManagementMachineProjection {endpoint:node.endpoint.clone(),epoch:node.epoch,components,members:Vec::new()});}
                }
                let mut descriptor=ManagementLayoutDescriptor {layout_id:String::new(),group_id:registered.id.clone(),
                    tier_index:Some(tier_index),data_parallel_rank:None,master_endpoint:group.master_endpoint.clone(),parameter:identity.parameter.clone(),revision:identity.revision.clone(),
                    schema:identity.schema.clone(),family:identity.family.clone(),canonical_components,machines};
                // Cold geometry is part of the same frozen startup declaration.
                let digest=blake3::hash(&serde_json::to_vec(&descriptor)?).to_hex();
                descriptor.layout_id=format!("{id}:{}:shared{tier_index}:{digest}",registered.id);
                result.push(descriptor);
            }
        }
        Ok(result)
    }

impl CompiledManagementDeployment {
    /// Compile all slot-owner members before any group is bound. Managed local
    /// pools are new immutable identities, not upgrades of pre-bound SDK pools.
    #[cfg(test)]
    pub(crate) fn registration_pools(&self,endpoint:&str,epoch:u64)->Result<Vec<super::super::registry::RegisteredPool>> {
        self.registration_pools_with_device_kind(endpoint,epoch,crate::memory::DeviceKind::Cuda)
    }
    pub(crate) fn registration_pools_with_device_kind(&self,endpoint:&str,epoch:u64,device_kind:crate::memory::DeviceKind)->Result<Vec<super::super::registry::RegisteredPool>> {
        let group=self.groups.iter().find(|group|group.placement.machines.iter().any(|node|node.endpoint==endpoint))
            .ok_or_else(||DataFlowError::Invalid("management MM absent from roster".into()))?;
        let node=group.placement.machines.iter().find(|node|node.endpoint==endpoint).unwrap();
        if node.epoch!=epoch {return Err(DataFlowError::Invalid("management MM incarnation differs".into()));}
        if group.placement.master_endpoint!=endpoint {return self.member_backings_with_device_kind(endpoint,epoch,device_kind);}
        let mut pools=Vec::new();
        for node in &group.placement.machines {pools.extend(self.node_pools(&node.endpoint,node.epoch,true,device_kind)?);}
        // Reject mismatched logical capacity before any registration side effect.
        let mut geometry=BTreeMap::new();
        for pool in &pools {
            let key=pool.aligned_group.as_ref().expect("compiled master group");
            let shape=(pool.config.slots,pool.config.reserved_prefix_slots);
            if geometry.insert(key,shape).is_some_and(|old|old!=shape) {
                return Err(DataFlowError::Invalid("management slot group has inconsistent logical capacity/prefix".into()));
            }
        }
        Ok(pools)
    }
    /// One physical registry per MM; shared cold pools are deduplicated across
    /// DP domains. No local allocator or rank-specific ownership table is built.
    #[cfg(test)]
    pub(crate) fn member_backings(&self,endpoint:&str,epoch:u64)->Result<Vec<super::super::registry::RegisteredPool>> {
        self.member_backings_with_device_kind(endpoint,epoch,crate::memory::DeviceKind::Cuda)
    }
    pub(crate) fn member_backings_with_device_kind(&self,endpoint:&str,epoch:u64,device_kind:crate::memory::DeviceKind)->Result<Vec<super::super::registry::RegisteredPool>> {
        self.node_pools(endpoint,epoch,false,device_kind)
    }
    fn node_pools(&self,endpoint:&str,epoch:u64,master_owned:bool,device_kind:crate::memory::DeviceKind)->Result<Vec<super::super::registry::RegisteredPool>> {
        use super::super::{registry::{RegisteredPool,PoolDomain,PoolOwnership},config::{PoolConfig,PoolStorage}};
        let invalid=|reason:&str|DataFlowError::Invalid(format!("management member backing {reason}"));
        let mut pools=BTreeMap::<String,RegisteredPool>::new();
        let mut found=false;
        for group in &self.groups {
            let Some(node)=group.placement.machines.iter().find(|node|node.endpoint==endpoint) else {continue};
            found=true;
            if node.epoch!=epoch {return Err(invalid("MM incarnation differs"));}
            if !master_owned && group.placement.master_endpoint==endpoint {return Err(invalid("slot master requires allocator-owned pools"));}
            let master=group.placement.machines.iter().find(|node|node.endpoint==group.placement.master_endpoint)
                .ok_or_else(||invalid("master absent from roster"))?;
            let mut insert=|component:&ModelComponent,storage:PoolStorage,layout_id:&str,load_scope:Option<crate::memory::PoolLoadScope>,reserve_dummy_prefix:bool|->Result<()> {
                let layout=component.layout.compile(layout_limits()).map_err(|error|invalid(&error.to_string()))?;
                let tensor=&component.layout.tensor;
                if tensor.page_size==0 || tensor.dummy_prefix_rows%tensor.page_size!=0 {return Err(invalid("unaligned prefix"));}
                let binding=crate::memory::CopyBackingBinding {
                    deployment_id:self.id.clone(),group_id:group.id.clone(),layout_id:layout_id.into(),
                    master_endpoint:master.endpoint.clone(),master_epoch:master.epoch};
                let ownership=if !master_owned {PoolOwnership::Member {binding}}
                    else if endpoint==master.endpoint {PoolOwnership::MasterLocal {binding}}
                    else {PoolOwnership::MasterRemote {endpoint:endpoint.into(),epoch,binding}};
                let aligned_group=if master_owned {
                    let plane=if component.resource_group.same_slots {None} else {
                        Some(component.slot_group.as_ref().ok_or_else(||invalid("independent plane lacks explicit slot coordinates"))?)
                    };
                    let stripe=component.page_stripe.filter(|s|!s.is_full());
                    Some(format!("management-slots-{}",blake3::hash(&serde_json::to_vec(&(layout_id,&component.resource_group,plane,stripe))?).to_hex()))
                } else {None};
                let pool=RegisteredPool {ownership,load_scope:if master_owned {load_scope}else{None},domain:PoolDomain::Global,aligned_group,
                    config:PoolConfig {name:component.pool.clone(),slots:component.slots,
                        page_bytes:usize::try_from(layout.bytes()).map_err(|_|invalid("page byte overflow"))?,storage,
                        reserved_prefix_slots:if reserve_dummy_prefix {usize::try_from(tensor.dummy_prefix_rows/tensor.page_size).map_err(|_|invalid("prefix overflow"))?}else{0}}};
                if let Some(previous)=pools.get(&component.pool) {
                    if previous!=&pool {return Err(invalid("conflicting physical pool identity"));}
                } else {pools.insert(component.pool.clone(),pool);}
                Ok(())
            };
            for member in &node.members {
                let layout=group.layouts.iter().find(|layout|layout.data_parallel_rank==member.data_parallel_rank)
                    .ok_or_else(||invalid("missing primary layout"))?;
                for component in &member.components {
                    insert(component,component.device.map_or(PoolStorage::Host,|ordinal|PoolStorage::device(ordinal,device_kind)),&layout.id,member.data_parallel_rank.map(|index|crate::memory::PoolLoadScope::DataParallel {index}),true)?;
                }
                for (tier_index,tier) in member.cold_tiers.iter().enumerate() {
                    let layout=self.shared_layouts.iter().find(|layout|layout.group_id==group.id && layout.tier_index==tier_index)
                        .ok_or_else(||invalid("missing cold layout"))?;
                    for component in &tier.components {insert(component,tier.storage.clone(),&layout.id,Some(crate::memory::PoolLoadScope::Shared),false)?;}
                }
            }
        }
        if !found {return Err(invalid("MM absent from roster"));}
        Ok(pools.into_values().collect())
    }
}

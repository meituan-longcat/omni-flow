//! Immutable resource identities and bounded dynamic physical pools. Metadata,
//! mmap/CUDA allocation and registration run outside this registry's lock.
use super::config::{PoolConfig,PoolStorage,ResourceConfig,ServiceConfig};
use crate::{types::{DataFlowError,Result},memory::{Location,StorageMedium}};
use parking_lot::Mutex;
use serde::{Deserialize,Serialize};
use std::collections::HashMap;
use indexmap::{IndexMap,IndexSet};
#[path="registration_retirement.rs"]mod retirement;
#[path="management_registration.rs"]mod management_registration;

#[derive(Clone,Copy,Debug,Default,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum PoolDomain {#[default] Global,Tmp,Weight}
#[derive(Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct RegistrationLimits {
    pub max_resources:usize,pub max_pools:usize,pub max_slots:usize,
    pub max_device_bytes:usize,pub max_file_bytes:usize,
}
impl RegistrationLimits {
    pub fn validate(&self)->Result<()> {
        if self.max_resources==0 || self.max_resources>64 || self.max_pools==0 || self.max_pools>4096
            || self.max_slots==0 || self.max_slots>16_777_216 {return Err(invalid("registration limits"));}
        Ok(())
    }
}
/// One registry key space: local names remain allocation-free borrowed lookups.
/// A remote pool is identified by its actual node incarnation and name, never
/// by an alias that can collide with a local model's physical pool.
#[derive(Clone,Debug,PartialEq,Eq,PartialOrd,Ord)]
enum PoolKey {Local(String),Remote {endpoint:String,epoch:u64,name:String}}
impl PoolKey {
    fn local_name(&self)->Option<&str> {match self {Self::Local(name)=>Some(name),Self::Remote {..}=>None}}
}
impl std::hash::Hash for PoolKey {
    fn hash<H:std::hash::Hasher>(&self,state:&mut H) {match self {
        Self::Local(name)=>name.hash(state),Self::Remote {endpoint,epoch,name}=>(endpoint,epoch,name).hash(state),
    }}
}
impl indexmap::Equivalent<PoolKey> for str {
    fn equivalent(&self,key:&PoolKey)->bool {key.local_name()==Some(self)}
}
impl indexmap::Equivalent<PoolKey> for String {
    fn equivalent(&self,key:&PoolKey)->bool {self.as_str().equivalent(key)}
}
#[derive(Clone,Default,Deserialize,Serialize,PartialEq,Eq,Debug)]
#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum PoolOwnership {
    #[default] Local,
    Member {binding:crate::memory::CopyBackingBinding},
    MasterLocal {binding:crate::memory::CopyBackingBinding},
    MasterRemote {endpoint:String,epoch:u64,binding:crate::memory::CopyBackingBinding},
}
impl PoolOwnership {
    pub(super) fn is_local(&self)->bool {matches!(self,Self::Local)}
    pub(super) fn is_remote(&self)->bool {matches!(self,Self::MasterRemote {..})}
    pub(crate) fn binding(&self)->Option<&crate::memory::CopyBackingBinding> {match self {
        Self::Local=>None,Self::Member {binding}|Self::MasterLocal {binding}|Self::MasterRemote {binding,..}=>Some(binding),
    }}
}
#[derive(Clone,Deserialize,Serialize,PartialEq,Eq,Debug)]
#[serde(deny_unknown_fields)]
pub struct RegisteredPool {
    #[serde(default)] pub ownership:PoolOwnership,
    #[serde(default)] pub load_scope:Option<crate::memory::PoolLoadScope>,
    pub config:PoolConfig,
    #[serde(default)] pub domain:PoolDomain,
    #[serde(default)] pub aligned_group:Option<String>,
}
impl RegisteredPool {
    fn key(&self)->PoolKey {match &self.ownership {
        PoolOwnership::MasterRemote {endpoint,epoch,..}=>PoolKey::Remote {endpoint:endpoint.clone(),epoch:*epoch,name:self.config.name.clone()},
        _=>PoolKey::Local(self.config.name.clone()),
    }}
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AlignedGroupRequest {pub owner:crate::lifecycle::OwnerToken,pub request:u64,pub name:String,pub pools:Vec<String>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegisterRequest {
    pub owner:crate::global_param::transfers::OwnerToken,pub request:u64,
    #[serde(default)] pub resources:Vec<ResourceConfig>,
    #[serde(default)] pub pools:Vec<RegisteredPool>,
    #[serde(default)] pub capacity_groups:Vec<String>,
}
/// Request-local immutable projection. No layout geometry, pool state or
/// lifetime authority is copied from the startup registration.
pub(super) struct ResourcePages {
    template:crate::global_param::replicas::PageIdentity,
    components:Vec<std::sync::Arc<str>>,
    pub layout:String,
}
impl ResourcePages {
    pub fn page(&self,component:&str,page_id:u64)->Result<crate::global_param::replicas::PageIdentity> {
        let component=self.components.iter().find(|registered|registered.as_ref()==component)
            .ok_or_else(||invalid("component is not registered for resource"))?;
        let mut page=self.template.clone();page.component=component.clone();page.page_id=page_id;Ok(page)
    }
}
struct Entry<T> {value:T,ready:bool,busy:bool}
struct State {deployments:HashMap<String,management_registration::Deployment>,management_pools:HashMap<String,String>,management:HashMap<String,management_registration::Registration>,resources:HashMap<String,Entry<ResourceConfig>>,pools:IndexMap<PoolKey,Entry<RegisteredPool>>,groups:HashMap<String,Entry<Vec<PoolKey>>>,models:HashMap<Vec<String>,super::models::ModelManifest>,model_domains:HashMap<Vec<String>,std::sync::Arc<[Vec<String>]>>,model_activations:HashMap<Vec<String>,Vec<std::sync::Arc<crate::lifecycle::RequestScope>>>,model_pool_domains:HashMap<String,std::sync::Arc<[Vec<String>]>>,retirement:retirement::State}
pub(super) struct Registry {state:Mutex<State>,endpoint:String,epoch:u64}
fn invalid(s:&str)->DataFlowError {DataFlowError::Invalid(s.into())}
impl Registry {
    pub fn new(config:&ServiceConfig,epoch:u64)->Self {
        Self {endpoint:config.endpoint.clone(),epoch,state:Mutex::new(State {deployments:HashMap::new(),management_pools:HashMap::new(),management:HashMap::new(),
            resources:config.resources.iter().map(|r|(r.name.clone(),Entry {value:r.clone(),ready:true,busy:false})).collect(),
            pools:config.pools.iter().map(|p|(PoolKey::Local(p.name.clone()),Entry {value:RegisteredPool {ownership:PoolOwnership::Local,load_scope:None,config:p.clone(),domain:config.pool_domains.get(&p.name).copied().unwrap_or_default(),aligned_group:None},ready:true,busy:false})).collect(),groups:HashMap::new(),models:HashMap::new(),model_domains:HashMap::new(),model_activations:HashMap::new(),model_pool_domains:HashMap::new(),retirement:retirement::State::new(config),
        })}
    }
    pub fn resource(&self,name:&str)->Result<ResourceConfig> {
        let state=self.state.lock();if state.retirement.resources.contains(name) {return Err(DataFlowError::Busy("resource retiring".into()));}
        state.resources.get(name).filter(|e|e.ready).map(|e|e.value.clone()).ok_or_else(||DataFlowError::NotFound("registered resource".into()))
    }
    pub fn resource_identity(&self,name:&str)->Result<(String,String)> {
        let state=self.state.lock();if state.retirement.resources.contains(name) {return Err(DataFlowError::Busy("resource retiring".into()));}
        state.resources.get(name).filter(|e|e.ready)
            .map(|e|(e.value.parameter.clone(),e.value.revision.clone()))
            .ok_or_else(||DataFlowError::NotFound("registered resource".into()))
    }
    pub fn resource_pages(&self,name:&str)->Result<ResourcePages> {
        let state=self.state.lock();
        if state.retirement.resources.contains(name) {return Err(DataFlowError::Busy("resource retiring".into()));}
        let resource=&state.resources.get(name).filter(|entry|entry.ready)
            .ok_or_else(||DataFlowError::NotFound("registered resource".into()))?.value;
        Ok(ResourcePages {
            template:crate::global_param::replicas::PageIdentity {parameter:resource.parameter.as_str().into(),
                revision:resource.revision.as_str().into(),schema:resource.schema.as_str().into(),component:"".into(),page_id:0},
            components:resource.components.iter().map(|component|component.as_str().into()).collect(),
            layout:resource.layout.clone(),
        })
    }
    /// Resolve only the immutable identity required by a page operation.
    /// Keep readiness and retirement checks under the original registry lock;
    /// no model layout declaration or cross-request lookup cache is copied.
    pub fn page(&self,name:&str,component:&str,page_id:u64)->Result<(crate::global_param::replicas::PageIdentity,String)> {
        let state=self.state.lock();
        if state.retirement.resources.contains(name) {return Err(DataFlowError::Busy("resource retiring".into()));}
        let resource=&state.resources.get(name).filter(|entry|entry.ready)
            .ok_or_else(||DataFlowError::NotFound("registered resource".into()))?.value;
        if !resource.components.iter().any(|registered|registered==component) {
            return Err(invalid("component is not registered for resource"));
        }
        Ok((crate::global_param::replicas::PageIdentity {parameter:resource.parameter.clone().into(),revision:resource.revision.clone().into(),
            schema:resource.schema.clone().into(),component:component.into(),page_id},resource.layout.clone()))
    }
    pub fn register_model(&self,manifest:super::models::ModelManifest,domain:&[super::models::ModelRegistrationDeclaration])->Result<()> {
        if manifest.components.is_empty() || manifest.components.len()>super::models::MAX_MODEL_COMPONENTS {return Err(invalid("model component bound"));}
        let coverage=manifest.resource.layout_coverage.as_ref().ok_or_else(||invalid("model manifest lacks complete TP declaration"))?;
        coverage.validate(&manifest.resource)?;
        let local_rank=manifest.local_rank()?;
        if coverage.declarations.iter().find(|d|d.rank==local_rank).is_none_or(|d|d.layout!=manifest.resource.layout || d.component_layouts!=manifest.resource.component_layouts)
            || manifest.components.len()!=manifest.resource.components.len()
            || manifest.components.iter().map(|c|&c.component).collect::<std::collections::BTreeSet<_>>() != manifest.resource.components.iter().collect() {
            return Err(invalid("model rank/component coverage differs from declaration"));
        }
        let local=domain.iter().find(|member|member.coverage.rank==local_rank && member.pipeline==manifest.pipeline)
            .ok_or_else(||invalid("DP registration omits manifest member"))?;
        if local.slot_domain!=manifest.slot_domain || local.mm_endpoint!=self.endpoint || local.mm_epoch!=self.epoch || local.data_parallel_rank!=manifest.data_parallel_rank
            || local.replica!=manifest.replica || local.components!=manifest.components
            || local.validate_domain(domain)?!=*coverage {
            return Err(invalid("DP registration differs from manifest or MM incarnation"));
        }
        let mut key=manifest.components.iter().map(|c|c.pool.clone()).collect::<Vec<_>>();key.sort();
        if key.windows(2).any(|pair|pair[0]==pair[1]) {return Err(invalid("duplicate model component pool"));}
        let mut state=self.state.lock();
        // Validate every physical member against MM's own registry, not just
        // the submitting rank. Other ranks need not have sealed their groups
        // yet, but all backing registrations must exist before any activation.
        for member in domain {
            let mut member_key=member.components.iter().map(|component|component.pool.clone()).collect::<Vec<_>>();
            member_key.sort();
            if let Some(registered)=state.models.get(&member_key) {
                // A peer's self-reported declaration cannot rewrite an already
                // sealed member's semantic group or pipeline ownership while
                // reusing the same physical backing. Validate before accepting
                // even an otherwise idempotent local manifest.
                if registered.slot_domain!=member.slot_domain || registered.local_rank()?!=member.coverage.rank
                    || registered.data_parallel_rank!=member.data_parallel_rank
                    || registered.replica!=member.replica || registered.pipeline!=member.pipeline
                    || registered.components!=member.components
                    || registered.resource.layout_coverage.as_ref().and_then(|coverage|
                        coverage.declarations.iter().find(|declaration|declaration.rank==member.coverage.rank))!=Some(&member.coverage) {
                    return Err(invalid("DP registration alters an already sealed member"));
                }
            }
            for component in &member.components {
                if state.retirement.pools.contains(&component.pool) {
                    return Err(DataFlowError::Busy("DP registration member retiring".into()));
                }
                let pool=&state.pools.get(&component.pool).filter(|entry|entry.ready && !entry.busy)
                    .ok_or_else(||invalid("DP registration member pool is not ready"))?.value;
                let device=match pool.config.storage {PoolStorage::Device {ordinal,..}=>Some(ordinal),_=>None};
                if !pool.ownership.is_local() || pool.domain!=PoolDomain::Global || pool.config.slots!=component.slots
                    || pool.aligned_group!=component.slot_group || device!=component.device
                    || pool.load_scope!=member.data_parallel_rank.map(|index|crate::memory::PoolLoadScope::DataParallel {index})
                    || component.layout.tensor.page_size==0
                    || component.layout.tensor.dummy_prefix_rows%component.layout.tensor.page_size!=0
                    || pool.config.reserved_prefix_slots as u64!=component.layout.tensor.dummy_prefix_rows/component.layout.tensor.page_size
                    || component.layout.compile(super::models::layout_limits()).map_err(|e|invalid(&e.to_string()))?.bytes()!=pool.config.page_bytes as u64 {
                    return Err(invalid("DP registration member differs from registered backing"));
                }
            }
        }
        if state.retirement.resources.contains(&manifest.resource.name) || manifest.components.iter().any(|c|state.retirement.pools.contains(&c.pool)) {
            return Err(DataFlowError::Busy("model registration retiring".into()));
        }
        if state.resources.get(&manifest.resource.name).filter(|entry|entry.ready).map(|entry|&entry.value)!=Some(&manifest.resource) {
            return Err(invalid("model manifest does not match registered resource"));
        }
        for component in &manifest.components {
            let pool=state.pools.get(&component.pool).filter(|entry|entry.ready).ok_or_else(||invalid("model pool is not registered"))?;
            if pool.value.domain!=PoolDomain::Global || pool.value.config.slots!=component.slots
                || component.slot_group.as_ref().is_some_and(|group|pool.value.aligned_group.as_ref()!=Some(group))
                || component.layout.compile(super::models::layout_limits()).map_err(|e|invalid(&e.to_string()))?.bytes()!=pool.value.config.page_bytes as u64
                || manifest.resource.component_layouts.get(&component.component)!=Some(&component.layout)
                || pool.value.aligned_group.as_ref().is_none_or(|group|!state.groups.get(group).is_some_and(|entry|entry.ready)) {
                return Err(invalid("model component geometry/group is not committed"));
            }
            let ordinal=match pool.value.config.storage {PoolStorage::Device {ordinal,..}=>Some(ordinal),_=>None};
            if component.device!=ordinal {return Err(invalid("model device identity differs"));}
            if let Some(index)=manifest.data_parallel_rank {
                if pool.value.load_scope!=Some(crate::memory::PoolLoadScope::DataParallel {index}) {
                    return Err(invalid("model DP identity differs from registered pool"));
                }
            }
        }
        if manifest.cold_tiers.len()>8 {
            return Err(invalid("canonical tier chain"));
        }
        let mut tier_pools=std::collections::HashSet::new();
        for (index,tier) in manifest.cold_tiers.iter().enumerate() {
            if local_rank!=0 || tier.low_percent>=tier.high_percent
                || tier.high_percent>100 || !(1..=128).contains(&tier.batch_pages)
                || tier.targets.is_empty()
                || tier.targets.keys().collect::<std::collections::BTreeSet<_>>()!=manifest.components.iter()
                    .filter(|component|super::models::is_token_page_group(&component.resource_group))
                    .map(|component|&component.component).collect() {
                return Err(invalid("canonical tier declaration"));
            }
            let mut group=None;
            for (component,name) in &tier.targets {
                let pool=state.pools.get(name).filter(|entry|entry.ready).ok_or_else(||invalid("canonical tier pool is not registered"))?;
                let spec=&coverage.declarations[0].canonical_component_layouts[component];
                let valid_storage=match &pool.value.config.storage {
                    PoolStorage::Host=>true,
                    PoolStorage::File {..}=>index>0,
                    PoolStorage::Device {..}=>false,
                };
                if !tier_pools.insert(name) || pool.value.domain!=PoolDomain::Global || pool.value.load_scope!=Some(crate::memory::PoolLoadScope::Shared) || !valid_storage
                    || spec.compile(super::models::layout_limits()).map_err(|e|invalid(&e.to_string()))?.bytes()!=pool.value.config.page_bytes as u64
                    || pool.value.aligned_group.as_ref().is_none_or(|name|!state.groups.get(name).is_some_and(|entry|entry.ready)) {
                    return Err(invalid("canonical tier geometry/group"));
                }
                if group.as_ref().is_some_and(|old|Some(old)!=pool.value.aligned_group.as_ref()) {return Err(invalid("canonical tier group differs"));}
                group=pool.value.aligned_group.clone();
            }
        }
        let mut domain_keys=domain.iter().map(|member| {
            let mut pools=member.components.iter().map(|component|component.pool.clone()).collect::<Vec<_>>();
            pools.sort();pools
        }).collect::<Vec<_>>();
        domain_keys.sort();
        let mut committed_domain=None;
        for member in &domain_keys {
            if let Some(previous)=state.model_domains.get(member) {
                if previous.as_ref()!=domain_keys.as_slice() {return Err(invalid("DP registration domain membership is immutable"));}
                committed_domain=Some(previous.clone());
            }
        }
        if let Some(old)=state.models.get(&key) {return if old==&manifest {Ok(())}else{Err(invalid("model manifest is immutable"))};}
        // Pipeline completeness is a discovery/admission barrier. Registration
        // accepts one stage at a time but cannot admit contradictory topology.
        for old in state.models.values().filter(|old|old.resource.parameter==manifest.resource.parameter
            && old.resource.revision==manifest.resource.revision && old.resource.schema==manifest.resource.schema) {
            if (old.pipeline.is_some() || manifest.pipeline.is_some()) && matches!((&old.replica,&manifest.replica),
                (Some(a),Some(b)) if a!=b && a.overlaps(b)) {
                return Err(invalid("pipeline replica participant sets overlap"));
            }
            match (&old.pipeline,&manifest.pipeline) {
                (Some(a),Some(b)) if old.replica==manifest.replica => {
                    if a.stages!=b.stages || old.rank==manifest.rank {
                        return Err(invalid("pipeline topology or participant binding conflicts"));
                    }
                    if a.stage!=b.stage && old.components.iter().any(|left|manifest.components.iter().any(|right|left.component==right.component)) {
                        return Err(invalid("pipeline stages declare overlapping canonical components"));
                    }
                }
                (Some(_),None)|(None,Some(_)) if old.replica==manifest.replica =>
                    return Err(invalid("pipeline and unpartitioned replica declarations cannot mix")),
                _=>{}
            }
        }
        for old in state.models.values().filter(|old| old.resource.parameter==manifest.resource.parameter
            && old.resource.revision==manifest.resource.revision && old.resource.schema==manifest.resource.schema
            && old.resource.layout_coverage==manifest.resource.layout_coverage) {
            match (&old.replica,&manifest.replica) {
                (Some(a),Some(b)) if a==b && old.rank==manifest.rank =>
                    return Err(invalid("replica local TP rank already binds different physical pools")),
                (Some(a),Some(b)) if a!=b && a.overlaps(b) =>
                    return Err(invalid("model replica participant sets overlap")),
                (Some(_),None)|(None,Some(_)) =>
                    return Err(invalid("explicit and legacy model replica declarations cannot mix")),
                _=>{}
            }
        }
        if state.models.len()>=4096 {return Err(invalid("model manifest bound"));}
        let domain=committed_domain.unwrap_or_else(||domain_keys.into());
        for pool in domain.iter().flatten() {state.model_pool_domains.insert(pool.clone(),domain.clone());}
        state.model_domains.insert(key.clone(),domain);
        state.models.insert(key,manifest);Ok(())
    }
    /// A member acknowledges initialization only after its native mapping
    /// fences have completed. The original registration scope owns this vote.
    pub(super) fn activate_model(&self,scope:std::sync::Arc<crate::lifecycle::RequestScope>,mut pools:Vec<String>)->Result<bool> {
        scope.check()?;pools.sort();
        if pools.is_empty() || pools.windows(2).any(|pair|pair[0]==pair[1]) {return Err(invalid("model activation pool coverage"));}
        let mut state=self.state.lock();state.retirement.validate_workspace_member(&scope,&pools)?;
        let domain=state.model_domains.get(&pools).cloned().ok_or_else(||invalid("model activation requires sealed membership"))?;
        // Multiple registration users may borrow the same immutable backing.
        // Each completion remains tied to its own original scope; retirement
        // withdraws only that user, never a surviving user's initialization.
        let votes=state.model_activations.entry(pools).or_default();
        votes.retain(|old|old.check().is_ok());
        if !votes.iter().any(|old|std::sync::Arc::ptr_eq(old,&scope)) {votes.push(scope);}
        Ok(domain.iter().all(|member|Self::member_active(&state,member)))
    }
    fn member_active(state:&State,member:&Vec<String>)->bool {
        state.model_activations.get(member).is_some_and(|votes|votes.iter().any(|scope|
            state.retirement.validate_workspace_member(scope,member).is_ok()))
    }
    pub(super) fn check_model_admission(&self,pools:&[String])->Result<()> {
        self.management_admission(pools)?;
        let state=self.state.lock();
        let mut checked=std::collections::HashSet::new();
        for pool in pools {
            let Some(domain)=state.model_pool_domains.get(pool) else {continue;};
            // Immutable lookup index only. The original registration scopes
            // remain the authority; check each selected domain once.
            if checked.insert(domain.as_ptr()) && !domain.iter().all(|key|Self::member_active(&state,key)) {
                return Err(DataFlowError::Busy("model domain initialization is not complete".into()));
            }
        }
        Ok(())
    }
    pub(super) fn workspace_domain(&self,scope:&crate::lifecycle::RequestScope,pools:&[String])->Result<Vec<Vec<String>>> {
        scope.check()?;
        let mut key=pools.to_vec();key.sort();
        if key.is_empty() || key.windows(2).any(|pair|pair[0]==pair[1]) {return Err(invalid("workspace member pool coverage"));}
        let state=self.state.lock();
        state.retirement.validate_workspace_member(scope,&key)?;
        let local=state.models.get(&key).ok_or_else(||invalid("workspace requires sealed model membership"))?;
        if state.retirement.resources.contains(&local.resource.name)
            || key.iter().any(|pool|state.retirement.pools.contains(pool)) {
            return Err(DataFlowError::Busy("workspace model retiring".into()));
        }
        state.model_domains.get(&key).map(|domain|domain.to_vec())
            .ok_or_else(||invalid("workspace requires sealed model domain"))
    }
    pub(super) fn workspace_members(&self,scope:&crate::lifecycle::RequestScope,pools:&[String])->Result<Vec<super::models::ModelManifest>> {
        scope.check()?;
        let mut key=pools.to_vec();key.sort();
        if key.is_empty() || key.windows(2).any(|pair|pair[0]==pair[1]) {return Err(invalid("workspace member pool coverage"));}
        let state=self.state.lock();
        state.retirement.validate_workspace_member(scope,&key)?;
        let domain=state.model_domains.get(&key).ok_or_else(||invalid("workspace requires sealed model membership"))?;
        domain.iter().map(|member|state.models.get(member).filter(|manifest|
            !state.retirement.resources.contains(&manifest.resource.name)
            && manifest.components.iter().all(|component|!state.retirement.pools.contains(&component.pool)))
            .cloned().ok_or_else(||DataFlowError::Busy("workspace awaits complete model domain".into()))).collect()
    }
    /// Internal stage-tier wiring may be installed before domain activation.
    /// These declarations must never be returned as request discovery results.
    pub(super) fn registration_members(&self,parameter:&str,revision:&str)->Vec<super::models::ModelManifest> {
        let state=self.state.lock();
        state.models.values().filter(|manifest|manifest.resource.parameter==parameter
            && manifest.resource.revision==revision
            && !state.retirement.resources.contains(&manifest.resource.name)
            && manifest.components.iter().all(|component|!state.retirement.pools.contains(&component.pool)))
            .cloned().collect()
    }
    pub fn models(&self,parameter:&str,revision:&str)->Vec<super::models::ModelManifest> {
        self.discover_models(parameter,revision,true)
    }
    /// Startup geometry only. These declarations cannot authorize request IO.
    pub fn model_registrations(&self,parameter:&str,revision:&str)->Vec<super::models::ModelManifest> {
        self.discover_models(parameter,revision,false)
    }
    fn model_visible(state:&State,key:&Vec<String>,active:bool)->bool {
        let available=|manifest:&super::models::ModelManifest| {
            !state.retirement.resources.contains(&manifest.resource.name)
                && manifest.components.iter().all(|component|!state.retirement.pools.contains(&component.pool))
        };
        // A member's seal receipt is not activation of its whole DP domain.
        // Discovery publishes all members together and withdraws the whole
        // domain as soon as any member enters physical retirement.
        state.model_domains.get(key).is_some_and(|domain|domain.iter().all(|member|
            state.models.get(member).is_some_and(&available) && (!active || Self::member_active(state,member))))
    }
    /// Advisory pool projection uses live domain visibility, just like model
    /// discovery. No layout clone, cached membership or capacity authority.
    pub(super) fn model_pools(&self,models:&[(String,String)],devices:Option<&std::collections::BTreeSet<u32>>)->std::collections::BTreeSet<String> {
        if models.is_empty() {return Default::default();}
        let state=self.state.lock();
        state.models.iter().filter(|(key,manifest)| {
            models.iter().any(|(parameter,revision)|manifest.resource.parameter==*parameter && manifest.resource.revision==*revision)
                && Self::model_visible(&state,key,true)
        }).flat_map(|(_,manifest)|manifest.components.iter()).filter(|component|
            component.device.is_none_or(|device|devices.is_none_or(|allowed|allowed.contains(&device))))
            .map(|component|component.pool.clone()).collect()
    }
    fn discover_models(&self,parameter:&str,revision:&str,active:bool)->Vec<super::models::ModelManifest> {
        let state=self.state.lock();
        let mut models=state.models.iter().filter(|(key,manifest)| {
            manifest.resource.parameter==parameter && manifest.resource.revision==revision
                && Self::model_visible(&state,key,active)
        }).map(|(_,manifest)|manifest.clone()).collect::<Vec<_>>();
        models.sort_by(|a,b|a.rank.cmp(&b.rank).then_with(||a.components[0].pool.cmp(&b.components[0].pool)));models
    }
    pub fn pool(&self,name:&str)->Result<RegisteredPool> {
        let state=self.state.lock();if state.retirement.pools.contains(name) {return Err(DataFlowError::Busy("pool retiring".into()));}
        let pool=state.pools.get(name).filter(|e|e.ready).ok_or_else(||DataFlowError::NotFound("registered pool".into()))?;
        if !pool.value.ownership.is_local() {return Err(invalid("copy-only backing has no local allocation authority"));}
        Ok(pool.value.clone())
    }
    /// Resolve all Global replica targets and page byte sizes for a multi-component
    /// operation under a single registry lock acquisition while preserving exact
    /// model domain admission, retirement, locality, domain, and aligned-group checks.
    pub(super) fn resolve_global_replicas<'a>(&self, targets: &[(&'a str, &'a str)]) -> Result<Vec<(crate::global_param::replicas::ReplicaKey, usize)>> {
        let pool_names: Vec<String> = targets.iter().map(|(pool, _)| (*pool).to_owned()).collect();
        self.management_admission(&pool_names)?;
        let state = self.state.lock();
        let mut checked_domains = std::collections::HashSet::new();
        let mut checked_groups: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut out = Vec::with_capacity(targets.len());
        for &(pool_name, _) in targets {
            if let Some(domain) = state.model_pool_domains.get(pool_name) {
                if checked_domains.insert(domain.as_ptr()) && !domain.iter().all(|key| Self::member_active(&state, key)) {
                    return Err(DataFlowError::Busy("model domain initialization is not complete".into()));
                }
            }
        }
        for &(pool_name, layout) in targets {
            if state.retirement.pools.contains(pool_name) {
                return Err(DataFlowError::Busy("pool retiring".into()));
            }
            let entry = state.pools.get(pool_name).filter(|e| e.ready)
                .ok_or_else(|| DataFlowError::NotFound("registered pool".into()))?;
            let pool = &entry.value;
            if !pool.ownership.is_local() {
                return Err(invalid("copy-only backing has no local allocation authority"));
            }
            if pool.domain != PoolDomain::Global {
                return Err(DataFlowError::Invalid("Global cannot use a Tmp/Weight pool".into()));
            }
            if let Some(group_name) = &pool.aligned_group {
                if checked_groups.insert(group_name.as_str()) {
                    if !state.groups.get(group_name).is_some_and(|group| group.ready) {
                        return Err(DataFlowError::Busy("model component group is not bound".into()));
                    }
                }
            }
            out.push((
                crate::global_param::replicas::ReplicaKey {
                    location: self.location(&pool.config),
                    layout: layout.into(),
                },
                pool.config.page_bytes,
            ));
        }
        Ok(out)
    }
    /// Advisory capacity feedback may race registration retirement. Missing
    /// bindings are no longer capacity dependencies; retiring pools still
    /// contribute their real live-job pressure until physically removed.
    /// Allocation/access retain the strict checks in `pool` above.
    pub fn admission_locations(&self,names:&[String])->std::collections::HashSet<Location> {
        let state=self.state.lock();
        names.iter().filter_map(|name|state.pools.get(name))
            .filter(|entry|entry.ready && entry.value.domain==PoolDomain::Global && entry.value.ownership.is_local())
            .map(|entry|self.location(&entry.value.config)).collect()
    }
    pub fn host_tensor_pool(&self)->Option<RegisteredPool> {
        let state=self.state.lock();state.pools.values().filter(|entry|entry.ready && !state.retirement.pools.contains(&entry.value.config.name) && entry.value.domain==PoolDomain::Tmp
            && matches!(entry.value.config.storage,PoolStorage::Host))
            .min_by_key(|entry|&entry.value.config.name).map(|entry|entry.value.clone())
    }
    pub fn device_tmp_pools(&self)->std::collections::BTreeMap<u32,Location> {
        let state=self.state.lock();
        let mut pools=std::collections::BTreeMap::new();
        for entry in state.pools.values() {
            if entry.ready && !state.retirement.pools.contains(&entry.value.config.name) && entry.value.domain==PoolDomain::Tmp {
                if let PoolStorage::Device {ordinal,..}=entry.value.config.storage {
                    pools.entry(ordinal).or_insert_with(||self.location(&entry.value.config));
                }
            }
        }
        pools
    }
    pub fn ready_local_global_pool(&self, preferred: Option<&str>) -> Option<RegisteredPool> {
        let state = self.state.lock();
        if let Some(name) = preferred {
            return state.pools.get(name)
                .filter(|entry| {
                    entry.ready
                        && !state.retirement.pools.contains(&entry.value.config.name)
                        && entry.value.domain == PoolDomain::Global
                        && entry.value.ownership.is_local()
                })
                .map(|entry| entry.value.clone());
        }
        state.pools.values()
            .filter(|entry| {
                entry.ready
                    && !state.retirement.pools.contains(&entry.value.config.name)
                    && entry.value.domain == PoolDomain::Global
                    && entry.value.ownership.is_local()
            })
            .min_by_key(|entry| (entry.value.aligned_group.is_some(), entry.value.config.page_bytes, &entry.value.config.name))
            .map(|entry| entry.value.clone())
    }
    pub fn ready_aligned_group_pools(&self, group_name: &str) -> Vec<RegisteredPool> {
        let state = self.state.lock();
        let Some(group) = state.groups.get(group_name).filter(|entry| entry.ready) else {
            return Vec::new();
        };
        group.value.iter()
            .filter_map(|key| state.pools.get(key))
            .filter(|entry| entry.ready && !state.retirement.pools.contains(&entry.value.key()))
            .map(|entry| entry.value.clone())
            .collect()
    }
    pub fn require_aligned_ready(&self,pool:&RegisteredPool)->Result<()> {
        if let Some(name)=&pool.aligned_group {
            if !self.state.lock().groups.get(name).is_some_and(|group|group.ready) {return Err(DataFlowError::Busy("model component group is not bound".into()));}
        }Ok(())
    }
    pub fn bind_aligned(&self,name:String,pools:Vec<String>,bind:impl FnOnce(&[Location])->Result<()>)->Result<()> {
        self.bind_slot_group(name,pools.into_iter().map(PoolKey::Local).collect(),false,bind)
    }
    /// Full managed groups are compiled from a complete deployment; callers
    /// cannot submit member subsets or stitch unrelated local slot owners.
    pub(super) fn bind_management_pools(&self,scope:&crate::lifecycle::RequestScope,pools:&[RegisteredPool],mut bind:impl FnMut(&[Location])->Result<()>)->Result<()> {
        if pools.is_empty() {return Err(invalid("management pool registration is empty"));}
        let keys=pools.iter().map(RegisteredPool::key).collect::<Vec<_>>();
        self.state.lock().retirement.validate_workspace_member(scope,&keys)?;
        let mut groups=std::collections::BTreeMap::<String,Vec<PoolKey>>::new();
        for pool in pools {
            if matches!(pool.ownership,PoolOwnership::MasterLocal {..}|PoolOwnership::MasterRemote {..}) {
                let group=pool.aligned_group.as_ref().ok_or_else(||invalid("master pool lacks compiled slot group"))?;
                groups.entry(group.clone()).or_default().push(pool.key());
            }
        }
        for (name,keys) in groups {scope.check()?;self.bind_slot_group(name,keys,true,&mut bind)?;}
        self.state.lock().retirement.validate_workspace_member(scope,&keys)

    }
    fn bind_slot_group(&self,name:String,mut pools:Vec<PoolKey>,managed:bool,bind:impl FnOnce(&[Location])->Result<()>)->Result<()> {
        if name.is_empty() || name.len()>128 || pools.is_empty() || pools.len()>super::models::MAX_MODEL_COMPONENTS {return Err(invalid("aligned model group bounds"));}
        pools.sort();if pools.windows(2).any(|pair|pair[0]==pair[1]) {return Err(invalid("duplicate model component pool"));}
        let locations={
            let mut state=self.state.lock();
            if pools.iter().any(|key|state.retirement.pools.contains(key)) {return Err(DataFlowError::Busy("slot group member retiring".into()));}
            let declared=state.pools.iter().filter(|(_,p)|p.value.aligned_group.as_ref()==Some(&name))
                .map(|(key,_)|key.clone()).collect::<std::collections::BTreeSet<_>>();
            if declared.iter().ne(pools.iter()) {return Err(invalid("aligned group must contain every declared component pool"));}
            let anchor=&state.pools[&pools[0]].value;
            let mut geometry=None;
            let locations=pools.iter().map(|key| {
                let pool=&state.pools[key];
                if !pool.ready || pool.busy {return Err(DataFlowError::Busy("model component pool is still registering".into()));}
                let master=matches!(pool.value.ownership,PoolOwnership::MasterLocal {..}|PoolOwnership::MasterRemote {..});
                if master!=managed || matches!(pool.value.ownership,PoolOwnership::Member {..}) {
                    return Err(invalid("slot group allocation authority differs"));
                }
                if pool.value.load_scope!=anchor.load_scope || pool.value.domain!=anchor.domain
                    || pool.value.ownership.binding()!=anchor.ownership.binding() {
                    return Err(invalid("slot group spans ownership scopes"));
                }
                let current=(pool.value.config.slots,pool.value.config.reserved_prefix_slots);
                if geometry.is_some_and(|g|g!=current) {return Err(invalid("model components have different logical capacity/dummy prefix"));}geometry=Some(current);
                Ok(self.registered_location(&pool.value))
            }).collect::<Result<Vec<_>>>()?;
            if let Some(group)=state.groups.get(&name) {
                if group.value!=pools {return Err(invalid("model group membership changed"));}
                if group.ready {return Ok(());}if group.busy {return Err(DataFlowError::Busy("model group binding".into()));}
            }
            state.groups.insert(name.clone(),Entry {value:pools,ready:false,busy:true});locations
        };
        let result=bind(&locations);
        let mut state=self.state.lock();let group=state.groups.get_mut(&name).expect("binding fences group retirement");
        group.busy=false;group.ready=result.is_ok();result
    }
    pub fn location(&self,pool:&PoolConfig)->Location {
        Location {endpoint:self.endpoint.clone(),epoch:self.epoch,pool:pool.name.clone(),storage:match &pool.storage {
            PoolStorage::Host=>StorageMedium::Host {numa:None,pinned:false},
            PoolStorage::Device {ordinal,..}=>StorageMedium::Device {device:*ordinal},
            PoolStorage::File {volume,..}=>StorageMedium::File {volume:volume.clone()},
        }}
    }
    pub(super) fn registered_location(&self,pool:&RegisteredPool)->Location {
        let mut location=self.location(&pool.config);
        if let PoolOwnership::MasterRemote {endpoint,epoch,..}=&pool.ownership {
            location.endpoint=endpoint.clone();location.epoch=*epoch;
        }
        location
    }
    pub fn identities(&self)->Vec<crate::global_param::replicas::PageIdentity> {
        // Existing in-flight operations still need their provider lease while
        // explicit retirement waits. Stop renewal only after exact withdrawals
        // and backing teardown have committed removal of the resource.
        self.state.lock().resources.values().filter(|e|e.ready).map(|e|identity(&e.value)).collect()
    }
    /// Failed registration remains charged and retryable with identical
    /// geometry: a native backend may already own backing after a later error.
    /// Never release accounting merely because the requesting owner went away.
    pub async fn register<Fut:std::future::Future<Output=Result<()>>>(&self,config:&ServiceConfig,scope:std::sync::Arc<crate::lifecycle::RequestScope>,resources:Vec<ResourceConfig>,pools:Vec<RegisteredPool>,capacity_groups:Vec<String>,
        mut resource_io:impl FnMut(ResourceConfig)->Fut,mut pool_io:impl FnMut(&RegisteredPool,Location)->Result<()>)->Result<()> {
        let limits=config.registration.as_ref().ok_or_else(||invalid("dynamic registration is disabled"))?;
        if (resources.is_empty() && pools.is_empty() && capacity_groups.is_empty()) || resources.len()>64 || pools.len()>64 {return Err(invalid("empty/oversized registration"));}
        if capacity_groups.len()>65 || capacity_groups.iter().any(|name|name.is_empty() || name.len()>512) {return Err(invalid("registration capacity-group bound"));}
        let mut resource_names=std::collections::HashSet::new();let mut pool_names=std::collections::HashSet::new();
        if resources.iter().any(|r|!resource_names.insert(&r.name)) || pools.iter().any(|p|!pool_names.insert(p.key())) {return Err(invalid("duplicate registration name"));}
        let (new_resources,new_pools)={
            let mut state=self.state.lock();
            if resources.iter().any(|r|state.retirement.resources.contains(&r.name)) || pools.iter().any(|p|state.retirement.pools.contains(&p.key())) {
                return Err(DataFlowError::Busy("registration is retiring".into()));
            }
            for pool in &pools {
                pool.config.validate_geometry(config.transfers.max_active_bytes)?;
                if let Some(binding)=pool.ownership.binding() {
                    binding.validate()?;
                    if pool.domain!=PoolDomain::Global {return Err(invalid("managed pool must belong to Global"));}
                    if matches!(pool.ownership,PoolOwnership::Member {..}) && (pool.load_scope.is_some() || pool.aligned_group.is_some()) {
                        return Err(invalid("copy-only backing cannot own local allocation groups"));
                    }
                    if matches!(pool.ownership,PoolOwnership::MasterLocal {..}) && (binding.master_endpoint!=self.endpoint || binding.master_epoch!=self.epoch) {
                        return Err(invalid("managed local pool differs from this master"));
                    }
                }
                if let PoolOwnership::MasterRemote {endpoint,epoch,binding}=&pool.ownership {
                    if endpoint.is_empty() || endpoint.len()>2048 || endpoint.contains('\0') || *epoch==0
                        || endpoint==&self.endpoint || binding.master_endpoint!=self.endpoint || binding.master_epoch!=self.epoch {
                        return Err(invalid("remote slots differ from this master or member identity"));
                    }
                }
                if let Some(group)=&pool.aligned_group {
                    if group.is_empty() || group.len()>128 || pool.domain!=PoolDomain::Global {return Err(invalid("aligned group is for named Global components only"));}
                    if state.groups.get(group).is_some_and(|g|!g.value.contains(&pool.key())) {return Err(invalid("cannot append a component after group binding"));}
                }
            }
            // Validate the complete prospective config before reserving any
            // name. Existing Ready/failed names can only be replayed exactly.
            let mut candidate=config.clone();candidate.resources=state.resources.values().map(|e|e.value.clone()).collect();
            candidate.pools=state.pools.values().filter(|e|!e.value.ownership.is_remote()).map(|e|e.value.config.clone()).collect();
            candidate.pool_domains=state.pools.values().filter(|e|!e.value.ownership.is_remote()).map(|e|(e.value.config.name.clone(),e.value.domain)).collect();
            for r in &resources {if let Some(e)=state.resources.get(&r.name) {if e.value!=*r{return Err(invalid("resource registration changed identity"));}if e.busy{return Err(DataFlowError::Busy("resource registration in progress".into()));}}else{candidate.resources.push(r.clone());}}
            for p in &pools {if let Some(e)=state.pools.get(&p.key()) {if e.value!=*p{return Err(invalid("pool registration changed geometry/domain"));}if e.busy{return Err(DataFlowError::Busy("pool registration in progress".into()));}}else if !p.ownership.is_remote() {candidate.pools.push(p.config.clone());candidate.pool_domains.insert(p.config.name.clone(),p.domain);}}
            candidate.validate()?;
            let remote_slots=state.pools.values().map(|e|&e.value).chain(pools.iter().filter(|p|!state.pools.contains_key(&p.key())))
                .filter(|p|p.ownership.is_remote()).try_fold(0usize,|n,p|n.checked_add(p.config.slots).ok_or_else(||invalid("remote slot capacity overflow")))?;
            let pool_count=state.pools.len()+pools.iter().filter(|p|!state.pools.contains_key(&p.key())).count();
            if candidate.resources.len()>limits.max_resources || pool_count>limits.max_pools {return Err(invalid("registered resource/pool capacity"));}
            let (mut slots,mut device,mut file)=(remote_slots,0usize,0usize);
            for p in &candidate.pools {let bytes=p.slots.checked_mul(p.page_bytes).ok_or_else(||invalid("pool bytes overflow"))?;
                slots=slots.checked_add(p.slots).ok_or_else(||invalid("pool slots overflow"))?;
                let total=match p.storage {PoolStorage::Device {..}=>Some(&mut device),PoolStorage::File {..}=>Some(&mut file),_=>None};
                if let Some(total)=total {*total=total.checked_add(bytes).ok_or_else(||invalid("physical bytes overflow"))?;}}
            if slots>limits.max_slots || device>limits.max_device_bytes || file>limits.max_file_bytes {
                return Err(invalid(&format!("dynamic physical capacity exceeded: slots={slots}/{} device_bytes={device}/{} file_bytes={file}/{} (includes existing pools)",
                    limits.max_slots,limits.max_device_bytes,limits.max_file_bytes)));
            }
            state.retirement.register(scope,resources.iter().map(|r|r.name.clone()),pools.iter().map(RegisteredPool::key),capacity_groups)?;
            let mut new_resources=Vec::new();let mut new_pools=Vec::new();
            for r in resources {let e=state.resources.entry(r.name.clone()).or_insert(Entry {value:r,ready:false,busy:false});if !e.ready {e.busy=true;new_resources.push(e.value.clone());}}
            for p in pools {let e=state.pools.entry(p.key()).or_insert(Entry {value:p,ready:false,busy:false});if !e.ready {e.busy=true;new_pools.push(e.value.clone());}}
            (new_resources,new_pools)
        };
        // Finish every reserved item even after one fails. This is a batch of
        // independent immutable registrations, not a rollbackable allocation.
        let mut error=None;
        for r in new_resources {let name=r.name.clone();let result=resource_io(r).await;let mut state=self.state.lock();let e=state.resources.get_mut(&name).unwrap();e.busy=false;e.ready=result.is_ok();if error.is_none(){error=result.err();}}
        for p in new_pools {let result=pool_io(&p,self.registered_location(&p));let mut state=self.state.lock();let e=state.pools.get_mut(&p.key()).unwrap();e.busy=false;e.ready=result.is_ok();if error.is_none(){error=result.err();}}
        match error {Some(e)=>Err(e),None=>Ok(())}
    }
}
pub(super) fn identity(r:&ResourceConfig)->crate::global_param::replicas::PageIdentity {
    crate::global_param::replicas::PageIdentity {parameter:r.parameter.clone().into(),revision:r.revision.clone().into(),schema:r.schema.clone().into(),component:r.components[0].clone().into(),page_id:0}
}

#[cfg(test)]
#[path="registry_page_tests.rs"] mod page_tests;

impl Registry {
    pub(super) fn landing_copy(&self,copy:super::transfers::RequestLandingCopy)->Result<crate::global_param::transfers::LandingCopy> {
        let (registered,_)=self.page(&copy.resource,&copy.page.component,copy.page.page_id)?;
        if registered!=copy.page {return Err(DataFlowError::Invalid("landing source identity differs from target registered resource".into()));}
        Ok(crate::global_param::transfers::LandingCopy {page:copy.page,sources:copy.sources,
            participant:copy.participant,branch:copy.branch,index:copy.index,
            byte_offset:copy.byte_offset,byte_length:copy.byte_length})
    }
}

impl Registry {
    /// Resolve physical model membership from the original frozen allocation,
    /// not a caller-supplied layout string or synthetic canonical page.
    pub(super) fn frozen_component(&self,binding:&super::transfers::FrozenComponentBinding,
        row:&super::remote::FrozenRangeDescriptor)->Result<super::remote::FrozenComponentRegistration> {
        let resource=self.resource(&binding.resource)?;
        let layout=resource.component_layouts.get(&binding.component)
            .ok_or_else(||invalid("frozen source requires a registered physical component layout"))?;
        if row.immutable_identity.as_ref().is_some_and(|identity|
            identity.parameter.as_ref()!=resource.parameter.as_str() || identity.revision.as_ref()!=resource.revision.as_str()
            || identity.schema.as_ref()!=resource.schema.as_str() || identity.component.as_ref()!=binding.component.as_str()) {
            return Err(invalid("retained source identity differs from registered component"));
        }
        let pool=self.pool(&row.allocation.location.pool)?;
        let location=self.location(&pool.config);
        if row.replica.location!=location || row.allocation.location!=location || row.replica.layout!=resource.layout
            || row.allocation.bytes!=layout.compile(super::models::layout_limits()).map_err(|e|invalid(&e.to_string()))?.bytes() as usize {
            return Err(invalid("frozen source differs from registered component geometry"));
        }
        let models=self.models(&resource.parameter,&resource.revision);
        if !models.iter().any(|model|model.resource==resource && model.rank==row.participant.rank
            && model.components.iter().any(|component|component.component==binding.component
                && component.pool==pool.config.name && component.layout==*layout)) {
            return Err(invalid("frozen source has no matching native model participant/component"));
        }
        Ok(super::remote::FrozenComponentRegistration {resource:resource.name.clone(),component:binding.component.clone(),
            parameter:resource.parameter.clone(),revision:resource.revision.clone(),schema:resource.schema.clone(),layout:layout.clone()})
    }
}

impl RegisteredPool {
    pub(super) fn physical_config(&self)->crate::memory::PhysicalPoolConfig {
        use crate::memory::PhysicalPoolConfig;
        match &self.config.storage {
            PoolStorage::Host=>PhysicalPoolConfig::Host,
            PoolStorage::Device {kind,..} if self.domain==PoolDomain::Weight=>PhysicalPoolConfig::DeviceOnDemand {kind:*kind},
            PoolStorage::Device {kind,..}=>PhysicalPoolConfig::Device {kind:*kind},
            PoolStorage::File {directory,durability,..}=>PhysicalPoolConfig::File {directory:directory.clone(),durability:*durability},
        }
    }
}

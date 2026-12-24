//! Canonical publication geometry is projected from validated resource plans,
//! never from a business-provided rank or completion list.
use super::resource_prepare::{PreparedResourceSchema,RegisteredPrepareTarget};
use crate::{DataFlowError,Result,lifecycle::OwnerToken,
    global_param::{sessions::SessionResources,transfers::{PhysicalTransfers,PublicationContextAdmission,
        PublicationContextDeclaration,PublicationContextRef,PublicationContextLane,PublicationAllocation,
        PublicationDomain,PublicationKind,PublicationIdentity,PublicationLane}},
    service::resource_prepare::{ResourcePublicationContext}};
use std::{collections::BTreeMap,sync::Arc};
use serde_json::{json,Value};
pub(super) struct PreparedPublicationContext {
    pub admission:PublicationContextAdmission,pub reference:PublicationContextRef,
    pub workers:BTreeMap<u32,u32>,pub engine_lane:u32,
    allocation_domains:Vec<PublicationDomain>,
}
fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}
pub(super) fn prepare_context(runtime:&super::ServiceRuntime,owner:OwnerToken,request:u64,schema:&PreparedResourceSchema)->Result<Option<PreparedPublicationContext>> {
    let Some(context)=&schema.declaration.publication_context else{return Ok(None)};
    let d=&schema.declaration;
    let mut allocations=d.allocation_operation.into_iter().collect::<Vec<_>>();
    allocations.extend(d.existing_allocations.iter().map(|a|a.operation));
    allocations.sort_unstable();allocations.dedup();
    let allocations=allocations.into_iter().map(|operation|PublicationAllocation {request,operation}).collect();
let mut registered_kv=Vec::new();
if !matches!(context,ResourcePublicationContext::CreateDeclared {use_prepare_kv:false,..}) {if let Some(kv)=&d.kv {registered_kv.push((kv,std::borrow::Cow::Borrowed(schema.kv_targets.as_slice())));}}
let allocation_domains=current_domains(schema)?;
if let ResourcePublicationContext::CreateDeclared {kv,use_prepare_kv,..}=context {
    if *use_prepare_kv && (!kv.is_empty() || d.kv.is_none()) {return Err(invalid("publication declared roster bounds"));}
    if !*use_prepare_kv && (kv.len()>64 || kv.is_empty()) {return Err(invalid("publication declared roster bounds"));}
    let mut resources=std::collections::HashMap::new();let mut pools=Vec::new();
    for config in kv {
        config.writer_groups()?;
        let components=if config.components.is_empty() {std::borrow::Cow::Owned(vec![crate::service::models::NativeKvComponent {
            component:config.component.clone(),pool:config.pool.clone().ok_or_else(||invalid("declared KV pool absent"))?,
            rank:config.rank.unwrap_or(crate::global_param::request_refs::RankComponent {rank:0,component:0}),resource:None,page_stripe:None}])}else{std::borrow::Cow::Borrowed(config.components.as_slice())};
        if components.is_empty() || components.len()>crate::types::MAX_MODEL_COMPONENTS {return Err(invalid("declared KV component bounds"));}
        let pages=components.iter().map(|component|
            runtime.page_cached(&mut resources,component.resource.as_deref().unwrap_or(&config.resource),&component.component,0)
        ).collect::<Result<Vec<_>>>()?;
        let replicas=runtime.replicas(components.iter().zip(&pages)
            .map(|(component,(_,layout))|(component.pool.as_str(),layout.as_str())))?;
        let mut targets=Vec::new();
        for ((component,(template,_)),target) in components.iter().zip(pages).zip(replicas) {
            pools.push(component.pool.clone());
            targets.push(RegisteredPrepareTarget {template,target,page_bytes:runtime.pool_config(&component.pool)?.page_bytes,token_major_contiguous:false,page_stripe:component.effective_page_stripe()});
        }
        registered_kv.push((config,std::borrow::Cow::Owned(targets)));
    }
    if !pools.is_empty() {
        runtime.registry.check_model_admission(&pools)?;
    }
}
match context {

        ResourcePublicationContext::Join {lane}=> {
            if lane.owner!=owner {return Err(invalid("publication context owner differs from resource owner"));}
            let fixed=runtime.transfers.publication_context_declaration(PublicationContextRef {owner:lane.owner,request:lane.request,context:lane.context})?;
            project_current_domains(&allocation_domains,&fixed)?;
            Ok(Some(PreparedPublicationContext {admission:PublicationContextAdmission::Join {lane:*lane,allocations},
                reference:PublicationContextRef {owner:lane.owner,request:lane.request,context:lane.context},workers:BTreeMap::new(),engine_lane:lane.lane,allocation_domains}))
        },
        ResourcePublicationContext::Create {operation}|ResourcePublicationContext::CreateDeclared {operation,..}=> {
            if *operation==0 {return Err(invalid("publication context operation is zero"));}
            let mut domains=Vec::new();let mut ranks:BTreeMap<u32,Vec<PublicationDomain>>=BTreeMap::new();
            for (kv,targets) in &registered_kv {
                if kv.components.is_empty() {
                    if kv.token_component_indices()?.contains(&0) {
                    if let Some(target)=targets.first() {
                        let rank=kv.rank.map_or(0,|rank|rank.rank);
                        ranks.entry(rank).or_default().push(PublicationDomain {kind:PublicationKind::Kv,resource:target.template.parameter.to_string(),component:target.template.component.to_string(),rank,identity:None});
                    }
                    }
                }else {
                    if kv.components.len()!=targets.len() {return Err(invalid("publication KV target geometry"));}
                    for index in kv.token_component_indices()? {
                        let component=kv.components.get(index).ok_or_else(||invalid("publication token component index"))?;
                        let target=targets.get(index).ok_or_else(||invalid("publication token target index"))?;
                        let rank=component.rank.rank;
                        ranks.entry(rank).or_default().push(PublicationDomain {kind:PublicationKind::Kv,resource:target.template.parameter.to_string(),component:target.template.component.to_string(),rank,identity:None});
                    }
                }
            }
            for row in ranks.values() {domains.extend(row.iter().cloned());}
            if domains.is_empty() {return Err(invalid("publication context has no registered domains"));}
            domains.sort();domains.dedup();let mut lanes=vec![PublicationLane {lane:0,domains}];let mut workers=BTreeMap::new();
// Resource geometry does not imply a worker participant. Direct
// native guards can all be owned by the engine lane.
if let ResourcePublicationContext::CreateDeclared {worker_ranks,..}=context {
    let selected=worker_ranks.iter().copied().collect::<std::collections::BTreeSet<_>>();
    if selected.len()!=worker_ranks.len() || selected.iter().any(|rank|!ranks.contains_key(rank)) {
        return Err(invalid("publication worker roster differs from registered ranks"));
    }
    ranks.retain(|rank,_|selected.contains(rank));
}
for (index,(rank,mut domains)) in ranks.into_iter().enumerate() {

                let lane=u32::try_from(index).ok().and_then(|n|n.checked_add(1)).ok_or_else(||invalid("publication lane overflow"))?;
                domains.sort();domains.dedup();workers.insert(rank,lane);lanes.push(PublicationLane {lane,domains});
            }
            if matches!(context,ResourcePublicationContext::CreateDeclared {..}) {
                project_current_domains(&allocation_domains,&PublicationContextDeclaration {lanes:lanes.clone(),allocations:allocations.clone()})?;
            }
            Ok(Some(PreparedPublicationContext {reference:PublicationContextRef {owner,request,context:*operation},workers,engine_lane:0,allocation_domains,
                admission:PublicationContextAdmission::Create {context:*operation,declaration:PublicationContextDeclaration {lanes,allocations}}}))
        },
    }
}
fn current_domains(schema:&PreparedResourceSchema)->Result<Vec<PublicationDomain>> {
    let mut domains=Vec::new();
    if let Some(kv)=&schema.declaration.kv {
        for index in kv.token_component_indices()? {
            let target=schema.kv_targets.get(index).ok_or_else(||invalid("current KV token target absent"))?;
            let rank=if kv.components.is_empty() {kv.rank.map_or(0,|rank|rank.rank)}else {
                kv.components.get(index).ok_or_else(||invalid("current KV token component absent"))?.rank.rank
            };
            domains.push(PublicationDomain {kind:PublicationKind::Kv,resource:target.template.parameter.to_string(),component:target.template.component.to_string(),rank,identity:None});
        }
    }
    domains.sort();domains.dedup();Ok(domains)
}
fn project_current_domains(current:&[PublicationDomain],canonical:&PublicationContextDeclaration)->Result<Vec<PublicationDomain>> {
    let mut index = ahash::AHashMap::with_capacity(
        canonical.lanes.iter().map(|lane| lane.domains.len()).sum(),
    );
    for domain in canonical.lanes.iter().flat_map(|lane| &lane.domains) {
        index
            .entry((domain.kind, domain.resource.as_str(), domain.component.as_str(), domain.rank))
            .or_insert(domain);
    }
    current.iter().map(|requested| {
        index
            .get(&(requested.kind, requested.resource.as_str(), requested.component.as_str(), requested.rank))
            .copied()
            .cloned()
            .ok_or_else(||invalid("joined allocation domain absent from fixed publication roster"))
    }).collect()
}
impl PreparedPublicationContext {
    // Return the same immutable declaration used to shape this wire receipt.
    // The caller needs it for geometry too; querying again would clone the
    // complete roster under the scheduler lock without a new authority check
    // at the actual mutation. Geometry methods retain those live checks.
    pub(super) fn bind(&self,transfers:&PhysicalTransfers,resources:Option<&Arc<SessionResources>>)->Result<(Value,PublicationContextDeclaration)> {
        let (declaration, allocation_domains) = self.bind_canonical(transfers, resources)?;
        let wire = json!({
            "reference": self.reference,
            "declaration": declaration,
            "allocation_domains": allocation_domains,
            "engine_lane": PublicationContextLane {
                owner: self.reference.owner,
                request: self.reference.request,
                context: self.reference.context,
                lane: self.engine_lane,
            },
            "worker_lanes": self.workers,
        });
        Ok((wire, declaration))
    }
    pub(super) fn bind_compact(
        &self,
        transfers: &PhysicalTransfers,
        resources: Option<&Arc<SessionResources>>,
    ) -> Result<(crate::service::resource_prepare::CompactPublicationContext, PublicationContextDeclaration)> {
        let (declaration, allocation_domains) = self.bind_canonical(transfers, resources)?;
        let engine_lane = PublicationContextLane {
            owner: self.reference.owner,
            request: self.reference.request,
            context: self.reference.context,
            lane: self.engine_lane,
        };
        let compact = crate::service::resource_prepare::CompactPublicationContext::from_parts(
            self.reference,
            &declaration,
            &allocation_domains,
            engine_lane,
            self.workers.clone(),
        );
        Ok((compact, declaration))
    }
    fn bind_canonical(
        &self,
        transfers: &PhysicalTransfers,
        resources: Option<&Arc<SessionResources>>,
    ) -> Result<(PublicationContextDeclaration, Vec<PublicationDomain>)> {
        if let PublicationContextAdmission::Create {declaration,..}=&self.admission {
            let identity=if let Some(resources)=resources {
                let source=resources.identity()?;
                PublicationIdentity::Session {epoch:source.session.epoch,instance:source.session.instance,id:source.session.id,version:source.version}
            }else {PublicationIdentity::Request {owner_id:self.reference.owner.id,owner_epoch:self.reference.owner.epoch,
                request:self.reference.request,context:self.reference.context}};
            let mut canonical=declaration.clone();
            for lane in &mut canonical.lanes {for domain in &mut lane.domains {domain.identity=Some(identity.clone());}}
            let handle=transfers.publication_context_handle(self.reference)?;
            transfers.bind_publication_context(&handle,canonical)?;
        }
        let declaration=transfers.publication_context_declaration(self.reference)?;
        if matches!(self.admission,PublicationContextAdmission::Join {..}) {
            if let Some(resources)=resources {
                let source=resources.identity()?;
                for domain in declaration.lanes.iter().flat_map(|lane|&lane.domains) {
                    match &domain.identity {
                        Some(PublicationIdentity::Session {epoch,instance,id,..})
                            if (*epoch,*instance,*id)==(source.session.epoch,source.session.instance,source.session.id)=>{},
                        _=>return Err(invalid("joined publication context belongs to another session incarnation")),
                    }
                }
            }
        }
// Expected ranges may use these current registered domains even when
// no writable slots exist. They are not accepted publication evidence.
let allocation_domains=project_current_domains(&self.allocation_domains,&declaration)?;
        Ok((declaration, allocation_domains))
    }
}

/// Borrow the existing allocator authority before admission. Numeric wire IDs
/// never prove an allocation's scope, target, physical shape or liveness.
pub(super) fn borrow_existing(schema:&PreparedResourceSchema,scope:&Arc<crate::lifecycle::RequestScope>,
    refs:&crate::global_param::request_refs::GlobalRequestRefs)
    ->Result<Vec<(PublicationAllocation,crate::global_param::request_refs::AllocationBorrow<crate::global_param::request_refs::PreparedAllocationGroup>)>> {
    let mut out=Vec::new();
    for reference in &schema.declaration.existing_allocations {
        if reference.request!=scope.request() || Some(reference.operation)==schema.declaration.allocation_operation {
            return Err(invalid("existing allocation must belong to the original preparation request"));
        }
        let group=refs.borrow_allocation_group(scope,reference.operation)?;
        let branches=group.branches()?;
        let independent=schema.declaration.kv.as_ref().is_some_and(|kv|kv.independent_groups);
        let striped=schema.declaration.kv.as_ref().is_some_and(|kv|kv.has_striped_token_components());
        if !independent && !striped && branches.len()!=schema.kv_targets.len() {
            return Err(invalid("existing allocation branch geometry"));
        }
        if (independent || striped) && (branches.is_empty() || branches.len()>schema.kv_targets.len()) {
            return Err(invalid("existing allocation branch geometry"));
        }
        let mut seen=std::collections::BTreeSet::new();
        for (branch,allocation) in branches {
            let index=usize::try_from(*branch).map_err(|_|invalid("existing allocation branch overflow"))?;
            let target=schema.kv_targets.get(index).ok_or_else(||invalid("existing allocation branch absent"))?;
            if !seen.insert(index) || allocation.target()?!=&target.target
                || allocation.allocations()?.iter().any(|a|a.bytes!=target.page_bytes) {
                return Err(invalid("existing allocation differs from registered KV target"));
            }
            allocation.assignment()?;
        }
        if independent && !striped {
            if let Some(kv)=&schema.declaration.kv {
                let required=kv.token_component_indices()?;
                if required.iter().any(|index|!seen.contains(index)) {
                    return Err(invalid("existing allocation branch geometry"));
                }
            }
        }
        out.push((*reference,group));
    }
    Ok(out)
}

#[cfg(test)]
mod fixed_roster_tests {
    use super::*;
    fn domain(resource:&str,rank:u32)->PublicationDomain {PublicationDomain {kind:PublicationKind::Kv,
        resource:resource.into(),component:"keys".into(),rank,identity:None}}
    #[test]
    fn current_allocation_projection_preserves_registered_domain_and_rejects_new_rank() {
        let mut first=domain("registered-a",0);first.identity=Some(PublicationIdentity::Request {owner_id:1,owner_epoch:2,request:3,context:4});
        let mut second=domain("registered-b",1);second.identity=first.identity.clone();
        let fixed=PublicationContextDeclaration {lanes:vec![PublicationLane {lane:0,domains:vec![first.clone(),second.clone()]}],allocations:vec![]};
        assert_eq!(project_current_domains(&[domain("registered-b",1)],&fixed).unwrap(),vec![second]);
        assert!(project_current_domains(&[domain("registered-b",0)],&fixed).is_err());
        assert!(project_current_domains(&[domain("registered-c",1)],&fixed).is_err());
        assert_eq!(fixed.lanes[0].domains.len(),2,"Join must not extend original roster");
    }
}

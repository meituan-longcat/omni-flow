// Registered schema projection for the canonical resource-preparation job.
// No IO, allocator, request registry or lifecycle authority lives here.
use crate::{types::{DataFlowError,Result},lifecycle::OwnerToken,
    global_param::{allocation_group::{AllocationBranch,AllocationGroup},
        allocation_plan::AllocationPlan,replicas::{PageIdentity,ReplicaKey},
        resource_prepare::{ResourceDemand,aligned_workspace_slots,component_intents},
        request_refs::RankComponent},
    service::resource_prepare::*};
use std::collections::HashSet;

fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}

#[derive(Clone)]
pub(crate) struct RegisteredPrepareTarget {
    pub template:PageIdentity,pub target:ReplicaKey,pub page_bytes:usize,pub token_major_contiguous:bool,
    pub page_stripe:crate::service::models::PageStripe,
}
impl RegisteredPrepareTarget {
    pub(super) fn branch_with_cow_bytes(&self,branch:usize,ids:Vec<u64>,cow:Option<u64>,scratch:usize,cow_valid_bytes:Option<usize>)->Result<AllocationBranch> {
        let mut plan=AllocationPlan::from_shared_ids(
            &self.template,self.target.clone(),self.target.clone(),self.page_bytes,
            ids.into(),cow,scratch)?;
        if let Some(bytes)=cow_valid_bytes {
            if bytes>self.page_bytes {
                return Err(invalid("COW valid byte bound exceeds target page_bytes"));
            }
            if !plan.cow_sources.is_empty() {
                plan.cow_copy_bytes=vec![Some(bytes); plan.cow_sources.len()];
            }
        }
        Ok(AllocationBranch {branch:branch as u64,plan})
    }
    pub(super) fn slice_token_intent_at(
        &self,
        token: &crate::global_param::allocation_plan::PageAllocationIntent,
        workspace: usize,
        origin_pages: usize,
    ) -> Result<crate::global_param::allocation_plan::PageAllocationIntent> {
        let stripe = self.page_stripe;
        if stripe.is_full() {
            let private_pages = token.private_pages.checked_add(workspace)
                .ok_or_else(||invalid("striped workspace capacity overflow"))?;
            return Ok(crate::global_param::allocation_plan::PageAllocationIntent {
                read_page_ids: token.read_page_ids.clone(),
                cow_source_page_id: token.cow_source_page_id,
                private_pages,
                cow_valid_bytes: token.cow_valid_bytes,
            });
        }
        let full = token.read_page_ids.len();
        let has_cow = token.cow_source_page_id.is_some();
        let total_resident = full.checked_add(usize::from(has_cow))
            .and_then(|n| n.checked_add(token.private_pages))
            .ok_or_else(||invalid("striped token page count overflow"))?;
        let shifted = crate::service::models::PageStripe {
            stride: stripe.stride,
            first: ((stripe.first as usize + stripe.stride as usize - (origin_pages % stripe.stride as usize)) % stripe.stride as usize) as u32,
        };
        let owned_reads = shifted.filter_pages(&token.read_page_ids);
        let owned_cow = if has_cow && shifted.owns(full) { token.cow_source_page_id } else { None };
        let owned_cow_bytes = if owned_cow.is_some() { token.cow_valid_bytes } else { None };
        let owned_resident = shifted.owned_count(total_resident);
        let occupied = owned_reads.len() + usize::from(owned_cow.is_some());
        let _ = owned_resident
            .checked_sub(occupied)
            .ok_or_else(|| invalid("striped token prefix exceeds capacity"))?;
        let total_with_workspace = total_resident
            .checked_add(workspace)
            .ok_or_else(||invalid("striped workspace capacity overflow"))?;
        let owned_private = shifted
            .owned_count(total_with_workspace)
            .checked_sub(occupied)
            .ok_or_else(|| invalid("striped token prefix exceeds capacity"))?;
        Ok(crate::global_param::allocation_plan::PageAllocationIntent {
            read_page_ids: owned_reads,
            cow_source_page_id: owned_cow,
            private_pages: owned_private,
            cow_valid_bytes: owned_cow_bytes,
        })
    }
}
/// Values supplied by the committed source's original result, never decoded
/// from a caller's asserted hit/snapshot.
pub(crate) struct ResolvedPreparationInput {
    pub total_len:usize,pub kv_hit_len:usize,
    pub content_page_ids:Vec<u64>,
}
pub(crate) struct PreparedResourceSchema {
    pub declaration:ResourcePrepareRequest,
    pub kv_targets:Vec<RegisteredPrepareTarget>,
}
pub(crate) struct ResolvedResourcePreparation {
    pub prefix_len:usize,pub capacity_rows:usize,pub resource_demands:Vec<ResourceDemand>,
    pub kv_allocation:Option<AllocationGroup>,
}

impl PreparedResourceSchema {
    /// Immutable replay material only. The scheduler separately digests each
    /// source plan and every operation ID in the atomic preparation admission.
    pub fn identity(&self)->Result<serde_json::Value> {
        let d=&self.declaration;
        let targets=self.kv_targets.iter().map(|target|(&target.template,&target.target,target.page_bytes)).collect::<Vec<_>>();
        Ok(serde_json::json!({"source_operation":d.source_operation,"allocation_operation":d.allocation_operation,
            "existing_serving":d.existing_serving,"existing_allocations":d.existing_allocations,"receipt_operation":d.receipt_operation,"publication_context":d.publication_context,"source":d.source,"kv":d.kv,"page_size":d.page_size,
            "kv_options":d.kv_options,"allocation_budget":d.allocation_budget,"prefix":d.prefix,"demands":d.demands,"demand_policy":d.demand_policy,"session_activation":d.session_activation,"targets":targets}))
    }
    pub fn identity_encoded(&self)->Result<std::sync::Arc<[u8]>> {
        #[derive(serde::Serialize)]
        struct SchemaIdentityWire<'a> {
            source_operation: u64,
            allocation_operation: Option<u64>,
            existing_serving: &'a [ResourceServingAdmission],
            existing_allocations: &'a [crate::global_param::transfers::PublicationAllocation],
            receipt_operation: u64,
            publication_context: &'a Option<ResourcePublicationContext>,
            source: &'a ResourcePrepareSource,
            kv: &'a Option<crate::service::models::NativeKvConfig>,
            page_size: usize,
            kv_options: &'a Option<ResourceKvPreparation>,
            allocation_budget: usize,
            prefix: &'a ResourcePrefixPolicy,
            demands: &'a [ResourceDemand],
            demand_policy: &'a Option<ResourceDemandPolicy>,
            session_activation: &'a Option<ResourceSessionActivation>,
            targets: Vec<(&'a PageIdentity, &'a ReplicaKey, usize)>,
        }
        let decl=&self.declaration;
        let targets=self.kv_targets.iter().map(|target|(&target.template,&target.target,target.page_bytes)).collect();
        let wire=SchemaIdentityWire {
            source_operation:decl.source_operation,
            allocation_operation:decl.allocation_operation,
            existing_serving:&decl.existing_serving,
            existing_allocations:&decl.existing_allocations,
            receipt_operation:decl.receipt_operation,
            publication_context:&decl.publication_context,
            source:&decl.source,
            kv:&decl.kv,
            page_size:decl.page_size,
            kv_options:&decl.kv_options,
            allocation_budget:decl.allocation_budget,
            prefix:&decl.prefix,
            demands:&decl.demands,
            demand_policy:&decl.demand_policy,
            session_activation:&decl.session_activation,
            targets,
        };
        let mut bytes=Vec::with_capacity(8192);
        serde_json::to_writer(&mut bytes,&wire)?;
        Ok(std::sync::Arc::from(bytes))
    }
    #[cfg(test)]
    fn frozen_identity_oracle(&self)->Result<serde_json::Value> {
        self.identity()
    }
    #[cfg(test)]
    pub fn resolve(&self,owner:OwnerToken,request:u64,input:&ResolvedPreparationInput)->Result<ResolvedResourcePreparation> {
        self.resolve_with_checkpoint(owner,request,input,false)
    }
    pub(super) fn resolve_with_checkpoint(&self,owner:OwnerToken,request:u64,input:&ResolvedPreparationInput,checkpoint_ready:bool)->Result<ResolvedResourcePreparation> {
        self.resolve_with_checkpoint_at(owner, request, input, checkpoint_ready, 0)
    }
    pub(super) fn resolve_with_checkpoint_at(&self,owner:OwnerToken,request:u64,input:&ResolvedPreparationInput,checkpoint_ready:bool,origin_pages:usize)->Result<ResolvedResourcePreparation> {
        if request==0 || owner.id==0 || owner.epoch==0 {return Err(invalid("resource preparation owner/request"));}
        let d=&self.declaration;
        let ordinary_capacity=input.total_len.checked_add(d.allocation_budget)
            .ok_or_else(||invalid("resource preparation capacity overflow"))?;
        let extension=d.kv_options.as_ref().and_then(|options|options.extension.as_ref());
        if let Some(extension)=extension {
            if extension.rows==0 || extension.rows>16_777_216 || extension.rows%d.page_size!=0
                || extension.predecessor.request!=request || extension.predecessor.operation==0
                || !matches!(d.prefix,ResourcePrefixPolicy::Exact {rows:0}) || d.allocation_operation.is_none()
                || d.kv.is_none() || d.allocation_budget!=0
                || d.kv_options.as_ref().is_some_and(|options|options.rewrite_last_full || options.clip_source_page_id.is_some()
                    || options.reuse.is_some() || options.checkpoint_operation.is_some()) {
                return Err(invalid("invalid original allocation extension declaration"));
            }
        }
        let capacity_rows=extension.map_or(ordinary_capacity,|extension|extension.rows);
        if input.kv_hit_len>input.total_len {
            return Err(invalid("resource preparation source boundary"));
        }
        let options=d.kv_options.clone().unwrap_or_default();
        if checkpoint_ready!=options.checkpoint_operation.is_some() {return Err(invalid("checkpoint authority was not resolved"));}
        let available=if d.kv.is_some() {input.kv_hit_len}else{0};
        let prefix_len=match &d.prefix {
            ResourcePrefixPolicy::MaxAvailable {limit,min_forward_rows}=>
                available.min(limit.unwrap_or(input.total_len)).min(input.total_len.saturating_sub(*min_forward_rows)),
            ResourcePrefixPolicy::Declared {constraints}=>constraints.select(input.total_len,available)?,
            ResourcePrefixPolicy::Exact {rows}=>{
                if *rows>available && !(options.clip_source_page_id.is_some() && *rows%d.page_size!=0 && *rows/d.page_size<=available/d.page_size) {return Err(invalid("selected prefix exceeds held KV"));}*rows
            },
        };
        // Demand depends on the FINAL selected prefix, not an earlier match.
        // No wire flag can supply checkpoint authority. Warm independent state
        // remains rejected until the original acquired checkpoint joins this DAG.
        let mut resource_demands=match &d.demand_policy {
            Some(declaration)=>{
                if !d.demands.is_empty() || d.kv.is_none() || d.allocation_operation.is_none() {
                    return Err(invalid("resource policy requires an exclusive KV allocation demand declaration"));
                }
                let samples=declaration.allocation_samples.unwrap_or(d.allocation_budget);
                if samples>d.allocation_budget {return Err(invalid("demand output budget exceeds allocation capacity budget"));}
                declaration.policy.execution_demands(input.total_len,prefix_len,samples,checkpoint_ready,
                    declaration.retained_context).map_err(|error|invalid(&error.to_string()))?
            },None=>d.demands.clone(),
        };
        let kv_allocation=match (&d.kv,d.allocation_operation) {
            (Some(kv),Some(_))=>{
                if prefix_len>input.total_len {return Err(invalid("selected prefix exceeds held input"));}
                if prefix_len>capacity_rows {return Err(invalid("selected prefix exceeds allocation capacity"));}
                if options.clip_source_page_id.is_some() && (prefix_len%d.page_size==0 || input.kv_hit_len/d.page_size<prefix_len/d.page_size) {
                    return Err(invalid("clipped source requires held full prefix and residual boundary"));
                }
                if kv.independent_groups && (options.clip_source_page_id.is_some() || options.rewrite_last_full) {
                    return Err(invalid("independent groups cannot use token-only rewrite policy"));
                }
                let full=prefix_len/d.page_size;
                let residual_tokens=prefix_len%d.page_size;
                let ids=input.content_page_ids.get(..full).ok_or_else(||invalid("held KV prefix is incomplete"))?.to_vec();
                let cow=if residual_tokens!=0 {Some(match options.clip_source_page_id {
                    Some(id)=>id,None=>*input.content_page_ids.get(full).ok_or_else(||invalid("held residual KV source is absent"))?,
                })} else {None};
                let mut token=crate::global_param::allocation_plan::PageAllocationIntent::contiguous(
                    ids,capacity_rows.div_ceil(d.page_size),cow,options.rewrite_last_full)?;
                // Compute Tier-2 valid-prefix COW byte cap for partial KV pages
                // strictly when the component's compiled layout is token-major
                // contiguous (prod(sub_axes) == 1 under L1Block). Non-token-major
                // multi-sub-axis L1Block pages interleave sub-axes outside T and
                // MUST copy full page_bytes to avoid truncating later layers/V.
                let cow_bytes_for_target=|target:&RegisteredPrepareTarget,has_cow:bool|->Option<usize> {
                    if !has_cow || !target.token_major_contiguous || residual_tokens==0 || target.page_bytes%d.page_size!=0 {
                        return None;
                    }
                    let bytes_per_tok=target.page_bytes/d.page_size;
                    residual_tokens.checked_mul(bytes_per_tok).filter(|&b| b>0 && b<target.page_bytes)
                };
                if let ResourcePrepareSource::StaticIntent {intent,..}=&d.source {
                    token=crate::global_param::resource_prepare::select_static_intent(intent,d.page_size,input.kv_hit_len,prefix_len)?;
                }
                let branches=if kv.independent_groups {
                    // Only the original completed checkpoint read authorizes warm state.
                    let token_set:HashSet<usize>=kv.token_component_indices()?.into_iter().collect();
                    let token_ws = kv.token_workspace_slots_from_demands(&resource_demands);
                    component_intents(kv,&token,&resource_demands,checkpoint_ready)?.into_iter().filter_map(|selected| {
                        let target=&self.kv_targets[selected.component_index];
                        let intent = if token_set.contains(&selected.component_index) && !target.page_stripe.is_full() {
                            match target.slice_token_intent_at(&token, token_ws, origin_pages) {
                                Ok(sliced) => sliced,
                                Err(err) => return Some(Err(err)),
                            }
                        } else {
                            selected.intent
                        };
                        let cow_bytes=intent.cow_valid_bytes.or_else(||cow_bytes_for_target(target,intent.cow_source_page_id.is_some()));
                        (!intent.read_page_ids.is_empty() || intent.cow_source_page_id.is_some() || intent.private_pages>0)
                            .then(||target.branch_with_cow_bytes(selected.component_index,
                                intent.read_page_ids,intent.cow_source_page_id,intent.private_pages,cow_bytes))
                    }).collect::<Result<Vec<_>>>()?
                } else {
                    let resident=capacity_rows.div_ceil(d.page_size);
                    let workspace=aligned_workspace_slots(kv,resident,&resource_demands)?;
                    let has_stripes=self.kv_targets.iter().any(|t|!t.page_stripe.is_full());
                    if !has_stripes {
                        token.private_pages=token.private_pages.checked_add(workspace)
                            .ok_or_else(||invalid("aligned workspace capacity overflow"))?;
                    }
                    self.kv_targets.iter().enumerate().filter_map(|(index,target)| {
                        let intent = if has_stripes {
                            match target.slice_token_intent_at(&token, workspace, origin_pages) {
                                Ok(intent) => intent,
                                Err(err) => return Some(Err(err)),
                            }
                        } else {
                            token.clone()
                        };
                        let cow_bytes=intent.cow_valid_bytes.or_else(||cow_bytes_for_target(target,intent.cow_source_page_id.is_some()));
                        (!intent.read_page_ids.is_empty() || intent.cow_source_page_id.is_some() || intent.private_pages>0)
                            .then(||target.branch_with_cow_bytes(index,
                                intent.read_page_ids,intent.cow_source_page_id,intent.private_pages,cow_bytes))
                    }).collect::<Result<Vec<_>>>()?
                };
                if branches.is_empty() {return Err(invalid("resource preparation has no KV allocation branches"));}
                // The MM receipt describes the final allocation even when the
                // caller needs no additional workspace policy. Token slots are
                // resident capacity; an empty declaration is not a missing
                // resource-role descriptor for a registered token group.
                if !kv.independent_groups && resource_demands.is_empty() {
                    let resident_slots=token.read_page_ids.len().checked_add(token.private_pages)
                        .and_then(|n|n.checked_add(usize::from(token.cow_source_page_id.is_some())))
                        .ok_or_else(||invalid("default resource demand capacity overflow"))?;
                    for group in &kv.resource_groups {
                        if group.kind!=crate::service::models::ResourceGroupKind::TokenPages {
                            return Err(invalid("non-token resource group requires explicit demand"));
                        }
                        resource_demands.push(ResourceDemand {group_id:group.group_id.clone(),resident_slots,workspace_slots:0});
                    }
                }
                // Independent groups retain the original registered physical
                // alignment partitions; they do not imply unaligned writes.
                let aligned=kv.independent_groups || branches.iter().any(|branch|
                    !branch.plan.cow_sources.is_empty() || branch.plan.scratch_pages!=0);
                Some(AllocationGroup {branches,aligned,persistent_workspace:false,reuse:options.reuse.clone()})
            },
            (None,Some(_))=>return Err(invalid("KV allocation requires registered KV geometry")),
            (_,None)=>None,
        };
        Ok(ResolvedResourcePreparation {prefix_len,capacity_rows,resource_demands,kv_allocation})
    }
}

impl super::ServiceRuntime {
    /// Resolve immutable registration under the original runtime admission.
    /// The dispatcher must bind management allocation for all target pools
    /// before atomically submitting the existing allocation jobs.
    pub(crate) fn resource_prepare_schema(&self,declaration:ResourcePrepareRequest)
        ->Result<PreparedResourceSchema> {
        if declaration.page_size==0 || declaration.page_size>65536 || declaration.allocation_budget>16_777_216 {
            return Err(invalid("resource preparation page/budget bounds"));
        }
        if declaration.allocation_wait_ms.is_some_and(|value|value>86_400_000) {
            return Err(invalid("allocation wait must be within 0..86400000 ms"));
        }
        if !declaration.existing_allocations.is_empty() && (declaration.publication_context.is_none() || declaration.kv.is_none()) {
    return Err(invalid("existing allocations require a KV publication context"));
}
if declaration.existing_allocations.len()>4096 || declaration.existing_allocations.iter().any(|a|a.operation==0 || a.request==0)
    || declaration.existing_allocations.iter().collect::<std::collections::BTreeSet<_>>().len()!=declaration.existing_allocations.len() {
    return Err(invalid("existing allocation identities"));
}
let mut operations=HashSet::new();

        for operation in [Some(declaration.source_operation),Some(declaration.receipt_operation),declaration.allocation_operation,declaration.session_activation.as_ref().map(|item|item.operation)] {
            if operation.is_some_and(|operation|operation==0 || !operations.insert(operation)) {return Err(invalid("resource preparation operation identities"));}
        }
        match &declaration.source {
            ResourcePrepareSource::NewInput {page_ids,total_len,kv_end}|ResourcePrepareSource::ExistingPrefix {page_ids,total_len,kv_end,..}=>{
                if *kv_end>*total_len || page_ids.len()!=kv_end.div_ceil(declaration.page_size) || page_ids.len()>65536 {
                    return Err(invalid("resource preparation input page coverage"));
                }
            },
            ResourcePrepareSource::StaticIntent {match_operation,intent}=>{
                if intent.read_page_ids.len()>65536 || intent.private_pages>65536 || declaration.allocation_budget!=0
|| declaration.kv_options.is_some()
                    || match_operation.is_some_and(|operation|operation==0 || operation!=declaration.source_operation)
                    || (match_operation.is_none() && !intent.read_page_ids.is_empty() && declaration.kv.as_ref().is_none_or(|kv|!kv.is_opaque())) {
                    return Err(invalid("static preparation original source/geometry"));
                }
                intent.read_page_ids.len().checked_add(usize::from(intent.cow_source_page_id.is_some()))
                    .and_then(|n|n.checked_add(intent.private_pages)).and_then(|n|n.checked_mul(declaration.page_size))
                    .ok_or_else(||invalid("static preparation capacity overflow"))?;
            },
        }
        if let ResourcePrepareSource::ExistingPrefix {match_operation,..}=&declaration.source {
            if *match_operation==0 || *match_operation!=declaration.source_operation {
                return Err(invalid("existing prefix must be the exact original match operation"));
            }
        }
        if declaration.kv.is_none() && (!declaration.demands.is_empty() || declaration.allocation_operation.is_some()) {
            return Err(invalid("resource demand requires KV geometry"));
        }
        let mut resources=std::collections::HashMap::new();
        let mut kv_targets=Vec::new();
        if let Some(kv)=&declaration.kv {
            kv.writer_groups()?;
            let components=if kv.components.is_empty() {
                std::borrow::Cow::Owned(vec![crate::service::models::NativeKvComponent {component:kv.component.clone(),pool:kv.pool.clone().ok_or_else(||invalid("KV pool absent"))?,
                    rank:kv.rank.unwrap_or(RankComponent {rank:0,component:0}),resource:None,page_stripe:None}])
            }else{std::borrow::Cow::Borrowed(kv.components.as_slice())};
            if components.is_empty() || components.len()>crate::types::MAX_MODEL_COMPONENTS {return Err(invalid("KV component bounds"));}
            for component in components.iter() {
                if let Some(stripe) = &component.page_stripe {stripe.validate()?;}
            }
            let pages=components.iter().map(|component|
                self.page_cached(&mut resources,component.resource.as_deref().unwrap_or(&kv.resource),&component.component,0)
            ).collect::<Result<Vec<_>>>()?;
            // One preparation checks every selected model domain once. Pool
            // registration and physical readiness are still checked per target.
            let target_pairs:Vec<(&str,&str)>=components.iter().zip(&pages)
                .map(|(component,(_,layout))|(component.pool.as_str(),layout.as_str())).collect();
            let targets=self.replicas_with_page_bytes(&target_pairs)?;
            let layout_pairs: Vec<(&str, &str)> = components
                .iter()
                .zip(&pages)
                .map(|(component, (_, layout_id))| (layout_id.as_str(), component.component.as_str()))
                .collect();
            let token_major_flags = self.replicas.compiled_component_token_major_flags(&layout_pairs);
            for (((component,(template,_)),(target,page_bytes)),token_major_contiguous) in components.iter().zip(pages).zip(targets).zip(token_major_flags) {
                kv_targets.push(RegisteredPrepareTarget {template,target,page_bytes,token_major_contiguous,page_stripe:component.effective_page_stripe()});
            }
        }
        Ok(PreparedResourceSchema {declaration,kv_targets})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{memory::{Location,StorageMedium},service::models::{NativeKvComponent,NativeKvConfig,NativeResourceGroup,ResourceGroupKind}};
    fn target(component:&str)->RegisteredPrepareTarget {
        RegisteredPrepareTarget {template:PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:component.into(),page_id:0},
            target:ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:component.into(),storage:StorageMedium::Host {numa:None,pinned:false}}},page_bytes:8,token_major_contiguous:false,page_stripe:crate::service::models::PageStripe::FULL}
    }
    fn schema()->PreparedResourceSchema {
        let kv=NativeKvConfig {content_lookahead:0,resource:"resource".into(),component:"token".into(),pool:Some("token".into()),rank:None,
            components:vec![],independent_groups:false,resource_groups:vec![]};
        PreparedResourceSchema {declaration:ResourcePrepareRequest {kv_options:None,existing_allocations:vec![],publication_context:None,session_activation:None,demand_policy:None,existing_serving:vec![],serving:vec![],source_operation:1,allocation_operation:Some(2),receipt_operation:3,
            source:ResourcePrepareSource::NewInput {page_ids:vec![11,13],total_len:8,kv_end:8},kv:Some(kv),page_size:4,allocation_budget:3,
            prefix:ResourcePrefixPolicy::MaxAvailable {limit:Some(7),min_forward_rows:2},demands:vec![],compact_aligned_assignments:false,compact_publication_context:false,allocation_wait_ms:None},kv_targets:vec![target("token")]}
    }
    #[test]
    fn preparation_schema_owned_identity_matches_frozen_macro_bytes() {
        for count in [0,1,1024] {
            let mut value=schema();
            value.declaration.source=ResourcePrepareSource::NewInput {page_ids:(0..count).collect(),total_len:count as usize*4,kv_end:count as usize*4};
            for fields in [1,4] {
                value.kv_targets=(0..fields).map(|i| {let mut t=target(&format!("component-{i}"));t.target.layout=format!("layout-{i}");t}).collect();
                let actual=value.identity().unwrap();let expected=value.frozen_identity_oracle().unwrap();
                assert_eq!(actual,expected);assert_eq!(serde_json::to_vec(&actual).unwrap(),serde_json::to_vec(&expected).unwrap());
            }
        }
    }
    #[test]
    fn preparation_schema_identity_encoded_matches_value_bytes() {
        for count in [0, 1, 64] {
            let mut value = schema();
            value.declaration.source = ResourcePrepareSource::NewInput {
                page_ids: (0..count).collect(),
                total_len: count as usize * 4,
                kv_end: count as usize * 4,
            };
            for fields in [1, 4] {
                value.kv_targets = (0..fields)
                    .map(|idx| {
                        let mut item = target(&format!("component-{idx}"));
                        item.target.layout = format!("layout-{idx}");
                        item
                    })
                    .collect();
                let encoded = value.identity_encoded().unwrap();
                let expected = serde_json::to_vec(&value.identity().unwrap()).unwrap();
                assert_eq!(encoded.as_ref(), expected.as_slice());
                assert_eq!(blake3::hash(encoded.as_ref()), blake3::hash(&expected));
            }
        }
    }
    #[test]
    #[ignore = "exclusive CPU performance window; seven independent processes"]
    fn preparation_identity_c30_actual_schema_and_helpers_benchmark() {
        use std::{hint::black_box,sync::{Arc,Barrier},time::Instant};
        use super::super::resource_prepare_runtime::{allocation_identity,receipt_identity};
        fn fixture()->PreparedResourceSchema {
            let mut s=schema();s.declaration.source=ResourcePrepareSource::NewInput {page_ids:(0..1024).collect(),total_len:4096,kv_end:4096};
            s.kv_targets=(0..4).map(|i|target(&format!("kv-{i}"))).collect();
            s
        }
        fn produce(s:&PreparedResourceSchema,arm:&str,kind:&str)->serde_json::Value {
            let schema=if arm=="old" {s.frozen_identity_oracle().unwrap()}else{s.identity().unwrap()};
            match kind {
                "schema"=>schema,
                "allocation"=>if arm=="old" {serde_json::json!({"schema":schema})}else{allocation_identity(schema)},
                "receipt"=>{let stage=super::super::checkpoint_preparation::PreparationStage::default();let stage=stage.identity();
                    if arm=="old" {serde_json::json!({"schema":schema,"stage":stage,"kind":"resource_prepared"})}else{receipt_identity(schema,stage)}},
                _=>unreachable!(),
            }
        }
        for c in [1,64] {for kind in ["schema","allocation","receipt"] {
            let s=fixture();assert_eq!(serde_json::to_vec(&produce(&s,"old",kind)).unwrap(),serde_json::to_vec(&produce(&s,"move",kind)).unwrap());
            for round in 0..=6 {for arm in if round%2==0 {["old","move"]}else{["move","old"]} {
                let gate=Arc::new(Barrier::new(c+1));let started=Instant::now();
                let samples=std::thread::scope(|scope| {
                    let jobs=(0..c).map(|_| {let gate=gate.clone();scope.spawn(move|| {
                        let s=fixture();gate.wait();let wall=Instant::now();let cpu=crate::service::observability::thread_cpu_ns();
                        for _ in 0..32 {drop(black_box(produce(black_box(&s),arm,kind)));}
                        let cpu=crate::service::observability::thread_cpu_ns().saturating_sub(cpu);(wall.elapsed().as_nanos(),cpu)
                    })}).collect::<Vec<_>>();gate.wait();jobs.into_iter().map(|j|j.join().unwrap()).collect::<Vec<_>>()
                });
                let batch=started.elapsed().as_nanos();
                for (lane,(wall,cpu)) in samples.into_iter().enumerate() {println!("C30 c={c} kind={kind} round={round} arm={arm} lane={lane} calls=32 wall_ns={wall} cpu_ns={cpu} batch_ns={batch}");}
            }}
        }}
    }
    fn input(hit:usize)->ResolvedPreparationInput {
        ResolvedPreparationInput {total_len:8,kv_hit_len:hit,content_page_ids:vec![11,13]}
    }
#[test]
fn existing_allocation_reference_is_not_a_prefix_completion_proof() {
    let mut s=schema();
    s.declaration.existing_allocations=vec![crate::global_param::transfers::PublicationAllocation{request:1,operation:17}];
    s.declaration.prefix=ResourcePrefixPolicy::Exact{rows:5};
    assert!(s.resolve(OwnerToken{epoch:1,id:1},1,&input(4)).is_err());
    assert_eq!(s.resolve(OwnerToken{epoch:1,id:1},1,&input(8)).unwrap().prefix_len,5);
}
#[test]
fn replay_digest_keeps_exact_existing_allocation_identity() {
    let mut s=schema();let empty=s.identity().unwrap();
    s.declaration.existing_allocations=vec![crate::global_param::transfers::PublicationAllocation{request:1,operation:17}];
    let original=s.identity().unwrap();assert_ne!(empty,original);
    s.declaration.existing_allocations[0].operation=18;assert_ne!(original,s.identity().unwrap());
    s.declaration.existing_allocations[0].operation=17;
    s.declaration.existing_allocations[0].request=2;assert_ne!(original,s.identity().unwrap());
}
#[test]
fn partial_residual_kv_page_sets_tier2_cow_valid_bytes() {
    let mut s=schema();
    s.declaration.page_size=4096;
    s.kv_targets[0].page_bytes=4096*16;
    s.kv_targets[0].token_major_contiguous=true;
    s.declaration.source=ResourcePrepareSource::NewInput {page_ids:vec![11,13],total_len:4096+512,kv_end:4096+512};
    s.declaration.prefix=ResourcePrefixPolicy::Exact {rows:4096+512};
    let resolved=s.resolve(OwnerToken{epoch:1,id:1},1,&ResolvedPreparationInput {
        total_len:4096+512,kv_hit_len:4096+512,content_page_ids:vec![11,13],
    }).unwrap();
    let kv=resolved.kv_allocation.expect("expected kv allocation");
    assert_eq!(kv.branches[0].plan.cow_sources.len(),1);
    assert_eq!(kv.branches[0].plan.cow_copy_bytes,vec![Some(512*16)]);
    // Non-token-major multi-sub-axis L1Block pages must preserve full page_bytes COW.
    s.kv_targets[0].token_major_contiguous=false;
    let resolved_full=s.resolve(OwnerToken{epoch:1,id:1},1,&ResolvedPreparationInput {
        total_len:4096+512,kv_hit_len:4096+512,content_page_ids:vec![11,13],
    }).unwrap();
    let kv_full=resolved_full.kv_allocation.expect("expected kv allocation");
    assert!(kv_full.branches[0].plan.cow_copy_bytes.is_empty());
}
    #[test]
    fn special_policies_preserve_original_cow_reuse_and_checkpoint_authority() {
        let owner=OwnerToken {epoch:1,id:1};
        let mut s=schema();s.declaration.prefix=ResourcePrefixPolicy::Exact {rows:4};
        s.declaration.kv_options=Some(ResourceKvPreparation {rewrite_last_full:true,..Default::default()});
        let plan=s.resolve(owner,1,&input(4)).unwrap().kv_allocation.unwrap();
        assert_eq!(plan.branches[0].plan.read_pages.len(),0);
        assert_eq!(plan.branches[0].plan.cow_sources[0].0.page_id,11);
        s.declaration.prefix=ResourcePrefixPolicy::Exact {rows:5};
        s.declaration.kv_options=Some(ResourceKvPreparation {clip_source_page_id:Some(99),..Default::default()});
        let plan=s.resolve(owner,1,&input(4)).unwrap().kv_allocation.unwrap();
        assert_eq!(plan.branches[0].plan.cow_sources[0].0.page_id,99);
        assert!(s.resolve(owner,1,&input(0)).is_err());
        s.declaration.prefix=ResourcePrefixPolicy::Exact {rows:4};
        assert!(s.resolve(owner,1,&input(4)).is_err());
        let reuse=crate::global_param::allocation_group::AllocationReuse {operation:17,
            branches:vec![crate::global_param::allocation_group::ReuseBranch {branch:0,indices:vec![1]}]};
        s.declaration.kv_options=Some(ResourceKvPreparation {reuse:Some(reuse.clone()),..Default::default()});
        assert_eq!(s.resolve(owner,1,&input(4)).unwrap().kv_allocation.unwrap().reuse,Some(reuse));
        s.declaration.kv_options=Some(ResourceKvPreparation {checkpoint_operation:Some(19),..Default::default()});
        assert!(s.resolve(owner,1,&input(4)).is_err(),"wire operation reference alone is not a completed checkpoint");
        assert!(s.resolve_with_checkpoint(owner,1,&input(4),true).is_ok());
    }
    #[test]
    fn prefix_constraints_use_held_containing_page_and_exact_capacity() {
        let s=schema();let planned=s.resolve(OwnerToken {epoch:1,id:1},1,&input(8)).unwrap();
        assert_eq!((planned.prefix_len,planned.capacity_rows),(6,11));
        let allocation=planned.kv_allocation.unwrap();assert!(allocation.aligned);
        let plan=&allocation.branches[0].plan;
        assert_eq!(plan.read_pages.len(),1);assert_eq!(plan.cow_sources[0].0.page_id,13);assert_eq!(plan.scratch_pages,1);
        let mut exact=schema();exact.declaration.prefix=ResourcePrefixPolicy::Exact {rows:5};
        assert!(exact.resolve(OwnerToken {epoch:1,id:1},1,&input(4)).is_err());
    }
    #[test]
    fn default_token_demand_matches_cold_partial_and_hot_allocation() {
        let mut s=schema();
        s.declaration.kv.as_mut().unwrap().resource_groups=vec![NativeResourceGroup {
            group_id:"full".into(),kind:ResourceGroupKind::TokenPages,components:vec![0]}];
        for hit in [0,4,8] {
            let planned=s.resolve(OwnerToken {epoch:1,id:1},1,&input(hit)).unwrap();
            let allocation=planned.kv_allocation.unwrap();
            let plan=&allocation.branches[0].plan;
            let count=plan.read_pages.len()+plan.cow_sources.len()+plan.scratch_pages;
            assert_eq!(planned.resource_demands,vec![ResourceDemand {group_id:"full".into(),resident_slots:count,workspace_slots:0}]);
            assert_eq!(count,3);
        }
        s.declaration.kv.as_mut().unwrap().independent_groups=true;
        assert!(s.resolve(OwnerToken {epoch:1,id:1},1,&input(0)).is_err(),"independent state still needs explicit demands");
    }
    #[test]
    fn declared_resource_policy_uses_final_prefix_and_preserves_allocation_geometry() {
        use crate::global_param::resource_policy::{ResourcePolicy,ResourceGeometry};
        let mut s=schema();
        s.declaration.kv.as_mut().unwrap().resource_groups=vec![NativeResourceGroup {
            group_id:"full".into(),kind:ResourceGroupKind::TokenPages,components:vec![0]}];
        s.declaration.demand_policy=Some(ResourceDemandPolicy {allocation_samples:None,policy:ResourcePolicy {
            groups:vec![ResourceGeometry {group_id:"full".into(),kind:"token_pages".into(),page_size:4,sliding_window:None}],
            draft_tokens:4,..Default::default()},retained_context:None});
        let planned=s.resolve(OwnerToken {epoch:1,id:1},1,&input(8)).unwrap();
        assert_eq!(planned.prefix_len,6);
        assert_eq!(planned.resource_demands,vec![ResourceDemand {group_id:"full".into(),resident_slots:3,workspace_slots:2}]);
        let allocation=planned.kv_allocation.unwrap();
        assert_eq!(allocation.branches[0].plan.read_pages.len(),1);
        assert_eq!(allocation.branches[0].plan.cow_sources[0].0.page_id,13);
        assert_eq!(allocation.branches[0].plan.scratch_pages,3);
// Extra input capacity must not become speculative output demand.
let baseline=planned.resource_demands.clone();
s.declaration.allocation_budget=4;
s.declaration.demand_policy.as_mut().unwrap().allocation_samples=Some(3);
let with_extra=s.resolve(OwnerToken {epoch:1,id:1},1,&input(8)).unwrap();
assert_eq!(with_extra.resource_demands,baseline);
assert_eq!(with_extra.capacity_rows,12);
s.declaration.demand_policy.as_mut().unwrap().allocation_samples=Some(5);
assert!(s.resolve(OwnerToken {epoch:1,id:1},1,&input(8)).is_err());
s.declaration.demand_policy.as_mut().unwrap().allocation_samples=None;
s.declaration.allocation_budget=3;
        s.declaration.demands=vec![ResourceDemand {group_id:"full".into(),resident_slots:3,workspace_slots:0}];
        assert!(s.resolve(OwnerToken {epoch:1,id:1},1,&input(8)).is_err());
        s.declaration.demands.clear();s.declaration.allocation_operation=None;
        assert!(s.resolve(OwnerToken {epoch:1,id:1},1,&input(8)).is_err());
    }
    #[test]
    fn independent_cold_groups_preserve_workspace_and_reject_unproved_warm_state() {
        let mut s=schema();let kv=s.declaration.kv.as_mut().unwrap();
        kv.independent_groups=true;
        kv.components=["token","state"].iter().enumerate().map(|(index,name)|NativeKvComponent {
            component:(*name).into(),pool:(*name).into(),rank:RankComponent {rank:0,component:index as u32},resource:None,page_stripe:None}).collect();
        kv.resource_groups=vec![NativeResourceGroup {group_id:"full".into(),kind:ResourceGroupKind::TokenPages,components:vec![0]},
            NativeResourceGroup {group_id:"state".into(),kind:ResourceGroupKind::StateSlots,components:vec![1]}];
        s.kv_targets.push(target("state"));s.declaration.allocation_budget=4;s.declaration.prefix=ResourcePrefixPolicy::Exact {rows:0};
        s.declaration.demands=vec![ResourceDemand {group_id:"full".into(),resident_slots:3,workspace_slots:1},
            ResourceDemand {group_id:"state".into(),resident_slots:1,workspace_slots:2}];
        let planned=s.resolve(OwnerToken {epoch:1,id:1},1,&input(8)).unwrap().kv_allocation.unwrap();
        assert!(planned.aligned);assert_eq!(planned.branches[0].plan.scratch_pages,4);assert_eq!(planned.branches[1].plan.scratch_pages,3);
        s.declaration.prefix=ResourcePrefixPolicy::Exact {rows:8};
        assert!(s.resolve(OwnerToken {epoch:1,id:1},1,&input(8)).is_err());
    }

    #[test]
    fn striped_workspace_respects_resident_tail_phase() {
        use crate::global_param::allocation_plan::PageAllocationIntent;
        use crate::service::models::PageStripe;
        let mut even = target("even");
        even.page_stripe = PageStripe { stride: 2, first: 0 };
        let mut odd = target("odd");
        odd.page_stripe = PageStripe { stride: 2, first: 1 };
        // origin_pages = 0, total_resident = 3 (pages 0,1,2 -> next workspace page is global index 3, which belongs to odd!).
        let token = PageAllocationIntent {
            read_page_ids: vec![10, 11],
            cow_source_page_id: Some(12),
            private_pages: 0,
            cow_valid_bytes: None,
        };
        let even_intent = even.slice_token_intent_at(&token, 1, 0).unwrap();
        let odd_intent = odd.slice_token_intent_at(&token, 1, 0).unwrap();
        assert_eq!(even_intent.read_page_ids, vec![10]);
        assert_eq!(even_intent.cow_source_page_id, Some(12));
        assert_eq!(even_intent.private_pages, 0, "global workspace page 3 is odd, so even rank must allocate 0");
        assert_eq!(odd_intent.read_page_ids, vec![11]);
        assert_eq!(odd_intent.cow_source_page_id, None);
        assert_eq!(odd_intent.private_pages, 1, "global workspace page 3 is odd, so odd rank must allocate 1");

        // With origin_pages = 1, total_resident = 2 (global pages 1,2 -> next workspace page is global index 3, still odd!).
        let token_two = PageAllocationIntent {
            read_page_ids: vec![21, 22],
            cow_source_page_id: None,
            private_pages: 0,
            cow_valid_bytes: None,
        };
        let even_shifted = even.slice_token_intent_at(&token_two, 1, 1).unwrap();
        let odd_shifted = odd.slice_token_intent_at(&token_two, 1, 1).unwrap();
        assert_eq!(even_shifted.private_pages, 0);
        assert_eq!(odd_shifted.private_pages, 1);
    }
}

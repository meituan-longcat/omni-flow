//! One request-owned preparation DAG. Schema policy is resolved once after the
//! original sources commit; capacity and IO remain in the canonical allocator.
use super::{ServiceRuntime,resource_prepare::{PreparedResourceSchema,ResolvedPreparationInput}};
use crate::{types::{DataFlowError,Result},lifecycle::{OwnerToken,RequestScope},
    global_param::{transfers::{PhysicalTransfers,PreparationSource,DeferredAllocationResolver,
        DeferredPreparationAllocation,NativeRequestOperation,TransferStatus},
        session_allocation::AllocationSubmission,
        request_refs::{GlobalRequestRefs,PageRef},metadata::redis::RedisMetadata},
    service::resource_prepare::{ResourcePrepareRequest,ResourcePrepareSource,ResourcePrefixPolicy},
    diagnostics::Timer};
use serde_json::{json,Value};
use std::{collections::HashSet,sync::{Arc,Weak,Mutex},future::Future,pin::Pin};

#[path="preparation_receipt_values.rs"]
mod preparation_receipt_values;

// Owned intermediate JSON is inserted directly, in the original macro order.
pub(super) fn allocation_identity(schema:Value)->Value {
    let mut fields=serde_json::Map::new();fields.insert("schema".into(),schema);
    Value::Object(fields)
}
pub(super) fn receipt_identity(schema:Value,stage:Value)->Value {
    let mut fields=serde_json::Map::new();fields.insert("schema".into(),schema);
    fields.insert("stage".into(),stage);fields.insert("kind".into(),Value::String("resource_prepared".into()));Value::Object(fields)
}
#[cfg(test)]
#[test]
fn preparation_runtime_owned_identity_matches_frozen_macro_bytes() {
    for count in [0,1,1024] {
        let schema=json!({"ids":(0..count).collect::<Vec<_>>()});
        let old=json!({"schema":schema});let new=allocation_identity(schema.clone());
        assert_eq!(new,old);assert_eq!(serde_json::to_vec(&new).unwrap(),serde_json::to_vec(&old).unwrap());
        let stage=json!({"parent":null,"pipeline":"immutable","read":17,"restored":true});
        let old=json!({"schema":schema,"stage":stage,"kind":"resource_prepared"});let new=receipt_identity(schema,stage);
        assert_eq!(new,old);assert_eq!(serde_json::to_vec(&new).unwrap(),serde_json::to_vec(&old).unwrap());
    }
}

#[cfg(test)]
#[test]
fn native_receipt_attachments_match_value_finish_bytes() {
    use crate::global_param::{allocation_group::AllocationSummary,allocation_plan::PageSlotAssignment,transfers::{NativeReceipt,TransferStatus}};
    let kv_status=TransferStatus::PreparedGroup {
        branches:vec![AllocationSummary {branch:0,read_pages:2,pages:3,page_bytes:64,
            assignment:Some(PageSlotAssignment {read_slots:vec![1,2],cow_slot:Some(3),private_slots:vec![4,5]})}].into(),
        cancel_requested:false,
    };
    let base=json!({"kind":"resource_prepared","kv":Value::Null,"publication_context":Value::Null,"prefix_len":128});
    let legacy=preparation_receipt_values::finish(base.clone(),Some(serde_json::to_value(&kv_status).unwrap()),None);
    let attached=NativeReceipt::with_attachments(base,vec![("kv",kv_status)]);
    assert_eq!(serde_json::to_vec(&attached).unwrap(),serde_json::to_vec(&legacy).unwrap());
    assert_eq!(attached["kind"],"resource_prepared");
    assert_eq!(attached["prefix_len"],128);
}

#[cfg(test)]
#[test]
fn native_receipt_compact_aligned_assignments_compacts_and_falls_back() {
    use crate::global_param::{allocation_group::AllocationSummary,allocation_plan::PageSlotAssignment,transfers::{NativeReceipt,TransferStatus}};
    let aligned_assignment=PageSlotAssignment {read_slots:vec![1,2,3],cow_slot:None,private_slots:vec![4,5]};
    let aligned=TransferStatus::PreparedGroup {
        branches:(0..4).map(|b|AllocationSummary {branch:b,read_pages:3,pages:2,page_bytes:64,assignment:Some(aligned_assignment.clone())}).collect::<Vec<_>>().into(),
        cancel_requested:false,
    };
    let base=json!({"kind":"resource_prepared","kv":Value::Null});
    let compact=NativeReceipt::with_compact_attachments(base.clone(),vec![("kv",aligned.clone())],true);
    let decoded:Value=serde_json::from_slice(&serde_json::to_vec(&compact).unwrap()).unwrap();
    assert_eq!(decoded["kv"]["shared_assignment"],json!(true));
    assert!(!decoded["kv"]["branches"][0]["assignment"].is_null());
    assert!(decoded["kv"]["branches"][1]["assignment"].is_null());
    let resolved=crate::sdk::kv_sequence::component_assignments(&decoded["kv"],4).unwrap();
    for a in &resolved {assert_eq!(*a,&decoded["kv"]["branches"][0]["assignment"]);}
    // Heterogeneous assignments must retain full per-branch serialization.
    let hetero=TransferStatus::PreparedGroup {
        branches:vec![
            AllocationSummary {branch:0,read_pages:3,pages:2,page_bytes:64,assignment:Some(aligned_assignment)},
            AllocationSummary {branch:1,read_pages:3,pages:2,page_bytes:64,assignment:Some(PageSlotAssignment {read_slots:vec![9],cow_slot:None,private_slots:vec![10]})},
        ].into(),
        cancel_requested:false,
    };
    let non_compact=NativeReceipt::with_compact_attachments(base,vec![("kv",hetero)],true);
    let decoded_h:Value=serde_json::from_slice(&serde_json::to_vec(&non_compact).unwrap()).unwrap();
    assert!(decoded_h["kv"]["shared_assignment"].is_null());
    assert!(!decoded_h["kv"]["branches"][1]["assignment"].is_null());
}

#[cfg(test)]
#[test]
fn compact_publication_context_roundtrips_and_shrinks_wire_bytes() {
    use crate::global_param::transfers::{
        NativeReceipt, PublicationAllocation, PublicationContextDeclaration, PublicationContextLane,
        PublicationContextRef, PublicationDomain, PublicationIdentity, PublicationKind, PublicationLane,
    };
    use crate::service::resource_prepare::CompactPublicationContext;
    let owner = OwnerToken { epoch: 1797892124055049514, id: 2 };
    let reference = PublicationContextRef { owner, request: 9, context: 9223372036854775813 };
    let identity = PublicationIdentity::Request {
        owner_id: owner.id,
        owner_epoch: owner.epoch,
        request: 9,
        context: reference.context,
    };
    let resource = "synthetic_model/main:kv_cache".to_string();
    let mut all_domains = Vec::new();
    let mut rank0 = Vec::new();
    let mut rank1 = Vec::new();
    for layer in 0..36 {
        for suffix in ["k", "v"] {
            for rank in 0..2u32 {
                let domain = PublicationDomain {
                    kind: PublicationKind::Kv,
                    resource: resource.clone(),
                    component: format!("layer_{layer:02}_{suffix}"),
                    rank,
                    identity: Some(identity.clone()),
                };
                all_domains.push(domain.clone());
                if rank == 0 { rank0.push(domain); } else { rank1.push(domain); }
            }
        }
    }
    let declaration = PublicationContextDeclaration {
        lanes: vec![
            PublicationLane { lane: 0, domains: all_domains.clone() },
            PublicationLane { lane: 1, domains: rank0 },
            PublicationLane { lane: 2, domains: rank1 },
        ],
        allocations: vec![PublicationAllocation { request: 9, operation: 9223372036854775812 }],
    };
    let engine_lane = PublicationContextLane { owner, request: 9, context: reference.context, lane: 0 };
    let mut worker_lanes = std::collections::BTreeMap::new();
    worker_lanes.insert(0, 1);
    worker_lanes.insert(1, 2);
    let legacy_wire = json!({
        "reference": reference,
        "declaration": declaration,
        "allocation_domains": all_domains,
        "engine_lane": engine_lane,
        "worker_lanes": worker_lanes,
    });
    let legacy_bytes = serde_json::to_vec(&legacy_wire).unwrap();
    let compact = CompactPublicationContext::from_parts(
        reference,
        &declaration,
        &all_domains,
        engine_lane,
        worker_lanes,
    );
    let base = json!({"kind": "resource_prepared", "publication_context": Value::Null});
    let receipt = NativeReceipt::with_compact_preparation_attachments(base, Vec::new(), Some(compact), true);
    let compact_bytes = serde_json::to_vec(&receipt).unwrap();
    assert!(
        compact_bytes.len() * 8 < legacy_bytes.len(),
        "expected >8x wire reduction, got compact={} legacy={}",
        compact_bytes.len(),
        legacy_bytes.len()
    );
    let decoded_envelope: Value = serde_json::from_slice(&compact_bytes).unwrap();
    let parsed: CompactPublicationContext =
        serde_json::from_value(decoded_envelope["publication_context"].clone()).unwrap();
    let (got_ref, got_decl, got_alloc_domains) = parsed.into_parts().unwrap();
    assert_eq!(got_ref, reference);
    assert_eq!(got_decl, declaration);
    assert_eq!(got_alloc_domains, all_domains);
}

fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}

/// When a `Declared` prefix policy's required lower bound and upper bound select
/// the exact same row count (`min_selected == max_selected`), the checkpoint
/// read's `max_end` is statically fixed before KV `Prefix` finishes. Running
/// `CheckpointReadOperation` concurrently with KV `Prefix` lets Decode acquire
/// explicit request-scoped `local_guards` and Redis snapshot leases immediately
/// upon admission instead of leaving Prefill's handoff checkpoint exposed while
/// KV reclaim/transfer runs.
fn static_checkpoint_read_bound(
    policy: &ResourcePrefixPolicy,
    total: Option<usize>,
    kv_end: Option<usize>,
    read_max_end: u64,
) -> Option<u64> {
    let ResourcePrefixPolicy::Declared { constraints } = policy else {
        return None;
    };
    let total_rows = total?;
    let min_available = constraints.required_available_rows;
    let max_available = kv_end.map_or(total_rows, |end| end.min(total_rows));
    if min_available == 0
        || min_available > max_available
        || constraints.forward_all
        || !constraints.atomic_ranges.is_empty()
    {
        return None;
    }
    let min_selected = constraints.select(total_rows, min_available).ok()?;
    let max_selected = constraints.select(total_rows, max_available).ok()?;
    if min_selected != max_selected || min_selected == 0 {
        return None;
    }
    let selected_u64 = u64::try_from(min_selected).ok()?;
    Some(read_max_end.min(selected_u64))
}

#[cfg(test)]
#[test]
fn static_checkpoint_read_bound_triggers_only_when_prefix_endpoint_is_fixed() {
    use crate::global_param::resource_prepare::PrefixConstraints;
    let pd_decode = ResourcePrefixPolicy::Declared {
        constraints: PrefixConstraints {
            required_available_rows: 13861,
            limit: Some(13861),
            min_forward_rows: 1,
            forward_all: false,
            atomic_ranges: vec![],
            chunk_rows: 0,
        },
    };
    assert_eq!(
        static_checkpoint_read_bound(&pd_decode, Some(13862), Some(13861), 13862),
        Some(13861)
    );
    let flexible = ResourcePrefixPolicy::Declared {
        constraints: PrefixConstraints {
            required_available_rows: 0,
            limit: Some(13861),
            min_forward_rows: 1,
            forward_all: false,
            atomic_ranges: vec![],
            chunk_rows: 0,
        },
    };
    assert_eq!(
        static_checkpoint_read_bound(&flexible, Some(13862), Some(13861), 13862),
        None
    );
    let partial_req = ResourcePrefixPolicy::Declared {
        constraints: PrefixConstraints {
            required_available_rows: 8192,
            limit: Some(13861),
            min_forward_rows: 1,
            forward_all: false,
            atomic_ranges: vec![],
            chunk_rows: 0,
        },
    };
    assert_eq!(
        static_checkpoint_read_bound(&partial_req, Some(13862), Some(13861), 13862),
        None
    );
}

// Preserve the first failure, including cancellation and capacity identity.
// Reconstructing an error never reruns policy or a partially completed trim.
fn copy_error(error:&DataFlowError)->DataFlowError {
    use DataFlowError::*;
    match error {
        Invalid(s)=>Invalid(s.clone()),Exhausted(s)=>Exhausted(s.clone()),Capacity(s)=>Capacity(s.clone()),
        RemoteBusy(s)=>RemoteBusy(s.clone()),DeviceCapacity(ticket)=>DeviceCapacity(ticket.clone()),
        Busy(s)=>Busy(s.clone()),Stale(s)=>Stale(s.clone()),NotFound(s)=>NotFound(s.clone()),
        MissingReplica=>MissingReplica,Stopping=>Stopping,Cancelled=>Cancelled,
        Transfer(s)=>Transfer(s.clone()),OperationFailed(s)=>OperationFailed(s.clone()),
        Quarantined(s)=>Quarantined(s.clone()),Metadata(s)=>Metadata(s.clone()),
        Io(e)=>Io(std::io::Error::new(e.kind(),e.to_string())),
        Protocol(e)=>Protocol(serde_json::Error::io(std::io::Error::other(e.to_string()))),
    }
}
// The actual production resolution critical section. Tests inject CPU policy
// failures here, before physical IO, without adding a runtime fault switch.
fn resolve_cached_preparation<T,F,D>(cache:&Mutex<Option<Result<Arc<T>>>>,resolve:impl FnOnce()->Result<T>,begin_diagnostic:D)->Result<Arc<T>>
where D:FnOnce()->F,F:FnOnce(bool) {
    let mut cached=cache.lock().unwrap_or_else(|poisoned|poisoned.into_inner());
    if cached.is_none() {
        let finish=begin_diagnostic();
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(resolve))
            .unwrap_or_else(|_|Err(invalid("resource preparation resolver unwound before physical IO")))
            .map(Arc::new);
        let success=result.is_ok();*cached=Some(result);
        drop(cached);finish(success);
        cached=cache.lock().unwrap_or_else(|poisoned|poisoned.into_inner());
    }
    match cached.as_ref().expect("resolved preparation result") {
        Ok(ready)=>Ok(ready.clone()),Err(error)=>Err(copy_error(error)),
    }
}

struct ResolvedPreparation {
    kv_origin:usize,input:ResolvedPreparationInput,prefix_len:usize,capacity_rows:usize,resource_demands:Vec<crate::global_param::resource_prepare::ResourceDemand>,
    kv:Option<AllocationSubmission>,
}
struct PreparationCache {
    stage:super::checkpoint_preparation::PreparationStage,
    existing:Vec<(crate::global_param::transfers::PublicationAllocation,crate::global_param::request_refs::AllocationBorrow<crate::global_param::request_refs::PreparedAllocationGroup>)>,
    publication:Option<super::resource_prepare_context::PreparedPublicationContext>,
    scope:Arc<RequestScope>,transfers:Weak<PhysicalTransfers>,schema:Arc<PreparedResourceSchema>,
    schema_identity:std::sync::OnceLock<Arc<Value>>,
    schema_identity_encoded:std::sync::OnceLock<Arc<[u8]>>,
    refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,prefix_templates:Vec<PageRef>,
    prefix_stripes:Vec<crate::service::models::PageStripe>,
    resolved:Mutex<Option<std::result::Result<Arc<ResolvedPreparation>,DataFlowError>>>,
}
impl PreparationCache {
    fn schema_identity(&self)->Result<Value> {
        Ok((*self.schema_identity_arc()?).clone())
    }
    fn schema_identity_arc(&self)->Result<Arc<Value>> {
        if let Some(cached)=self.schema_identity.get() {return Ok(cached.clone());}
        let built=Arc::new(self.schema.identity()?);
        let _=self.schema_identity.set(built.clone());
        Ok(built)
    }
    fn schema_identity_encoded_arc(&self)->Result<Arc<[u8]>> {
        if let Some(cached)=self.schema_identity_encoded.get() {return Ok(cached.clone());}
        let built=self.schema.identity_encoded()?;
        let _=self.schema_identity_encoded.set(built.clone());
        Ok(built)
    }
    fn transfers(&self)->Result<Arc<PhysicalTransfers>> {
        self.transfers.upgrade().ok_or(DataFlowError::Stopping)
    }
    fn status(&self,transfers:&PhysicalTransfers,operation:u64)->Result<TransferStatus> {
        let mut reports=transfers.poll_request_operation(self.scope.owner(),self.scope.request(),Some(operation))?;
        if reports.len()!=1 || reports[0].operation!=operation {return Err(invalid("resource preparation operation result"));}
        let status=reports.remove(0).status;
        match &status {
            TransferStatus::PrefixMatched {cancel_requested:true,..}
            |TransferStatus::Prepared {cancel_requested:true,..}
            |TransferStatus::PreparedGroup {cancel_requested:true,..}
            |TransferStatus::NativeOperation {cancel_requested:true,..}
            |TransferStatus::Cancelled|TransferStatus::CancelRequested=>return Err(DataFlowError::Cancelled),
            _=>{},
        }
        Ok(status)
    }
    fn resolve(&self)->Result<Arc<ResolvedPreparation>> {
        self.scope.check()?;
        resolve_cached_preparation(&self.resolved,||self.resolve_once(),|| {
            let timer=Timer::sync(self.scope.request(),self.schema.declaration.receipt_operation,"unified.resolve");
            move |success|timer.finish(success)
        })
    }
    fn resolve_once(&self)->Result<ResolvedPreparation> {
        self.scope.check()?;
        let transfers=self.transfers()?;
        let d=&self.schema.declaration;
        let primary=self.status(&transfers,d.source_operation)?;
        let (total_len,kv_hit_len,content_page_ids,matched_pages)=match &d.source {
            ResourcePrepareSource::StaticIntent {intent,..}=>{
                let pages=match &primary {
                    TransferStatus::PrefixMatched {pages,..}=>*pages,
                    TransferStatus::NativeOperation {receipt,..} if receipt["kind"]=="empty_prefix"=>0,
                    _=>return Err(invalid("static source is not original completed prefix")),
                };
                if pages>intent.read_page_ids.len() {return Err(invalid("static match exceeds original declaration"));}
                let count=intent.read_page_ids.len().checked_add(usize::from(intent.cow_source_page_id.is_some()))
                    .and_then(|n|n.checked_add(intent.private_pages)).ok_or_else(||invalid("static capacity overflow"))?;
                let total=count.checked_mul(d.page_size).ok_or_else(||invalid("static rows overflow"))?;
                (total,pages.checked_mul(d.page_size).ok_or_else(||invalid("static prefix overflow"))?,intent.read_page_ids.clone(),pages)
            },

            ResourcePrepareSource::NewInput {page_ids,total_len,kv_end}|ResourcePrepareSource::ExistingPrefix {page_ids,total_len,kv_end,..}=>{
                let pages=match &primary {
                    TransferStatus::PrefixMatched {pages,..}=>*pages,
                    TransferStatus::NativeOperation {receipt,..} if receipt["kind"]=="empty_prefix"=>0,
                    _=>return Err(invalid("KV prefix source is not committed")),
                };
                if pages>page_ids.len() {return Err(invalid("KV prefix exceeds declared content"));}
                (*total_len,pages.checked_mul(d.page_size).ok_or_else(||invalid("KV prefix overflow"))?.min(*kv_end),page_ids.clone(),pages)
            },
        };
        let input=ResolvedPreparationInput {total_len,kv_hit_len,content_page_ids};
        if d.kv_options.as_ref().is_some_and(|options|options.checkpoint_hash_ids.is_some() && options.checkpoint_operation.is_none()) {
            return Err(invalid("checkpoint hashes require an original checkpoint read"));
        }
        let checkpoint_ready=if let Some(operation)=d.kv_options.as_ref().and_then(|options|options.checkpoint_operation) {
            let TransferStatus::NativeOperation {receipt,..}=self.status(&transfers,operation)? else {
                return Err(invalid("checkpoint source is not the original completed native read"));
            };
            let expected=match &d.prefix {crate::service::resource_prepare::ResourcePrefixPolicy::Exact {rows}=>*rows,
                _=>return Err(invalid("checkpoint allocation requires its exact selected endpoint"))};
            if expected==0 || receipt["kind"]!="checkpoint_read" || receipt["end"].as_u64()!=Some(expected as u64) {
                return Err(invalid("checkpoint native read endpoint differs from allocation"));
            }
let declared=d.kv_options.as_ref().and_then(|options|options.checkpoint_hash_ids.as_ref());
let hashes:crate::global_param::sequence::identity::IdentityRows=match &d.source {
    ResourcePrepareSource::NewInput{page_ids,total_len,kv_end}|ResourcePrepareSource::ExistingPrefix {page_ids,total_len,kv_end,..}=>{
        let hashes=declared.ok_or_else(||invalid("KV checkpoint requires original input hash declaration"))?;
        let kv=d.kv.as_ref().ok_or_else(||invalid("KV checkpoint config absent"))?;
        crate::global_param::resource_prepare::checkpoint_input_prefix(hashes,page_ids,*total_len,d.page_size,kv.content_lookahead,*kv_end,expected)?
    },
    ResourcePrepareSource::StaticIntent {..}=>return Err(invalid("KV checkpoint requires original token input source")),
};
            let hashes=hashes.iter().map(ToString::to_string).collect::<Vec<_>>();
            let identity=blake3::hash(&serde_json::to_vec(&hashes)?).to_hex().to_string();
            if receipt["prefix_identity"]!=identity {return Err(invalid("checkpoint read content differs from held history"));}
            true
        }else{false};

        let kv_origin=if let Some(extension)=d.kv_options.as_ref().and_then(|options|options.extension.as_ref()) {
            let domains=super::resource_prepare_geometry::layout_declaration(&self.schema)?;
            transfers.preparation_extension_origin(self.scope.owner(),self.scope.request(),extension.predecessor,
                &domains.lanes[0].domains,d.page_size)?
        }else{0};
        let origin_pages = kv_origin / d.page_size;
        let planned=self.schema.resolve_with_checkpoint_at(self.scope.owner(),self.scope.request(),&input,checkpoint_ready,origin_pages)?;

        // Validate the complete source/geometry footprint before releasing any
        // excess pins. Each resulting immutable submission is reused by retries.
        let kv=planned.kv_allocation.map(|plan|->Result<AllocationSubmission> {
            plan.counts()?;
            Ok(plan.into())
        }).transpose()?;
        if let Some(kv)=&kv {
            let matched=input.content_page_ids.get(..matched_pages)
                .ok_or_else(||invalid("held KV prefix lacks content identities"))?;
            let has_stripes = self.prefix_stripes.iter().any(|s| !s.is_full());
            if has_stripes {
                let mut pages = Vec::new();
                for ((template, key), &stripe) in self.prefix_templates.iter().zip(&self.prefix_stripes) {
                    let mut selected: HashSet<u64, ahash::RandomState> = HashSet::default();
                    for branch in &kv.branches {
                        if branch.plan.target == *key {
                            selected.extend(branch.plan.read_pages.page_ids());
                            selected.extend(branch.plan.cow_sources.iter().map(|(page, _)| page.page_id));
                        }
                    }
                    let mut seen_unselected: HashSet<u64, ahash::RandomState> = HashSet::default();
                    for (col, &id) in matched.iter().enumerate() {
                        if stripe.owns(col) && !selected.contains(&id) && seen_unselected.insert(id) {
                            let mut page = template.clone();
                            page.page_id = id;
                            pages.push((page, key.clone()));
                        }
                    }
                }
                if !pages.is_empty() {
                    self.scope.check()?;
                    for batch in pages.chunks(256) { self.refs.release_batch(&self.scope, batch)?; }
                    self.metadata.release_published_cache_protection(&self.scope, pages.iter().map(|(page, _)| page))?;
                }
            } else {
                let all_matched_selected=matched.is_empty() || kv.branches.first().is_some_and(|branch|
                    branch.plan.read_pages.len()==matched.len()
                    && branch.plan.read_pages.page_ids().eq(matched.iter().copied()));
                let ids=if all_matched_selected {
                    HashSet::new()
                } else {
                    // The group may repeat a physical page. Keep every identity selected
                    // anywhere, exactly as the existing SDK release contract does.
                    let mut selected:HashSet<u64,ahash::RandomState>=HashSet::with_capacity_and_hasher(matched.len(),Default::default());
                    for branch in &kv.branches {
                        selected.extend(branch.plan.read_pages.page_ids());
                        selected.extend(branch.plan.cow_sources.iter().map(|(page,_)|page.page_id));
                    }
                    matched.iter().copied().filter(|id|!selected.contains(id)).collect::<HashSet<_>>()
                };
                if !ids.is_empty() {
                    self.scope.check()?;
                    let pages=self.prefix_templates.iter().flat_map(|(template,key)|ids.iter().map(move |id| {
                        let mut page=template.clone();page.page_id=*id;(page,key.clone())
                    })).collect::<Vec<_>>();
                    for batch in pages.chunks(256) {self.refs.release_batch(&self.scope,batch)?;}
                    self.metadata.release_published_cache_protection(&self.scope,pages.iter().map(|(page,_)|page))?;
                }
            }
        }
        self.scope.check()?;
        Ok(ResolvedPreparation {kv_origin,input,prefix_len:planned.prefix_len,capacity_rows:planned.capacity_rows,resource_demands:planned.resource_demands,
            kv})
    }
}
struct PreparationAllocation {cache:Arc<PreparationCache>}
impl DeferredAllocationResolver for PreparationAllocation {
    fn scope(&self)->&Arc<RequestScope> {&self.cache.scope}
    fn identity(&self)->Result<Value> {Ok(allocation_identity(self.cache.schema_identity()?))}
    fn shared_identity(&self)->Result<crate::global_param::transfers::SharedIdentityValue> {
        Ok(crate::global_param::transfers::SharedIdentityValue::Object(vec![
            ("schema",crate::global_param::transfers::SharedIdentityValue::EncodedJson(self.cache.schema_identity_encoded_arc()?)),
        ]))
    }
    fn resolve(&self)->Result<AllocationSubmission> {
        let ready=self.cache.resolve()?;
        ready.kv.clone().ok_or_else(||invalid("missing resource allocation plan"))
    }
    fn allocation_wait_override(&self)->Option<std::time::Duration> {
        self.cache.schema.declaration.allocation_wait_ms.map(std::time::Duration::from_millis)
    }
}
struct PreparationReceipt {cache:Arc<PreparationCache>,after:Vec<u64>}
impl NativeRequestOperation for PreparationReceipt {
    fn scope(&self)->&Arc<RequestScope> {&self.cache.scope}
    fn priority(&self)->crate::global_param::transfers::NativeOperationPriority {
        crate::global_param::transfers::NativeOperationPriority::ResourceAdmission
    }
    fn identity(&self)->Result<Value> {Ok(receipt_identity(self.cache.schema_identity()?,self.cache.stage.identity()))}
    fn shared_identity(&self)->Result<crate::global_param::transfers::SharedIdentityValue> {
        Ok(crate::global_param::transfers::SharedIdentityValue::Object(vec![
            ("schema",crate::global_param::transfers::SharedIdentityValue::EncodedJson(self.cache.schema_identity_encoded_arc()?)),
            ("stage",self.cache.stage.identity().into()),
            ("kind",Value::String("resource_prepared".into()).into()),
        ]))
    }
    fn preparation_parent(&self)->Option<u64> {self.cache.stage.parent}
    fn preparation_identity(&self)->Option<Arc<str>> {self.cache.stage.identity.as_deref().map(Arc::from)}
    fn dependencies(&self)->Vec<u64> {self.after.clone()}
    fn existing_serving_dependencies(&self)->Vec<(u64,crate::global_param::transfers::ServingBorrow)> {
        self.cache.schema.declaration.existing_serving.iter().map(|item|(item.operation,item.binding)).collect()
    }
    fn publication_context_admission(&self)->Option<crate::global_param::transfers::PublicationContextAdmission> {
        self.cache.publication.as_ref().map(|context|context.admission.clone())
    }
    fn retirement_owner(&self)->Option<u64> {
        self.cache.schema.declaration.allocation_operation
    }
    fn execute(&self)->Pin<Box<dyn Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async move {
            let receipt=self.execute_receipt().await?;
            Ok(serde_json::to_value(&receipt)?)
        })
    }
    fn execute_receipt(&self)->Pin<Box<dyn Future<Output=Result<crate::global_param::transfers::NativeReceipt>>+Send+'_>> {
        Box::pin(async move {
            let timer=Timer::sync(self.cache.scope.request(),self.cache.schema.declaration.receipt_operation,"unified.receipt");
            let checkpoint_restore=match self.cache.stage.restored_operation {
                Some(mat_op)=>match async {
                    let transfers=self.cache.transfers()?;
                    let reports=transfers.wait_request_selected(self.cache.scope.owner(),self.cache.scope.request(),&[mat_op]).await?;
                    super::checkpoint_preparation::receipt(json!({"operations":reports}),mat_op)
                }.await {
                    Ok(val)=>Some(val),
                    Err(err)=>{timer.finish(false);return Err(err);}
                },
                None=>self.cache.stage.restored.clone(),
            };
            let result=(|| {
                self.cache.scope.check()?;
                let ready=self.cache.resolve()?;let transfers=self.cache.transfers()?;
                let d=&self.cache.schema.declaration;
                let kv=if let Some(operation)=d.allocation_operation {
                    let mut reports=transfers.poll_request_selected(self.cache.scope.owner(),self.cache.scope.request(),Some(&[operation]))?;
                    if reports.len()!=1 || reports[0].operation!=operation {return Err(invalid("resource operation missing"));}
                    let status=reports.remove(0).status;
                    if !matches!(status,TransferStatus::Prepared {..}|TransferStatus::PreparedGroup {..}) {
                        return Err(invalid("resource allocation did not commit"));
                    }
                    Some(status)
                }else{None};
                let context_timer=Timer::sync(self.cache.scope.request(),d.receipt_operation,"unified.receipt.context");
                let (publication_context,compact_publication_context,canonical)=match &self.cache.publication {
                    Some(context) if d.compact_publication_context => {
                        let (compact,canonical)=context.bind_compact(&transfers,None)?;
                        (None,Some(compact),canonical)
                    }
                    Some(context)=> {let (wire,canonical)=context.bind(&transfers,None)?;(Some(wire),None,canonical)},
                    None=>(None,None,super::resource_prepare_geometry::layout_declaration(&self.cache.schema)?),
                };
                context_timer.finish(true);
                if let Some(operation)=d.allocation_operation {
                    let end=ready.capacity_rows.div_ceil(d.page_size).checked_mul(d.page_size)
                        .and_then(|rows|ready.kv_origin.checked_add(rows)).ok_or_else(||invalid("allocation extent overflow"))?;
                    let extents=canonical.lanes.iter().filter(|lane|lane.lane==0).flat_map(|lane|&lane.domains)
                        .filter(|domain|domain.kind==crate::global_param::transfers::PublicationKind::Kv)
                        .map(|domain|crate::global_param::transfers::PublicationRange {domain:domain.clone(),start:ready.kv_origin as u64,end:end as u64})
                        .collect::<Vec<_>>();
                    // Opaque arena/state-only groups have no token publication
                    // domain. Their original allocation still owns the slots;
                    // do not invent a KV extent for that different geometry.
                    if !extents.is_empty() {
                        transfers.bind_preparation_extents(self.cache.scope.owner(),self.cache.scope.request(),
                            crate::global_param::transfers::PublicationAllocation {request:self.cache.scope.request(),operation},extents)?;
                    }
                }
                let slots_timer=Timer::sync(self.cache.scope.request(),d.receipt_operation,"unified.receipt.slots");
                let ranges=super::resource_prepare_geometry::slot_ranges_at(&self.cache.schema,&canonical,self.cache.scope.request(),
                    ready.kv_origin,ready.prefix_len,ready.capacity_rows,ready.kv.as_ref())?;
                slots_timer.finish(true);
                if let Some(context)=&self.cache.publication {
                    let bind_timer=Timer::sync(self.cache.scope.request(),d.receipt_operation,"unified.receipt.bind_geometry");
                    transfers.bind_preparation_slot_ranges(self.cache.scope.owner(),self.cache.scope.request(),context.reference,ranges)?;
                    bind_timer.finish(true);
                    if !self.cache.existing.is_empty() {
                        let rebind_timer=Timer::sync(self.cache.scope.request(),d.receipt_operation,"unified.receipt.rebind_geometry");
                        transfers.rebind_existing_slot_ranges(self.cache.scope.owner(),self.cache.scope.request(),context.reference,
                            &self.cache.existing.iter().map(|(reference,_)|*reference).collect::<Vec<_>>())?;
                        rebind_timer.finish(true);
                    }
                }else {
                    let bind_timer=Timer::sync(self.cache.scope.request(),d.receipt_operation,"unified.receipt.bind_geometry");
                    transfers.bind_preparation_geometry(self.cache.scope.owner(),self.cache.scope.request(),ranges)?;
                    bind_timer.finish(true);
                }
                self.cache.scope.check()?;
                let checkpoint_read=self.cache.stage.read.as_ref().map(|read|self.cache.status(&transfers,read.read_operation)).transpose()?;
                let envelope=preparation_receipt_values::finish(json!({"checkpoint_read":checkpoint_read,"checkpoint_restore":checkpoint_restore,"checkpoint_pipeline":self.cache.stage.identity,"publication_context":Value::Null,"kind":"resource_prepared","continuation":Value::Null,"continuation_hash_tail":Value::Null,"source_operation":d.source_operation,
                    "receipt_operation":d.receipt_operation,"receipt_retirement_owner":self.retirement_owner(),"allocation_operation":d.allocation_operation,
                    "kv_origin":ready.kv_origin,"prefix_len":ready.prefix_len,"capacity_rows":ready.capacity_rows,"total_len":ready.input.total_len,
                    "kv_hit_len":ready.input.kv_hit_len,
                    "content_page_ids":ready.input.content_page_ids,
                    "kv":Value::Null,"resource_demands":ready.resource_demands}),None,publication_context);
                let mut attachments=Vec::with_capacity(1);
                if let Some(status)=kv {attachments.push(("kv",status));}
                Ok(crate::global_param::transfers::NativeReceipt::with_compact_preparation_attachments(envelope,attachments,compact_publication_context,d.compact_aligned_assignments))
            })();
            timer.finish(result.is_ok());result
        })
    }
}
impl ServiceRuntime {
    pub(crate) async fn prepare_resources_operations(&self,owner:OwnerToken,request:u64,declaration:ResourcePrepareRequest)->Result<Vec<crate::global_param::transfers::OperationReport>> {
        self.prepare_resources_stage_operations(owner,request,declaration,Default::default()).await
    }
    pub(super) async fn prepare_resources(&self,owner:OwnerToken,request:u64,declaration:ResourcePrepareRequest)->Result<Value> {
        self.prepare_resources_stage(owner,request,declaration,Default::default()).await
    }
    pub(super) async fn prepare_resources_stage(&self,owner:OwnerToken,request:u64,declaration:ResourcePrepareRequest,stage:super::checkpoint_preparation::PreparationStage)->Result<Value> {
        Ok(json!({"operations":self.prepare_resources_stage_operations(owner,request,declaration,stage).await?}))
    }
    async fn prepare_resources_stage_operations(&self,owner:OwnerToken,request:u64,declaration:ResourcePrepareRequest,stage:super::checkpoint_preparation::PreparationStage)->Result<Vec<crate::global_param::transfers::OperationReport>> {
        if !self.healthy() {return Err(DataFlowError::Metadata("provider heartbeat is not confirmed".into()));}
        let operation=declaration.receipt_operation;
        let schema_timer=Timer::sync(request,operation,"unified.schema");
        let schema=self.resource_prepare_schema(declaration);
        schema_timer.finish(schema.is_ok());
        let schema=schema?;
        let scope=self.transfers.request_scopes(&[(owner,request)])?.remove(0);scope.check()?;
        let pools=schema.kv_targets.iter().map(|target|target.target.location.pool.clone()).collect::<Vec<_>>();
        self.registry.check_model_admission(&pools)?;
        self.bind_management_allocation(owner,request,&pools)?;
        let existing=super::resource_prepare_context::borrow_existing(&schema,&scope,&self.global_refs)?;
        let publication=super::resource_prepare_context::prepare_context(self,owner,request,&schema)?;
        let prefix_templates=match &schema.declaration.kv {
            Some(kv)=>{
                let token_indices=kv.token_component_indices()?;
                let token_index_set:std::collections::HashSet<usize>=token_indices.iter().copied().collect();
                let metadata_entries: Vec<_> = schema
                    .kv_targets
                    .iter()
                    .enumerate()
                    .map(|(idx, target)| {
                        let page_tokens = if token_index_set.contains(&idx) { schema.declaration.page_size } else { 0 };
                        (&target.template, &target.target, page_tokens, target.page_stripe)
                    })
                    .collect();
                self.replicas.register_prepare_component_metadata(&metadata_entries);
                token_indices.into_iter().map(|index| {
                    let target=&schema.kv_targets[index];(target.template.clone(),target.target.clone())
                }).collect::<Vec<_>>()
            },
            None=>vec![],
        };
        let prefix_stripes_vec=match &schema.declaration.kv {
            Some(kv)=> kv.token_component_indices()?.into_iter()
                .map(|index|schema.kv_targets[index].page_stripe).collect::<Vec<_>>(),
            None=>vec![],
        };
        let prefix_stripes = prefix_stripes_vec.iter().any(|s| !s.is_full())
            .then(|| prefix_stripes_vec.clone());
        let d=&schema.declaration;
        let require_complete_prefix = match &d.prefix {
            crate::service::resource_prepare::ResourcePrefixPolicy::Declared { constraints } => {
                constraints.required_available_rows > 0
            }
            crate::service::resource_prepare::ResourcePrefixPolicy::Exact { rows } => *rows > 0,
            crate::service::resource_prepare::ResourcePrefixPolicy::MaxAvailable { .. } => false,
        };
        let source=match &d.source {
            ResourcePrepareSource::NewInput {page_ids,kv_end,..}=>{
                let rem = *kv_end % d.page_size;
                let tail_partial_tokens = (rem > 0 && page_ids.len() == kv_end.div_ceil(d.page_size))
                    .then_some((d.page_size, rem));
                if prefix_templates.is_empty() || page_ids.is_empty() {if stage.parent.is_some() {PreparationSource::ExistingNative {operation:d.source_operation}}else{PreparationSource::Empty}}
                else{PreparationSource::Prefix {templates:prefix_templates.clone(),stripes:prefix_stripes.clone(),ids:page_ids.clone(),tail_partial_tokens,require_complete:require_complete_prefix,metadata:self.metadata.clone(),materializer:self.materializer.clone()}}
            },
            ResourcePrepareSource::StaticIntent {match_operation,intent}=>match match_operation {
                Some(operation)=>PreparationSource::ExistingPrefix {operation:*operation,templates:prefix_templates.clone(),stripes:prefix_stripes.clone(),ids:intent.read_page_ids.clone()},
                None=>PreparationSource::Empty,
            },
            ResourcePrepareSource::ExistingPrefix {match_operation,page_ids,..}=>PreparationSource::ExistingPrefix {

                operation:*match_operation,templates:prefix_templates.clone(),stripes:prefix_stripes.clone(),ids:page_ids.clone()},
        };
        let mut sources=vec![(d.source_operation,source)];
        if let Some(operation)=d.kv_options.as_ref().and_then(|options|options.checkpoint_operation) {
            if !sources.iter().any(|(id,_)|*id==operation) {
                sources.push((operation,PreparationSource::ExistingNative {operation}));
            }
        }
        if let Some(read)=&stage.read {
            let constraints=match &d.prefix {
                ResourcePrefixPolicy::Declared {constraints}=>constraints.clone(),
                ResourcePrefixPolicy::MaxAvailable {limit,min_forward_rows}=>crate::global_param::resource_prepare::PrefixConstraints {
                    limit:*limit,min_forward_rows:*min_forward_rows,..Default::default()},
                ResourcePrefixPolicy::Exact {rows}=>crate::global_param::resource_prepare::PrefixConstraints {
                    required_available_rows:*rows,limit:Some(*rows),..Default::default()},
            };
            let (total,end)=match &d.source {
                ResourcePrepareSource::NewInput {total_len,kv_end,..}|ResourcePrepareSource::ExistingPrefix {total_len,kv_end,..}=>(Some(*total_len),Some(*kv_end)),
                _=>(None,None),
            };
            let (effective_max_end, prefix_source) =
                if let Some(fixed_end) = static_checkpoint_read_bound(&d.prefix, total, end, read.max_end) {
                    (fixed_end, None)
                } else {
                    let source = self
                        .transfers
                        .native_prefix_source(owner, request, d.source_operation, d.page_size)?
                        .with_selection(total, end, constraints);
                    (read.max_end, Some(source))
                };

            let kv_macro_sample = prefix_templates
                .first()
                .map(|(page, _)| (page.clone(), d.page_size));
            let (work,cleanup)=self.metadata.prepare_checkpoint_read_work(&self.transfers,owner,request,&read.parameter,&read.name,&read.chain,
                effective_max_end,read.members.clone(),read.other.clone(),read.hash_ids.clone(),Some(read.endpoint.clone()),prefix_source,kv_macro_sample)?;
            sources.push((read.read_operation,PreparationSource::Native {work,cleanup:Some((read.cleanup_operation,cleanup))}));
        }
        let source_ids=sources.iter().map(|(operation,_)|*operation).collect::<Vec<_>>();
        let activation=d.session_activation.as_ref().map(|declaration|Ok::<_,DataFlowError>((declaration.operation,super::resource_prepare_activation::preparation_activation(self,scope.clone(),declaration,source_ids.clone())?))).transpose()?;
        let cache=Arc::new(PreparationCache {stage,existing,publication,scope,transfers:Arc::downgrade(&self.transfers),schema:Arc::new(schema),
            schema_identity:std::sync::OnceLock::new(),
            schema_identity_encoded:std::sync::OnceLock::new(),
            refs:self.global_refs.clone(),metadata:self.metadata.clone(),prefix_templates,prefix_stripes:prefix_stripes_vec,resolved:Mutex::new(None)});
        let mut allocations=Vec::new();
        if let Some(operation)=cache.schema.declaration.allocation_operation {allocations.push(DeferredPreparationAllocation {
            operation,resolver:Arc::new(PreparationAllocation {cache:cache.clone()})});}
        let producers=Vec::new();
        let after=if allocations.is_empty() {
            activation.as_ref().map_or(source_ids,|(id,_)|vec![*id])
        } else {
            let mut deps:Vec<u64>=allocations.iter().map(|allocation|allocation.operation).collect();
            if let Some((id,_))=&activation {deps.push(*id);}
            deps
        };
        let serving=cache.schema.declaration.serving.iter().map(|item|(item.operation,item.binding.clone())).collect();
        let wait_operations=vec![operation];
        let receipt=Arc::new(PreparationReceipt {cache,after});
        let admit_timer=Timer::sync(request,operation,"unified.admit");
        let admitted=self.transfers.submit_resource_preparation(owner,request,sources,self.global_refs.clone(),allocations,producers,serving,activation,operation,receipt);
        admit_timer.finish(admitted.is_ok());admitted?;
        // This is an observer only. A failed dependency can be reported before
        // a sibling's IO drains; the original request owner must still cancel
        // and await its canonical physical drain on failure/disconnection.
        let wait_timer=Timer::wall(request,operation,"unified.wait");
        // The same RPC includes logical readiness, never the physical C which
        // still depends on the original unsealed Compute producers.
        let reports=self.transfers.wait_request_selected(owner,request,&wait_operations).await;
        wait_timer.finish(reports.as_ref().is_ok_and(|reports|reports.iter().all(|report|
            matches!(report.status,TransferStatus::NativeOperation {cancel_requested:false,..}))));
        reports
    }
}

#[cfg(test)]
#[path="resource_prepare_runtime_tests.rs"]
mod resolution_tests;

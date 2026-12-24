//! Deferred plan resolution is a CPU phase of the original allocation job.
//! It never waits for another queued job or owns a second request registry.
use super::*;
use crate::{lifecycle::RequestScope,global_param::{request_refs::{GlobalRequestRefs,PageRef},
    session_allocation::AllocationSubmission,metadata::redis::RedisMetadata}};
use super::sequence_materializer::SequenceMaterializer;

// Consume already-built identity Values without json!'s to_value(&value)
// traversal. Field order is part of the existing serialized replay identity.
fn identity_object<const N:usize>(fields:[(&str,Value);N])->Value {
    #[cfg(test)]
    let reference=IDENTITY_PARITY.with(|enabled|enabled.get()).then(|| {
        let get=|name:&str| &fields.iter().find(|(key,_)|*key==name).expect("original identity field").1;
        // Frozen old json! wrappers: independent names and insertion order.
        // Identity callbacks already ran once; reference only borrows their Values.
        let reference=if fields.iter().any(|(key,_)|*key=="sequence_pair") {
            assert_eq!(N,10);
            json!({"sequence_pair":get("sequence_pair"),"activation":get("activation"),"sources":get("sources"),
                "allocations":get("allocations"),"producers":get("producers"),"serving":get("serving"),
                "receipt_operation":get("receipt_operation"),"receipt":get("receipt"),
                "receipt_after":get("receipt_after"),"receipt_bytes":get("receipt_bytes")})
        }else if fields.iter().any(|(key,_)|*key=="source") {
            assert_eq!(N,2);
            json!({"operation":get("operation"),"source":get("source")})
        }else if fields.iter().any(|(key,_)|*key=="resolver") {
            assert_eq!(N,2);
            json!({"operation":get("operation"),"resolver":get("resolver")})
        }else {
            assert_eq!(N,4);
            json!({"operation":get("operation"),"work":get("work"),"after":get("after"),"bytes":get("bytes")})
        };
        serde_json::to_vec(&reference).unwrap()
    });
    let mut object=serde_json::Map::new();
    for (key,value) in fields {object.insert(key.to_owned(),value);}
    let value=Value::Object(object);
    #[cfg(test)]
    if let Some(reference)=reference {assert_eq!(serde_json::to_vec(&value).unwrap(),reference,"actual preparation identity bytes changed");}
    value
}
#[cfg(test)]
thread_local! {static IDENTITY_PARITY:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};}
#[cfg(test)]
pub(super) struct IdentityParityGuard(bool);
#[cfg(test)]
impl IdentityParityGuard {pub(super) fn new()->Self {Self(IDENTITY_PARITY.with(|value|value.replace(true)))}}
#[cfg(test)]
impl Drop for IdentityParityGuard {fn drop(&mut self) {IDENTITY_PARITY.with(|value|value.set(self.0));}}

pub(crate) enum PreparationSource {
    Empty,
    /// Original native source and its mandatory disposer enter this same batch.
    Native {work:Arc<dyn NativeRequestOperation>,cleanup:Option<(u64,Arc<dyn RequestCleanup>)>},
    Prefix {templates:Vec<PageRef>,stripes:Option<Vec<crate::service::models::PageStripe>>,ids:Vec<u64>,tail_partial_tokens:Option<(usize,usize)>,require_complete:bool,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>},
    ExistingNative {operation:u64},
    ExistingPrefix {operation:u64,templates:Vec<PageRef>,stripes:Option<Vec<crate::service::models::PageStripe>>,ids:Vec<u64>},
}
impl PreparationSource {
    fn identity(&self)->Result<Value> {Ok(match self {
        Self::Prefix {templates,stripes,ids,..}=>if let Some(stripes) = stripes.as_ref().filter(|s| s.iter().any(|st| !st.is_full())) {
            json!({"kind":"prefix","templates":templates,"stripes":stripes,"ids":ids})
        } else {
            json!({"kind":"prefix","templates":templates,"ids":ids})
        },
        Self::Native {work,cleanup}=>json!({"kind":"native_source","work":work.identity()?,"after":work.dependencies(),"bytes":work.active_bytes(),"cleanup":cleanup.as_ref().map(|(id,work)|Ok::<_,DataFlowError>(json!({"operation":id,"identity":work.identity()?}))).transpose()?}),
        Self::Empty=>json!({"kind":"empty_prefix"}),
        Self::ExistingPrefix {operation,templates,stripes,ids}=>if let Some(stripes) = stripes.as_ref().filter(|s| s.iter().any(|st| !st.is_full())) {
            json!({"kind":"existing_prefix","operation":operation,"templates":templates,"stripes":stripes,"ids":ids})
        } else {
            json!({"kind":"existing_prefix","operation":operation,"templates":templates,"ids":ids})
        },
        Self::ExistingNative {operation}=>json!({"kind":"existing_native_receipt","operation":operation}),
    })}
    fn shared_identity(&self)->Result<requests::SharedIdentityValue> {
        match self {
            Self::Prefix {templates,stripes,ids,..}=>{
                let bytes=if let Some(stripes)=stripes.as_ref().filter(|vals| vals.iter().any(|stripe| !stripe.is_full())) {
                    #[derive(serde::Serialize)]
                    struct Wire<'a> {kind:&'static str,templates:&'a [PageRef],stripes:&'a [crate::service::models::PageStripe],ids:&'a [u64]}
                    serde_json::to_vec(&Wire {kind:"prefix",templates,stripes,ids})?
                } else {
                    #[derive(serde::Serialize)]
                    struct Wire<'a> {kind:&'static str,templates:&'a [PageRef],ids:&'a [u64]}
                    serde_json::to_vec(&Wire {kind:"prefix",templates,ids})?
                };
                Ok(requests::SharedIdentityValue::EncodedJson(Arc::from(bytes)))
            },
            Self::Empty=>Ok(requests::SharedIdentityValue::EncodedJson(Arc::from(&b"{\"kind\":\"empty_prefix\"}"[..]))),
            Self::ExistingPrefix {operation,templates,stripes,ids}=>{
                let bytes=if let Some(stripes)=stripes.as_ref().filter(|vals| vals.iter().any(|stripe| !stripe.is_full())) {
                    #[derive(serde::Serialize)]
                    struct Wire<'a> {kind:&'static str,operation:u64,templates:&'a [PageRef],stripes:&'a [crate::service::models::PageStripe],ids:&'a [u64]}
                    serde_json::to_vec(&Wire {kind:"existing_prefix",operation:*operation,templates,stripes,ids})?
                } else {
                    #[derive(serde::Serialize)]
                    struct Wire<'a> {kind:&'static str,operation:u64,templates:&'a [PageRef],ids:&'a [u64]}
                    serde_json::to_vec(&Wire {kind:"existing_prefix",operation:*operation,templates,ids})?
                };
                Ok(requests::SharedIdentityValue::EncodedJson(Arc::from(bytes)))
            },
            Self::ExistingNative {operation}=>{
                #[derive(serde::Serialize)]
                struct Wire {kind:&'static str,operation:u64}
                Ok(requests::SharedIdentityValue::EncodedJson(Arc::from(serde_json::to_vec(&Wire {kind:"existing_native_receipt",operation:*operation})?)))
            },
            Self::Native {..}=>Ok(self.identity()?.into()),
        }
    }
}

/// Short synchronous policy resolution, outside the scheduler mutex. An
/// implementation may trim already authorized local references through the
/// original GlobalRequestRefs/metadata authority, checking the original scope
/// and caching the first success OR failure when several resolvers share it.
/// It must not do IO, reserve capacity, submit jobs, or wait for scheduler work.
/// Dependencies have committed before resolve; the returned plan still passes
/// the same canonical resource, footprint and source checks as direct work.
pub(crate) trait DeferredAllocationResolver:Send+Sync {
    fn scope(&self)->&Arc<RequestScope>;
    fn identity(&self)->Result<Value>;
    fn shared_identity(&self)->Result<requests::SharedIdentityValue> {
        Ok(requests::SharedIdentityValue::Owned(self.identity()?))
    }
    fn resolve(&self)->Result<AllocationSubmission>;
    fn allocation_wait_override(&self)->Option<std::time::Duration> {None}
}
pub(crate) struct DeferredPreparationAllocation {
    pub operation:u64,
    pub resolver:Arc<dyn DeferredAllocationResolver>,
}
/// Final writer identity is reserved in the original atomic preparation batch.
#[derive(Clone,serde::Serialize)]
pub(crate) struct DeferredPreparationProducer {
    pub operation:u64,pub allocation_operation:u64,
}
pub(super) struct DeferredProducerWork {
    pub scope:Arc<RequestScope>,pub allocation_operation:u64,
    receipt_operation:u64,refs:Arc<GlobalRequestRefs>,
}
pub(super) struct PrepareAllocationWork {
    resolver:Arc<dyn DeferredAllocationResolver>,refs:Arc<GlobalRequestRefs>,operation:u64,
    pub(super) prefix_pools:Arc<[crate::memory::Location]>,
    pub(super) prefix_pages:usize,
    pub(super) prefix_capacity:usize,
    pub(super) prefix_signature:Option<[u64;4]>,
}
struct EmptySource {scope:Arc<RequestScope>}
impl NativeRequestOperation for EmptySource {
    fn scope(&self)->&Arc<RequestScope> {&self.scope}
    fn identity(&self)->Result<Value> {Ok(json!({"kind":"empty_prefix"}))}
    fn execute(&self)->std::pin::Pin<Box<dyn std::future::Future<Output=Result<Value>>+Send+'_>> {
        Box::pin(async {self.scope.check()?;Ok(json!({"kind":"empty_prefix","pages":0}))})
    }
}

impl PhysicalTransfers {
    /// Admit the entire fixed DAG under the ordinary request ledger. Every
    /// member's digest includes all IDs/declarations, so an identical replay
    /// cannot attach a new successor to a previously admitted partial batch.
    pub(crate) fn submit_resource_preparation(&self,owner:OwnerToken,request:u64,
        sources:Vec<(u64,PreparationSource)>,refs:Arc<GlobalRequestRefs>,
        allocations:Vec<DeferredPreparationAllocation>,producers:Vec<DeferredPreparationProducer>,mut serving:Vec<(u64,ServingBorrow)>,activation:Option<(u64,Arc<dyn NativeRequestOperation>)>,receipt_operation:u64,
        receipt:Arc<dyn NativeRequestOperation>)->Result<Vec<OperationReport>> {
        let source_cleanups=sources.iter().filter(|(_,source)|matches!(source,PreparationSource::Native {cleanup:Some(_),..})).count();
        let publication=receipt.publication_context_admission();
        if !refs.uses_store(&self.shared.store) || sources.is_empty() || receipt_operation==0 || sources.len().saturating_add(source_cleanups).saturating_add(allocations.len()).saturating_add(producers.len()).saturating_add(usize::from(activation.is_some())).saturating_add(1)>256 {
            return Err(DataFlowError::Invalid("resource preparation store or operation bound".into()));
        }
        let scope=self.request_scopes(&[(owner,request)])?.remove(0);
        if !Arc::ptr_eq(receipt.scope(),&scope) || allocations.iter().any(|item|!Arc::ptr_eq(item.resolver.scope(),&scope)) {
            return Err(DataFlowError::Stale("resource preparation request authority".into()));
        }
        let allocation_ids=allocations.iter().map(|item|item.operation).collect::<Vec<_>>();
        let source_ids=sources.iter().map(|(operation,_)|*operation).collect::<Vec<_>>();
        let mut all=HashSet::new();
        if let Some((operation,work))=&activation {
            if *operation==0 || !all.insert(*operation) || !Arc::ptr_eq(work.scope(),&scope)
                || work.dependencies()!=source_ids || work.active_bytes()>self.shared.limits.max_active_bytes {
                return Err(DataFlowError::Invalid("preparation activation identity, authority or dependencies".into()));
            }
        }
        let allocation_after=source_ids.clone();

        if source_ids.iter().any(|id|*id==0 || !all.insert(*id)) {return Err(DataFlowError::Invalid("resource preparation source identities".into()));}
        for (index,(_,source)) in sources.iter().enumerate() {
            if let PreparationSource::Native {work,cleanup}=source {
                let after=work.dependencies();
                if !Arc::ptr_eq(work.scope(),&scope) || work.active_bytes()>self.shared.limits.max_active_bytes
                    || after.iter().any(|id|!source_ids[..index].contains(id))
                    || after.iter().collect::<HashSet<_>>().len()!=after.len()
                    || !work.existing_serving_dependencies().is_empty() || work.publication_context_admission().is_some() {
                    return Err(DataFlowError::Invalid("native preparation source authority or dependencies".into()));
                }
                if let Some((operation,cleanup))=cleanup {
                    if *operation==0 || !all.insert(*operation) || !Arc::ptr_eq(cleanup.scope(),&scope) {
                        return Err(DataFlowError::Invalid("native preparation source cleanup authority".into()));
                    }
                }
            }
        }
        if allocation_ids.iter().any(|id|*id==0 || !all.insert(*id)) || !all.insert(receipt_operation) {
            return Err(DataFlowError::Invalid("resource preparation operation identities".into()));
        }
        if producers.iter().any(|producer|producer.operation==0 || !all.insert(producer.operation)
            || producer.allocation_operation==0) {
            return Err(DataFlowError::Invalid("resource preparation producer identities or allocation".into()));
        }
        serving.sort_by_key(|(operation,_)|*operation);
        if serving.iter().any(|(operation,_)|!allocation_ids.contains(operation))
            || serving.windows(2).any(|rows|rows[0].0==rows[1].0) {
            return Err(DataFlowError::Invalid("preparation serving allocation coverage".into()));
        }
        let mut expected=if allocation_ids.is_empty() {
            activation.as_ref().map_or_else(||source_ids.clone(),|(id,_)|vec![*id])
        } else {
            let mut deps=allocation_ids.clone();
            if let Some((id,_))=&activation {deps.push(*id);}
            deps
        };
        expected.shrink_to_fit();
        if receipt.dependencies()!=expected || receipt.active_bytes()>self.shared.limits.max_active_bytes {
            return Err(DataFlowError::Invalid("resource preparation receipt dependencies or byte budget".into()));
        }
        for (source_operation,source) in &sources {
            if matches!(source,PreparationSource::ExistingNative {operation}|PreparationSource::ExistingPrefix {operation,..} if operation!=source_operation) {
                return Err(DataFlowError::Invalid("existing snapshot operation differs".into()));
            }
        }
        let identity_timer=crate::diagnostics::Timer::sync(request,receipt_operation,"unified.identity_build");
        let source_declarations=sources.iter().map(|(operation,source)|Ok(requests::SharedIdentityValue::Object(vec![
            ("operation",json!(operation).into()),("source",source.shared_identity()?),
        ]))).collect::<Result<Vec<_>>>()?;
        let activation_identity=activation.as_ref().map(|(id,work)|Ok::<_,DataFlowError>(identity_object([
            ("operation",json!(id)),("work",work.identity()?),
            ("after",json!(work.dependencies())),("bytes",json!(work.active_bytes())),
        ]))).transpose()?;
        let alloc_identities=allocations.iter().map(|item|Ok::<_,DataFlowError>(requests::SharedIdentityValue::Object(vec![
            ("operation",json!(item.operation).into()),
            ("resolver",item.resolver.shared_identity()?),
        ]))).collect::<Result<Vec<_>>>()?;
        let declaration=requests::SharedIdentityValue::Object(vec![
            ("sequence_pair",Value::Null.into()),
            ("activation",activation_identity.unwrap_or(Value::Null).into()),
            ("sources",requests::SharedIdentityValue::Array(source_declarations)),
            ("allocations",requests::SharedIdentityValue::Array(alloc_identities)),
            ("producers",json!(producers).into()),
            ("serving",json!(serving).into()),
            ("receipt_operation",json!(receipt_operation).into()),
            ("receipt",receipt.shared_identity()?),
            ("receipt_after",json!(expected).into()),
            ("receipt_bytes",json!(receipt.active_bytes()).into()),
        ]);
        identity_timer.finish(true);
        let entries_timer=crate::diagnostics::Timer::sync(request,receipt_operation,"unified.identity_entries");
        let encoding=requests::PreparationEncoding::new_shared(&declaration)?;
        let encode=|plan:&u8,out:&mut Vec<u8>|encoding.append_tagged(*plan,out);
        // The admission helper is synchronous: entries borrow this one immutable
        // declaration through both validation locks and the preparation closure.
        // Serde bytes, per-operation tags/digests and logical byte bounds are unchanged.
        let mut entries=sources.iter().filter(|(_,source)|!matches!(source,PreparationSource::ExistingNative {..}|PreparationSource::ExistingPrefix {..}))
            .flat_map(|(operation,source)| {
                let mut entries=vec![(*operation,0u8)];
                if let PreparationSource::Native {cleanup:Some((id,_)),..}=source {entries.push((*id,7u8));}
                entries
            }).collect::<Vec<_>>();
        if let Some((id,_))=&activation {entries.push((*id,4u8));}
        entries.extend(allocation_ids.iter().map(|operation|(*operation,1u8)));
        entries.push((receipt_operation,2u8));
        entries.extend(producers.iter().map(|producer|(producer.operation,3u8)));
        let count=entries.len();
        entries_timer.finish(true);
        // Only newly created transient receipts follow the original resource
        // owner. Sequence snapshots remain independently exportable roots;
        // borrowed existing operations retain their original retirement owner.
        let retirement_root=receipt.retirement_owner().unwrap_or(receipt_operation);
        let mut attachments=sources.iter().filter_map(|(operation,source)|
            matches!(source,PreparationSource::Empty|PreparationSource::Prefix {..})
                .then_some((*operation,retirement_root))).collect::<Vec<_>>();
        if let Some((operation,_))=&activation {attachments.push((*operation,retirement_root));}
        let prefix_sources=sources.iter().filter_map(|(_,source)|match source {
            PreparationSource::ExistingPrefix {operation,templates,stripes,ids}=>Some((*operation,templates.clone(),stripes.clone(),ids.clone())),
            _=>None,
        }).collect();
        let submitted=self.submit_request_work_with_encoded_context(owner,request,"resource_preparation",serving,attachments,publication,receipt_operation,prefix_sources,entries,&encode,move |entries| {
            if entries.len()!=count {return Err(DataFlowError::Invalid("resource preparation must be admitted atomically".into()));}
            for producer in &producers {
                if !allocation_ids.contains(&producer.allocation_operation) {
                    refs.borrow_allocation_group(&scope,producer.allocation_operation)?;
                }
            }
            let mut pending=Vec::with_capacity(count);
            let mut prepare_prefix_pools:Arc<[crate::memory::Location]>=Arc::from([]);
            let mut prepare_prefix_pages:usize=0;
            let mut prepare_prefix_capacity:usize=usize::MAX;
            let mut prepare_prefix_signature:Option<[u64;4]>=None;
            for (_,source) in sources {match source {
                PreparationSource::Native {work,cleanup}=> {
                    pending.push(Pending {bytes:work.active_bytes(),after:work.dependencies(),waiting_for:None,frontier:vec![],
                        plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {operation:work}))});
                    if let Some((_,cleanup))=cleanup {pending.push(Pending {bytes:0,after:vec![],waiting_for:None,frontier:vec![],plan:WorkPlan::Cleanup(cleanup)});}
                },
                PreparationSource::Empty=>pending.push(Pending {plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {
                    operation:Arc::new(EmptySource {scope:scope.clone()})})),bytes:0,waiting_for:None,after:vec![],frontier:vec![]}),
                PreparationSource::Prefix {templates,stripes,ids,tail_partial_tokens,require_complete,metadata,materializer}=>{
                    let prefix_pending=self.prepare_compact_prefix_work_striped(scope.clone(),templates,stripes,ids,tail_partial_tokens,require_complete,refs.clone(),metadata,materializer)?;
                    if let WorkPlan::Prefix(work)=&prefix_pending.plan {
                        prepare_prefix_pools=work.target_locations().into();
                        prepare_prefix_pages=work.target_page_count();
                        prepare_prefix_capacity=work.target_pool_capacity();
                        prepare_prefix_signature=Some(work.prefix_signature());
                    }
                    pending.push(prefix_pending);
                },
                PreparationSource::ExistingPrefix {..}=>{}, // Original source proof is checked by admission before enqueue.
                PreparationSource::ExistingNative {operation}=>{

                    let reports=self.poll_request_operation(owner,request,Some(operation))?;
                    if reports.len()!=1 || !matches!(reports[0].status,TransferStatus::NativeOperation {cancel_requested:false,..}) {
                        return Err(DataFlowError::Stale("preparation source native receipt is not committed".into()));
                    }
                },
            }
            }
            if let Some((_,work))=activation {
                pending.push(Pending {bytes:work.active_bytes(),after:source_ids.clone(),waiting_for:None,frontier:vec![],
                    plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {operation:work}))});
            }
            pending.extend(allocations.into_iter().map(|item|Pending {
                plan:WorkPlan::PrepareAllocation(PrepareAllocationWork {
                    resolver:item.resolver,refs:refs.clone(),operation:item.operation,
                    prefix_pools:prepare_prefix_pools.clone(),prefix_pages:prepare_prefix_pages,prefix_capacity:prepare_prefix_capacity,prefix_signature:prepare_prefix_signature,
                }),
                bytes:0,waiting_for:None,after:allocation_after.clone(),frontier:vec![],
            }));
            pending.push(Pending {bytes:receipt.active_bytes(),plan:WorkPlan::NativeOperation(Arc::new(native_operation::NativeOperationWork {operation:receipt})),
                waiting_for:None,after:expected,frontier:vec![]});
            pending.extend(producers.into_iter().map(|producer|Pending {
                plan:WorkPlan::DeferredProducer(DeferredProducerWork {scope:scope.clone(),refs:refs.clone(),
                    allocation_operation:producer.allocation_operation,receipt_operation}),
                bytes:0,waiting_for:None,after:vec![receipt_operation],frontier:vec![],
            }));
            Ok(pending)
        });
        let drop_timer=crate::diagnostics::Timer::sync(request,receipt_operation,"unified.identity_drop");
        drop(declaration);
        drop_timer.finish(true);
        submitted
    }
    /// Realize the already admitted final writer ID. The ordinary receipt edge
    /// keeps this job queued until installation succeeds; no second enqueue,
    /// completion milestone or operation registry is needed.
    pub(crate) fn realize_preparation_producer(&self,owner:OwnerToken,request:u64,receipt_operation:u64,
        operation:u64,plan:ProducerPlan)->Result<()> {
        let (id,receipt_id,refs,scope)={
            let state=self.shared.state.lock();self.check_owner(&state,owner)?;
            let id=requests::operation_job(&state,owner,request,operation)?;
            let receipt_id=requests::operation_job(&state,owner,request,receipt_operation)?;
            let job=&state.jobs[&id];
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            let Some(pending)=job.pending.as_ref() else {return Err(DataFlowError::Stale("preparation producer is not queued".into()));};
            let WorkPlan::DeferredProducer(work)=&pending.plan else {return Err(DataFlowError::Stale("preparation producer already realized".into()));};
            if work.receipt_operation!=receipt_operation || work.allocation_operation!=plan.allocation_operation
                || pending.after!=[receipt_id] || !plan.pages.is_empty() {
                return Err(DataFlowError::Invalid("preparation producer declaration changed".into()));
            }
            work.scope.check()?;
            (id,receipt_id,work.refs.clone(),work.scope.clone())
        };
        // Rank grants and their physical fence are constructed without holding
        // the scheduler lock. On rejected installation they drop unlocked.
        let mut prepared=self.prepare_staged_producer_work_with_scope(owner,request,plan,refs,scope.clone()).map_err(|error|match error {
            // The constructor has not exposed a grant or submitted IO. A
            // bounded registration rejection is safe failure, not quarantine.
            DataFlowError::Exhausted(message)|DataFlowError::Capacity(message)=>DataFlowError::Busy(message),
            other=>other,
        })?;
        let retired;
        {
            let mut state=self.shared.state.lock();self.check_owner(&state,owner)?;
            scope.check()?;
            let budget=state.bytes.clone();
            let job=state.jobs.get_mut(&id).ok_or_else(||DataFlowError::Stale("preparation producer disappeared".into()))?;
            if job.cancelled() {return Err(DataFlowError::Cancelled);}
            let pending=job.pending.as_ref().ok_or_else(||DataFlowError::Stale("preparation producer no longer queued".into()))?;
            if !matches!(&pending.plan,WorkPlan::DeferredProducer(_)) || pending.after!=[receipt_id] {
                return Err(DataFlowError::Stale("preparation producer changed during realization".into()));
            }
            // Native producers reserve their complete byte charge before any
            // grant becomes observable, including time spent waiting for seal.
            match &mut job.admission {
                Some(charge)=>if !charge.resize(prepared.bytes,self.shared.limits.max_active_bytes) {
                    return Err(DataFlowError::Busy("preparation producer in-flight byte budget".into()));
                },
                None=>job.admission=Some(budget.reserve(prepared.bytes,self.shared.limits.max_active_bytes)
                    .ok_or_else(||DataFlowError::Busy("preparation producer in-flight byte budget".into()))?),
            }
            prepared.after=vec![receipt_id];
            job.install_prepared_producer(&prepared.plan)?;
            retired=job.pending.replace(prepared);
            if !state.jobs[&id].pending.as_ref().unwrap().plan.native_ready() {
                state.park_native(id);
                if let Some(fence)=state.jobs[&id].pending.as_ref().and_then(|pending|pending.plan.native_events()) {
                    self.shared.native_ready.register(id,&fence);
                }
            }
        }
        drop(retired);self.shared.events.notify();Ok(())
    }

}

/// Shared direct/deferred allocation validation. No slot or IO is acquired.
pub(super) fn validate_allocation_submission(shared:&Shared,owner:OwnerToken,request:u64,operation:u64,
    submission:&AllocationSubmission,refs:&GlobalRequestRefs)->Result<usize> {
    if !refs.uses_store(&shared.store) || operation==0 {return Err(DataFlowError::Invalid("private operation/store".into()));}
    let mut detail=requests::request_timing::Trace::new(owner.id,request,"allocation_plan");
    let plan=&*submission;
    let (write_pages,bytes)=plan.counts()?;
    if bytes>shared.limits.max_active_bytes {return Err(DataFlowError::Exhausted("private batch exceeds active byte budget".into()));}
    if let Some(detail)=&mut detail {
        detail.mark("counts");detail.count("components",plan.branches.len() as u64);
        detail.count("read_rows",plan.branches.iter().map(|b|b.plan.read_pages.len() as u64).sum());
        detail.count("cow_rows",plan.branches.iter().map(|b|b.plan.cow_sources.len() as u64).sum());
        detail.count("scratch_rows",plan.branches.iter().map(|b|b.plan.scratch_pages as u64).sum());
        detail.count("write_pages",write_pages as u64);detail.count("write_bytes",bytes as u64);
    }
    submission.check_footprint(&shared.events)?;
    if let Some(detail)=&mut detail {detail.mark("footprint");}
    if let Some(resources)=submission.resources() {
        if resources.scope().owner()!=owner || resources.scope().request()!=request {
            return Err(DataFlowError::Stale("resources submission identity".into()));
        }
    } else {
        let inspected=refs.inspect_allocation_sources(owner,request,plan)?;
        if let Some(detail)=&mut detail {detail.count("inspected_sources",inspected as u64);}
    }
    if let Some(detail)=&mut detail {detail.mark("inspect");}
    Ok(bytes)
}
pub(super) fn prepare_validated_pending(shared:&Shared,scope:Arc<RequestScope>,operation:u64,
    submission:AllocationSubmission,refs:Arc<GlobalRequestRefs>,bytes:usize,wait_override:Option<std::time::Duration>)->Result<Pending> {
    scope.check()?;
    submission.check_resources(&scope,&shared.store)?;
    Ok(Pending {plan:WorkPlan::Allocation(AllocationWork {plan:submission,refs,scope,operation,preload_retry:Mutex::new(None),wait_override}),
        bytes,waiting_for:None,after:Vec::new(),frontier:Vec::new()})
}
pub(super) fn prepare_pending(shared:&Shared,scope:Arc<RequestScope>,operation:u64,
    submission:AllocationSubmission,refs:Arc<GlobalRequestRefs>,wait_override:Option<std::time::Duration>)->Result<Pending> {
    scope.check()?;
    let bytes=validate_allocation_submission(shared,scope.owner(),scope.request(),operation,&submission,&refs)?;
    prepare_validated_pending(shared,scope,operation,submission,refs,bytes,wait_override)
}

pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,pending)=wave.pop().unwrap();
    let WorkPlan::PrepareAllocation(work)=&pending.plan else {unreachable!()};
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        work.resolver.scope().check()?;
        let submission=work.resolver.resolve()?;
        prepare_pending(shared,work.resolver.scope().clone(),work.operation,submission,work.refs.clone(),work.resolver.allocation_wait_override())
    })).unwrap_or_else(|_|Err(DataFlowError::Invalid("allocation resolver unwound before physical IO".into())));
    let resolved=match result {
        Ok(resolved)=>resolved,
        Err(error)=>return vec![(id,pending,Event::AbortConfirmed,Some(Outcome::from_error(error)))],
    };
    // Compute lockful inventory projections outside the scheduler mutex. The
    // original job retains its signal, cancellation, replay identity and age.
    let scheduling=job::AllocationScheduling::from_plan(&resolved.plan);
    let can_run_inline={
        let mut state=shared.state.lock();
        let bytes=resolved.bytes;
        let budget=state.bytes.clone();
        let stopping=state.stopping;
        let job=state.jobs.get_mut(&id).expect("running preparation job");
        job.install_allocation_scheduling(scheduling);
        job.deadline=resolved.plan.timeout().map(|timeout|job.created+timeout);
        let cancelled=job.cancelled() || stopping;
        if !cancelled {
            match &mut job.admission {
                Some(charge)=>charge.resize(bytes,shared.limits.max_active_bytes),
                None=>match budget.reserve(bytes,shared.limits.max_active_bytes) {
                    Some(charge)=>{job.admission=Some(charge);true}
                    None=>false,
                },
            }
        } else {false}
    };
    if can_run_inline {
        // Byte budget and scheduling metadata are installed on this same job.
        // Execute the allocation immediately on the current worker instead of
        // requeueing through the scheduler mutex and waking another worker.
        return worker::run_allocation(shared,vec![(id,resolved)]).await;
    }
    // No physical allocation ran. Return this same job through the existing
    // requeue reducer; its resolved byte/pool demand is visible to the next
    // ordinary capacity selection before any slot reservation or COW begins.
    vec![(id,resolved,Event::CapacityUnavailable,None)]
}

#[cfg(test)]
mod borrowed_identity_tests {
    use super::*;
#[test]
fn frozen_identity_oracle_rejects_key_order_omission_and_addition() {
    let _guard=IdentityParityGuard::new();
    let valid=identity_object([("operation",json!(7)),("source",Value::Null)]);
    assert_eq!(serde_json::to_vec(&valid).unwrap(),br#"{"operation":7,"source":null}"#);
    assert!(std::panic::catch_unwind(||identity_object([
        ("source",Value::Null),("operation",json!(7)),
    ])).is_err(),"preserve_order replay bytes must not change");
    assert!(std::panic::catch_unwind(||identity_object([
        ("source",Value::Null),
    ])).is_err(),"missing original key must fail oracle");
    assert!(std::panic::catch_unwind(||identity_object([
        ("operation",json!(7)),("source",Value::Null),("extra",json!(true)),
    ])).is_err(),"extra key must fail oracle");
}
    fn declaration(pages:usize)->Value {
        // Same full source cardinality and repeated resolver/receipt schema as
        // production; timing below isolates identity material, not MM IO.
        let schema=json!({"source":{"kind":"new_input","page_ids":(0..pages as u64).collect::<Vec<_>>(),"total_len":pages*64,"kv_end":pages*64},"page_size":64,"allocation_budget":256});
        json!({"sources":[{"operation":1,"source":{"ids":(0..pages as u64).collect::<Vec<_>>()}}],
            "allocations":[{"operation":2,"resolver":{"schema":schema,"history":false,"reservation":false}}],
            "receipt_operation":3,"receipt":{"schema":schema,"kind":"resource_prepared"},"receipt_after":[2]})
    }
    fn payload<P:serde::Serialize>(plan:P)->Vec<u8> {
        serde_json::to_vec(&("resource_preparation",Vec::<(u64,ServingBorrow)>::new(),vec![(1u64,2u64)],plan)).unwrap()
    }
    #[test]
    fn borrowed_declaration_preserves_each_payload_digest_and_original_byte_budget() {
        for pages in [0,1,1024] {
            let declaration=declaration(pages);let mut owned_bytes=0;let mut borrowed_bytes=0;
            for tag in 0u8..8 {
                let old=payload((tag,declaration.clone()));let new=payload((tag,&declaration));
                assert_eq!(old,new);assert_eq!(blake3::hash(&old),blake3::hash(&new));
                owned_bytes+=old.len();borrowed_bytes+=new.len();
                let mut changed=declaration.clone();changed["receipt_operation"]=json!(4);
                assert_ne!(blake3::hash(&new),blake3::hash(&payload((tag,&changed))));
                assert_ne!(blake3::hash(&new),blake3::hash(&payload((tag+1,&declaration))));
            }
            assert_eq!(owned_bytes,borrowed_bytes);
            assert_eq!(owned_bytes>8*1024*1024,borrowed_bytes>8*1024*1024);
        }
        // The large declaration must not evade the original cumulative bound.
        let declaration=json!({"source":"x".repeat(3*1024*1024)});
        let old=(0u8..3).map(|tag|payload((tag,declaration.clone())).len()).sum::<usize>();
        let new=(0u8..3).map(|tag|payload((tag,&declaration)).len()).sum::<usize>();
        assert_eq!(old,new);assert!(new>8*1024*1024);
    }
    #[test]
    #[ignore="local identity construction/clone/serialize/drop phases; not MM IO or model latency"]
    fn preparation_borrowed_identity_local_cost() {
        use std::{hint::black_box,time::Instant};
        for concurrency in [1,64] {for round in 0..6 {for borrowed in if round%2==0 {[false,true]}else{[true,false]} {
            let start=Instant::now();
            let samples=std::thread::scope(|scope| {
                let threads=(0..concurrency).map(|_|scope.spawn(move || {
                    let mut totals=[0u128;4];
                    for _ in 0..20 {
                        let began=Instant::now();let value=declaration(1024);totals[0]+=began.elapsed().as_nanos();
                        if borrowed {
                            let began=Instant::now();let entries=(0u8..3).map(|tag|(tag,&value)).collect::<Vec<_>>();totals[1]+=began.elapsed().as_nanos();
                            let began=Instant::now();for entry in &entries {black_box(blake3::hash(&payload(entry)));}totals[2]+=began.elapsed().as_nanos();
                            let began=Instant::now();drop(entries);drop(value);totals[3]+=began.elapsed().as_nanos();
                        }else {
                            let began=Instant::now();let entries=(0u8..3).map(|tag|(tag,value.clone())).collect::<Vec<_>>();totals[1]+=began.elapsed().as_nanos();
                            let began=Instant::now();for entry in &entries {black_box(blake3::hash(&payload(entry)));}totals[2]+=began.elapsed().as_nanos();
                            let began=Instant::now();drop(entries);drop(value);totals[3]+=began.elapsed().as_nanos();
                        }
                    }totals
                })).collect::<Vec<_>>();
                threads.into_iter().map(|thread|thread.join().unwrap()).collect::<Vec<_>>()
            });
            let sums=(0..4).map(|i|samples.iter().map(|row|row[i]).sum::<u128>()).collect::<Vec<_>>();
            eprintln!("preparation_identity concurrency={concurrency} pages=1024 entries=3 calls_per_thread=20 round={round} borrowed={borrowed} batch_wall_ns={} build_thread_wall_ns={} entries_thread_wall_ns={} serialize_hash_thread_wall_ns={} drop_thread_wall_ns={}",start.elapsed().as_nanos(),sums[0],sums[1],sums[2],sums[3]);
        }}}
    }
    // Frozen old wrappers are deliberately independent of identity_object's
    // field arrays. Callback results are represented by owned Values once.
    fn move_bench_declaration(moved:bool,pages:usize)->Value {
        let schema=json!({"source":{"kind":"new_input","page_ids":(0..pages as u64).collect::<Vec<_>>(),"total_len":pages*64,"kv_end":pages*64},"page_size":64,"allocation_budget":256});
        let source=json!({"ids":(0..pages as u64).collect::<Vec<_>>(),"templates":[{"component":0,"rank":0}]});
        let resolver=json!({"schema":schema,"history":false,"reservation":false});
        let receipt=json!({"schema":schema,"kind":"resource_prepared"});
        assemble_move_bench(moved,source,resolver,receipt)
    }
    fn assemble_move_bench(moved:bool,source:Value,resolver:Value,receipt:Value)->Value {
        if moved {
            let sources=vec![identity_object([("operation",json!(1)),("source",source)])];
            let allocations=vec![identity_object([("operation",json!(2)),("resolver",resolver)])];
            identity_object([("sequence_pair",Value::Null),("activation",Value::Null),
                ("sources",Value::Array(sources)),("allocations",Value::Array(allocations)),
                ("producers",json!([])),("serving",json!([])),("receipt_operation",json!(3)),
                ("receipt",receipt),("receipt_after",json!([2])),("receipt_bytes",json!(0))])
        } else {
            let sources=vec![json!({"operation":1,"source":source})];
            let allocations=vec![json!({"operation":2,"resolver":resolver})];
            json!({"sequence_pair":null,"activation":null,"sources":sources,"allocations":allocations,
                "producers":[],"serving":[],"receipt_operation":3,"receipt":receipt,"receipt_after":[2],"receipt_bytes":0})
        }
    }
    #[test]
    #[ignore="frozen macro versus moved full declaration; local CPU only, not daemon latency"]
    fn preparation_json_move_local_cost() {
        use std::{hint::black_box,time::Instant};
        fn cpu()->u128 {
            let mut t=libc::timespec {tv_sec:0,tv_nsec:0};
            assert_eq!(unsafe {libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID,&mut t)},0);
            t.tv_sec as u128*1_000_000_000+t.tv_nsec as u128
        }
        // Independent frozen keys/order and complete serialized bytes, not Value equality.
        for pages in [0,1,1024] {
            assert_eq!(serde_json::to_vec(&move_bench_declaration(false,pages)).unwrap(),
                serde_json::to_vec(&move_bench_declaration(true,pages)).unwrap());
        }
        for concurrency in [1,64] {for round in 0..6 {for moved in if round%2==0 {[false,true]} else {[true,false]} {
            let began=Instant::now();
            let sums=std::thread::scope(|scope| {
                let threads=(0..concurrency).map(|_|scope.spawn(move || {
                    let mut sums=[0u128;8];
                    for _ in 0..20 {
                        let w=Instant::now();let c=cpu();
                        // Both arms create exactly the same owned callback results.
                        let schema=json!({"source":{"kind":"new_input","page_ids":(0..1024u64).collect::<Vec<_>>(),"total_len":65536,"kv_end":65536},"page_size":64,"allocation_budget":256});
                        let source=json!({"ids":(0..1024u64).collect::<Vec<_>>(),"templates":[{"component":0,"rank":0}]});
                        let resolver=json!({"schema":schema,"history":false,"reservation":false});
                        let receipt=json!({"schema":schema,"kind":"resource_prepared"});
                        drop(schema);
                        sums[0]+=w.elapsed().as_nanos();sums[1]+=cpu()-c;
                        let w=Instant::now();let c=cpu();
                        let value=assemble_move_bench(moved,source,resolver,receipt);
                        sums[2]+=w.elapsed().as_nanos();sums[3]+=cpu()-c;
                        let w=Instant::now();let c=cpu();
                        let bytes=serde_json::to_vec(&value).unwrap();black_box(blake3::hash(&bytes));
                        sums[4]+=w.elapsed().as_nanos();sums[5]+=cpu()-c;
                        let w=Instant::now();let c=cpu();drop(bytes);drop(value);
                        sums[6]+=w.elapsed().as_nanos();sums[7]+=cpu()-c;
                    } sums
                })).collect::<Vec<_>>();
                let mut total=[0u128;8];for thread in threads {let row=thread.join().unwrap();for i in 0..8 {total[i]+=row[i];}}total
            });
            eprintln!("preparation_json_move concurrency={concurrency} pages=1024 calls_per_thread=20 round={round} moved={moved} batch_wall_ns={} input_wall_ns={} input_cpu_ns={} assemble_wall_ns={} assemble_cpu_ns={} serialize_hash_wall_ns={} serialize_hash_cpu_ns={} drop_wall_ns={} drop_cpu_ns={}",began.elapsed().as_nanos(),sums[0],sums[1],sums[2],sums[3],sums[4],sums[5],sums[6],sums[7]);
        }}}
    }

    #[test]
    fn preparation_source_shared_identity_matches_value_bytes() {
        let template = (
            PageIdentity {
                parameter: "kv".into(),
                revision: "rev1".into(),
                schema: "schema1".into(),
                component: "layer_00_k".into(),
                page_id: 0,
            },
            ReplicaKey {
                layout: "full".into(),
                location: crate::memory::Location {
                    endpoint: "local".into(),
                    epoch: 1,
                    pool: "pool0".into(),
                    storage: crate::memory::StorageMedium::Host {
                        numa: None,
                        pinned: false,
                    },
                },
            },
        );
        let full_stripe = crate::service::models::PageStripe::FULL;
        let partial_stripe = crate::service::models::PageStripe {
            stride: 2,
            first: 1,
        };
        let cases = vec![
            PreparationSource::Empty,
            PreparationSource::ExistingNative { operation: 42 },
            PreparationSource::ExistingPrefix {
                operation: 17,
                templates: vec![template.clone()],
                stripes: Some(vec![full_stripe]),
                ids: vec![10, 20, 30],
            },
            PreparationSource::ExistingPrefix {
                operation: 18,
                templates: vec![template.clone()],
                stripes: Some(vec![partial_stripe]),
                ids: vec![10, 20],
            },
            PreparationSource::Prefix {
                templates: vec![template.clone()],
                stripes: Some(vec![full_stripe]),
                ids: vec![1, 2, 3],
                tail_partial_tokens: None,
                require_complete: false,
                metadata: Arc::new(RedisMetadata::new_local("shared-id-test-1").unwrap()),
                materializer: None,
            },
            PreparationSource::Prefix {
                templates: vec![template],
                stripes: Some(vec![partial_stripe]),
                ids: vec![1, 2],
                tail_partial_tokens: Some((32, 64)),
                require_complete: true,
                metadata: Arc::new(RedisMetadata::new_local("shared-id-test-2").unwrap()),
                materializer: None,
            },
        ];
        for source in cases {
            let old_val = source.identity().unwrap();
            let new_shared = source.shared_identity().unwrap();
            let old_enc = requests::PreparationEncoding::new(&old_val).unwrap();
            let new_enc = requests::PreparationEncoding::new_shared(&new_shared).unwrap();
            let mut old_bytes = Vec::new();
            let mut new_bytes = Vec::new();
            old_enc.append_tagged(0, &mut old_bytes).unwrap();
            new_enc.append_tagged(0, &mut new_bytes).unwrap();
            assert_eq!(new_bytes, old_bytes);
            assert_eq!(blake3::hash(&new_bytes), blake3::hash(&old_bytes));
        }
    }
}

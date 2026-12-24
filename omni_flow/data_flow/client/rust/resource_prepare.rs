//! A thin adapter for the daemon's single terminal preparation declaration.
//! Matching, prefix choice, allocation and COW remain in MM. Adoption below
//! projects original jobs into existing SDK owners without another RPC.
use super::{
    kv_sequence::{KvLease, ResourceDemand},
    RpcClient,
};
pub use crate::service::resource_prepare::{ResourcePrefixPolicy, ResourcePrepareSource};
use crate::{DataFlowError, Result};
use serde_json::{json, Value};
use std::{sync::Arc, task::Poll};

pub struct PreparationSession {pub session:String,pub service_id:String}
pub struct PrepareRequest {
    pub kv_options:Option<crate::service::resource_prepare::ResourceKvPreparation>,
    pub existing_allocations:Vec<crate::global_param::transfers::PublicationAllocation>,
    pub publication_context:Option<crate::service::resource_prepare::ResourcePublicationContext>,
    pub session:Option<PreparationSession>,
    pub demand_policy:Option<crate::service::resource_prepare::ResourceDemandPolicy>,
    pub serving:Option<crate::global_param::transfers::ServingBorrow>,
    pub source: ResourcePrepareSource,
    pub kv: Option<super::sequence::NativeKvConfig>,
    pub allocate_kv: bool,
    pub page_size: usize,
    pub allocation_budget: usize,
    pub prefix: ResourcePrefixPolicy,
    pub demands: Vec<ResourceDemand>,
}
pub struct PreparedResources {
    pub checkpoint:Option<super::checkpoint::AcquiredCheckpoint>,
    /// Canonical domains of this preparation batch, including read-only allocations.
    /// Business expected ranges must supply their own logical start/end.
    pub allocation_domains:Vec<crate::global_param::transfers::PublicationDomain>,
    pub publication_context:Option<super::publication_context::NativePublicationContext>,
    pub source_operation: u64,
    pub allocation_operation: Option<u64>,
    pub receipt_operation: u64,
    pub prefix_len: usize,
    pub capacity_rows: usize,
    pub kv: Option<Arc<KvLease>>,
    pub raw: Value,
    // Dependency labels only. Accepted work remains owned by the original
    // request even if this observation or its containing Future is dropped.
    _admission: Arc<super::admission::AdmissionBinding>,
    client:Arc<RpcClient>,owner:crate::lifecycle::OwnerToken,request:u64,unowned_readonly:bool,
}
impl PreparedResources {
    /// A read-only prefix has no allocation/snapshot close path. Its caller
    /// explicitly consumes the two original receipts, without async Drop or IO
    /// on the successful preparation path. Resource-bearing results retire via
    /// their original MM allocation/producer/snapshot owner instead.
    pub async fn close_readonly_async(&self)->Result<()> {
        if !self.unowned_readonly {return Err(invalid("resource preparation has an original retirement owner"));}
        self.client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
            "owner":self.owner,"request":self.request,"operations":[self.source_operation,self.receipt_operation]}})).await?;
        Ok(())
    }
}
fn invalid(message: &str) -> DataFlowError {
    DataFlowError::Invalid(message.into())
}
fn number(value: &Value, key: &str) -> Result<usize> {
    value[key]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid("resource preparation receipt geometry"))
}

pub async fn prepare_async(
    client: Arc<RpcClient>,
    request: u64,
    prepare: PrepareRequest,
) -> Result<PreparedResources> {
    prepare_internal_async(client,request,prepare,None,None,None).await
}
pub async fn prepare_with_allocation_wait_async(
    client: Arc<RpcClient>,
    request: u64,
    prepare: PrepareRequest,
    allocation_wait_ms: Option<u64>,
) -> Result<PreparedResources> {
    prepare_internal_async(client,request,prepare,None,None,allocation_wait_ms).await
}
// Only original SDK owners may consume an already admitted allocation ID.
// The daemon still verifies the serving borrow atomically with its DAG.
pub(super) async fn prepare_input_async(client:Arc<RpcClient>,request:u64,prepare:PrepareRequest,
    reserved:Option<(u64,u64,u64)>)->Result<PreparedResources> {
    prepare_internal_async(client,request,prepare,reserved,None,None).await
}
/// One MM call for declarative checkpoint source/read, native materialization,
/// and final allocation. Business policy callbacks use the explicit older boundary.
pub async fn prepare_checkpoint_async(client:Arc<RpcClient>,request:u64,prepare:PrepareRequest,
    checkpoint:crate::service::resource_prepare::ResourceCheckpointPreparation)->Result<PreparedResources> {
    prepare_internal_async(client,request,prepare,None,Some(checkpoint),None).await
}
pub async fn prepare_checkpoint_with_allocation_wait_async(client:Arc<RpcClient>,request:u64,prepare:PrepareRequest,
    checkpoint:crate::service::resource_prepare::ResourceCheckpointPreparation,allocation_wait_ms:Option<u64>)->Result<PreparedResources> {
    prepare_internal_async(client,request,prepare,None,Some(checkpoint),allocation_wait_ms).await
}
async fn prepare_internal_async(client:Arc<RpcClient>,request:u64,prepare:PrepareRequest,
    input_reserved:Option<(u64,u64,u64)>,checkpoint:Option<crate::service::resource_prepare::ResourceCheckpointPreparation>,
    allocation_wait_ms:Option<u64>)->Result<PreparedResources> {
    let owner=client.owner()?;
    let (inherited_serving,reserved_allocation)=match input_reserved {
        Some((operation,serving_request,epoch))=>(Some((serving_request,epoch,operation)),Some(operation)),
        None=>(None,None),
    };
    let inherited_serving=inherited_serving.map(|(serving_request,epoch,_)|
        crate::global_param::transfers::ServingBorrow {serving_owner:owner,serving_request,epoch});
    if prepare.serving.zip(inherited_serving).is_some_and(|(explicit,inherited)|explicit!=inherited) {
        return Err(invalid("preparation serving declaration differs from original authority"));
    }
    let serving=prepare.serving.or(inherited_serving);
    if reserved_allocation.is_some() && !prepare.allocate_kv {
        return Err(invalid("reserved serving allocation must be included in preparation"));
    }
    let mut serving_admissions=Vec::new();
    let next_operation=||client.next_operation_id(request);
    if request == 0 || prepare.page_size == 0 || (prepare.allocate_kv && prepare.kv.is_none()) {
        return Err(invalid("resource preparation identity/geometry"));
    }
    let pools = prepare
        .kv
        .as_ref()
        .map(super::kv_sequence::components)
        .transpose()?
        .unwrap_or_default()
        .into_iter()
        .map(|component| (true, component.pool));
    let admission = client.bind_admission_pools(pools);
    let source = prepare.source;
    let source_operation = match &source {
        ResourcePrepareSource::NewInput { .. } => next_operation()?,
        ResourcePrepareSource::ExistingPrefix {match_operation,..} => *match_operation,
        ResourcePrepareSource::StaticIntent {match_operation,..} => match match_operation {Some(operation)=>*operation,None=>next_operation()?},
    };
    let allocation_operation = if prepare.allocate_kv {
        Some(match reserved_allocation {Some(operation)=>operation,None=>next_operation()?})
    }else{None};
    if let Some((operation,binding))=allocation_operation.zip(serving) {
        serving_admissions.push(crate::service::resource_prepare::ResourceServingAdmission {operation,binding});
    }
    let receipt_operation = next_operation()?;
    let session=prepare.session.map(|session|Ok::<_,DataFlowError>(crate::service::resource_prepare::ResourceSessionActivation {
        operation:next_operation()?,session:session.session,service_id:session.service_id})).transpose()?;
    let mut body = json!({"existing_allocations":prepare.existing_allocations,"publication_context":prepare.publication_context,"source_operation":source_operation,"allocation_operation":allocation_operation,
        "receipt_operation":receipt_operation,"source":source,"kv":prepare.kv,"kv_options":prepare.kv_options,
        "page_size":prepare.page_size,"allocation_budget":prepare.allocation_budget,
        "prefix":prepare.prefix,"demands":prepare.demands,"session_activation":session,"demand_policy":prepare.demand_policy});
    body["serving"]=serde_json::to_value(serving_admissions)?;
    body["compact_aligned_assignments"]=json!(true);
    body["compact_publication_context"]=json!(true);
    if let Some(wait_ms) = allocation_wait_ms {
        body["allocation_wait_ms"] = json!(wait_ms);
    }
    // This is the sole MM call. A terminal reply includes the original source,
    // allocations and staged writer; there is no SDK match/poll/allocate loop.
    let cancellation_receipt=checkpoint.as_ref().map_or(receipt_operation,|checkpoint|checkpoint.source_receipt_operation);
    let cancellation_identity=checkpoint.as_ref().map(|checkpoint| -> std::result::Result<String, serde_json::Error> {
        struct HashWriter(blake3::Hasher);
        impl std::io::Write for HashWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> { self.0.update(buf); Ok(buf.len()) }
            fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
        }
        #[derive(serde::Serialize)]
        struct Envelope<'a> {
            prepare: &'a Value,
            checkpoint: &'a crate::service::resource_prepare::ResourceCheckpointPreparation,
        }
        let mut writer = HashWriter(blake3::Hasher::new());
        serde_json::to_writer(&mut writer, &Envelope { prepare: &body, checkpoint })?;
        Ok(writer.0.finalize().to_hex().to_string())
    }).transpose()?;
    let call=match &checkpoint {
        Some(checkpoint)=>json!({"method":"transfer","request":{"operation":"prepare_checkpoint_resources","owner":owner,"request":request,"prepare":body,"checkpoint":checkpoint}}),
        None=>json!({"method":"transfer","request":{"operation":"prepare_resources","owner":owner,"request":request,"prepare":body}}),
    };
    let result = async {
        let mut reply = client
            .call_async(call)
            .await?;
        let mut status = match super::operations::operation_status(&mut reply, receipt_operation)? {
            Poll::Ready(status) => status,
            Poll::Pending => {
                return Err(invalid(
                    "resource preparation returned before its terminal receipt",
                ))
            }
        };
        if status["state"] != "native_operation" {
            return Err(invalid("resource preparation terminal receipt schema"));
        }
        if status["cancel_requested"] == true {
            return Err(DataFlowError::Cancelled);
        }
        let mut raw = status.get_mut("receipt").map(Value::take).unwrap_or(Value::Null);
        if raw["source_operation"].as_u64() != Some(source_operation)
            || raw["receipt_operation"].as_u64() != Some(receipt_operation)
            || raw["allocation_operation"] != json!(allocation_operation)
        {
            return Err(invalid("resource preparation receipt operation identity"));
        }
        let (publication_context, allocation_domains) = if !raw["publication_context"].is_null() {
            let expected=match &prepare.publication_context {
                Some(crate::service::resource_prepare::ResourcePublicationContext::Create {operation} | crate::service::resource_prepare::ResourcePublicationContext::CreateDeclared {operation,..})=>*operation,
                Some(crate::service::resource_prepare::ResourcePublicationContext::Join {lane})=>lane.context,
                None=>return Err(invalid("MM returned undeclared publication context")),
            };
            let is_compact = raw["publication_context"].get("compact").and_then(Value::as_bool) == Some(true);
            let (reference, declaration, domains) = if is_compact {
                let compact_val = raw.get_mut("publication_context").map(Value::take).unwrap_or(Value::Null);
                let compact: crate::service::resource_prepare::CompactPublicationContext =
                    serde_json::from_value(compact_val)?;
                compact.into_parts()?
            } else {
                let reference:crate::global_param::transfers::PublicationContextRef=
                    serde_json::from_value(raw["publication_context"]["reference"].clone())?;
                let declaration:crate::global_param::transfers::PublicationContextDeclaration=
                    serde_json::from_value(raw["publication_context"]["declaration"].clone())?;
                let domains:Vec<crate::global_param::transfers::PublicationDomain>=
                    serde_json::from_value(raw["publication_context"]["allocation_domains"].clone())?;
                (reference, declaration, domains)
            };
            if reference.owner!=owner || reference.request!=request || reference.context!=expected {
                return Err(invalid("MM publication context changed original preparation authority"));
            }
            let adopted = super::publication_context::NativePublicationContext::adopt(client.clone(), reference, declaration)?;
            let canonical_set: ahash::AHashSet<&crate::global_param::transfers::PublicationDomain> = adopted
                .declaration()
                .lanes
                .iter()
                .flat_map(|lane| lane.domains.iter())
                .collect();
            if domains.iter().any(|domain| !canonical_set.contains(domain)) {
                return Err(invalid("preparation allocation domain outside original context roster"));
            }
            (Some(adopted), domains)
        }else {
            if prepare.publication_context.is_some() {return Err(invalid("MM preparation omitted declared publication context"));}
            (None, Vec::new())
        };
        let prefix_len = number(&raw, "prefix_len")?;
        let capacity_rows = number(&raw, "capacity_rows")?;
        if prefix_len > capacity_rows {
            return Err(invalid("resource preparation prefix exceeds capacity"));
        }
        let kv = match (prepare.kv, allocation_operation) {
            (Some(config), Some(operation)) => {
                let mut receipt=raw.get_mut("kv").map(Value::take).unwrap_or(Value::Null);
                // Independent groups own per-group resident/workspace roles.
                // Aligned groups share one slot assignment; their demand list
                // need not contain a descriptor for every resource group.
                // Preserve the same receipt contract as direct KV preparation.
                if config.independent_groups {
                    receipt["resource_demands"]=raw["resource_demands"].clone();
                }
                if config.has_striped_token_components() {
                    let origin_pages = raw.get("kv_origin").and_then(Value::as_u64).unwrap_or(0)
                        / (prepare.page_size.max(1) as u64);
                    if origin_pages > 0 {
                        receipt["striped_origin_pages"] = serde_json::json!(origin_pages);
                    }
                }
                Some(KvLease::adopt_prepared(client.clone(),request,operation,config,
                    receipt,capacity_rows)?)
            },
            _ => None,
        };
        let mut kv=kv;
        if let (Some(lease),Some(context))=(&mut kv,&publication_context) {
            // Fresh projection only: do not mutate any pre-existing allocation lease.
            Arc::get_mut(lease).ok_or_else(||invalid("prepared KV projection already shared"))?
                .preparation_context=Some(super::kv_sequence::KvPreparationContext {lane:context.lane(0)?,domains:allocation_domains.clone()});
        }
        let checkpoint=if checkpoint.is_some() {Some(super::checkpoint::AcquiredCheckpoint::from_prepared(&client,request,raw["checkpoint_restore"].clone())?)}else{None};
        Ok(PreparedResources {checkpoint,
            allocation_domains,
            publication_context,

            source_operation,
            allocation_operation,
            receipt_operation,
            prefix_len,
            capacity_rows,
            kv,
            unowned_readonly:raw["receipt_retirement_owner"].is_null(),
            raw,
            _admission: admission,client:client.clone(),owner,request,
        })
    }
    .await;
    match result {
        Ok(prepared) => Ok(prepared),
        Err(failure) => {
// Cancel only the original atomic batch. Its exact R also closes
// late admission after a lost reply; existing request resources stay.
match client.call_async(json!({"method":"transfer","request":{
    "operation":"cancel_resource_preparation","owner":owner,"request":request,
    "receipt_operation":cancellation_receipt,"identity":cancellation_identity}})).await {
    Ok(reply)=>{
        let disposition=serde_json::from_value::<crate::global_param::transfers::PreparationCancellation>(reply["disposition"].clone());
        match disposition {
            Ok(crate::global_param::transfers::PreparationCancellation::Drained)=>Err(failure),
            Ok(crate::global_param::transfers::PreparationCancellation::DeclarationConflict) if cancellation_identity.is_some()=>Err(failure),
            _=>Err(DataFlowError::Transfer(format!("{failure}; original preparation cancellation disposition was not confirmed"))),
        }
    },

    Err(cleanup)=>Err(DataFlowError::Transfer(format!("{failure}; original resource preparation drain unconfirmed: {cleanup}"))),
}

        }
    }
}

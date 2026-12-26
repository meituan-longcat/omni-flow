//! History-free KV: one canonical request and allocation group, without a
//! synthetic history session or a second allocator. Forward authority is an
//! original MM producer capability, never a Python fence label.
use super::{RpcClient,sequence::{NativeKvConfig,NativeKvComponent}};
use crate::{global_param::{allocation_plan::PageAllocationIntent,request_refs::RankComponent},types::{DataFlowError,Result}};
use serde_json::{json,Value};
use crate::global_param::sequence::identity::IdentityRows;
use serde::{Serialize,Deserialize};
use std::{sync::{Arc,atomic::{AtomicBool,Ordering}},task::Poll};
use std::collections::BTreeMap;

/// Project the original receipt in component order. Index once rather than
/// searching all branches separately for every component. Keep the original
/// first matching branch semantics, including malformed/missing assignments.
pub(super) fn branch_assignment<'a>(receipt: &'a Value, branch: &'a Value) -> &'a Value {
    crate::global_param::allocation_plan::PageSlotAssignment::branch_assignment(receipt, branch)
}
pub(crate) fn component_assignments(receipt: &Value, count: usize) -> Result<Vec<&Value>> {
    let branches = receipt["branches"].as_array()
        .ok_or_else(|| DataFlowError::Invalid("KV branches absent".into()))?;
    let missing = || DataFlowError::Invalid("KV branch absent".into());
    // There is no repeated scan to eliminate for a single component.
    if count == 0 {
        return Ok(Vec::new());
    }
    if count == 1 {
        let branch = branches.iter().find(|branch| branch["branch"].as_u64() == Some(0))
            .ok_or_else(missing)?;
        return Ok(vec![branch_assignment(receipt, branch)]);
    }
    let mut assignments = vec![None; count];
    for branch in branches {
        let index = branch["branch"].as_u64().and_then(|index| usize::try_from(index).ok());
        if let Some(assignment) = index.and_then(|index| assignments.get_mut(index)) {
            assignment.get_or_insert(branch_assignment(receipt, branch));
        }
    }
    assignments.into_iter().map(|assignment| assignment.ok_or_else(missing)).collect()
}
fn empty_assignment() -> &'static Value {
    static EMPTY: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    EMPTY.get_or_init(|| json!({"read_slots": [], "cow_slot": null, "private_slots": []}))
}
pub(crate) fn component_assignments_for_config<'a>(config: &NativeKvConfig, receipt: &'a Value, count: usize) -> Result<Vec<&'a Value>> {
    let striped = config.has_striped_token_components();
    if !config.independent_groups && !striped {
        return component_assignments(receipt, count);
    }
    let raw = optional_component_assignments(receipt, count)?;
    let token_indices: std::collections::HashSet<usize> = if striped {
        config.token_component_indices()?.into_iter().collect()
    } else {
        std::collections::HashSet::new()
    };
    let mut out: Vec<&'a Value> = Vec::with_capacity(count);
    for (index, assignment) in raw.into_iter().enumerate() {
        if config.empty_component_demand(receipt, index) {
            if assignment.is_some() {
                return Err(DataFlowError::Invalid("empty demand has physical branch".into()));
            }
            out.push(empty_assignment());
        } else if striped && token_indices.contains(&index) {
            out.push(match assignment {
                Some(value) => value,
                None => empty_assignment(),
            });
        } else {
            out.push(assignment.ok_or_else(|| DataFlowError::Invalid("KV branch absent".into()))?);
        }
    }
    Ok(out)
}
pub(crate) fn optional_component_assignments(receipt: &Value, count: usize) -> Result<Vec<Option<&Value>>> {
    let branches = receipt["branches"].as_array()
        .ok_or_else(|| DataFlowError::Invalid("KV branches absent".into()))?;
    let mut assignments = vec![None; count];
    for branch in branches {
        let index = branch["branch"].as_u64().and_then(|index| usize::try_from(index).ok());
        if let Some(assignment) = index.and_then(|index| assignments.get_mut(index)) {
            assignment.get_or_insert(branch_assignment(receipt, branch));
        }
    }
    Ok(assignments)
}

fn require_complete_component_pools(components:&[NativeKvComponent],pools:&[String])->Result<()> {
    let expected=components.iter().map(|component|component.pool.as_str()).collect::<std::collections::BTreeSet<_>>();
    let selected=pools.iter().map(String::as_str).collect::<std::collections::BTreeSet<_>>();
    if expected.is_empty() || selected.len()!=pools.len() || selected!=expected {
        return Err(DataFlowError::Invalid("opaque activation fence requires the complete original component pool set".into()));
    }
    Ok(())
}

/// Submission identities, not completion state. The original daemon jobs own
/// all fences; the batch is observed separately to avoid counting pages twice.
#[derive(Clone,Debug)]
pub struct KvPublication {pub operations:Vec<u64>,pub batch:Option<u64>}
impl KvPublication {
    pub async fn observe_batch(&self,lease:&KvLease,wait:bool,page_count:u64)->Result<Poll<()>> {
        let Some(batch)=self.batch else {return Ok(Poll::Ready(()))};
        // The original producer declarations survive group ACK. Reusing collect
        // observes their immutable binding without resurrecting the retired job.
        let replay=||async {
            let mut response=lease.client.call_async(json!({"method":"transfer","request":{"operation":"collect_native_producers",
                "owner":lease.owner,"request":lease.request,"group_operation":batch,
                "allocation_operation":lease.operation,"producer_operations":self.operations}})).await?;
            let rows=response["operations"].as_array().filter(|rows|rows.len()==1)
                .ok_or_else(||DataFlowError::Invalid("publication batch replay response".into()))?;
            if rows[0]["operation"].as_u64()!=Some(batch) {
                return Err(DataFlowError::Stale("publication batch replay changed original identity".into()));
            }
            super::operations::operation_status(&mut response,batch)
        };
        let status=match replay().await? {
            Poll::Ready(status)=>status,
            Poll::Pending if !wait=>return Ok(Poll::Pending),
            Poll::Pending=>match super::operations::wait_native_completion_async(&lease.client,lease.owner,lease.request,batch).await {
                Ok(status)=>status,
                Err(error)=>match replay().await? {
                    // A concurrent observer may ACK between replay and wait.
                    // Only the same original successful receipt resolves that race.
                    Poll::Ready(status)=>status,
                    Poll::Pending=>return Err(error),
                },
            },
        };
        self.validate_batch(&status,lease.operation,page_count)?;
        Ok(Poll::Ready(()))
    }
    fn validate_batch(&self,status:&Value,allocation:u64,page_count:u64)->Result<()> {
        let mut expected=self.operations.clone();expected.sort_unstable();
        let actual:Vec<u64>=serde_json::from_value(status["producer_operations"].clone())?;
        if status["state"]!="native_producer_group" || status["cancel_requested"]!=false
            || status["allocation_operation"].as_u64()!=Some(allocation) || actual!=expected
            || status["page_count"].as_u64()!=Some(page_count) {
            return Err(DataFlowError::Stale("publication batch receipt differs from original submission".into()));
        }
        Ok(())
    }
}

pub struct KvLease {
    // Keep admission dependency selectors alive with the adopted allocation.
    _admission:Arc<super::admission::AdmissionBinding>,
    writer:Arc<super::publication::PublicationWriter>,
    pub client:Arc<RpcClient>,pub request:u64,pub operation:u64,pub receipt:Value,
    config:NativeKvConfig,components:Vec<NativeKvComponent>,closed:AtomicBool,closing:AtomicBool,close_guard:omni_native_runtime::io::StateMutex<()>,
    owner:crate::lifecycle::OwnerToken,ids:Option<parking_lot::Mutex<std::ops::Range<u64>>>,operation_budget:u64,
    pub(super) preparation_context:Option<KvPreparationContext>,
    pub(super) publication_request_owner:Option<std::sync::Weak<super::publication_owner::NativePublicationOwner>>,
}
#[derive(Clone,Serialize,Deserialize)]
pub(super) struct KvPreparationContext {pub lane:crate::global_param::transfers::PublicationContextLane,pub domains:Vec<crate::global_param::transfers::PublicationDomain>}
#[derive(Clone)]
pub struct KvProducer {publication_slots:Option<Vec<u32>>,pub lease:Arc<KvLease>,pub operation:u64,pub capabilities:Vec<Value>,pub publication_delegate:Option<u32>,pub publication_plan:Option<super::publication::PublicationPlan>,slots:Vec<u32>,components:Vec<usize>,canonical_slots:Vec<u32>}
#[derive(Serialize,Deserialize)]
pub struct KvProducerTicket {owner:crate::lifecycle::OwnerToken,request:u64,allocation_operation:u64,operation:u64,slots:Vec<u32>,#[serde(default)] components:Vec<usize>,participants:Vec<RankComponent>,#[serde(default)] publication_delegate:Option<u32>,#[serde(default,skip_serializing_if="Option::is_none")] publication_plan:Option<super::publication::PublicationPlan>}
#[derive(Serialize,Deserialize)]
pub struct KvAuthority {config:NativeKvConfig,#[serde(default,skip_serializing_if="Vec::is_empty")] components:Vec<NativeKvComponent>,owner:crate::lifecycle::OwnerToken,
    request:u64,operation:u64,receipt:Value,first_operation:u64,operation_count:u64,#[serde(default)] preparation_context:Option<KvPreparationContext>}
/// Borrowed serialization of one freshly delegated operation range. This is
/// metadata, not a lease or admission owner. Serialize the returned descriptor
/// for that handoff; a later handoff must export another independent range.
#[derive(Serialize)]
pub struct KvAuthorityView<'a> {config:&'a NativeKvConfig,#[serde(skip_serializing_if="<[NativeKvComponent]>::is_empty")] components:&'a [NativeKvComponent],owner:crate::lifecycle::OwnerToken,
    request:u64,operation:u64,receipt:&'a Value,first_operation:u64,operation_count:u64,preparation_context:&'a Option<KvPreparationContext>}
pub use crate::global_param::resource_prepare::{ComponentIntent,ResourceDemand,cold_component_intents};
#[cfg(test)]
use crate::global_param::resource_prepare::aligned_workspace_slots;
/// Enrich a physical projection using immutable request-use descriptors.
/// Logical positions select roles; physical slot numbers never imply a role.
pub fn attach_resource_roles(row:&mut Value,config:&NativeKvConfig,receipt:&Value,component:usize,positions:&[usize])->Result<()> {
    let branch=receipt["branches"].as_array().and_then(|branches|branches.iter()
        .find(|branch|branch["branch"].as_u64()==Some(component as u64)))
        .ok_or_else(||DataFlowError::Invalid("resource access allocation branch absent".into()))?;
    let assignment=crate::global_param::allocation_plan::PageSlotAssignment::from_assignment(branch_assignment(receipt, branch))?;
    attach_resource_roles_from_assignment(row,config,receipt,component,positions,&assignment)
}
/// Reuse this operation's already parsed assignment, without caching permission
/// or changing the checks and partial-row error behavior of the public adapter.
pub(crate) fn attach_resource_roles_from_assignment(row:&mut Value,config:&NativeKvConfig,receipt:&Value,
    component:usize,positions:&[usize],assignment:&crate::global_param::allocation_plan::PageSlotAssignment)->Result<()> {
    let count=assignment.read_slots.len()+usize::from(assignment.cow_slot.is_some())+assignment.private_slots.len();
    if positions.iter().any(|position|*position>=count) {
        return Err(DataFlowError::Invalid("resource access exceeds original slot assignment".into()));
    }
    row["slot_access"]=json!(positions.iter().map(|position|
        if *position<assignment.read_slots.len() {"read"} else {"write"}).collect::<Vec<_>>());
    if let Some(group)=config.resource_groups.iter().find(|group|group.components.contains(&(component as u64))) {
        row["resource_group"]=json!({"group_id":group.group_id,"kind":group.kind});
        if let Some(values)=receipt.get("resource_demands") {
            let resident=resource_roles_resident(values,group,count)?;
            row["slot_roles"]=json!(positions.iter().map(|position|
                if *position<resident {"resident"} else {"workspace"}).collect::<Vec<_>>());
        }
    }
    Ok(())
}
// Keep the complete decode and first-descriptor semantics shared by the
// mutating public Value adapter and immutable typed producer projection. Call
// only after the original slot-access/group boundary has been reached.
fn resource_roles_resident(values:&Value,group:&super::sequence::NativeResourceGroup,count:usize)->Result<usize> {
    let demands:Vec<ResourceDemand>=serde_json::from_value(values.clone())?;
    let demand=demands.iter().find(|demand|demand.group_id==group.group_id)
        .ok_or_else(||DataFlowError::Invalid("resource role descriptor missing".into()))?;
    if demand.resident_slots.checked_add(demand.workspace_slots)!=Some(count) {
        return Err(DataFlowError::Invalid("resource roles differ from original slot assignment".into()));
    }
    Ok(demand.resident_slots)
}
/// Local identity adapter for callers that still expose token rows in their
/// business API. All MM IO is delegated to the page-only request below.
pub struct KvInput {input_ids:IdentityRows,hash_ids:IdentityRows,pages:KvPageInput}
impl std::ops::Deref for KvInput {
    type Target=KvPageInput;
    fn deref(&self)->&KvPageInput {&self.pages}
}
/// Engine-produced immutable page identity. No token arrays or physical owner.
pub struct KvPagePlan {page_ids:Arc<Vec<u64>>,kv_page_ids:Vec<u64>,total_len:usize,kv_end:usize,page_size:usize}
impl KvPagePlan {
    pub fn from_hashes(hashes:&IdentityRows,page_size:usize,lookahead:usize,kv_end_len:Option<usize>)->Result<Self> {
        let (page_ids,kv_page_ids,kv_end)=crate::global_param::resource_prepare::kv_input_pages(hashes,page_size,lookahead,kv_end_len)?;
        let total_len=hashes.len();
        Ok(Self {page_ids,kv_page_ids,total_len,kv_end,page_size})
    }
    pub fn content_pages(&self)->&[u64] {&self.page_ids}
    pub fn computed_pages(&self)->&[u64] {&self.kv_page_ids}
    pub fn kv_end(&self)->usize {self.kv_end}
    /// Immutable content projection only; the daemon derives all hit/slot/COW
    /// decisions from these identities and its original resource state.
    pub fn resource_prepare_source(&self)->crate::service::resource_prepare::ResourcePrepareSource {
        crate::service::resource_prepare::ResourcePrepareSource::NewInput {
            page_ids:self.kv_page_ids.clone(),total_len:self.total_len,kv_end:self.kv_end,
        }
    }
}
/// MM matching/allocation consumes only engine-computed pages and row counts.
/// Token and hash tensors stay with the engine/history payload owner.
pub struct KvPageInput {_admission:Arc<super::admission::AdmissionBinding>,client:Arc<RpcClient>,request:u64,config:NativeKvConfig,
    page_ids:Arc<Vec<u64>>,kv_page_ids:Vec<u64>,total_len:usize,kv_end:usize,page_size:usize,budget:usize,hit_len:usize,
    match_operation:Option<u64>,
    checkpoint_hash_ids:Option<IdentityRows>,
    serving_allocation:Option<(u64,u64,u64)>,
    publication_owner:Option<Arc<super::publication_owner::NativePublicationOwner>>,
    allocation:omni_native_runtime::io::StateMutex<InputAllocation>}
enum InputAllocation {
    Fresh,
    // An ambiguous RPC failure must not silently issue a second allocation.
    Attempted,
    Ready {prefix_len:usize,total_len:usize,demands:Vec<ResourceDemand>,lease:Arc<KvLease>},
}
/// Exact request-owned static-prefix match, before any writable reservation.
pub struct KvStatic {
    _admission:Arc<super::admission::AdmissionBinding>,
    client:Arc<RpcClient>, request:u64, config:NativeKvConfig,
    intent:PageAllocationIntent, page_size:usize, hit:usize, match_operation:Option<u64>,
    serving_allocation:Option<(u64,u64,u64)>,
    publication_owner:Option<Arc<super::publication_owner::NativePublicationOwner>>,
    allocation:omni_native_runtime::io::StateMutex<InputAllocation>,
}
impl KvStatic {
pub async fn with_publication_owner(mut self,owner:Arc<super::publication_owner::NativePublicationOwner>)->Result<Self> {
    if owner.request()!=self.request || !owner.uses_client(&self.client) {
        return Err(DataFlowError::Invalid("publication owner differs from original KV request".into()));
    }
    {
        let allocation=self.allocation.lock_async().await;
        if !matches!(*allocation,InputAllocation::Fresh) || self.publication_owner.is_some() {
            return Err(DataFlowError::Invalid("publication owner must bind before original allocation".into()));
        }
    }
    self.publication_owner=Some(owner);Ok(self)
}

    pub async fn finish_alloc_activated_async(&self,prefix_len:usize,activation:Option<(String,String)>)->Result<Arc<KvLease>> {
        if let Some((session,service_id))=activation {
            self.client.ensure_session_service_async(self.request,&session,&service_id).await?;
        }
        self.finish_alloc_async(prefix_len).await
    }
    pub fn prepare(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,intent:PageAllocationIntent,page_size:usize,allow_prefix_miss:bool)->Result<Self> {
        omni_native_runtime::task::block_on(Self::prepare_async(client,request,config,intent,page_size,allow_prefix_miss))
    }
    pub async fn prepare_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,intent:PageAllocationIntent,page_size:usize,allow_prefix_miss:bool)->Result<Self> {
        Self::prepare_serving_async(client,request,config,intent,page_size,allow_prefix_miss,None).await
    }
    pub async fn prepare_serving_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,intent:PageAllocationIntent,page_size:usize,allow_prefix_miss:bool,serving:Option<(u64,u64)>)->Result<Self> {
        use crate::global_param::limits::MAX_SEQUENCE_PAGES;
        if request==0 || page_size==0 || intent.read_page_ids.len()>MAX_SEQUENCE_PAGES || intent.private_pages>MAX_SEQUENCE_PAGES {
            return Err(DataFlowError::Invalid("static KV geometry".into()));
        }
        let admission=client.bind_admission_pools(components(&config)?.into_iter().map(|c|(true,c.pool)));
        let serving_allocation=reserve_serving_allocation(&client,request,serving).await?;
        let matched:Result<(usize,Option<u64>)>=async {
            let (hit,operation)=match_prefix_operation_async(&client,request,&config,&components(&config)?,&intent.read_page_ids,None,true,!allow_prefix_miss).await?;
            hit.checked_mul(page_size).ok_or_else(||DataFlowError::Invalid("static KV prefix overflow".into()))?;
            if !allow_prefix_miss && hit!=intent.read_page_ids.len() {
                return Err(DataFlowError::Stale("required static KV prefix is unavailable".into()));
            }
            Ok((hit,operation))
        }.await;
        let (hit,match_operation)=match matched {Ok(hit)=>hit,Err(error)=>return Err(abort_serving_allocation(&client,request,serving_allocation,error).await)};
        Ok(Self {_admission:admission,client,request,config,intent,page_size,hit,match_operation,serving_allocation,publication_owner:None,allocation:omni_native_runtime::io::StateMutex::new(InputAllocation::Fresh)})
    }
    pub fn snapshot(&self)->(&[u64],usize) {
        (&self.intent.read_page_ids[..self.hit],self.hit*self.page_size)
    }
    pub fn summary(&self)->Value {json!({"kv_hit_len":self.hit*self.page_size,"content_page_ids":self.intent.read_page_ids[..self.hit]})}
    pub fn finish_alloc(&self,prefix_len:usize)->Result<Arc<KvLease>> {
        omni_native_runtime::task::block_on(self.finish_alloc_async(prefix_len))
    }
    pub async fn finish_alloc_async(&self,prefix_len:usize)->Result<Arc<KvLease>> {
        self.finish_alloc_resources_async(prefix_len,&[]).await
    }
    pub async fn finish_alloc_resources_async(&self,prefix_len:usize,demands:&[ResourceDemand])->Result<Arc<KvLease>> {
        if prefix_len>self.hit*self.page_size {return Err(DataFlowError::Invalid("static KV prefix exceeds held pages".into()));}
        let intent=crate::global_param::resource_prepare::select_static_intent(&self.intent,self.page_size,self.hit*self.page_size,prefix_len)?;
        let total=self.intent.read_page_ids.len().checked_add(usize::from(self.intent.cow_source_page_id.is_some()))
            .and_then(|count|count.checked_add(self.intent.private_pages)).ok_or_else(||DataFlowError::Invalid("static capacity overflow".into()))?;
        let mut allocation=self.allocation.lock_async().await;
        match &*allocation {
            InputAllocation::Ready {prefix_len:old,demands:old_demands,lease,..} if *old==prefix_len && old_demands==demands=>{lease.check()?;return Ok(lease.clone());},
            InputAllocation::Ready {..}=>return Err(DataFlowError::Stale("static KV allocation policy changed".into())),
            InputAllocation::Attempted=>return Err(DataFlowError::Stale("static KV allocation failed; cancel original request".into())),
            InputAllocation::Fresh=>{},
        }
        *allocation=InputAllocation::Attempted;
        release_unselected_prefix_async(&self.client,self.request,&self.config,&self.intent.read_page_ids[..self.hit],&intent).await?;
        use super::resource_prepare::{PrepareRequest,ResourcePrepareSource,ResourcePrefixPolicy};
        let prepared=super::publication_owner::prepare_input_async(self.publication_owner.as_ref(),self.client.clone(),self.request,PrepareRequest {
            kv_options:None,existing_allocations:vec![],publication_context:None,session:None,demand_policy:None,serving:None,
            source:ResourcePrepareSource::StaticIntent {match_operation:self.match_operation,intent:self.intent.clone()},
            kv:Some(self.config.clone()),allocate_kv:true,page_size:self.page_size,allocation_budget:0,
            prefix:ResourcePrefixPolicy::Exact {rows:prefix_len},demands:demands.to_vec(),
        },self.serving_allocation).await;
        let prepared=match prepared {Ok(prepared)=>prepared,Err(failure)=>return Err(
            abort_serving_allocation(&self.client,self.request,self.serving_allocation,failure).await)};
        let lease=prepared.kv.ok_or_else(||DataFlowError::Invalid("static preparation omitted allocation".into()))?;
        if let Some(operation)=self.match_operation {
            self.client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
                "owner":self.client.owner()?,"request":self.request,"operations":[operation]}})).await?;
        }
        *allocation=InputAllocation::Ready {prefix_len,total_len:total,demands:demands.to_vec(),lease:lease.clone()};
        Ok(lease)
    }
}
async fn reserve_serving_allocation(client:&RpcClient,request:u64,serving:Option<(u64,u64)>)->Result<Option<(u64,u64,u64)>> {
    let Some((serving_request,epoch))=serving else {return Ok(None)};
    let operation=client.next_operation_id(request)?;
    client.admit_serving_operation_async(request,operation,serving_request,epoch).await?;
    Ok(Some((operation,serving_request,epoch)))
}
async fn abort_serving_allocation(client:&RpcClient,request:u64,serving:Option<(u64,u64,u64)>,failure:DataFlowError)->DataFlowError {
    if let Some((operation,serving_request,epoch))=serving {
        if let Err(cleanup)=client.abort_unsubmitted_serving_operation_async(request,operation,serving_request,epoch).await {
            return DataFlowError::Transfer(format!("{failure}; serving allocation remains with original request: {cleanup}"));
        }
    }
    failure
}
pub fn components(config:&NativeKvConfig)->Result<Vec<NativeKvComponent>> {
    let values=if config.components.is_empty() {vec![NativeKvComponent {component:config.component.clone(),pool:config.pool.clone().ok_or_else(||DataFlowError::Invalid("KV pool absent".into()))?,
        rank:config.rank.unwrap_or(RankComponent {rank:0,component:0}),resource:None,page_stripe:None}]} else {config.components.clone()};
    if values.is_empty() || values.len()>crate::service::models::MAX_MODEL_COMPONENTS {return Err(DataFlowError::Invalid("KV component bounds".into()));}
    Ok(values)
}
/// Subdivide the original controller-reserved namespace, never allocate IDs
/// in a worker. Lane zero belongs to the coordinator; actual physical ranks
/// use disjoint lanes within their original writer group.
pub(crate) fn forward_operation_lanes(config:&NativeKvConfig,components:&[NativeKvComponent])->Result<Vec<Vec<u32>>> {
    let mut groups=config.writer_groups()?;
    if groups.is_empty() {groups.push((0..components.len() as u64).collect());}
    groups.into_iter().map(|group| {
        let mut ranks=Vec::new();
        for index in group {
            let rank=components.get(index as usize).ok_or_else(||DataFlowError::Invalid("forward operation component absent".into()))?.rank.rank;
            if !ranks.contains(&rank) {ranks.push(rank);}
        }
        if ranks.is_empty() {return Err(DataFlowError::Invalid("forward operation group is empty".into()));}
        Ok(ranks)
    }).collect()
}
pub(crate) fn split_forward_operation_range(first:u64,count:u64,groups:&[Vec<u32>],stage:usize,rank:Option<u32>)->Result<(u64,u64)> {
    if first==0 || count==0 || groups.is_empty() || stage>=groups.len() || count%groups.len() as u64!=0 {
        return Err(DataFlowError::Invalid("forward operation range geometry".into()));
    }
    let ranks=&groups[stage];
    let lane=match rank {None=>0,Some(rank)=>ranks.iter().position(|value|*value==rank)
        .ok_or_else(||DataFlowError::Invalid("forward operation rank absent".into()))?+1};
    let group_count=count/groups.len() as u64;
    let lanes=ranks.len() as u64+1;
    let base=group_count/lanes;let remainder=group_count%lanes;
    let lane_count=base+u64::from((lane as u64)<remainder);
    let offset=group_count.checked_mul(stage as u64)
        .and_then(|value|value.checked_add(base.checked_mul(lane as u64)?))
        .and_then(|value|value.checked_add((lane as u64).min(remainder)))
        .ok_or_else(||DataFlowError::Invalid("forward operation range overflow".into()))?;
    let begin=first.checked_add(offset).ok_or_else(||DataFlowError::Invalid("forward operation range overflow".into()))?;
    begin.checked_add(lane_count).filter(|_|lane_count>0)
        .ok_or_else(||DataFlowError::Invalid("forward operation lane is empty or overflows".into()))?;
    Ok((begin,lane_count))
}
// Matching precedes the joint recovery decision. Discard only token pages
// excluded by that final decision, keeping the selected read prefix and COW
// source. Native borrowers retain their original physical completion fences.
async fn release_unselected_prefix_async(client:&RpcClient,request:u64,config:&NativeKvConfig,
    matched:&[u64],intent:&PageAllocationIntent)->Result<()> {
    let selected=intent.read_page_ids.iter().copied().chain(intent.cow_source_page_id).collect::<std::collections::HashSet<_>>();
    let striped = config.has_striped_token_components();
    let bindings=components(config)?;
    if striped {
        for index in config.token_component_indices()? {
            let c = &bindings[index];
            let stripe = c.effective_page_stripe();
            let page_ids: Vec<u64> = matched.iter().enumerate()
                .filter(|&(col, id)| stripe.owns(col) && !selected.contains(id))
                .map(|(_, &id)| id)
                .collect();
            if page_ids.is_empty() { continue; }
            let comp = vec![json!({"resource":c.resource.as_ref().unwrap_or(&config.resource),"component":c.component,"pool":c.pool})];
            client.call_async(json!({"method":"transfer","request":{"operation":"release_matched_pages",
                "owner":client.owner()?,"request":request,"components":comp,"page_ids":page_ids}})).await?;
        }
    } else {
        let page_ids=matched.iter().copied().filter(|id|!selected.contains(id)).collect::<Vec<_>>();
        if page_ids.is_empty() {return Ok(());}
        let components=config.token_component_indices()?.into_iter().map(|index| {
            let c=&bindings[index];json!({"resource":c.resource.as_ref().unwrap_or(&config.resource),"component":c.component,"pool":c.pool})
        }).collect::<Vec<_>>();
        client.call_async(json!({"method":"transfer","request":{"operation":"release_matched_pages",
            "owner":client.owner()?,"request":request,"components":components,"page_ids":page_ids}})).await?;
    }
    Ok(())
}

pub(super) async fn release_all_matched_pages_async(client:&RpcClient,request:u64,config:&NativeKvConfig,matched:&[u64])->Result<()> {
    if config.is_opaque() || matched.is_empty() {return Ok(());}
    let striped = config.has_striped_token_components();
    let bindings = components(config)?;
    if striped {
        for index in config.token_component_indices()? {
            let c = &bindings[index];
            let stripe = c.effective_page_stripe();
            let page_ids: Vec<u64> = matched.iter().enumerate()
                .filter(|&(col, _)| stripe.owns(col))
                .map(|(_, &id)| id)
                .collect();
            if page_ids.is_empty() { continue; }
            let comp = vec![json!({"resource":c.resource.as_ref().unwrap_or(&config.resource),"component":c.component,"pool":c.pool})];
            client.call_async(json!({"method":"transfer","request":{"operation":"release_matched_pages",
                "owner":client.owner()?,"request":request,"components":comp,"page_ids":page_ids}})).await?;
        }
    } else {
        let components = config.token_component_indices()?.into_iter().map(|index| {
            let c = &bindings[index];
            json!({"resource":c.resource.as_ref().unwrap_or(&config.resource),"component":c.component,"pool":c.pool})
        }).collect::<Vec<_>>();
        client.call_async(json!({"method":"transfer","request":{"operation":"release_matched_pages",
            "owner":client.owner()?,"request":request,"components":components,"page_ids":matched}})).await?;
    }
    Ok(())
}

pub(super) fn build_prefix_match_components(config:&NativeKvConfig)->Result<Vec<Value>> {
    config.writer_groups()?;
    let bindings = components(config)?;
    let indices = config.token_component_indices()?;
    Ok(indices.iter().map(|index| {
        let c = &bindings[*index];
        let mut row = json!({"resource":c.resource.as_ref().unwrap_or(&config.resource),"component":c.component,"pool":c.pool});
        if let Some(stripe) = c.page_stripe.filter(|s| !s.is_full()) {
            row["page_stripe"] = json!(stripe);
        }
        row
    }).collect())
}

async fn match_prefix_async(client:&RpcClient,request:u64,config:&NativeKvConfig,components:&[NativeKvComponent],pages:&[u64])->Result<usize> {
    Ok(match_prefix_operation_async(client,request,config,components,pages,None,false,false).await?.0)
}
async fn match_prefix_operation_async(client:&RpcClient,request:u64,config:&NativeKvConfig,components:&[NativeKvComponent],pages:&[u64],tail_partial:Option<(usize,usize)>,retain:bool,require_complete:bool)->Result<(usize,Option<u64>)> {
    config.writer_groups()?;
    if config.is_opaque() || pages.is_empty() {return Ok((0,None));}
    let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
    let started=std::time::Instant::now();
    let indices=config.token_component_indices()?;
    let components=indices.iter().map(|index| {
        let c=&components[*index];
        let mut row = json!({"resource":c.resource.as_ref().unwrap_or(&config.resource),"component":c.component,"pool":c.pool});
        if let Some(stripe) = c.page_stripe.filter(|s| !s.is_full()) {
            row["page_stripe"] = json!(stripe);
        }
        row
    }).collect::<Vec<_>>();
    let encoded=started.elapsed();
    // The original request owns both remote materialization and the resulting
    // local read pins. Polling never creates another owner or a history session.
    let operation=client.next_operation_id(request)?;
    let submit_diagnostic=super::history_diagnostics::Timer::wall(request,operation,"kv.match.submit");
    let mut req = json!({"operation":"submit_prefix_match","owner":client.owner()?,
        "request":request,"operation_id":operation,"components":components,"page_ids":pages});
    if let Some((page_size, tail_valid_tokens)) = tail_partial.filter(|&(ps, vt)| ps > 0 && vt > 0 && vt < ps) {
        req["page_size"] = json!(page_size);
        req["tail_valid_tokens"] = json!(tail_valid_tokens);
    }
    if require_complete {
        req["require_complete"] = json!(true);
    }
    client.call_async(json!({"method":"transfer","request":req})).await?;
    submit_diagnostic.finish(true);
    let submitted=started.elapsed();
    let wait_diagnostic=super::history_diagnostics::Timer::wall(request,operation,"kv.match.wait");
    let result=super::operations::wait_async(client,client.owner()?,request,operation).await?;
    wait_diagnostic.finish(true);
    let waited=started.elapsed();
    if result["state"]!="prefix_matched" {return Err(DataFlowError::Invalid("KV prefix terminal state".into()));}
    if result["cancel_requested"]==true {return Err(DataFlowError::Cancelled);}
    let matched=result["pages"].as_u64().and_then(|n|usize::try_from(n).ok()).filter(|n|*n<=pages.len())
        .ok_or_else(||DataFlowError::Invalid("KV prefix response".into()))?;
    // The completed job has installed its exact read pins in the original
    // request. Retiring the receipt does not release those held pages.
    if !retain {
    let retire_diagnostic=super::history_diagnostics::Timer::wall(request,operation,"kv.match.retire");
    client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
        "owner":client.owner()?,"request":request,"operations":[operation]}})).await?;
    retire_diagnostic.finish(true);
    }
    if trace {eprintln!("[ttft.v2.kv.match] request={request} pages={} matched={matched} components={} encode_ms={:.3} submit_ms={:.3} wait_ms={:.3} retire_ms={:.3}",
        pages.len(),config.components.len(),encoded.as_secs_f64()*1000.0,
        (submitted-encoded).as_secs_f64()*1000.0,(waited-submitted).as_secs_f64()*1000.0,
        (started.elapsed()-waited).as_secs_f64()*1000.0);}
    Ok((matched,retain.then_some(operation)))
}
impl KvInput {
    pub async fn with_publication_owner(mut self,owner:Arc<super::publication_owner::NativePublicationOwner>)->Result<Self> {
        self.pages=self.pages.with_publication_owner(owner).await?;Ok(self)
    }

    pub fn checkpoint_hash_rows(&self,end:usize,lookahead:usize)->Result<Vec<String>> {
        let end=end.saturating_add(lookahead).min(self.hash_ids.len());
        self.hash_ids.get(..end).map(|rows|rows.iter().map(ToString::to_string).collect())
            .ok_or_else(||DataFlowError::Invalid("checkpoint hash prefix exceeds held input".into()))
    }
    pub fn prepare(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,input_ids:IdentityRows,hash_ids:IdentityRows,page_size:usize,budget:usize,kv_end_len:Option<usize>)->Result<Self> {
        omni_native_runtime::task::block_on(Self::prepare_async(client,request,config,input_ids,hash_ids,page_size,budget,kv_end_len))
    }
    pub async fn prepare_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,input_ids:IdentityRows,hash_ids:IdentityRows,page_size:usize,budget:usize,kv_end_len:Option<usize>)->Result<Self> {
        Self::prepare_serving_async(client,request,config,input_ids,hash_ids,page_size,budget,kv_end_len,None).await
    }
    pub async fn prepare_serving_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,input_ids:IdentityRows,hash_ids:IdentityRows,page_size:usize,budget:usize,kv_end_len:Option<usize>,serving:Option<(u64,u64)>)->Result<Self> {
        Self::prepare_serving_with_policy_async(client,request,config,input_ids,hash_ids,page_size,budget,kv_end_len,serving,false).await
    }
    pub async fn prepare_serving_with_policy_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,input_ids:IdentityRows,mut hash_ids:IdentityRows,page_size:usize,budget:usize,kv_end_len:Option<usize>,serving:Option<(u64,u64)>,require_complete:bool)->Result<Self> {
        if request==0 || input_ids.is_empty() || input_ids.len()>16_777_216 || page_size==0 || budget>16_777_216 {
            return Err(DataFlowError::Invalid("KV input geometry".into()));
        }
        if hash_ids.is_empty() || hash_ids==input_ids {hash_ids=input_ids.clone();}
        if hash_ids.len()!=input_ids.len() {return Err(DataFlowError::Invalid("KV input/hash length".into()));}
        let plan=KvPagePlan::from_hashes(&hash_ids,page_size,config.content_lookahead,kv_end_len)?;
        let mut pages=KvPageInput::prepare_serving_with_policy_async(client,request,config,plan,budget,serving,require_complete).await?;
        pages.checkpoint_hash_ids=Some(hash_ids.clone());
        Ok(Self {input_ids,hash_ids,pages})
    }
    /// Atomic single-RPC prefix match + KV slot allocation using the shared
    /// `prepare_resources` DAG. Keeps prefix read-pin acquisition and writable
    /// slot allocation inside one scheduler admission group so concurrent
    /// requests cannot enter a two-phase circular hold-and-wait deadlock under
    /// tight HBM capacity.
    pub async fn prepare_lease_async(
        client: Arc<RpcClient>,
        request: u64,
        config: NativeKvConfig,
        input_ids: IdentityRows,
        mut hash_ids: IdentityRows,
        page_size: usize,
        budget: usize,
        kv_end_len: Option<usize>,
        serving: Option<(u64, u64)>,
        require_complete: bool,
    ) -> Result<(Arc<KvLease>, usize, Arc<Vec<u64>>)> {
        if request == 0
            || input_ids.is_empty()
            || input_ids.len() > 16_777_216
            || page_size == 0
            || budget > 16_777_216
        {
            return Err(DataFlowError::Invalid("KV input geometry".into()));
        }
        if hash_ids.is_empty() || hash_ids == input_ids {
            hash_ids = input_ids.clone();
        }
        if hash_ids.len() != input_ids.len() {
            return Err(DataFlowError::Invalid("KV input/hash length".into()));
        }
        let plan = KvPagePlan::from_hashes(&hash_ids, page_size, config.content_lookahead, kv_end_len)?;
        let content_page_ids = plan.page_ids.clone();
        let owner = client.owner()?;
        let serving = serving.map(|(serving_request, epoch)| {
            crate::global_param::transfers::ServingBorrow {
                serving_owner: owner,
                serving_request,
                epoch,
            }
        });
        use super::resource_prepare::{PrepareRequest, ResourcePrefixPolicy};
        let constraints = crate::global_param::resource_prepare::PrefixConstraints {
            required_available_rows: if require_complete { plan.kv_end } else { 0 },
            limit: Some(plan.kv_end),
            min_forward_rows: if require_complete { 0 } else { 1 },
            forward_all: false,
            atomic_ranges: vec![],
            chunk_rows: 0,
        };
        let prepared = super::resource_prepare::prepare_async(
            client,
            request,
            PrepareRequest {
                kv_options: None,
                existing_allocations: vec![],
                publication_context: None,
                session: None,
                demand_policy: None,
                serving,
                source: plan.resource_prepare_source(),
                kv: Some(config),
                allocate_kv: true,
                page_size,
                allocation_budget: budget,
                prefix: ResourcePrefixPolicy::Declared { constraints },
                demands: vec![],
            },
        )
        .await?;
        let prefix_len = prepared.prefix_len;
        let capacity_rows = prepared.capacity_rows;
        let mut lease = prepared
            .kv
            .ok_or_else(|| DataFlowError::Invalid("KV preparation omitted allocation".into()))?;
        Arc::get_mut(&mut lease)
            .ok_or_else(|| DataFlowError::Invalid("prepared KV lease already shared".into()))?
            .operation_budget = (capacity_rows as u64)
            .checked_add(2)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| DataFlowError::Invalid("KV operation budget overflow".into()))?;
        Ok((lease, prefix_len, content_page_ids))
    }
    /// Local business projection, not an MM request payload.
    pub fn snapshot(&self)->(&IdentityRows,&IdentityRows,&[u64],usize) {
        (&self.input_ids,&self.hash_ids,&self.pages.page_ids,self.pages.hit_len)
    }
    pub fn summary(&self)->Value {json!({"input_ids":self.input_ids.as_ref(),"hash_ids":self.hash_ids.as_ref(),"content_page_ids":self.pages.page_ids,"kv_page_ids":self.pages.kv_page_ids,"kv_hit_len":self.pages.hit_len,"total_len":self.input_ids.len()})}
}
impl KvPageInput {
pub async fn with_publication_owner(mut self,owner:Arc<super::publication_owner::NativePublicationOwner>)->Result<Self> {
    if owner.request()!=self.request || !owner.uses_client(&self.client) {
        return Err(DataFlowError::Invalid("publication owner differs from original KV request".into()));
    }
    {
        let allocation=self.allocation.lock_async().await;
        if !matches!(*allocation,InputAllocation::Fresh) || self.publication_owner.is_some() {
            return Err(DataFlowError::Invalid("publication owner must bind before original allocation".into()));
        }
    }
    self.publication_owner=Some(owner);Ok(self)
}

    pub async fn prepare_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,plan:KvPagePlan,budget:usize)->Result<Self> {
        Self::prepare_serving_async(client,request,config,plan,budget,None).await
    }
    pub async fn prepare_serving_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,plan:KvPagePlan,budget:usize,serving:Option<(u64,u64)>)->Result<Self> {
        Self::prepare_serving_with_policy_async(client,request,config,plan,budget,serving,false).await
    }
    pub async fn prepare_serving_with_policy_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,plan:KvPagePlan,budget:usize,serving:Option<(u64,u64)>,require_complete:bool)->Result<Self> {
        if request==0 || budget>16_777_216 {return Err(DataFlowError::Invalid("KV request geometry".into()));}
        let KvPagePlan {page_ids,kv_page_ids,total_len,kv_end,page_size}=plan;
        let admission=client.bind_admission_pools(components(&config)?.into_iter().map(|c|(true,c.pool)));
        let serving_allocation=reserve_serving_allocation(&client,request,serving).await?;
        let matched:Result<(usize,Option<u64>)>=async {
            let rem = kv_end % page_size;
            let tail_partial = (rem > 0 && kv_page_ids.len() == kv_end.div_ceil(page_size))
                .then_some((page_size, rem));
            let (hit,operation)=match_prefix_operation_async(&client,request,&config,&components(&config)?,&kv_page_ids,tail_partial,true,require_complete).await?;
            let hit_len = hit.checked_mul(page_size).ok_or_else(||DataFlowError::Invalid("KV prefix overflow".into()))?.min(kv_end);
            if require_complete && hit_len < kv_end {
                return Err(DataFlowError::NotFound(format!(
                    "required PD KV prefix is unavailable: matched={hit_len}, required={kv_end}"
                )));
            }
            Ok((hit_len,operation))
        }.await;
        let (hit_len,match_operation)=match matched {Ok(hit)=>hit,Err(error)=>return Err(abort_serving_allocation(&client,request,serving_allocation,error).await)};
        Ok(Self {_admission:admission,client,request,config,page_ids,kv_page_ids,total_len,kv_end,page_size,budget,hit_len,match_operation,checkpoint_hash_ids:None,serving_allocation,publication_owner:None,allocation:omni_native_runtime::io::StateMutex::new(InputAllocation::Fresh)})
    }
    pub fn snapshot(&self)->(&[u64],usize) {(&self.page_ids,self.hit_len)}
    pub async fn finish_alloc_activated_async(&self,prefix_len:usize,total_len:usize,activation:Option<(String,String)>)->Result<Arc<KvLease>> {
        if let Some((session,service_id))=activation {
            self.client.ensure_session_service_async(self.request,&session,&service_id).await?;
        }
        self.finish_alloc_async(prefix_len,total_len).await
    }
    pub fn finish_alloc(&self,prefix_len:usize,total_len:usize)->Result<Arc<KvLease>> {
        omni_native_runtime::task::block_on(self.finish_alloc_async(prefix_len,total_len))
    }
    pub async fn finish_alloc_async(&self,prefix_len:usize,total_len:usize)->Result<Arc<KvLease>> {
        self.finish_alloc_resources_async(prefix_len,total_len,&[]).await
    }
    pub async fn finish_alloc_resources_async(&self,prefix_len:usize,total_len:usize,demands:&[ResourceDemand])->Result<Arc<KvLease>> {
        self.finish_alloc_checkpoint_async(prefix_len,total_len,demands,None).await
    }
    pub async fn finish_alloc_checkpoint_async(&self,prefix_len:usize,total_len:usize,demands:&[ResourceDemand],checkpoint:Option<&super::checkpoint::AcquiredCheckpoint>)->Result<Arc<KvLease>> {
        use crate::global_param::allocation_plan::SequenceBoundary;
        let expected=self.total_len.checked_add(self.budget).ok_or_else(||DataFlowError::Invalid("KV input budget overflow".into()))?;
        if total_len!=expected {return Err(DataFlowError::Invalid("KV allocation must preserve declared input/output budget".into()));}
        let boundary=SequenceBoundary {total_len:self.total_len,kv_hit_len:self.hit_len,prefix_len,kv:true};
        let intent=boundary.contiguous_plan(self.page_size,self.budget,&self.kv_page_ids)?;
        // Only this opaque input is serialized. No client/global mutex is held
        // while the original MM request waits for capacity.
        let mut allocation=self.allocation.lock_async().await;
        match &*allocation {
            InputAllocation::Ready {prefix_len:old_prefix,total_len:old_total,demands:old_demands,lease} => {
                if (*old_prefix,*old_total)!=(prefix_len,total_len) || old_demands!=demands {
                    return Err(DataFlowError::Invalid("KV input allocation already finalized with different geometry".into()));
                }
                lease.check()?;
                return Ok(lease.clone());
            }
            InputAllocation::Attempted => return Err(DataFlowError::Stale("KV input allocation failed; cancel the original request before retrying".into())),
            InputAllocation::Fresh => {}
        }
        *allocation=InputAllocation::Attempted;
let checkpoint_operation=checkpoint.map(|proof|proof.preparation_operation(&self.client,self.request,prefix_len)).transpose()?.flatten();
        let checkpoint_hash_ids=if checkpoint_operation.is_some() {
            Some(self.checkpoint_hash_ids.clone().ok_or_else(||DataFlowError::Invalid("checkpoint input hashes absent".into()))?)
        } else {None};
        release_unselected_prefix_async(&self.client,self.request,&self.config,&self.kv_page_ids[..self.hit_len.div_ceil(self.page_size)],&intent).await?;
        use super::resource_prepare::{PrepareRequest,ResourcePrepareSource,ResourcePrefixPolicy};
        let source=match self.match_operation {
            Some(match_operation)=>ResourcePrepareSource::ExistingPrefix {match_operation,
                page_ids:self.kv_page_ids.clone(),total_len:self.total_len,kv_end:self.kv_end},
            // An empty/opaque input had no match operation. Preparation creates
            // its original empty source; no remote matching is duplicated.
            None=>ResourcePrepareSource::NewInput {page_ids:self.kv_page_ids.clone(),total_len:self.total_len,kv_end:self.kv_end},
        };
        let prepared=super::publication_owner::prepare_input_async(self.publication_owner.as_ref(),self.client.clone(),self.request,PrepareRequest {
            kv_options:checkpoint_operation.map(|operation|crate::service::resource_prepare::ResourceKvPreparation {
                checkpoint_operation:Some(operation),checkpoint_hash_ids,..Default::default()}),
            existing_allocations:vec![],publication_context:None,session:None,demand_policy:None,serving:None,
            source,kv:Some(self.config.clone()),allocate_kv:true,page_size:self.page_size,allocation_budget:self.budget,
            prefix:ResourcePrefixPolicy::Exact {rows:prefix_len},demands:demands.to_vec(),
        },self.serving_allocation).await;
        let prepared=match prepared {Ok(prepared)=>prepared,Err(failure)=>
            return Err(abort_serving_allocation(&self.client,self.request,self.serving_allocation,failure).await)};
        let mut lease=prepared.kv.ok_or_else(||DataFlowError::Invalid("input preparation omitted allocation".into()))?;
        Arc::get_mut(&mut lease).unwrap().operation_budget=(total_len as u64).checked_add(2).and_then(|n|n.checked_mul(4)).ok_or_else(||DataFlowError::Invalid("KV operation budget overflow".into()))?;
        if let Some(operation)=self.match_operation {
            self.client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations",
                "owner":self.client.owner()?,"request":self.request,"operations":[operation]}})).await?;
        }
        *allocation=InputAllocation::Ready {prefix_len,total_len,demands:demands.to_vec(),lease:lease.clone()};
        Ok(lease)
    }
}

pub fn poll(client:&RpcClient,request:u64,operation:u64)->Result<Poll<Value>> {
    poll_owned(client,client.owner()?,request,operation)
}
fn poll_owned(client:&RpcClient,owner:crate::lifecycle::OwnerToken,request:u64,operation:u64)->Result<Poll<Value>> {
    let mut result=client.call(json!({"method":"transfer","request":{"operation":"poll_request","operation_id":operation,"owner":owner,"request":request}}))?;
    super::operations::operation_status(&mut result,operation)
}
pub fn poll_many(lease:&KvLease,operations:&[u64])->Result<Poll<Vec<Value>>> {
    poll_many_with(operations,|ids|lease.client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":lease.owner,"request":lease.request,"operation_ids":ids,"native_completion":true}})))
}
pub async fn poll_many_async(lease:&KvLease,operations:&[u64])->Result<Poll<Vec<Value>>> {
    let mut rows=Vec::new();
    let selected=operations.iter().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>();
    for ids in selected.chunks(super::sequence_producer::MAX_OPERATION_BATCH_IDS).chain(if selected.is_empty() {Some(&[][..])} else {None}) {
        let mut result=lease.client.call_async(json!({"method":"transfer","request":{"operation":"poll_request","owner":lease.owner,"request":lease.request,"operation_ids":ids,"native_completion":true}})).await?;
        let Value::Array(batch)=result["operations"].take() else {return Err(DataFlowError::Invalid("KV operations response".into()))};
        rows.extend(batch);
    }
    parse_many(operations,&rows)
}
pub async fn wait_many_async(lease:&KvLease,operations:&[u64])->Result<Vec<Value>> {
    if operations.is_empty() {
        return match poll_many_async(lease,operations).await? {Poll::Ready(values)=>Ok(values),Poll::Pending=>unreachable!()};
    }
    let selected=operations.iter().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>();
    let waits=selected.chunks(super::sequence_producer::MAX_OPERATION_BATCH_IDS).map(|ids|async move {
        loop {
            let mut result=lease.client.observe_operations_projection_async(lease.owner,lease.request,ids,true).await?;
            let Value::Array(rows)=result["operations"].take() else {return Err(DataFlowError::Invalid("KV operations response".into()))};
            // A failed member is not a physical fence for its pending siblings.
            if parse_many_mode(ids,&rows,true)?.is_ready() {return Ok(rows);}
        }
    }).collect::<Vec<_>>();
    let rows=settle_kv_batches(waits,selected.len().div_ceil(super::sequence_producer::MAX_OPERATION_BATCH_IDS)).await?;
    match parse_many(operations,&rows)? {Poll::Ready(values)=>Ok(values),Poll::Pending=>unreachable!()}
}
async fn settle_kv_batches<I,F>(waits:I,count:usize)->Result<Vec<Value>>
where I:IntoIterator<Item=F>,F:std::future::Future<Output=Result<Vec<Value>>> {
    let outcomes=omni_native_runtime::task::collect_bounded(waits,std::num::NonZeroUsize::new(count.max(1)).unwrap()).await;
    let mut rows=Vec::new();let mut failure=None;
    for outcome in outcomes {match outcome {Ok(batch)=>rows.extend(batch),Err(error)=>retain_kv_failure(&mut failure,error)}}
    failure.map_or(Ok(rows),Err)
}
fn retain_kv_failure(first:&mut Option<DataFlowError>,error:DataFlowError) {
    fn severity(error:&DataFlowError)->u8 {match error {DataFlowError::Cancelled=>0,DataFlowError::Quarantined(_)=>2,_=>1}}
    if first.as_ref().is_none_or(|prior|severity(&error)>severity(prior)) {*first=Some(error);}
}
fn poll_many_with(operations:&[u64],mut fetch:impl FnMut(&[u64])->Result<Value>)->Result<Poll<Vec<Value>>> {
    // Fetch only relevant producers; retain original caller order/duplicates
    // below, and inspect all waves so a pending job cannot mask a later failure.
    let selected=operations.iter().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect::<Vec<_>>();
    let mut statuses=Vec::new();
    for ids in selected.chunks(super::sequence_producer::MAX_OPERATION_BATCH_IDS).chain(if selected.is_empty() {Some(&[][..])} else {None}) {
        let mut result=fetch(ids)?;
        let Value::Array(rows)=result["operations"].take() else {return Err(DataFlowError::Invalid("KV operations response".into()))};
        statuses.extend(rows);
    }
    parse_many(operations,&statuses)
}
fn parse_many(operations:&[u64],statuses:&[Value])->Result<Poll<Vec<Value>>> {
    parse_many_mode(operations,statuses,false)
}
fn parse_many_mode(operations:&[u64],statuses:&[Value],drain:bool)->Result<Poll<Vec<Value>>> {
    let by_id=statuses.iter().filter_map(|item|item["operation"].as_u64().map(|id|(id,&item["status"]))).collect::<ahash::AHashMap<_,_>>();
    let mut ready=Vec::with_capacity(operations.len());let mut pending=false;let mut failure=None;
    for operation in operations {
        let result=match by_id.get(operation) {
            None=>Err(DataFlowError::Stale("KV operation absent".into())),
            Some(status)=>match super::operations::operation_result(status) {
                Ok(Poll::Pending)=>{pending=true;Ok(())},
                Ok(Poll::Ready(())) if status["state"]=="native_produced"=>{ready.push((*status).clone());Ok(())},
                Ok(Poll::Ready(()))=>Err(DataFlowError::Stale("KV producer did not publish".into())),
                Err(error)=>Err(error),
            },
        };
        if let Err(error)=result {retain_kv_failure(&mut failure,error);}
    }
    if drain && pending {return Ok(Poll::Pending);}
    if let Some(error)=failure {return Err(error);}
    Ok(if pending {Poll::Pending} else {Poll::Ready(ready)})
}
pub fn seal_many(lease:&KvLease,producers:&[&KvProducer],slots:&[u32],page_ids:&[u64])->Result<KvPublication> {
    omni_native_runtime::task::block_on(seal_many_impl(lease,producers,slots,page_ids,false,None))
}
pub fn seal_many_complete(lease:&KvLease,producers:&[&KvProducer],slots:&[u32],page_ids:&[u64])->Result<KvPublication> {
    omni_native_runtime::task::block_on(seal_many_impl(lease,producers,slots,page_ids,true,None))
}
// A transaction-local projection of immutable allocation geometry. Keep the
// first position just like slice::position; it grants no ownership or lease.
pub(crate) fn slot_position_index(slots:&[u32])->std::collections::HashMap<u32,usize,ahash::RandomState> {
    let mut positions=std::collections::HashMap::with_capacity_and_hasher(slots.len(),ahash::RandomState::new());
    for (index,slot) in slots.iter().enumerate() {positions.entry(*slot).or_insert(index);}
    positions
}
async fn seal_many_impl(lease:&KvLease,producers:&[&KvProducer],slots:&[u32],page_ids:&[u64],complete:bool,group_id:Option<&str>)->Result<KvPublication> {
    let selected=if let Some(group_id)=group_id {
        let group=lease.config.resource_groups.iter().find(|group|group.group_id==group_id)
            .ok_or_else(||DataFlowError::Invalid("publication resource group absent".into()))?;
        if !complete || group.kind!=super::sequence::ResourceGroupKind::TokenPages {
            return Err(DataFlowError::Invalid("page publication requires a token_pages group; state/window publication needs a checkpoint contract".into()));
        }
        group.components.iter().map(|index|*index as usize).collect::<Vec<_>>()
    } else {
        if lease.config.independent_groups {return Err(DataFlowError::Invalid("independent state groups require group-scoped publication".into()));}
        (0..lease.components.len()).collect()
    };
    lease.config.writer_groups()?;
    let anchor=*selected.first().ok_or_else(||DataFlowError::Invalid("publication resource group empty".into()))?;
    lease.check()?;
    use crate::global_param::limits::MAX_SEQUENCE_PAGES;
    if producers.is_empty() || producers.len()>crate::global_param::transfers::MAX_PUBLICATION_BATCH_PRODUCERS || slots.is_empty() || slots.len()>MAX_SEQUENCE_PAGES || slots.len()!=page_ids.len()
        || !super::sequence_producer::all_unique_u32(slots) {
        return Err(DataFlowError::Invalid("KV publication batch bounds".into()));
    }
    // Resolve each component's original physical-slot positions once. A
    // publication and its producer roster used to rescan the same allocation
    // for every selected slot, then scan every producer for every position.
    let assignments=lease.assignments()?;
    let mut allocation_positions=std::collections::HashMap::new();
    let striped_group = lease.config.has_striped_token_components()
        && selected.iter().any(|&idx| !lease.components[idx].effective_page_stripe().is_full());
    if striped_group {
        let canonical_writable = lease.config.striped_token_assignment(&lease.receipt)?.writable_slots();
        let set: std::collections::HashSet<u32, ahash::RandomState> = canonical_writable.into_iter().collect();
        if slots.iter().any(|slot| !set.contains(slot)) {
            return Err(DataFlowError::Invalid("KV publication slot not owned by striped allocation".into()));
        }
    }
    let positions=if complete && !striped_group {
        let index=slot_position_index(&KvLease::writable(assignments[anchor])?);
        let positions=slots.iter().map(|slot|index.get(slot).copied()
            .ok_or_else(||DataFlowError::Invalid("KV publication slot not owned by allocation".into())))
            .collect::<Result<Vec<_>>>()?;
        allocation_positions.insert(anchor,index);positions
    } else {Vec::new()};
    let selection_positions=positions.iter().enumerate().map(|(i,p)|(*p,i))
        .collect::<std::collections::HashMap<_,_,ahash::RandomState>>();
    let selection_slots=slot_position_index(slots);
    let expected_coverage = if !complete {
        slots.len()
    } else if striped_group {
        let mut total = 0usize;
        for &slot in slots {
            for &comp in &selected {
                if lease.components[comp].effective_page_stripe().decode_local_slot(slot).is_some() {
                    total += 1;
                }
            }
        }
        total
    } else {
        slots.len() * selected.len()
    };
    let mut coverage:std::collections::HashSet<(usize,usize),ahash::RandomState>=std::collections::HashSet::with_capacity_and_hasher(expected_coverage,ahash::RandomState::new());
    let mut operations:std::collections::HashSet<u64,ahash::RandomState>=std::collections::HashSet::with_capacity_and_hasher(producers.len(),ahash::RandomState::new());
    let mut batches=vec![(Vec::new(),Vec::new());producers.len()];
    for (index,producer) in producers.iter().enumerate() {
        if !lease.same_allocation(&producer.lease) || !operations.insert(producer.operation) {
            return Err(DataFlowError::Invalid("KV publication batch original scope or duplicate producer".into()));
        }
        if producer.components.iter().any(|component|!selected.contains(component)) {
            return Err(DataFlowError::Invalid("publication producer belongs to another resource group".into()));
        }
        let mut selected_rows=Vec::new();
        if complete && striped_group {
            for slot in &producer.slots {
                if let Some(&slot_index) = selection_slots.get(slot) {
                    if producer.publication_slots.as_ref().is_some_and(|selected| !selected.contains(slot)) { continue; }
                    let mut matched_any = false;
                    for &component in &producer.components {
                        if lease.components[component].effective_page_stripe().decode_local_slot(*slot).is_some() {
                            matched_any = true;
                            if !coverage.insert((slot_index, component)) {
                                return Err(DataFlowError::Invalid("KV publication batch has overlapping component proofs".into()));
                            }
                        }
                    }
                    if matched_any {
                        selected_rows.push((slot_index, *slot));
                    }
                }
            }
        } else if complete {
            let component=producer.components[0];
            if !allocation_positions.contains_key(&component) {
                allocation_positions.insert(component,slot_position_index(&KvLease::writable(assignments[component])?));
            }
            let index=&allocation_positions[&component];
            for (producer_index,slot) in producer.slots.iter().enumerate() {
                let position=index.get(slot).ok_or_else(||DataFlowError::Invalid("KV producer slot not owned by allocation".into()))?;
                if let Some(&slot_index)=selection_positions.get(position) {
                    if producer.publication_slots.as_ref().is_some_and(|selected|!selected.contains(&slots[slot_index])) {continue;}
                    for component in &producer.components {
                        if !coverage.insert((slot_index,*component)) {
                            return Err(DataFlowError::Invalid("KV publication batch has overlapping component proofs".into()));
                        }
                    }
                    selected_rows.push((slot_index,producer.slots[producer_index]));
                }
            }
        } else {
            for slot in &producer.slots {
                if let Some(&slot_index)=selection_slots.get(slot) {
                    if producer.publication_slots.as_ref().is_some_and(|selected|!selected.contains(slot)) {continue;}
                    if !coverage.insert((slot_index,0)) {return Err(DataFlowError::Invalid("KV publication batch has overlapping producer slots".into()));}
                    selected_rows.push((slot_index,*slot));
                }
            }
        }
        // The original seal wire order follows the requested publication,
        // independently of producer order and component-local slot numbers.
        selected_rows.sort_unstable_by_key(|(position,_)|*position);
        for (position,slot) in selected_rows {batches[index].0.push(slot);batches[index].1.push(page_ids[position]);}
    }
    if coverage.len()!=expected_coverage {
        return Err(DataFlowError::Invalid("KV publication batch lacks complete component proofs".into()));
    }
    // Validate every selected coverage before sending any seal. Individual
    // immutable pages are published by the original jobs, not a new queue.
    let selected_producers=producers.iter().zip(&batches).filter(|(_, (slots,_))|!slots.is_empty()).collect::<Vec<_>>();
    let plans=selected_producers.iter().map(|(producer,(slots,pages))| {
        let (pages,indices)=producer.seal_group_payload(slots,pages)?;
        Ok((producer.operation,pages,indices))
    }).collect::<Result<Vec<_>>>()?;
    let operations=plans.iter().map(|(operation,_,_)|*operation).collect::<Vec<_>>();
    // When `complete` is false and everything fits in one seal frame, attach
    // publication admissions directly to `seal_native_producer_batch` so the
    // daemon admits and seals atomically in one RPC round trip. When `complete`
    // is true, `collect_native_producers` requires producer jobs to exist first.
    let total_pages:usize=plans.iter().map(|(_,groups,_)|groups.iter().map(|g|g.page_ids.len()).sum::<usize>()).sum();
    let inline_admissions=!complete && super::sequence_producer::seal_fits_single_frame_counts(plans.len(),total_pages);
    let mut admissions=Vec::new();
    for producer in producers {
        if let Some(plan)=&producer.publication_plan {
            if inline_admissions && operations.contains(&producer.operation) {
                admissions.push(super::sequence_producer::publication_admission_json(plan));
            } else {
                plan.submit(&lease.client).await?;
            }
        }
    }
    let batch=if complete {
        // Declare once for the complete logical publication, before any seal
        // frame can publish or notify. Empty rank contributions remain in each
        // producer's declared physical membership; unrelated writers stay live.
        let batch=lease.next_operation()?;
        let response=lease.client.call_async(json!({"method":"transfer","request":{"operation":"collect_native_producers",
            "owner":lease.owner,"request":lease.request,"group_operation":batch,
            "allocation_operation":lease.operation,"producer_operations":operations}})).await?;
        let rows=response["operations"].as_array().filter(|rows|rows.len()==1)
            .ok_or_else(||DataFlowError::Invalid("publication batch admission response".into()))?;
        let original=rows[0]["operation"].as_u64().filter(|id|*id>0)
            .ok_or_else(||DataFlowError::Invalid("publication batch admission identity".into()))?;
        Some(original)
    } else {None};
    for frame in super::sequence_producer::partition_seal_frames(plans,true) {
        match frame {
            super::sequence_producer::SealFrameItem::Batch(items)=>{
                let mut request=json!({"operation":"seal_native_producer_batch","owner":lease.owner,"request":lease.request,"items":items});
                if !admissions.is_empty() {
                    request["admissions"]=Value::Array(std::mem::take(&mut admissions));
                }
                lease.client.call_async(json!({"method":"transfer","request":request})).await?;
            }
            super::sequence_producer::SealFrameItem::Oversized {operation,pages,indices}=>{
                let pages=super::sequence_producer::expand_legacy_seal_pages(pages);
                lease.client.call_async(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":lease.owner,"request":lease.request,"producer_operation":operation,"pages":pages,"indices":indices}})).await?;
            }
        }
    }
    Ok(KvPublication {operations,batch})
}
#[derive(Clone,Copy,Debug)]
pub enum ForwardPurpose { Bounded, Request, Publication(u64), Activation {parent:u64,serving_request:u64,epoch:u64} }
impl ForwardPurpose {
    // Only a direct bounded producer owns the complete physical child fence.
    // Request writers are long-lived parents; activation/publication children
    // receive invocation affiliation through their explicit publication plan.
    pub(super) fn has_bounded_completion(self)->bool {matches!(self,Self::Bounded)}

    /// A request writer owns a resource domain, while publication fences may
    /// cover independently computed subsets of that domain. Publication groups
    /// must not truncate the request's original participant authority.
    pub(crate) fn component_group(self,config:&NativeKvConfig,anchor:usize,count:usize)->Result<Vec<usize>> {
        if anchor>=count {return Err(DataFlowError::Invalid("writer anchor outside component coverage".into()));}
        let groups=if matches!(self,Self::Request) {
            config.resource_groups.iter().map(|group|group.components.clone()).collect()
        } else {config.writer_groups()?};
        if groups.is_empty() {return Ok((0..count).collect());}
        let selected=groups.iter().find(|group|group.contains(&(anchor as u64)))
            .ok_or_else(||DataFlowError::Invalid("writer group does not cover its anchor".into()))?;
        if selected.iter().any(|index|*index>=count as u64) {
            return Err(DataFlowError::Invalid("writer group exceeds component coverage".into()));
        }
        Ok(selected.iter().map(|index|*index as usize).collect())
    }
    pub fn serving(self)->Option<(u64,u64)> {match self {Self::Activation {serving_request,epoch,..}=>Some((serving_request,epoch)),_=>None}}
    pub fn configure(self,body:&mut Value) {
        match self {
            Self::Bounded=>(),
            Self::Request=>{
                body["operation"]=json!("submit_request_writer_v2");
                // The controller's registered component order assigns the one
                // submission delegate. Workers never elect themselves.
                body["publication_delegate"]=body["ranks"][0]["participant"]["rank"].clone();
                body.as_object_mut().unwrap().remove("pages");
            },
            Self::Publication(parent) | Self::Activation {parent,..}=>{body["operation"]=json!("submit_publication_fence_v1");body["parent_operation"]=json!(parent);body.as_object_mut().unwrap().remove("pages");},
        }
        if matches!(self,Self::Activation {..}) {body["joined_completion"]=json!(true);}
    }
    pub fn physical_capabilities(self,capabilities:Vec<Value>,response:&Value)->Result<Vec<Value>> {
        if !matches!(self,Self::Request|Self::Activation {..}) {return Ok(capabilities);}
        let participants:Vec<RankComponent>=serde_json::from_value(response["participants"].clone())?;
        if participants.is_empty() || participants.iter().collect::<std::collections::BTreeSet<_>>().len()!=participants.len() {
            return Err(DataFlowError::Invalid("completion writer physical participant coverage".into()));
        }
        let mut result=Vec::with_capacity(participants.len());
        for participant in participants {
            let value=serde_json::to_value(participant)?;
            result.push(capabilities.iter().find(|cap|cap["participant"]==value)
                .ok_or_else(||DataFlowError::Invalid("completion writer returned foreign participant".into()))?.clone());
        }
        Ok(result)
    }
    pub fn slot_limit(self)->usize {
        use crate::global_param::limits::{MAX_BOUNDED_PRODUCER_SLOTS,MAX_SEQUENCE_PAGES};
        if matches!(self,Self::Request) {MAX_SEQUENCE_PAGES} else {MAX_BOUNDED_PRODUCER_SLOTS}
    }
}
impl KvLease {
    pub fn resource(&self) -> &str {
        &self.config.resource
    }
    pub fn publication_context(&self)->Option<crate::global_param::transfers::PublicationContextLane> {self.preparation_context.as_ref().map(|value|value.lane)}
    /// The original provider registry keeps this allocation until its shared
    /// request barrier. This does not alter the SDK's actual close operation.
    pub fn defers_branch_release(&self)->bool {self.publication_request_owner.as_ref().is_some_and(|owner|owner.strong_count()>0)}
    pub async fn declare_publication_expected_async(&self,name:&str,session:Option<&str>,start:usize,end:usize)->Result<()> {
        let projection=self.preparation_context.as_ref().ok_or_else(||DataFlowError::Invalid("canonical forward has no prepared publication context".into()))?;
        let owner=self.client.existing_publication_owner(name,session,self.request)?
            .ok_or_else(||DataFlowError::Invalid("canonical forward has no original named request owner".into()))?;
        let ranges=super::sequence_producer::expected_publication_ranges(
            &projection.domains,
            crate::global_param::transfers::PublicationKind::Kv,
            start,
            end,
        );
        owner.declare_allocation_expected(crate::global_param::transfers::PublicationContextRef {owner:projection.lane.owner,request:projection.lane.request,context:projection.lane.context},crate::global_param::transfers::PublicationAllocation {request:self.request,operation:self.operation},ranges).await
    }

/// Original allocation reference for preparation; the daemon re-borrows
/// its scope and validates the registered geometry before admitting it.
pub fn preparation_allocation(&self)->Result<crate::global_param::transfers::PublicationAllocation> {
    if self.closed.load(Ordering::Acquire) || self.closing.load(Ordering::Acquire) {
        return Err(DataFlowError::Invalid("preparation allocation is closing".into()));
    }
    Ok(crate::global_param::transfers::PublicationAllocation{request:self.request,operation:self.operation})
}

    /// Project a terminal MM preparation's original allocation. This performs
    /// no matching, allocation, polling or speculative lifecycle transition.
    pub fn adopt_prepared(client:Arc<RpcClient>,request:u64,operation:u64,
        config:NativeKvConfig,mut receipt:Value,capacity_rows:usize)->Result<Arc<Self>> {
        let owner=client.owner()?;let components=components(&config)?;
        if request==0 || operation==0 || components.is_empty() {
            return Err(DataFlowError::Invalid("prepared KV allocation identity".into()));
        }
        if receipt["state"]=="prepared" && components.len()==1 {
            receipt["branches"]=json!([{"branch":0,"assignment":receipt["assignment"]}]);
        } else if receipt["state"]!="prepared_group" {
            return Err(DataFlowError::Invalid("prepared KV allocation completion schema".into()));
        }
        component_assignments_for_config(&config,&receipt,components.len())?;
        let operation_budget=u64::try_from(capacity_rows).ok().and_then(|v|v.checked_add(2))
            .and_then(|v|v.checked_mul(4)).ok_or_else(||DataFlowError::Invalid("KV operation budget overflow".into()))?;
        Ok(Arc::new(Self {_admission:client.bind_admission_pools(components.iter().map(|c|(true,c.pool.clone()))),writer:super::publication::PublicationWriter::new()?,publication_request_owner:None,preparation_context:None,client,request,operation,
            receipt,config,components,closed:AtomicBool::new(false),closing:AtomicBool::new(false),
            close_guard:omni_native_runtime::io::StateMutex::new(()),owner,ids:None,operation_budget}))
    }

    pub fn submit_publication(self:&Arc<Self>,producers:Vec<KvProducer>,slots:Vec<u32>,pages:Vec<u64>)
        ->Result<omni_native_runtime::promise::Promise<std::result::Result<KvPublication,Arc<DataFlowError>>>> {
        self.submit_publication_on(&self.writer,producers,slots,pages)
    }
    pub fn submit_publication_on(self:&Arc<Self>,writer:&Arc<super::publication::PublicationWriter>,producers:Vec<KvProducer>,slots:Vec<u32>,pages:Vec<u64>)
        ->Result<omni_native_runtime::promise::Promise<std::result::Result<KvPublication,Arc<DataFlowError>>>> {
        let lease=self.clone();
        writer.submit(async move {
            lease.publish_complete_async(producers,slots,pages).await
        })
    }

    pub fn submit_group_publication(self:&Arc<Self>,group_id:String,producers:Vec<KvProducer>,slots:Vec<u32>,pages:Vec<u64>)
        ->Result<omni_native_runtime::promise::Promise<std::result::Result<KvPublication,Arc<DataFlowError>>>> {
        let lease=self.clone();
        self.writer.submit(async move {
            let refs=producers.iter().collect::<Vec<_>>();
            seal_many_impl(&lease,&refs,&slots,&pages,true,Some(&group_id)).await
        })
    }
    pub fn submit_token_publication(self:&Arc<Self>,producers:Vec<KvProducer>,slots:Vec<u32>,pages:Vec<u64>)
        ->Result<omni_native_runtime::promise::Promise<std::result::Result<KvPublication,Arc<DataFlowError>>>> {
        let lease=self.clone();
        self.writer.submit(async move {lease.publish_token_complete_async(producers,slots,pages).await})
    }
    /// Page-sequence publication covers all token components, never state or
    /// workspace. Explicit resource kinds establish that scope.
    pub async fn publish_token_complete_async(self:&Arc<Self>,producers:Vec<KvProducer>,slots:Vec<u32>,pages:Vec<u64>)->Result<KvPublication> {
        if !self.config.independent_groups {return self.publish_complete_async(producers,slots,pages).await;}
        self.canonical_token_components()?;
        let group=self.config.resource_groups.iter().find(|group|group.kind==super::sequence::ResourceGroupKind::TokenPages)
            .ok_or_else(||DataFlowError::Invalid("token publication requires token_pages resource group".into()))?;
        let refs=producers.iter().collect::<Vec<_>>();
        seal_many_impl(self,&refs,&slots,&pages,true,Some(&group.group_id)).await
    }
    pub async fn publish_complete_async(self:&Arc<Self>,producers:Vec<KvProducer>,slots:Vec<u32>,pages:Vec<u64>)->Result<KvPublication> {
        let refs=producers.iter().collect::<Vec<_>>();
        seal_many_impl(self,&refs,&slots,&pages,true,None).await
    }
    fn assignments(&self)->Result<Vec<&Value>> {
        component_assignments_for_config(&self.config,&self.receipt,self.components.len())
    }
    fn writable(assignment:&Value)->Result<Vec<u32>> {
        crate::global_param::allocation_plan::PageSlotAssignment::writable_from_assignment(assignment)
    }
    fn canonical_slot_projection(assignment:&Value,indices:&[usize])->Result<Vec<u32>> {
        let canonical=Self::writable(assignment)?;
        indices.iter().map(|position|canonical.get(*position).copied()
            .ok_or_else(||DataFlowError::Invalid("KV producer slot position absent from canonical branch".into())))
            .collect()
    }
    pub fn is_opaque_allocation(&self)->bool {self.config.is_opaque()}
    /// True when this lease uses striped (`PageStripe`) token components and
    /// none of the given local `pools` received a physical branch in the
    /// allocation receipt (e.g. a short 1-page prompt under DCP>=2 where only
    /// stripe 0 owns page 0 and stripe 1 legitimately holds 0 slots).
    pub fn is_striped_unallocated_pools(&self, pools: &[String]) -> Result<bool> {
        if !self.config.has_striped_token_components() {
            return Ok(false);
        }
        let opt = optional_component_assignments(&self.receipt, self.components.len())?;
        let mut matched_any = false;
        for pool in pools {
            let branch = self.components.iter().position(|component| &component.pool == pool)
                .ok_or_else(|| DataFlowError::Invalid("local KV pool absent from authority".into()))?;
            matched_any = true;
            if opt[branch].is_some() {
                return Ok(false);
            }
        }
        Ok(matched_any)
    }
    pub fn rank_stripes_for_plan(&self, ranks: &[crate::global_param::request_refs::RankSelection]) -> Option<Vec<crate::service::models::PageStripe>> {
        if !self.config.has_striped_token_components() {
            return None;
        }
        let stripes: Vec<_> = ranks.iter().map(|r| {
            self.components.get(r.branch as usize)
                .map(|c| c.effective_page_stripe())
                .unwrap_or_default()
        }).collect();
        stripes.iter().any(|s| !s.is_full()).then_some(stripes)
    }
    pub fn token_workspace_slots(&self)->usize {self.config.token_workspace_slots(&self.receipt)}
    pub fn allocation_assignment(&self)->Result<crate::global_param::allocation_plan::PageSlotAssignment> {
        self.check()?;
        if self.config.has_striped_token_components() {
            return self.config.striped_token_assignment(&self.receipt);
        }
        let branch=self.canonical_token_components()?.map(|indices|indices[0] as usize).unwrap_or(0);
        crate::global_param::allocation_plan::PageSlotAssignment::from_assignment(self.assignments()?[branch])
    }
    fn canonical_token_components(&self)->Result<Option<&[u64]>> {
        if !self.config.independent_groups {return Ok(None);}
        let mut groups=self.config.resource_groups.iter().filter(|group|group.kind==super::sequence::ResourceGroupKind::TokenPages);
        let group=groups.next().ok_or_else(||DataFlowError::Invalid("page projection requires a canonical token group".into()))?;
        if groups.next().is_some() || group.components.is_empty() {return Err(DataFlowError::Invalid("ambiguous canonical token group".into()));}
        Ok(Some(&group.components))
    }
    pub fn allocation_slot_views(&self)->Result<crate::global_param::allocation_plan::AllocationSlotViews> {
        self.check()?;
        if self.config.has_striped_token_components() {
            return Ok(self.config.allocation_projection(&self.receipt)?.1);
        }
        if let Some(indices)=self.canonical_token_components()? {
            // Rank views remain the canonical full-token table. Every pool,
            // including state/workspace, retains its own physical projection.
            let assignments=self.assignments()?;
            let mut ranks=BTreeMap::new();
            for index in indices {
                let component=&self.components[*index as usize];
                let slots=crate::global_param::allocation_plan::PageSlotAssignment::from_assignment(assignments[*index as usize])?.position_slots();
                if let Some(previous)=ranks.insert(component.rank.rank,slots.clone()) {
                    if previous!=slots {return Err(DataFlowError::Invalid("token group rank slots differ".into()));}
                }
            }
            return Ok(crate::global_param::allocation_plan::AllocationSlotViews {ranks,pools:self.pool_slots()?});
        }
        crate::global_param::allocation_plan::AllocationSlotViews::from_receipt(&self.receipt,
            self.components.iter().map(|component|(component.rank.rank,component.pool.as_str())))
    }
    pub fn rank_slots(&self)->Result<BTreeMap<u32,Vec<u32>>> {
        self.check()?;
        if self.config.has_striped_token_components() {
            return Ok(self.config.allocation_projection(&self.receipt)?.1.ranks);
        }
        let mut result=BTreeMap::new();
        for (component,assignment) in self.components.iter().zip(self.assignments()?) {
            let read:Vec<u32>=serde_json::from_value(assignment["read_slots"].clone())?;
            let slots=read.into_iter().chain(Self::writable(assignment)?).collect::<Vec<_>>();
            match result.entry(component.rank.rank) {
                std::collections::btree_map::Entry::Vacant(entry)=>{entry.insert(slots);},
                std::collections::btree_map::Entry::Occupied(entry) if entry.get()==&slots=>{},
                _=>return Err(DataFlowError::Invalid("KV components of one rank have different slot assignments".into())),
            }
        }
        Ok(result)
    }
    pub fn pool_slots(&self)->Result<BTreeMap<String,Vec<u32>>> {
        self.check()?;
        if self.config.has_striped_token_components() {
            return Ok(self.config.allocation_projection(&self.receipt)?.1.pools);
        }
        self.components.iter().zip(self.assignments()?).map(|(component,assignment)| {
            let read:Vec<u32>=serde_json::from_value(assignment["read_slots"].clone())?;
            let slots=read.into_iter().chain(Self::writable(assignment)?).collect();
            Ok((component.pool.clone(),slots))
        }).collect()
    }
    pub fn local_binding(&self,pool:&str)->Result<Value> {
        self.check()?;
        let branch=self.components.iter().position(|component|component.pool==pool)
            .ok_or_else(||DataFlowError::Invalid("local KV pool absent from authority".into()))?;
        let comp = &self.components[branch];
        if self.config.has_striped_token_components() && !comp.effective_page_stripe().is_full() {
            let slots = self.config.striped_token_assignment(&self.receipt)?.position_slots();
            return Ok(json!({"slots": slots, "rank": comp.rank.rank}));
        }
        let assignment=self.assignments()?[branch];
        let read:Vec<u32>=serde_json::from_value(assignment["read_slots"].clone())?;
        let slots=read.into_iter().chain(Self::writable(assignment)?).collect::<Vec<_>>();
        Ok(json!({"slots":slots,"rank":self.components[branch].rank.rank}))
    }
    /// Project each selected component's original assignment independently.
    /// This is metadata inspection, never allocation or a new grant.
    pub fn local_component_bindings(&self,pools:&[String])->Result<Vec<Value>> {
        self.local_component_bindings_typed(pools)?.into_iter().map(|row|
            serde_json::to_value(row).map_err(DataFlowError::from)).collect()
    }
    /// Owned allocation geometry only: no placement validation or new grant.
    /// Native consumers validate at their original placement boundary, after
    /// preparation has retained the original producer and attached grants.
    pub fn local_component_bindings_typed(&self,pools:&[String])->Result<Vec<super::forward_projection::ComponentBindingProjection>> {
        self.check()?;
        if pools.is_empty() {return Err(DataFlowError::Invalid("local KV pool selection is empty".into()));}
        let assignments=self.assignments()?;
        let striped_canonical = if self.config.has_striped_token_components() {
            Some(self.config.striped_token_assignment(&self.receipt)?)
        } else {
            None
        };
        let mut pool_to_branch:std::collections::HashMap<&str,usize,ahash::RandomState>=
            std::collections::HashMap::with_capacity_and_hasher(self.components.len(),ahash::RandomState::default());
        for (branch_index,component) in self.components.iter().enumerate() {
            pool_to_branch.entry(component.pool.as_str()).or_insert(branch_index);
        }
        let mut parsed_cache:Option<(*const Value,crate::global_param::allocation_plan::PageSlotAssignment)>=None;
        let mut rows=Vec::with_capacity(pools.len());
        let mut selected=std::collections::BTreeSet::new();
        for pool in pools {
            let branch=*pool_to_branch.get(pool.as_str())
                .ok_or_else(||DataFlowError::Invalid("local KV pool absent from authority".into()))?;
            if !selected.insert(branch) {return Err(DataFlowError::Invalid("duplicate local KV component selection".into()));}
            let comp = &self.components[branch];
            let assignment = if let Some(canonical) = striped_canonical.as_ref().filter(|_| !comp.effective_page_stripe().is_full()) {
                canonical.clone()
            } else {
                let raw_ptr=assignments[branch] as *const Value;
                match &parsed_cache {
                    Some((cached_ptr,cached_assignment)) if *cached_ptr==raw_ptr => cached_assignment.clone(),
                    _ => {
                        let parsed=crate::global_param::allocation_plan::PageSlotAssignment::from_assignment(assignments[branch])?;
                        parsed_cache=Some((raw_ptr,parsed.clone()));
                        parsed
                    }
                }
            };
            let count=assignment.read_slots.len()+usize::from(assignment.cow_slot.is_some())+assignment.private_slots.len();
            let group=self.config.resource_groups.iter().find(|group|group.components.contains(&(branch as u64)));
            let resident_slots=match (group,self.receipt.get("resource_demands")) {
                (Some(group),Some(values))=>Some(resource_roles_resident(values,group,count)?),
                _=>None,
            };
            let row=super::forward_projection::ComponentBindingProjection {
                component_index:branch,pool:pool.clone(),registered_component:self.components[branch].component.clone(),
                rank:self.components[branch].rank.rank,assignment,resource_group:group.cloned(),resident_slots,
            };
            rows.push(row);
        }
        Ok(rows)
    }
    /// Writer-group geometry from the original receipt; no new MM operations.
    pub fn forward_groups(&self)->Result<Value> {
        self.check()?;
        let assignments=self.assignments()?.into_iter().map(Some).collect::<Vec<_>>();
        super::sequence_producer::project_forward_groups(&self.config,&self.components,&self.receipt,&assignments,false)
    }
    /// Validate a framework's aligned local pools in one authority snapshot.
    /// No cached permission: every call checks the lease and every selected
    /// pool, while indexing the immutable allocation receipt only once.
    pub fn local_binding_for_pools(&self,pools:&[String])->Result<(u32,Vec<u32>)> {
        self.check()?;
        if pools.is_empty() {return Err(DataFlowError::Invalid("local KV pool selection is empty".into()));}
        let assignments=self.assignments()?;
        let striped_canonical = if self.config.has_striped_token_components() {
            Some(self.config.striped_token_assignment(&self.receipt)?.position_slots())
        } else {
            None
        };
        let mut binding=None;
        for pool in pools {
            let branch=self.components.iter().position(|component|&component.pool==pool)
                .ok_or_else(||DataFlowError::Invalid("local KV pool absent from authority".into()))?;
            let comp = &self.components[branch];
            let pos = if let Some(canonical) = striped_canonical.as_ref().filter(|_| !comp.effective_page_stripe().is_full()) {
                canonical.clone()
            } else {
                crate::global_param::allocation_plan::PageSlotAssignment::from_assignment(assignments[branch])?.position_slots()
            };
            let next=(comp.rank.rank,pos);
            match &binding {
                None=>binding=Some(next),
                Some(previous) if previous==&next=>{},
                _=>return Err(DataFlowError::Invalid("local KV pools have different slot or participant bindings".into())),
            }
        }
        Ok(binding.expect("nonempty pool selection"))
    }
    pub fn import_forward_for_pool(client:Arc<RpcClient>,mut authority:KvAuthority,pool:&str)->Result<Arc<Self>> {
        if authority.components.is_empty() && !authority.config.components.is_empty() {
            authority.components=authority.config.components.clone();
        }
        let branch=authority.components.iter().position(|component|component.pool==pool)
            .ok_or_else(||DataFlowError::Invalid("local KV pool absent from authority".into()))?;
        let groups=authority.config.writer_groups()?;
        let stage=if groups.is_empty() {0} else {
            groups.iter().position(|group|group.contains(&(branch as u64)))
                .ok_or_else(||DataFlowError::Invalid("local KV publication group absent".into()))?
        };
        let lanes=forward_operation_lanes(&authority.config,&authority.components)?;
        let rank=authority.components[branch].rank.rank;
        let (first,budget)=split_forward_operation_range(authority.first_operation,authority.operation_count,&lanes,stage,Some(rank))?;
        Self::import_forward_range(client,authority,first,budget)
    }
    pub async fn retire_native_operations_async(&self,operations:&[u64])->Result<()> {
        super::sequence_producer::retire_operations_async(&self.client,self.owner,self.request,operations).await
    }
    pub fn retire_native_operations(&self,operations:&[u64])->Result<()> {
        omni_native_runtime::task::block_on(self.retire_native_operations_async(operations))
    }
    pub fn prepare(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,intent:PageAllocationIntent,allow_prefix_miss:bool)->Result<Arc<Self>> {
        omni_native_runtime::task::block_on(Self::prepare_async(client,request,config,intent,allow_prefix_miss))
    }
    pub async fn prepare_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,intent:PageAllocationIntent,allow_prefix_miss:bool)->Result<Arc<Self>> {
        Self::prepare_serving_async(client,request,config,intent,allow_prefix_miss,None).await
    }
    /// Extend the original allocation through resource preparation so MM owns
    /// the new span's logical origin as well as its physical allocation.
    pub async fn prepare_extension_async(self:&Arc<Self>,page_size:usize,tokens:usize,
        serving:Option<(u64,u64)>)->Result<Arc<Self>> {
        self.check()?;
        if page_size==0 || tokens==0 {return Err(DataFlowError::Invalid("KV extension geometry".into()));}
        let rows=tokens.div_ceil(page_size).checked_mul(page_size)
            .ok_or_else(||DataFlowError::Invalid("KV extension capacity overflow".into()))?;
        use super::resource_prepare::{self,PrepareRequest};
        use crate::service::resource_prepare::{ResourceKvPreparation,ResourceKvExtension,ResourcePrepareSource,ResourcePrefixPolicy};
        let demands=if self.config.independent_groups {self.config.resource_groups.iter().map(|group|ResourceDemand {
            group_id:group.group_id.clone(),resident_slots:if group.kind==super::sequence::ResourceGroupKind::TokenPages {rows/page_size}else{0},workspace_slots:0}).collect()}else{vec![]};
        let mut prepared=resource_prepare::prepare_async(self.client.clone(),self.request,PrepareRequest {
            kv_options:Some(ResourceKvPreparation {extension:Some(ResourceKvExtension {predecessor:self.preparation_allocation()?,rows}),..Default::default()}),
            existing_allocations:vec![],publication_context:None,session:None,demand_policy:None,
            serving:serving.map(|(serving_request,epoch)|crate::global_param::transfers::ServingBorrow {serving_owner:self.owner,serving_request,epoch}),
            source:ResourcePrepareSource::NewInput {page_ids:vec![],total_len:0,kv_end:0},
            kv:Some(self.config.clone()),allocate_kv:true,page_size,allocation_budget:0,
            prefix:ResourcePrefixPolicy::Exact {rows:0},demands,
        }).await?;
        prepared.kv.take().ok_or_else(||DataFlowError::Invalid("KV extension omitted original allocation".into()))
    }
    pub async fn prepare_serving_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,intent:PageAllocationIntent,allow_prefix_miss:bool,serving:Option<(u64,u64)>)->Result<Arc<Self>> {
        Self::prepare_with_operation_async(client,request,config,intent,allow_prefix_miss,serving,None).await
    }
    async fn prepare_with_operation_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,mut intent:PageAllocationIntent,allow_prefix_miss:bool,serving:Option<(u64,u64)>,admitted_operation:Option<u64>)->Result<Arc<Self>> {
        if config.independent_groups {return Err(DataFlowError::Invalid("independent KV groups require component intents".into()));}
        let components=components(&config)?;
        use crate::global_param::limits::MAX_SEQUENCE_PAGES;
        if request==0 || components.is_empty() || components.len()>crate::service::models::MAX_MODEL_COMPONENTS || intent.read_page_ids.len()>MAX_SEQUENCE_PAGES || intent.private_pages>MAX_SEQUENCE_PAGES {
            return Err(DataFlowError::Invalid("KV allocation bounds".into()));
        }
        // Admission precedes any prefix IO and borrows the exact allocation operation.
        // Errors retain the original request obligation until native cancellation drains it.
        let admitted_operation=if admitted_operation.is_some() {admitted_operation} else if let Some((serving_request,epoch))=serving {
            let operation=client.next_operation_id(request)?;
            client.admit_serving_operation_async(request,operation,serving_request,epoch).await?;
            Some(operation)
        } else {None};
        if allow_prefix_miss && !intent.read_page_ids.is_empty() {
            let hit=match_prefix_async(&client,request,&config,&components,&intent.read_page_ids).await?;
            intent.private_pages=intent.private_pages.checked_add(intent.read_page_ids.len()-hit).ok_or_else(||DataFlowError::Invalid("KV page overflow".into()))?;
            intent.read_page_ids.truncate(hit);
        }
        let aligned=intent.cow_source_page_id.is_some() || intent.private_pages>0;
        let intents=std::iter::repeat(&intent).take(components.len());
        Self::prepare_intents_async(client,request,config,components,intents,aligned,false,admitted_operation).await
    }
    pub async fn prepare_components_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,demands:Vec<ComponentIntent>)->Result<Arc<Self>> {
        Self::prepare_component_workspace_async(client,request,config,demands,false,None,None).await
    }
    pub async fn prepare_persistent_components_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,demands:Vec<ComponentIntent>)->Result<Arc<Self>> {
        Self::prepare_component_workspace_async(client,request,config,demands,true,None,None).await
    }
    pub async fn prepare_serving_components_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,demands:Vec<ComponentIntent>,serving_request:u64,epoch:u64)->Result<Arc<Self>> {
        Self::prepare_component_workspace_async(client,request,config,demands,false,Some((serving_request,epoch)),None).await
    }
    async fn prepare_component_workspace_async(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,demands:Vec<ComponentIntent>,persistent_workspace:bool,serving:Option<(u64,u64)>,admitted_operation:Option<u64>)->Result<Arc<Self>> {
        if !config.independent_groups || config.resource_groups.is_empty() {
            return Err(DataFlowError::Invalid("component intents require explicit independent resource groups".into()));
        }
        let components=components(&config)?;
        if request==0 || components.is_empty() || components.len()>crate::service::models::MAX_MODEL_COMPONENTS || demands.len()!=components.len() {
            return Err(DataFlowError::Invalid("component intent coverage".into()));
        }
        let mut intents=vec![None;components.len()];
        for demand in demands {
            if demand.component_index>=intents.len() || intents[demand.component_index].is_some()
                || demand.intent.read_page_ids.len()>crate::global_param::limits::MAX_SEQUENCE_PAGES
                || demand.intent.private_pages>crate::global_param::limits::MAX_SEQUENCE_PAGES {
                return Err(DataFlowError::Invalid("component intent identity/bounds".into()));
            }
            intents[demand.component_index]=Some(demand.intent);
        }
        let intents=intents.into_iter().map(|v|v.ok_or_else(||DataFlowError::Invalid("missing component intent".into()))).collect::<Result<Vec<_>>>()?;
        config.writer_groups()?;
        let mut covered=std::collections::HashSet::new();
        for resource in &config.resource_groups {
            let group=&resource.components;
            let Some(first)=group.first().and_then(|i|intents.get(*i as usize)) else {
                return Err(DataFlowError::Invalid("empty or invalid component group".into()));
            };
            for index in group {
                if !covered.insert(*index) || intents.get(*index as usize)!=Some(first) {
                    return Err(DataFlowError::Invalid("component group needs identical intents and unique coverage".into()));
                }
            }
        }
        if covered.len()!=components.len() {return Err(DataFlowError::Invalid("component groups omit demand".into()));}
        let admitted_operation=if admitted_operation.is_some() {admitted_operation} else if let Some((serving_request,epoch))=serving {
            let operation=client.next_operation_id(request)?;
            client.admit_serving_operation_async(request,operation,serving_request,epoch).await?;
            Some(operation)
        } else {None};
        Self::prepare_intents_async(client,request,config,components,intents.iter(),true,persistent_workspace,admitted_operation).await
    }
    async fn prepare_intents_async<'a>(client:Arc<RpcClient>,request:u64,config:NativeKvConfig,components:Vec<NativeKvComponent>,intents:impl Iterator<Item=&'a PageAllocationIntent>+Clone,aligned:bool,persistent_workspace:bool,admitted_operation:Option<u64>)->Result<Arc<Self>> {
        let owner=client.owner()?;
        let (read_page_sets,read_indices)=super::allocation_result::intern_read_page_sets(intents.clone().map(|intent|intent.read_page_ids.as_slice()));
        let branches=components.iter().zip(intents).enumerate().map(|(index,(c,intent))|json!({"branch":index,"resource":c.resource.as_ref().unwrap_or(&config.resource),"component":c.component,
            "source":c.pool,"target":c.pool,"read_page_set":read_indices[index],"cow_page_ids":intent.cow_source_page_id.into_iter().collect::<Vec<_>>(),"scratch_pages":intent.private_pages})).collect::<Vec<_>>();
        let operation=match admitted_operation {Some(operation)=>operation,None=>client.next_operation_id(request)?};
        use crate::service::observability::{OperationIdentity,OperationOutcome,OperationSpan};
        let mut timing=OperationSpan::sdk(OperationIdentity {owner,request,operation},"allocation_submit_to_usable");
        let result=async {
        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let started=trace.then(std::time::Instant::now);
        let submit_diagnostic=super::history_diagnostics::Timer::wall(request,operation,"kv.allocate.submit");
        client.call_async(json!({"method":"transfer","request":{"operation":"submit_allocation_groups","owner":owner,"request":request,"items":[{"operation":operation,"branches":branches,"aligned":aligned,
            "persistent_workspace":persistent_workspace,"read_page_sets":read_page_sets}]}})).await?;
        submit_diagnostic.finish(true);
        let submitted=trace.then(std::time::Instant::now);
        let wait_diagnostic=super::history_diagnostics::Timer::wall(request,operation,"kv.allocate.wait");
        let mut receipt=super::operations::wait_async(&client,client.owner()?,request,operation).await?;
        wait_diagnostic.finish(true);
        if let (Some(started),Some(submitted))=(started,submitted) {
            eprintln!("[ttft.v2.kv.allocate] request={request} components={} submit_ms={:.3} wait_ms={:.3}",
                components.len(),submitted.duration_since(started).as_secs_f64()*1000.0,
                submitted.elapsed().as_secs_f64()*1000.0);
        }
        if receipt["state"]=="prepared" && components.len()==1 {
            receipt["branches"]=json!([{"branch":0,"assignment":receipt["assignment"]}]);
        } else if receipt["state"]!="prepared_group" {return Err(DataFlowError::Stale("KV allocation did not return a group".into()));}
        Ok(Arc::new(Self {_admission:client.bind_admission_pools(components.iter().map(|c|(true,c.pool.clone()))),writer:super::publication::PublicationWriter::new()?,publication_request_owner:None,preparation_context:None,client,request,operation,receipt,config,components,closed:AtomicBool::new(false),closing:AtomicBool::new(false),close_guard:omni_native_runtime::io::StateMutex::new(()),owner,ids:None,operation_budget:262144}))
        }.await;
        if let Some(span)=&mut timing {span.finish(if result.is_ok() {OperationOutcome::Completed}else{OperationOutcome::ObservationError});}
        result
    }
    pub fn check(&self)->Result<()> {
        self.client.owner()?;
        if self.closed.load(Ordering::Acquire) || self.closing.load(Ordering::Acquire) {return Err(DataFlowError::Stale("KV lease is closing or closed".into()));}Ok(())
    }
    pub fn close(&self)->Result<bool> {
        omni_native_runtime::task::block_on(self.close_async())
    }
    pub async fn close_async(&self)->Result<bool> {
        self.client.owner()?;
        let _guard=self.close_guard.lock_async().await;
        if self.closed.load(Ordering::Acquire) {return Ok(self.ids.is_none());}
        self.closing.store(true,Ordering::Release);
        if self.ids.is_none() {
            self.client.release_prepared_allocation_async(self.owner,self.request,self.operation,true).await?;
        }
        // Delegated forward handles never retire their parent's allocation.
        self.closed.store(true,Ordering::Release);Ok(self.ids.is_none())
    }
    pub fn closed(&self)->bool {self.closed.load(Ordering::Acquire)}
    pub fn same_allocation(&self,other:&Self)->bool {
        self.owner==other.owner && self.request==other.request && self.operation==other.operation
    }
    pub fn import_producer(self:&Arc<Self>,ticket:KvProducerTicket)->Result<KvProducer> {
        self.check()?;
        if ticket.owner!=self.owner || ticket.request!=self.request || ticket.allocation_operation!=self.operation
            || ticket.operation==0 || ticket.slots.is_empty() || ticket.slots.len()>crate::global_param::limits::MAX_SEQUENCE_PAGES
            || !super::sequence_producer::all_unique_u32(&ticket.slots) {
            return Err(DataFlowError::Invalid("KV producer ticket scope or geometry".into()));
        }
        let components=if ticket.components.is_empty() {(0..self.components.len()).collect::<Vec<_>>()} else {ticket.components.clone()};
        if components.is_empty() || components.iter().any(|index|*index>=self.components.len())
            || components.iter().collect::<std::collections::HashSet<_>>().len()!=components.len() {
            return Err(DataFlowError::Invalid("KV producer ticket components".into()));
        }
        let assignments=self.assignments()?;
        let striped = self.config.has_striped_token_components()
            && components.iter().any(|&idx| !self.components[idx].effective_page_stripe().is_full());
        let canonical_slots = if striped {
            let canonical_writable = self.config.striped_token_assignment(&self.receipt)?.writable_slots();
            for &slot in &ticket.slots {
                if !canonical_writable.contains(&slot) {
                    return Err(DataFlowError::Invalid("KV producer ticket slot not owned by original striped allocation".into()));
                }
            }
            if ticket.participants.is_empty() || ticket.participants.iter().collect::<std::collections::BTreeSet<_>>().len()!=ticket.participants.len()
                || ticket.participants.iter().any(|rank|!components.iter().any(|index|self.components[*index].rank==*rank)) {
                return Err(DataFlowError::Invalid("KV producer ticket physical participants".into()));
            }
            if let Some(plan)=&ticket.publication_plan {
                plan.check_identity(self.owner,self.request,ticket.operation,self.operation)?;
                let opt_assignments = optional_component_assignments(&self.receipt, self.components.len())?;
                let (active, expected_ranks) = super::sequence_producer::build_striped_producer_ranks(
                    &self.components, &components, &opt_assignments, &ticket.slots)?;
                if plan.request_staging || plan.ranks.len()!=active.len()
                    || plan.ranks.iter().zip(&expected_ranks).any(|(a, b)|
                        a.participant != b.participant || a.branch != b.branch || a.indices != b.indices)
                {
                    return Err(DataFlowError::Invalid("planned striped KV producer component coverage".into()));
                }
            }
            ticket.slots.clone()
        } else {
        let anchor=Self::writable(assignments[components[0]])?;
        let indices=ticket.slots.iter().map(|slot|anchor.iter().position(|s|s==slot)
            .ok_or_else(||DataFlowError::Invalid("KV producer ticket slot not owned by original allocation".into())))
            .collect::<Result<Vec<_>>>()?;
        for index in &components {
            let writable=Self::writable(assignments[*index])?;
            if indices.iter().any(|index|*index>=writable.len()) {
                return Err(DataFlowError::Invalid("KV producer ticket slot position absent from rank".into()));
            }
        }
        // This only reconstructs a reference to the original MM job. The MM
        // still validates its real producer, fences and publication coverage.
        if ticket.participants.is_empty() || ticket.participants.iter().collect::<std::collections::BTreeSet<_>>().len()!=ticket.participants.len()
            || ticket.participants.iter().any(|rank|!components.iter().any(|index|self.components[*index].rank==*rank)) {
            return Err(DataFlowError::Invalid("KV producer ticket physical participants".into()));
        }
        if let Some(plan)=&ticket.publication_plan {
            plan.check_identity(self.owner,self.request,ticket.operation,self.operation)?;
            if plan.request_staging || plan.ranks.len()!=components.len()
                || plan.ranks.iter().zip(&components).any(|(rank,index)|
                    rank.participant!=self.components[*index].rank || rank.branch!=*index as u64 || rank.indices!=indices) {
                return Err(DataFlowError::Invalid("planned KV producer component coverage".into()));
            }
        }
        let canonical_branch=if self.config.independent_groups {components[0]} else {0};
        Self::canonical_slot_projection(assignments[canonical_branch],&indices)?
        };
        let capabilities=components.iter().filter(|index|ticket.participants.contains(&self.components[**index].rank))
            .map(|index|{let c=&self.components[*index];json!({"owner":self.owner,"request":self.request,"operation":ticket.operation,"participant":c.rank,"pool":c.pool})}).collect();
        Ok(KvProducer {publication_slots:None,lease:self.clone(),operation:ticket.operation,capabilities,publication_delegate:ticket.publication_delegate,publication_plan:ticket.publication_plan,slots:ticket.slots,components,canonical_slots})
    }
    pub fn poll(&self,operation:u64)->Result<Poll<Value>> {poll_owned(&self.client,self.owner,self.request,operation)}
    fn next_operation(&self)->Result<u64> {
        if let Some(ids)=&self.ids {ids.lock().next().ok_or_else(||DataFlowError::Exhausted("delegated KV operation range".into()))}
        else {self.client.next_operation_id(self.request)}
    }
    fn forward_operation_range(&self)->Result<(u64,u64)> {
        self.check()?;
        if self.ids.is_some() {return Err(DataFlowError::Invalid("KV authority cannot be redelegated".into()));}
        let stages=self.config.writer_groups()?.len().max(1) as u64;
        let lanes=forward_operation_lanes(&self.config,&self.components)?;
        let width=lanes.iter().map(|ranks|ranks.len() as u64+1).max().unwrap();
        let count=self.operation_budget.checked_mul(stages).and_then(|value|value.checked_mul(width))
            .ok_or_else(||DataFlowError::Invalid("KV stage operation budget overflow".into()))?;
        Ok((self.client.reserve_request_operation_ids(self.request,count)?,count))
    }
    pub fn export_forward_view(&self)->Result<KvAuthorityView<'_>> {
        let (first_operation,operation_count)=self.forward_operation_range()?;
        let components: &[NativeKvComponent] = if !self.config.components.is_empty() && self.components==self.config.components {
            &[]
        } else {
            &self.components
        };
        Ok(KvAuthorityView {config:&self.config,components,owner:self.owner,
            request:self.request,operation:self.operation,receipt:&self.receipt,first_operation,operation_count,preparation_context:&self.preparation_context})
    }
    pub fn export_forward(&self)->Result<KvAuthority> {
        let (first_operation,operation_count)=self.forward_operation_range()?;
        let components = if !self.config.components.is_empty() && self.components==self.config.components {
            Vec::new()
        } else {
            self.components.clone()
        };
        Ok(KvAuthority {config:self.config.clone(),components,owner:self.owner,
            request:self.request,operation:self.operation,receipt:self.receipt.clone(),first_operation,operation_count,preparation_context:self.preparation_context.clone()})
    }
    pub fn import_forward(client:Arc<RpcClient>,mut authority:KvAuthority,stage:usize)->Result<Arc<Self>> {
        if authority.components.is_empty() && !authority.config.components.is_empty() {
            authority.components=authority.config.components.clone();
        }
        let lanes=forward_operation_lanes(&authority.config,&authority.components)?;
        let (first,budget)=split_forward_operation_range(authority.first_operation,authority.operation_count,&lanes,stage,None)?;
        Self::import_forward_range(client,authority,first,budget)
    }
    fn import_forward_range(client:Arc<RpcClient>,mut authority:KvAuthority,first:u64,budget:u64)->Result<Arc<Self>> {
        if authority.components.is_empty() && !authority.config.components.is_empty() {
            authority.components=authority.config.components.clone();
        }
        client.owner()?;
        let end=first.checked_add(budget).filter(|_|first>0 && budget>0)
            .ok_or_else(||DataFlowError::Invalid("KV authority operation range".into()))?;
        Ok(Arc::new(Self {_admission:client.bind_admission_pools(authority.components.iter().map(|c|(true,c.pool.clone()))),writer:super::publication::PublicationWriter::new()?,client,request:authority.request,operation:authority.operation,receipt:authority.receipt,config:authority.config,components:authority.components,
            publication_request_owner:None,preparation_context:authority.preparation_context,closed:AtomicBool::new(false),closing:AtomicBool::new(false),close_guard:omni_native_runtime::io::StateMutex::new(()),owner:authority.owner,ids:Some(parking_lot::Mutex::new(first..end)),operation_budget:budget}))
    }
    pub fn summary(&self)->Result<Value> {self.check()?;Ok(json!({"operation":self.operation,"branches":self.receipt["branches"],"assignment":self.receipt["branches"][0]["assignment"]}))}
    pub fn begin_kv(self:&Arc<Self>,slots:Vec<u32>)->Result<KvProducer> {
        self.begin_kv_for_pools(slots,&[])
    }
    pub fn begin_kv_for_pool(self:&Arc<Self>,slots:Vec<u32>,pool:&str)->Result<KvProducer> {
        omni_native_runtime::task::block_on(self.begin_kv_for_pool_async(slots,pool))
    }
    pub async fn begin_kv_for_pool_async(self:&Arc<Self>,slots:Vec<u32>,pool:&str)->Result<KvProducer> {
        self.begin_forward_for_pool_async(slots,pool,ForwardPurpose::Bounded).await
    }
    pub async fn begin_forward_for_pool_async(self:&Arc<Self>,slots:Vec<u32>,pool:&str,purpose:ForwardPurpose)->Result<KvProducer> {
        self.check()?;
        let branch=self.components.iter().position(|component|component.pool==pool)
            .ok_or_else(||DataFlowError::Invalid("local KV pool absent from authority".into()))?;
        let selected=purpose.component_group(&self.config,branch,self.components.len())?;
        let striped = self.config.has_striped_token_components()
            && selected.iter().any(|&idx| !self.components[idx].effective_page_stripe().is_full());
        let anchor_slots=if selected[0]==branch || striped {slots} else {
            let assignments=self.assignments()?;
            if std::ptr::eq(assignments[branch],assignments[selected[0]]) {slots} else {
                let local=Self::writable(assignments[branch])?;
                let index_map:std::collections::HashMap<u32,usize>=local.iter().enumerate().map(|(i,&s)|(s,i)).collect();
                let anchor=Self::writable(assignments[selected[0]])?;
                slots.iter().map(|slot|{
                    let position=*index_map.get(slot).ok_or_else(||DataFlowError::Invalid("local KV producer slot not writable".into()))?;
                    anchor.get(position).copied().ok_or_else(||DataFlowError::Invalid("KV producer slot position absent from publication group".into()))
                }).collect::<Result<Vec<_>>>()?
            }
        };
        if selected.len()==self.components.len() {self.begin_forward_for_pools_async(anchor_slots,&[],purpose).await} else {
            let pools=selected.iter().map(|index|self.components[*index].pool.clone()).collect::<Vec<_>>();
            self.begin_forward_for_pools_async(anchor_slots,&pools,purpose).await
        }
    }
    pub fn begin_kv_for_pools(self:&Arc<Self>,slots:Vec<u32>,pools:&[String])->Result<KvProducer> {
        omni_native_runtime::task::block_on(self.begin_kv_for_pools_async(slots,pools))
    }
    pub async fn begin_kv_for_pools_async(self:&Arc<Self>,slots:Vec<u32>,pools:&[String])->Result<KvProducer> {
        self.begin_forward_for_pools_async(slots,pools,ForwardPurpose::Bounded).await
    }
    pub async fn begin_forward_for_pools_async(self:&Arc<Self>,slots:Vec<u32>,pools:&[String],purpose:ForwardPurpose)->Result<KvProducer> {
        self.begin_forward_serving_for_pools_async(slots,pools,purpose,purpose.serving()).await
    }
    pub async fn begin_activation_fence_for_pools_async(self:&Arc<Self>,slots:Vec<u32>,pools:&[String],parent_operation:u64,serving_request:u64,epoch:u64)->Result<KvProducer> {
        // An opaque allocation has no independently publishable groups. Its
        // compute fence still covers the original complete component set;
        // explicit local pools may name that set, never a subset of it.
        if self.config.writer_groups()?.is_empty() {
            require_complete_component_pools(&self.components,pools)?;
            return self.begin_forward_serving_for_pools_async(slots,&[],ForwardPurpose::Publication(parent_operation),Some((serving_request,epoch))).await;
        }
        self.begin_forward_serving_for_pools_async(slots,pools,ForwardPurpose::Publication(parent_operation),Some((serving_request,epoch))).await
    }
    /// Reserve a child descriptor locally; admission and attachment are native async work.
    pub fn plan_publication_for_pool(self:&Arc<Self>,slots:Vec<u32>,pool:&str,parent:u64)->Result<KvProducer> {
        let purpose=ForwardPurpose::Publication(parent);
        let branch=self.components.iter().position(|component|component.pool==pool)
            .ok_or_else(||DataFlowError::Invalid("local KV pool absent from authority".into()))?;
        let selected=purpose.component_group(&self.config,branch,self.components.len())?;
        let striped = self.config.has_striped_token_components()
            && selected.iter().any(|&idx| !self.components[idx].effective_page_stripe().is_full());
        let slots=if selected[0]==branch || striped {slots} else {
            let assignments=self.assignments()?;
            if std::ptr::eq(assignments[branch],assignments[selected[0]]) {slots} else {
                let local=Self::writable(assignments[branch])?;
                let index_map:std::collections::HashMap<u32,usize>=local.iter().enumerate().map(|(i,&s)|(s,i)).collect();
                let anchor=Self::writable(assignments[selected[0]])?;
                slots.iter().map(|slot|{
                    let position=*index_map.get(slot).ok_or_else(||DataFlowError::Invalid("local KV producer slot not writable".into()))?;
                    anchor.get(position).copied().ok_or_else(||DataFlowError::Invalid("KV producer slot position absent from publication group".into()))
                }).collect::<Result<Vec<_>>>()?
            }
        };
        let pools=if selected.len()==self.components.len() {Vec::new()} else {
            selected.iter().map(|index|self.components[*index].pool.clone()).collect()
        };
        self.plan_publication_for_pools(slots,&pools,parent)
    }
    fn forward_geometry(&self,slots:&[u32],pools:&[String],purpose:ForwardPurpose)->Result<(Vec<usize>,Vec<crate::global_param::request_refs::RankSelection>,Vec<u32>)> {
        self.check()?;
        if slots.is_empty() || slots.len()>purpose.slot_limit() || !super::sequence_producer::all_unique_u32(slots) {return Err(DataFlowError::Invalid("KV producer slot bounds".into()));}
        if !pools.is_empty() && self.config.writer_groups()?.is_empty() {return Err(DataFlowError::Invalid("selected KV producer requires publication groups".into()));}
        let components=(0..self.components.len()).filter(|index|pools.is_empty() || pools.contains(&self.components[*index].pool)).collect::<Vec<_>>();
        if components.is_empty() || (!pools.is_empty() && pools.iter().any(|pool|!components.iter().any(|index|&self.components[*index].pool==pool))) {
            return Err(DataFlowError::Invalid("KV producer pools do not cover a local stage".into()));
        }
        let assignments=self.assignments()?;
        let striped = self.config.has_striped_token_components()
            && components.iter().any(|&idx| !self.components[idx].effective_page_stripe().is_full());
        if striped {
            let canonical_writable = self.config.striped_token_assignment(&self.receipt)?.writable_slots();
            for &slot in slots {
                if !canonical_writable.contains(&slot) {
                    return Err(DataFlowError::Invalid("striped KV producer slot not writable".into()));
                }
            }
            let opt_assignments = optional_component_assignments(&self.receipt, self.components.len())?;
            let (active_components, ranks) = super::sequence_producer::build_striped_producer_ranks(
                &self.components, &components, &opt_assignments, slots)?;
            return Ok((active_components, ranks, slots.to_vec()));
        }
        let opt_assignments=assignments.iter().copied().map(Some).collect::<Vec<_>>();
        let first_assignment=assignments[components[0]];
        let indices=crate::global_param::allocation_plan::PageSlotAssignment::writable_indices(
            first_assignment,slots)?;
        let first_writable_len=Self::writable(first_assignment)?.len();
        let ranks=super::sequence_producer::build_producer_ranks(&self.components,&components,&opt_assignments,first_assignment,first_writable_len,&indices)?;
        let canonical_branch=if self.config.independent_groups {components[0]} else {0};
        let canonical_slots=Self::canonical_slot_projection(assignments[canonical_branch],&indices)?;
        Ok((components,ranks,canonical_slots))
    }
    pub fn plan_publication_for_pools(self:&Arc<Self>,slots:Vec<u32>,pools:&[String],parent:u64)->Result<KvProducer> {
        let (components,ranks,canonical_slots)=self.forward_geometry(&slots,pools,ForwardPurpose::Publication(parent))?;
        let owner=self.owner;let operation=self.next_operation()?;
        let plan=super::publication::PublicationPlan {owner,request:self.request,producer_operation:operation,
            allocation_operation:self.operation,parent_operation:parent,
            ranks,request_staging:false,publication_context:None};
        plan.check()?;
        let capabilities=super::sequence_producer::producer_capabilities(owner,self.request,operation,&self.components,&components);
        Ok(KvProducer {publication_slots:None,lease:self.clone(),operation,capabilities,publication_delegate:None,
            publication_plan:Some(plan),slots,components,canonical_slots})
    }
    async fn begin_forward_serving_for_pools_async(self:&Arc<Self>,slots:Vec<u32>,pools:&[String],purpose:ForwardPurpose,serving:Option<(u64,u64)>)->Result<KvProducer> {
        let (components,ranks,canonical_slots)=self.forward_geometry(&slots,pools,purpose)?;
        let owner=self.owner;let operation=self.next_operation()?;
        let mut body=json!({"operation":"submit_native_producer","owner":owner,"request":self.request,"producer_operation":operation,
            "allocation_operation":self.operation,"ranks":ranks,"pages":[],"request_staging":false});
        purpose.configure(&mut body);
        if purpose.has_bounded_completion() {
            if let Some(context)=&self.preparation_context {
                body["publication_context"]=serde_json::to_value(&context.lane)?;
            }
        }
        if let Some((serving_request,epoch))=serving {
            body["serving"]=serde_json::to_value(crate::global_param::transfers::ServingBorrow {serving_owner:self.owner,serving_request,epoch})?;
        }
        let response=self.client.call_async(json!({"method":"transfer","request":body})).await?;
        let capabilities=super::sequence_producer::producer_capabilities(owner,self.request,operation,&self.components,&components);
        let capabilities=purpose.physical_capabilities(capabilities,&response)?;
        Ok(KvProducer {publication_slots:None,lease:self.clone(),operation,capabilities,publication_delegate:serde_json::from_value(response.get("publication_delegate").cloned().unwrap_or(Value::Null))?,publication_plan:None,slots,components,canonical_slots})
    }
}
impl KvProducer {
    /// Restrict a publication view without changing the original operation,
    /// physical capabilities, or completion plan. This grants no new slots.
    pub fn publication_view(&self, selected:&[u32])->Result<Self> {
        let canonical=self.publication_slots.as_ref().unwrap_or(&self.canonical_slots);
        let mut view=self.clone();
        view.publication_slots=Some(super::sequence_producer::validate_publication_view_slots(canonical,selected)?);
        Ok(view)
    }

    fn build_ticket(&self,publication_plan:Option<super::publication::PublicationPlan>)->KvProducerTicket {
        KvProducerTicket {owner:self.lease.owner,request:self.lease.request,allocation_operation:self.lease.operation,operation:self.operation,slots:self.slots.clone(),components:self.components.clone(),publication_delegate:self.publication_delegate,publication_plan,participants:self.capabilities.iter().map(|cap|serde_json::from_value(cap["participant"].clone()).expect("validated native participant")).collect()}
    }
    pub fn ticket(&self)->KvProducerTicket {self.build_ticket(self.publication_plan.clone())}
    pub fn ticket_without_plan(&self)->KvProducerTicket {self.build_ticket(None)}
    fn canonical_positions(&self)->Result<Vec<usize>> {
        let assignments=self.lease.assignments()?;
        let anchor=slot_position_index(&KvLease::writable(assignments[self.components[0]])?);
        self.slots.iter().map(|slot|anchor.get(slot).copied()
            .ok_or_else(||DataFlowError::Invalid("KV producer slot not owned by allocation".into())))
            .collect()
    }
    pub fn canonical_slots(&self)->Result<Vec<u32>> {
        // Allocation geometry and producer positions are immutable. Project
        // once at creation/import; observing rows does not reparse every rank.
        // Return an owned copy so callers cannot mutate the stored descriptor.
        Ok(self.canonical_slots.clone())
    }
    /// Rank-local projection of this producer's contiguous writable span.
    /// Never include allocation read slots or writable slots outside its ticket.
    pub fn local_span_slots(&self,pools:&[String],rank:u32)->Result<Vec<u32>> {
        self.lease.check()?;
        let striped = self.lease.config.has_striped_token_components()
            && self.components.iter().any(|&idx| !self.lease.components[idx].effective_page_stripe().is_full());
        if striped {
            if pools.is_empty() || self.slots.is_empty() {
                return Err(DataFlowError::Invalid("held striped writer requires pools and producer slots".into()));
            }
            let canonical_writable = self.lease.config.striped_token_assignment(&self.lease.receipt)?.writable_slots();
            let pos_map = slot_position_index(&canonical_writable);
            let positions = self.slots.iter().map(|slot| pos_map.get(slot).copied()
                .ok_or_else(|| DataFlowError::Invalid("striped KV producer slot not owned by allocation".into())))
                .collect::<Result<Vec<_>>>()?;
            if positions.windows(2).any(|pair| pair[1] != pair[0] + 1) {
                return Err(DataFlowError::Invalid("held striped writer requires contiguous producer positions".into()));
            }
            let mut selected = std::collections::BTreeSet::new();
            for pool in pools {
                let index = self.lease.components.iter().position(|component| {
                    &component.pool == pool && component.rank.rank == rank
                }).ok_or_else(|| DataFlowError::Invalid("worker pool/rank absent from striped allocation".into()))?;
                if !selected.insert(index) {
                    return Err(DataFlowError::Invalid("duplicate worker component".into()));
                }
            }
            return Ok(self.slots.clone());
        }
        let positions=self.canonical_positions()?;
        if pools.is_empty() || positions.is_empty() || positions.windows(2).any(|pair|pair[1]!=pair[0]+1) {
            return Err(DataFlowError::Invalid("held writer requires pools and contiguous producer positions".into()));
        }
        let assignments=self.lease.assignments()?;
        let mut local=None;
        let mut selected=std::collections::BTreeSet::new();
        for pool in pools {
            let index=self.components.iter().copied().find(|index| {
                let component=&self.lease.components[*index];
                &component.pool==pool && component.rank.rank==rank
            }).ok_or_else(||DataFlowError::Invalid("worker pool/rank absent from producer allocation".into()))?;
            if !selected.insert(index) {return Err(DataFlowError::Invalid("duplicate worker component".into()));}
            let writable=KvLease::writable(assignments[index])?;
            let slots=positions.iter().map(|position|writable.get(*position).copied()
                .ok_or_else(||DataFlowError::Invalid("worker slot outside original allocation".into())))
                .collect::<Result<Vec<_>>>()?;
            if local.as_ref().is_some_and(|previous|previous!=&slots) {
                return Err(DataFlowError::Invalid("worker component pools require aligned physical slots".into()));
            }
            local=Some(slots);
        }
        Ok(local.expect("nonempty validated pools"))
    }
    pub fn component_indices(&self)->&[usize] {&self.components}
    /// Logical publication coverage is independent of coalesced physical fences.
    pub fn component_pools(&self)->Vec<String> {
        self.components.iter().map(|index|self.lease.components[*index].pool.clone()).collect()
    }
    pub fn finish_private(&self)->Result<()> {
        omni_native_runtime::task::block_on(self.finish_private_async())
    }
    pub async fn finish_private_async(&self)->Result<()> {
        self.lease.check()?;
        // A local publication descriptor is not an admitted MM operation.
        // Reuse its exact idempotent admission before sealing private writes,
        // just as the content-publication path does. Completion stays separate.
        if let Some(plan)=&self.publication_plan {plan.submit(&self.lease.client).await?;}
        self.lease.client.call_async(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":self.lease.owner,"request":self.lease.request,
            "producer_operation":self.operation,"pages":[],"indices":[]}})).await?;Ok(())
    }
    pub async fn finish_private_and_retire_async(&self)->Result<bool> {
        self.lease.check()?;
        if let Some(plan)=&self.publication_plan {plan.submit(&self.lease.client).await?;}
        match self.lease.client.call_async(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":self.lease.owner,"request":self.lease.request,
            "producer_operation":self.operation,"pages":[],"indices":[],"retire_private":true}})).await {
            Ok(response) => Ok(response["retired"].as_bool().unwrap_or(false)),
            Err(DataFlowError::NotFound(message)) => {
                let proof = self.lease.client.call_async(json!({"method":"transfer","request":{
                    "operation":"private_native_producer_retired",
                    "owner":self.lease.owner,
                    "request":self.lease.request,
                    "producer_operation":self.operation}})).await?;
                if proof["retired"].as_bool() == Some(true) {
                    Ok(true)
                } else {
                    Err(DataFlowError::NotFound(message))
                }
            }
            Err(DataFlowError::Busy(_)) => Ok(false),
            Err(error) => Err(error),
        }
    }
    pub fn seal(&self,slots:&[u32],page_ids:&[u64])->Result<()> {
        self.lease.check()?;
        let (pages,indices)=self.seal_payload(slots,page_ids)?;
        self.lease.client.call(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":self.lease.owner,"request":self.lease.request,
            "producer_operation":self.operation,"pages":pages,"indices":indices}}))?;Ok(())
    }
    fn seal_group_payload(&self,slots:&[u32],page_ids:&[u64])->Result<(Vec<crate::service::transfers::ProducerPageGroup>,Vec<usize>)> {
        if slots.is_empty() || slots.len()!=page_ids.len() {return Err(DataFlowError::Invalid("KV publication coverage".into()));}
        let striped = self.lease.config.has_striped_token_components()
            && self.components.iter().any(|&idx| !self.lease.components[idx].effective_page_stripe().is_full());
        if striped {
            let mut groups = Vec::new();
            let mut indices = Vec::new();
            let mut flat_offset = 0usize;
            for &component in &self.components {
                let c = &self.lease.components[component];
                let stripe = c.effective_page_stripe();
                let comp_slots: Vec<u32> = self.slots.iter().copied()
                    .filter(|&slot| stripe.decode_local_slot(slot).is_some())
                    .collect();
                let pos_map = slot_position_index(&comp_slots);
                let mut comp_page_ids = Vec::new();
                for (&slot, &page_id) in slots.iter().zip(page_ids) {
                    if stripe.decode_local_slot(slot).is_some() {
                        let local_idx = pos_map.get(&slot).copied()
                            .ok_or_else(|| DataFlowError::Invalid("striped KV publication slot was not authorized".into()))?;
                        indices.push(flat_offset + local_idx);
                        comp_page_ids.push(page_id);
                    }
                }
                flat_offset += comp_slots.len();
                if !comp_page_ids.is_empty() {
                    groups.push(crate::service::transfers::ProducerPageGroup {
                        resource: c.resource.as_ref().unwrap_or(&self.lease.config.resource).clone(),
                        component: c.component.clone(),
                        page_ids: comp_page_ids,
                    });
                }
            }
            if indices.windows(2).any(|w| w[0] >= w[1]) {
                return Err(DataFlowError::Invalid("striped KV publication slot order".into()));
            }
            return Ok((groups, indices));
        }
        let positions=slot_position_index(&self.slots);
        let local=slots.iter().map(|slot|positions.get(slot).copied().ok_or_else(||DataFlowError::Invalid("KV publication slot was not authorized".into()))).collect::<Result<Vec<_>>>()?;
        let mut groups=Vec::with_capacity(self.components.len());let mut indices=Vec::with_capacity(self.components.len()*slots.len());
        for (ci,component) in self.components.iter().enumerate() {
            let c=&self.lease.components[*component];
            indices.extend(local.iter().map(|index|ci*self.slots.len()+index));
            groups.push(crate::service::transfers::ProducerPageGroup {resource:c.resource.as_ref().unwrap_or(&self.lease.config.resource).clone(),component:c.component.clone(),page_ids:page_ids.to_vec()});
        }
        if indices.windows(2).any(|w|w[0]>=w[1]) {return Err(DataFlowError::Invalid("KV publication slot order".into()));}
        Ok((groups,indices))
    }
    fn seal_payload(&self,slots:&[u32],page_ids:&[u64])->Result<(Vec<Value>,Vec<usize>)> {
        if slots.is_empty() || slots.len()!=page_ids.len() {return Err(DataFlowError::Invalid("KV publication coverage".into()));}
        let striped = self.lease.config.has_striped_token_components()
            && self.components.iter().any(|&idx| !self.lease.components[idx].effective_page_stripe().is_full());
        if striped {
            let (groups, indices) = self.seal_group_payload(slots, page_ids)?;
            let mut pages = Vec::new();
            for group in groups {
                for page_id in group.page_ids {
                    pages.push(json!({"resource": group.resource, "component": group.component, "page_id": page_id}));
                }
            }
            return Ok((pages, indices));
        }
        let mut pages=Vec::new();let mut indices=Vec::new();
        let positions=slot_position_index(&self.slots);
        for (ci,component) in self.components.iter().enumerate() {let c=&self.lease.components[*component];for (slot,page_id) in slots.iter().zip(page_ids) {
            let index=positions.get(slot).copied().ok_or_else(||DataFlowError::Invalid("KV publication slot was not authorized".into()))?;
            indices.push(ci*self.slots.len()+index);
            pages.push(json!({"resource":c.resource.as_ref().unwrap_or(&self.lease.config.resource),"component":c.component,"page_id":page_id}));
        }}
        if indices.windows(2).any(|w|w[0]>=w[1]) {return Err(DataFlowError::Invalid("KV publication slot order".into()));}
        Ok((pages,indices))
    }
}

#[cfg(test)]
mod poll_tests {
    fn scan_assignments(receipt:&Value,count:usize)->Result<Vec<&Value>> {
        let branches=receipt["branches"].as_array().ok_or_else(||DataFlowError::Invalid("KV branches absent".into()))?;
        (0..count).map(|index|branches.iter().find(|branch|branch["branch"].as_u64()==Some(index as u64))
            .map(|branch|&branch["assignment"]).ok_or_else(||DataFlowError::Invalid("KV branch absent".into()))).collect()
    }
    #[test]
    fn component_assignment_index_preserves_order_first_match_and_errors() {
        for receipt in [json!({}),json!({"branches":null}),json!({"branches":[]}),
            json!({"branches":[{"branch":1,"assignment":{"private_slots":[8]}},
                {"branch":0,"assignment":{"private_slots":[4]}},{"branch":0,"assignment":{"private_slots":[99]}},
                {"branch":18446744073709551615u64,"assignment":{}},{"branch":-1},{"branch":"0"}]}),
            json!({"branches":[{"branch":0},{"branch":0,"assignment":{}},{"branch":1,"assignment":null}]})] {
            for count in 0..=4 {
                let old=scan_assignments(&receipt,count);
                let new=component_assignments(&receipt,count);
                match (old,new) {
                    (Ok(old),Ok(new))=>{
                        assert_eq!(old,new);
                        assert!(old.iter().zip(&new).all(|(old,new)|std::ptr::eq(*old,*new)));
                    },
                    (Err(old),Err(new))=>assert_eq!(old.to_string(),new.to_string()),
                    _=>panic!("assignment projection changed: {receipt} count={count}"),
                }
            }
        }
    }
    #[test]
    #[ignore = "CPU benchmark: run alone, never beside a GPU measurement"]
    fn component_assignment_cpu_benchmark() {
        use std::{hint::black_box,time::Instant};
        for count in [1,16,32,96,192] {
            for pages in [8,16,24] {
                let receipt=json!({"branches":(0..count).rev().map(|index|json!({"branch":index,
                    "assignment":{"read_slots":[],"cow_slot":null,"private_slots":(0..pages).collect::<Vec<_>>()}})).collect::<Vec<_>>()});
                let iterations=if count<=32 {10_000}else{2_000};
                let mut samples=[Vec::new(),Vec::new()];
                for trial in 0..5 {
                    for offset in 0..2 {
                        let which=(trial+offset)%2;
                        let start=Instant::now();
                        for _ in 0..iterations {
                            let refs=if which==0 {scan_assignments(black_box(&receipt),count)} else {component_assignments(black_box(&receipt),count)}.unwrap();
                            let assignment=crate::global_param::allocation_plan::PageSlotAssignment::from_assignment(refs[0]).unwrap();
                            black_box(assignment.position_slots().len());
                        }
                        samples[which].push(start.elapsed().as_secs_f64()*1e9/f64::from(iterations));
                    }
                }
                samples.iter_mut().for_each(|samples|samples.sort_by(f64::total_cmp));
                eprintln!("capacity_projection components={count} pages={pages} old_ns={:.1} indexed_ns={:.1} improvement_pct={:.2}",
                    samples[0][2],samples[1][2],100.0*(1.0-samples[1][2]/samples[0][2]));
            }
        }
    }
    #[test]
    fn publication_batch_receipt_must_match_original_members_and_count() {
        use super::*;
        let publication=KvPublication {operations:vec![4,3],batch:Some(5)};
        let good=json!({"state":"native_producer_group","allocation_operation":1,
            "producer_operations":[3,4],"page_count":2,"cancel_requested":false});
        publication.validate_batch(&good,1,2).unwrap();
        for (field,value) in [("producer_operations",json!([3])),("producer_operations",json!([3,3])),
            ("producer_operations",json!([3,99])),("allocation_operation",json!(2)),
            ("page_count",json!(4)),("cancel_requested",json!(true)),("state",json!("native_produced"))] {
            let mut wrong=good.clone();wrong[field]=value;
            assert!(publication.validate_batch(&wrong,1,2).is_err());
        }
    }
    use super::*;
    #[test]
    fn opaque_activation_fence_requires_exact_component_pools() {
        let components=["a","b"].iter().enumerate().map(|(index,pool)|NativeKvComponent {
            component:format!("component-{index}"),pool:(*pool).into(),rank:RankComponent {rank:0,component:index as u32},resource:None,page_stripe:None,
        }).collect::<Vec<_>>();
        assert!(require_complete_component_pools(&components,&["b".into(),"a".into()]).is_ok());
        for pools in [vec![],vec!["a".into()],vec!["a".into(),"b".into(),"b".into()],vec!["a".into(),"unknown".into()]] {
            assert!(require_complete_component_pools(&components,&pools).is_err());
        }
    }
    #[test]
    fn bounded_waves_preserve_original_order_duplicates_and_empty_scope_check() {
        let mut ids=(1..=300).rev().collect::<Vec<u64>>();ids.extend([1,300]);
        let mut sizes=Vec::new();
        let result=poll_many_with(&ids,|wave| {
            sizes.push(wave.len());
            Ok(json!({"operations":wave.iter().map(|id|json!({"operation":id,"status":{"state":"native_produced","id":id}})).collect::<Vec<_>>()}))
        }).unwrap();
        assert_eq!(sizes,vec![256,44]);
        let Poll::Ready(rows)=result else {panic!("completed producers")};
        assert_eq!(rows.iter().map(|s|s["id"].as_u64().unwrap()).collect::<Vec<_>>(),ids);
        let mut called=false;
        assert!(matches!(poll_many_with(&[],|ids|{called=true;assert!(ids.is_empty());Err(DataFlowError::Stale("released".into()))}),Err(DataFlowError::Stale(_))));
        assert!(called);
    }
    #[test]
    fn pending_first_wave_cannot_mask_later_failure_or_missing_operation() {
        let ids=(1..=257).collect::<Vec<_>>();
        for terminal in ["failed","cancelled","quarantined","missing"] {
            let result=poll_many_with(&ids,|wave|Ok(json!({"operations":wave.iter().filter(|id|**id!=257 || terminal!="missing").map(|id|json!({"operation":id,"status":{"state":if *id==257 {terminal}else{"running"}}})).collect::<Vec<_>>()})));
            match terminal {
                "failed"=>assert!(matches!(result,Err(DataFlowError::Transfer(_)))),
                "cancelled"=>assert!(matches!(result,Err(DataFlowError::Cancelled))),
                "quarantined"=>assert!(matches!(result,Err(DataFlowError::Quarantined(_)))),
                _=>assert!(matches!(result,Err(DataFlowError::Stale(_)))),
            }
        }
    }
}

#[cfg(test)]
mod resource_demand_tests {
    use super::*;
    #[test]
    fn roles_keep_logical_read_cow_private_order_and_partial_error_projection() {
        let config=config();
        let receipt=json!({"branches":[{"branch":0,"assignment":{
            "read_slots":[9],"cow_slot":8,"private_slots":[7]}}],
            "resource_demands":[{"group_id":"state","resident_slots":1,"workspace_slots":2}]});
        let assignment=crate::global_param::allocation_plan::PageSlotAssignment::from_assignment(
            &receipt["branches"][0]["assignment"]).unwrap();
        assert_eq!(assignment.position_slots(),vec![9,8,7]);
        let mut row=json!({});
        attach_resource_roles(&mut row,&config,&receipt,0,&[2,0,1]).unwrap();
        assert_eq!(row["slot_access"],json!(["write","read","write"]));
        assert_eq!(row["slot_roles"],json!(["workspace","resident","workspace"]));
        assert_eq!(row["resource_group"],json!({"group_id":"state","kind":"state_slots"}));
        let mut untouched=json!({"original":true});
        assert!(attach_resource_roles(&mut untouched,&config,&receipt,0,&[3]).is_err());
        assert_eq!(untouched,json!({"original":true}));
        let mut malformed=receipt.clone();malformed["branches"][0]["assignment"]["private_slots"]=json!(["7"]);
        assert!(attach_resource_roles(&mut untouched,&config,&malformed,0,&[0]).is_err());
        assert_eq!(untouched,json!({"original":true}));
        malformed=receipt.clone();malformed["resource_demands"][0]["workspace_slots"]=json!(1);
        let mut partial=json!({});
        let failure=attach_resource_roles(&mut partial,&config,&malformed,0,&[0]).unwrap_err();
        assert!(failure.to_string().contains("resource roles differ from original slot assignment"));
        assert_eq!(partial["slot_access"],json!(["read"]));
        assert_eq!(partial["resource_group"],row["resource_group"]);
        assert!(partial.get("slot_roles").is_none());
        let mut without_demands=receipt;without_demands.as_object_mut().unwrap().remove("resource_demands");
        let mut row=json!({});
        attach_resource_roles(&mut row,&config,&without_demands,0,&[0,1,2]).unwrap();
        assert_eq!(row["slot_access"],json!(["read","write","write"]));
        assert!(row.get("slot_roles").is_none());
    }
    fn config()->NativeKvConfig {
        serde_json::from_value(json!({"resource":"kv","component":"full","pool":null,"rank":null,
            "independent_groups":true,"resource_groups":[
                {"group_id":"state","kind":"state_slots","components":[0]},
                {"group_id":"full","kind":"token_pages","components":[1,2]}],
            "components":(0..3).map(|i|json!({"component":format!("c{i}"),"pool":format!("p{i}"),
                "rank":{"rank":0,"component":i}})).collect::<Vec<_>>()})).unwrap()
    }
    fn demands()->Vec<ResourceDemand> {vec![ResourceDemand {group_id:"full".into(),resident_slots:3,workspace_slots:0},
        ResourceDemand {group_id:"state".into(),resident_slots:1,workspace_slots:2}]}
    fn intent()->PageAllocationIntent {PageAllocationIntent {read_page_ids:vec![],cow_source_page_id:None,private_pages:3,cow_valid_bytes:None}}
    #[test]
    fn cold_groups_keep_workspace_separate_from_token_geometry() {
        let planned=cold_component_intents(&config(),&intent(),&demands()).unwrap();
        assert_eq!(planned.iter().map(|i|i.component_index).collect::<Vec<_>>(),vec![0,1,2]);
        assert_eq!(planned.iter().map(|i|i.intent.private_pages).collect::<Vec<_>>(),vec![3,3,3]);
        let mut changed=demands();changed[1].workspace_slots=1;
        assert_eq!(cold_component_intents(&config(),&intent(),&changed).unwrap()[0].intent.private_pages,2);
    }
    #[test]
    fn demand_rejects_missing_duplicate_unknown_and_overflow_groups() {
        let cfg=config();let mut duplicate=demands();duplicate[1].group_id="full".into();
        let mut unknown=demands();unknown[1].group_id="missing".into();
        let mut overflow=demands();overflow[1].resident_slots=usize::MAX;
        for values in [vec![],duplicate,unknown,overflow] {
            assert!(cold_component_intents(&cfg,&intent(),&values).is_err());
        }
    }
    #[test]
    fn state_resume_requires_checkpoint_not_token_hashes() {
        let mut warm=intent();warm.read_page_ids=vec![19];
        assert!(cold_component_intents(&config(),&warm,&demands()).is_err());
        warm.read_page_ids.clear();warm.cow_source_page_id=Some(19);
        assert!(cold_component_intents(&config(),&warm,&demands()).is_err());
    }
    #[test]
    fn token_group_preserves_resident_geometry_and_adds_private_workspace() {
        let mut changed=demands();changed[0].resident_slots=2;
        assert!(cold_component_intents(&config(),&intent(),&changed).is_err());
        changed[0].resident_slots=3;changed[0].workspace_slots=2;
        let result=cold_component_intents(&config(),&intent(),&changed).unwrap();
        assert_eq!(result.iter().map(|row|row.intent.private_pages).collect::<Vec<_>>(),vec![3,5,5]);
        let mut aligned=config();aligned.independent_groups=false;
        aligned.resource_groups.retain(|g|g.kind==super::super::sequence::ResourceGroupKind::TokenPages);
        assert_eq!(aligned_workspace_slots(&aligned,3,&changed[..1]).unwrap(),2);
        assert!(aligned_workspace_slots(&aligned,2,&changed[..1]).is_err());
        assert!(aligned_workspace_slots(&aligned,3,&changed).is_err());
    }
}

// Identity projection only; daemon state remains the physical authority.
fn forward_producer_identity(caps:&[Value])->Result<(crate::lifecycle::OwnerToken,u64,u64)> {
    let cap=caps.first().filter(|_|caps.len()<=crate::types::MAX_MODEL_COMPONENTS)
        .ok_or_else(||DataFlowError::Invalid("producer participant bounds".into()))?;
    let owner:crate::lifecycle::OwnerToken=serde_json::from_value(cap["owner"].clone())?;
    let request=cap["request"].as_u64().filter(|id|*id>0)
        .ok_or_else(||DataFlowError::Invalid("producer request absent".into()))?;
    let operation=cap["operation"].as_u64().filter(|id|*id>0)
        .ok_or_else(||DataFlowError::Invalid("producer operation absent".into()))?;
    if owner.epoch==0 || owner.id==0 {return Err(DataFlowError::Invalid("producer owner absent".into()));}
    let mut participants=std::collections::BTreeSet::new();
    for cap in caps {
        let participant:RankComponent=serde_json::from_value(cap["participant"].clone())?;
        if serde_json::from_value::<crate::lifecycle::OwnerToken>(cap["owner"].clone())?!=owner
            || cap["request"].as_u64()!=Some(request) || cap["operation"].as_u64()!=Some(operation)
            || cap["pool"].as_str().filter(|pool|!pool.is_empty()).is_none()
            || !participants.insert(participant) {
            return Err(DataFlowError::Invalid("producer drain requires one original scope and distinct participants".into()));
        }
    }
    Ok((owner,request,operation))
}
/// Join and retire an existing original producer. Cancelled completion is a
/// physical terminal state, not a successful publication or an absent job.
pub async fn drain_forward_producer_async(client:&RpcClient,caps:&[Value],cancel:bool)->Result<()> {
    drain_forward_receipt(client,caps,cancel,None).await
}

pub(crate) async fn drain_forward_receipt(client:&RpcClient,caps:&[Value],cancel:bool,
    planned:Option<&super::publication::PublicationPlan>)->Result<()> {
    // Validate the complete supplied projection before cancellation can affect
    // any original scope. A first-row shortcut would hide a foreign producer.
    let (owner,request,operation)=forward_producer_identity(caps)?;
    if cancel {client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request","owner":owner,"request":request}})).await?;}
    loop {
        match client.call_async(json!({"method":"transfer","request":{"operation":"retire_native_operations","owner":owner,"request":request,"operations":[operation]}})).await {
            Ok(_)=>return Ok(()),
            Err(original @ DataFlowError::NotFound(_)) if cancel && planned.is_some()=>{
                // The cancel RPC above closed admission. Replaying this exact plan
                // distinguishes a never-admitted child from a lost receipt. Any
                // other result still requires the original physical evidence.
                let plan=planned.expect("checked planned child");
                if plan.owner!=owner || plan.request!=request || plan.producer_operation!=operation {
                    return Err(DataFlowError::Invalid("cancelled publication identity mismatch".into()));
                }
                return match plan.submit(client).await {
                    Err(DataFlowError::Cancelled)=>Ok(()),
                    Err(failure)=>Err(failure),
                    Ok(())=>Err(original),
                };
            },
            Err(DataFlowError::Busy(_))=>{},Err(error)=>return Err(error),
        }
        let status=client.observe_operations_async(owner,request,&[operation]).await?;
        for row in status["operations"].as_array().into_iter().flatten() {
            match row["status"]["state"].as_str() {
                Some("cancelled") if cancel=>return Ok(()),
                Some("failed") if row["status"].get("quarantined")==Some(&Value::Bool(false))=>{
                    return Err(DataFlowError::OperationFailed(format!("producer drain failed: {}",row["status"])));
                }
                Some("failed"|"quarantined"|"expired")=>return Err(DataFlowError::Quarantined(format!("producer drain failed: {}",row["status"]))),
                _=>{},
            }
        }
    }
}

impl KvLease {
    pub async fn land_into_async(&self,producer:&KvProducer,inputs:Vec<super::landing::LandingInput>,serving_request:u64,epoch:u64)->Result<Value> {
        self.check()?;
        if !self.same_allocation(&producer.lease) {return Err(DataFlowError::Invalid("landing producer belongs to another allocation".into()));}
        let copies=super::landing::project(inputs,&self.components,&self.config.resource,&self.receipt,&producer.components)?;
        let operation=self.next_operation()?;
        super::landing::submit(&self.client,self.owner,self.request,operation,self.operation,producer.operation,copies,serving_request,epoch).await
    }
}

impl KvProducer {
    pub async fn cancel_and_drain(&self)->Result<()> {
        drain_forward_receipt(&self.lease.client,&self.capabilities,true,self.publication_plan.as_ref()).await
    }

    /// Positions refer to the original prefix read inventory, never arena slots.
    pub async fn prepare_retained_source_async(&self,positions:Vec<usize>,serving_request:u64,epoch:u64,
        allow_device:bool)->Result<Arc<super::frozen_source::FrozenSource>> {
        self.lease.check()?;
        if positions.is_empty() || positions.len()>crate::global_param::limits::MAX_SEQUENCE_PAGES
            || positions.iter().collect::<std::collections::BTreeSet<_>>().len()!=positions.len() {
            return Err(DataFlowError::Invalid("retained prefix positions bounds/duplicates".into()));
        }
        let assignments=self.lease.assignments()?;
        let mut batches=Vec::new();
        for branch in &self.components {
            let component=&self.lease.components[*branch];
            let reads=assignments[*branch]["read_slots"].as_array()
                .ok_or_else(||DataFlowError::Invalid("original prefix read slots absent".into()))?;
            if positions.iter().any(|index|*index>=reads.len()) {
                return Err(DataFlowError::Invalid("retained prefix position outside original reader".into()));
            }
            for chunk in positions.chunks(256) {
                batches.push(chunk.iter().map(|index|json!({"participant":component.rank,"branch":branch,"index":index,
                    "binding":{"resource":component.resource.as_deref().unwrap_or(&self.lease.config.resource),
                        "component":component.component}})).collect());
            }
        }
        super::frozen_source::prepare_retained(self.lease.client.clone(),self.lease.owner,self.lease.request,
            self.lease.operation,||self.lease.next_operation(),batches,serving_request,epoch,allow_device).await
    }
    pub async fn prepare_frozen_source_async(&self,serving_request:u64,epoch:u64,allow_device:bool)->Result<Arc<super::frozen_source::FrozenSource>> {
        self.prepare_frozen_source_completion_async(serving_request,epoch,allow_device).await.map_err(|failure|failure.error)
    }
    pub async fn prepare_frozen_source_completion_async(&self,serving_request:u64,epoch:u64,allow_device:bool)->std::result::Result<Arc<super::frozen_source::FrozenSource>,super::frozen_source::PreparationFailure> {
        self.lease.check()?;
        super::frozen_source::prepare(self.lease.client.clone(),self.lease.owner,self.lease.request,self.operation,
            ||self.lease.next_operation(),&self.lease.components,&self.lease.config.resource,&self.components,
            serving_request,epoch,allow_device).await
    }
}
impl KvLease {
    pub async fn land_frozen_into_async(&self,producer:&KvProducer,inputs:super::landing::FrozenLandingInput,serving_request:u64,epoch:u64)->Result<Value> {
        self.check()?;
        if !self.same_allocation(&producer.lease) {return Err(DataFlowError::Invalid("landing producer belongs to another allocation".into()));}
        let copies=super::landing::project_frozen(inputs,&self.components,&self.config.resource,&self.receipt,&producer.components)?;
        let operation=self.next_operation()?;
        super::landing::submit_frozen(&self.client,self.owner,self.request,operation,self.operation,producer.operation,copies,serving_request,epoch).await
    }
}

#[cfg(test)]
mod delegated_operation_tests {
    use super::*;
    #[test]
    fn request_and_bounded_authority_cover_complete_resource_domains() {
        let mut config:NativeKvConfig=serde_json::from_value(json!({
            "resource":"kv","component":"layers","pool":null,"rank":null,
            "components":[]
        })).unwrap();
        for anchor in 0..4 {
            assert_eq!(ForwardPurpose::Request.component_group(&config,anchor,4).unwrap(),vec![0,1,2,3]);
            assert_eq!(ForwardPurpose::Bounded.component_group(&config,anchor,4).unwrap(),
                vec![0,1,2,3]);
        }
        config.resource_groups=serde_json::from_value(json!([
            {"group_id":"tokens","kind":"token_pages","components":[0,1]},
            {"group_id":"state","kind":"state_slots","components":[2,3]}
        ])).unwrap();
        assert_eq!(ForwardPurpose::Request.component_group(&config,0,4).unwrap(),vec![0,1]);
        assert_eq!(ForwardPurpose::Request.component_group(&config,3,4).unwrap(),vec![2,3]);
        assert!(ForwardPurpose::Request.component_group(&config,4,4).is_err());
    }
    #[test]
    fn workers_and_coordinators_have_disjoint_original_operation_ranges() {
        // Unequal stage sizes and non-contiguous ranks are deliberate.
        let groups=vec![vec![7,3],vec![11]];
        let mut all=std::collections::BTreeSet::new();
        for (stage,ranks) in groups.iter().enumerate() {
            for rank in std::iter::once(None).chain(ranks.iter().copied().map(Some)) {
                let (first,count)=split_forward_operation_range(101,50,&groups,stage,rank).unwrap();
                assert!(count>0);
                for operation in first..first+count {assert!(all.insert(operation));}
            }
        }
        assert_eq!(all,(101..151).collect());
        assert!(split_forward_operation_range(101,50,&groups,0,Some(11)).is_err());
        assert!(split_forward_operation_range(101,50,&groups,2,None).is_err());
        assert!(split_forward_operation_range(101,2,&groups,0,Some(3)).is_err());
        assert!(split_forward_operation_range(u64::MAX-4,50,&groups,1,None).is_err());
    }
}

#[cfg(test)]
mod producer_drain_identity_tests {
    use super::*;
    #[test]
    fn drain_identity_validates_all_capabilities_before_scope_mutation() {
        let one=json!({"owner":{"epoch":7,"id":11},"request":13,"operation":17,
            "participant":{"rank":0,"component":0},"pool":"one"});
        let mut two=one.clone();two["participant"]["rank"]=json!(1);two["pool"]=json!("two");
        assert_eq!(forward_producer_identity(&[one.clone(),two.clone()]).unwrap().2,17);
        assert!(forward_producer_identity(&[]).is_err());
        assert!(forward_producer_identity(&[one.clone(),one.clone()]).is_err());
        for field in ["owner","request","operation","pool"] {
            let mut foreign=two.clone();
            foreign[field]=match field {"owner"=>json!({"epoch":8,"id":11}),"pool"=>json!(""),_=>json!(99)};
            assert!(forward_producer_identity(&[one.clone(),foreign]).is_err(),"{field}");
        }
    }
}

#[cfg(test)]
#[path="kv_sequence_forward_metadata_tests.rs"]
mod forward_metadata_tests;

impl KvLease {
    /// Submit content identities against the original MM context. MM selects
    /// registered producers; no producer tickets travel through model output.
    pub async fn publish_token_context_async(self:&Arc<Self>,
        context:crate::global_param::transfers::PublicationContextLane,
        slots:Vec<u32>,page_ids:Vec<u64>,actual_start:usize,actual_end:usize)->Result<KvPublication> {
        self.publish_token_context_scoped_async(context,slots,page_ids,actual_start,actual_end,Vec::new()).await
    }
    pub async fn publish_token_context_scoped_async(self:&Arc<Self>,
        context:crate::global_param::transfers::PublicationContextLane,
        slots:Vec<u32>,page_ids:Vec<u64>,actual_start:usize,actual_end:usize,local_only_pages:Vec<u64>)->Result<KvPublication> {
        self.check()?;
        if context.owner!=self.owner || context.request!=self.request {
            return Err(DataFlowError::Invalid("publication context belongs to another KV allocation request".into()));
        }
        self.config.writer_groups()?;
        let selected=self.canonical_token_components()?.map(|indices|indices.iter().map(|i|*i as usize).collect::<Vec<_>>())
            .unwrap_or_else(||(0..self.components.len()).collect());
        if actual_start>=actual_end {return Err(DataFlowError::Invalid("context publication actual range".into()));}
        let group=self.next_operation()?;
        let striped = self.config.has_striped_token_components()
            && selected.iter().any(|&idx| !self.components[idx].effective_page_stripe().is_full());
        let request_body = if striped {
            let (selections, pages) = context_striped_token_pages(
                &self.config, &self.components, &self.receipt, &selected,
                &slots, &page_ids, &self.config.resource)?;
            json!({
                "operation":"submit_context_publication","owner":context.owner,"request":context.request,
                "context":context.context,"lane":context.lane,"allocation_operation":self.operation,
                "group_operation":group,"selections":selections,"pages":pages,"freeze":false,"local_only_pages":local_only_pages,"actual_start":actual_start,"actual_end":actual_end
            })
        } else {
            let (selections,page_set)=context_token_page_set(&self.components,&self.assignments()?,&selected,
                &slots,&page_ids,&self.config.resource)?;
            json!({
                "operation":"submit_context_publication","owner":context.owner,"request":context.request,
                "context":context.context,"lane":context.lane,"allocation_operation":self.operation,
                "group_operation":group,"selections":selections,"page_set":page_set,"freeze":false,"local_only_pages":local_only_pages,"actual_start":actual_start,"actual_end":actual_end
            })
        };
        let response=self.client.call_async(json!({"method":"transfer","request":request_body})).await?;
        let reports=response["operations"].as_array().ok_or_else(||DataFlowError::Invalid("context publication reports absent".into()))?;
        let mut operations=Vec::new();let mut seen=std::collections::BTreeSet::new();
        for report in reports {
            let operation=report["operation"].as_u64().filter(|id|*id>0)
                .ok_or_else(||DataFlowError::Invalid("context publication operation absent".into()))?;
            if !seen.insert(operation) {return Err(DataFlowError::Invalid("duplicate context publication operation".into()));}
            if operation!=group {operations.push(operation);}
        }
        if !seen.contains(&group) || operations.is_empty() {
            return Err(DataFlowError::Invalid("context publication group or producer absent".into()));
        }
        Ok(KvPublication {operations,batch:Some(group)})
    }
}

#[cfg(test)]
pub(super) fn context_token_geometry(components:&[NativeKvComponent],assignments:&[&Value],selected:&[usize],
    slots:&[u32],page_ids:&[u64],resource:&str)
    ->Result<(Vec<crate::global_param::request_refs::RankSelection>,Vec<Value>)> {
    let assignments:Vec<Option<&Value>>=assignments.iter().copied().map(Some).collect();
    context_token_geometry_optional(components,&assignments,selected,slots,page_ids,resource)
}
fn context_token_page_set(components:&[NativeKvComponent],assignments:&[&Value],selected:&[usize],
    slots:&[u32],page_ids:&[u64],resource:&str)
    ->Result<(Vec<crate::global_param::request_refs::RankSelection>,crate::service::transfers::ProducerPageSet)> {
    let anchor=*selected.first().ok_or_else(||DataFlowError::Invalid("token publication group empty".into()))?;
    if components.len()!=assignments.len() || selected.iter().any(|i|*i>=components.len())
        || selected.iter().collect::<std::collections::HashSet<_,ahash::RandomState>>().len()!=selected.len()
        || slots.is_empty() || slots.len()>crate::global_param::limits::MAX_SEQUENCE_PAGES || slots.len()!=page_ids.len()
        || !super::sequence_producer::all_unique_u32(slots) {
        return Err(DataFlowError::Invalid("context publication component or page geometry".into()));
    }
    let anchor_assignment=assignments[anchor];
    let indices=crate::global_param::allocation_plan::PageSlotAssignment::writable_indices(anchor_assignment,slots)?;
    if indices.windows(2).any(|pair|pair[0]>=pair[1]) {
        return Err(DataFlowError::Invalid("context publication slot order".into()));
    }
    let anchor_writable_len=KvLease::writable(anchor_assignment)?.len();
    let max_index=indices.last().copied().unwrap_or(0);
    let mut selections=Vec::with_capacity(selected.len());
    let mut targets=Vec::with_capacity(selected.len());
    for &branch in selected {
        let component=&components[branch];
        let assignment=assignments[branch];
        let writable_len=if std::ptr::eq(assignment,anchor_assignment) {anchor_writable_len} else {KvLease::writable(assignment)?.len()};
        if max_index>=writable_len {
            return Err(DataFlowError::Invalid("context publication component lacks slot position".into()));
        }
        selections.push(crate::global_param::request_refs::RankSelection {
            participant:component.rank,branch:branch as u64,indices:indices.clone()});
        targets.push(crate::service::transfers::ProducerComponentRef {
            resource:component.resource.as_deref().unwrap_or(resource).to_owned(),
            component:component.component.clone(),
        });
    }
    Ok((selections,crate::service::transfers::ProducerPageSet {components:targets,page_ids:page_ids.to_vec()}))
}
fn context_striped_token_pages(
    config: &NativeKvConfig,
    components: &[NativeKvComponent],
    receipt: &Value,
    selected: &[usize],
    slots: &[u32],
    page_ids: &[u64],
    resource: &str,
) -> Result<(Vec<crate::global_param::request_refs::RankSelection>, Vec<crate::service::transfers::ProducerPage>)> {
    if selected.is_empty()
        || selected.iter().any(|&i| i >= components.len())
        || slots.is_empty()
        || slots.len() > crate::global_param::limits::MAX_SEQUENCE_PAGES
        || slots.len() != page_ids.len()
        || !super::sequence_producer::all_unique_u32(slots)
    {
        return Err(DataFlowError::Invalid("striped context publication geometry".into()));
    }
    let canonical_writable = config.striped_token_assignment(receipt)?.writable_slots();
    let global_pos = slot_position_index(&canonical_writable);
    let mut prev_pos: Option<usize> = None;
    for &slot in slots {
        let pos = global_pos.get(&slot).copied()
            .ok_or_else(|| DataFlowError::Invalid("striped context publication slot not writable".into()))?;
        if prev_pos.is_some_and(|p| p >= pos) {
            return Err(DataFlowError::Invalid("striped context publication slot order".into()));
        }
        prev_pos = Some(pos);
    }
    let opt_assignments = optional_component_assignments(receipt, components.len())?;
    let mut selections = Vec::with_capacity(selected.len());
    let mut pages = Vec::new();
    for &branch in selected {
        let component = &components[branch];
        let Some(assignment) = opt_assignments[branch] else { continue; };
        let writable = KvLease::writable(assignment)?;
        if writable.is_empty() { continue; }
        let stripe = component.effective_page_stripe();
        let mut local_indices = Vec::new();
        let comp_res = component.resource.as_deref().unwrap_or(resource);
        for (&slot, &page_id) in slots.iter().zip(page_ids) {
            if let Some(phys) = stripe.decode_local_slot(slot) {
                let pos = writable.iter().position(|&s| s == phys)
                    .ok_or_else(|| DataFlowError::Invalid("striped context publication slot missing from branch".into()))?;
                local_indices.push(pos);
                pages.push(crate::service::transfers::ProducerPage {
                    resource: comp_res.to_owned(),
                    component: component.component.clone(),
                    page_id,
                });
            }
        }
        if !local_indices.is_empty() {
            selections.push(crate::global_param::request_refs::RankSelection {
                participant: component.rank,
                branch: branch as u64,
                indices: local_indices,
            });
        }
    }
    if selections.is_empty() || pages.is_empty() {
        return Err(DataFlowError::Invalid("striped context publication has no owned slots".into()));
    }
    Ok((selections, pages))
}
#[cfg(test)]
pub(super) fn context_token_geometry_optional(components:&[NativeKvComponent],assignments:&[Option<&Value>],selected:&[usize],
    slots:&[u32],page_ids:&[u64],resource:&str)
    ->Result<(Vec<crate::global_param::request_refs::RankSelection>,Vec<Value>)> {
    let anchor=*selected.first().ok_or_else(||DataFlowError::Invalid("token publication group empty".into()))?;
    if components.len()!=assignments.len() || selected.iter().any(|i|*i>=components.len())
        || selected.iter().collect::<std::collections::BTreeSet<_>>().len()!=selected.len()
        || slots.is_empty() || slots.len()>crate::global_param::limits::MAX_SEQUENCE_PAGES || slots.len()!=page_ids.len()
        || slots.iter().collect::<std::collections::BTreeSet<_>>().len()!=slots.len() {
        return Err(DataFlowError::Invalid("context publication component or page geometry".into()));
    }
    let anchor_assignment=assignments[anchor].ok_or_else(||DataFlowError::Invalid("KV branch absent".into()))?;
    let indices=crate::global_param::allocation_plan::PageSlotAssignment::writable_indices(anchor_assignment,slots)?;
    if indices.windows(2).any(|pair|pair[0]>=pair[1]) {
        return Err(DataFlowError::Invalid("context publication slot order".into()));
    }
    let mut selections=Vec::with_capacity(selected.len());let mut pages=Vec::new();
    for &branch in selected {
        let component=&components[branch];
        let assignment=assignments[branch].ok_or_else(||DataFlowError::Invalid("KV branch absent".into()))?;
        let writable=KvLease::writable(assignment)?;
        if indices.iter().any(|index|*index>=writable.len()) {
            return Err(DataFlowError::Invalid("context publication component lacks slot position".into()));
        }
        selections.push(crate::global_param::request_refs::RankSelection {
            participant:component.rank,branch:branch as u64,indices:indices.clone()});
        for page_id in page_ids {pages.push(json!({"resource":component.resource.as_deref().unwrap_or(resource),
            "component":component.component,"page_id":page_id}));}
    }
    Ok((selections,pages))
}

#[cfg(test)]
mod context_publication_tests {
    use super::*;
    fn component(rank:u32,name:&str)->NativeKvComponent {
        NativeKvComponent {component:name.into(),pool:format!("p{rank}"),
            rank:RankComponent {rank,component:0},resource:None,page_stripe:None}
    }
    #[test]
    fn context_geometry_uses_allocation_positions_across_physical_rank_layouts() {
        let components=vec![component(0,"k"),component(1,"v"),component(0,"state")];
        let a=json!({"read_slots":[1],"cow_slot":2,"private_slots":[3,4]});
        let b=json!({"read_slots":[101],"cow_slot":102,"private_slots":[103,104]});
        let state=json!({"read_slots":[],"cow_slot":null,"private_slots":[55]});
        let (selections,pages)=context_token_geometry(&components,&[&a,&b,&state],&[0,1],&[2,4],&[70,90],"base").unwrap();
        assert_eq!(selections.iter().map(|row|(row.branch,row.indices.clone())).collect::<Vec<_>>(),vec![(0,vec![0,2]),(1,vec![0,2])]);
        assert_eq!(pages,vec![json!({"resource":"base","component":"k","page_id":70}),json!({"resource":"base","component":"k","page_id":90}),
            json!({"resource":"base","component":"v","page_id":70}),json!({"resource":"base","component":"v","page_id":90})]);
    }
    #[test]
    fn context_geometry_rejects_missing_position_duplicate_read_slot_and_order() {
        let components=vec![component(0,"k"),component(1,"v")];
        let a=json!({"read_slots":[1],"cow_slot":2,"private_slots":[3]});
        let b=json!({"read_slots":[],"cow_slot":null,"private_slots":[12]});
        for slots in [vec![1],vec![3],vec![2,2],vec![3,2]] {
            assert!(context_token_geometry(&components,&[&a,&b],&[0,1],&slots,&vec![70;slots.len()],"base").is_err());
        }
        assert!(context_token_geometry(&components,&[&a,&a],&[0,0],&[2],&[70],"base").is_err());
        assert!(context_token_geometry(&components,&[&a,&a],&[0,1],&[2],&[],"base").is_err());
    }
}

#[cfg(test)]
mod sibling_drain_tests {
    use super::*;
    #[test]
    fn same_chunk_failure_waits_for_pending_sibling_and_keeps_unknown() {
        let rows=vec![json!({"operation":1,"status":{"state":"failed","quarantined":false}}),
            json!({"operation":2,"status":{"state":"running"}})];
        assert!(parse_many_mode(&[1,2],&rows,true).unwrap().is_pending());
        assert!(matches!(parse_many(&[1,2],&rows),Err(DataFlowError::OperationFailed(_))));
        for first in ["cancelled","quarantined"] {
            let rows=vec![json!({"operation":1,"status":{"state":first}}),
                json!({"operation":2,"status":{"state":"failed","quarantined":false}})];
            let result=parse_many_mode(&[1,2],&rows,true);
            if first=="quarantined" {assert!(matches!(result,Err(DataFlowError::Quarantined(_))));}
            else {assert!(matches!(result,Err(DataFlowError::OperationFailed(_))));}
        }
    }
    #[test]
    fn failed_batch_cannot_drop_a_real_pending_sibling_future() {
        use std::{future::Future,task::Poll};
        omni_native_runtime::task::block_on(async {
            let (complete,pending)=omni_native_runtime::promise::promise();
            let waits:Vec<std::pin::Pin<Box<dyn Future<Output=Result<Vec<Value>>>>>> = vec![
                Box::pin(async {Err(DataFlowError::OperationFailed("first IO".into()))}),
                Box::pin(async {pending.await.unwrap()})];
            let mut drain=Box::pin(settle_kv_batches(waits,2));
            std::future::poll_fn(|cx| {assert!(drain.as_mut().poll(cx).is_pending());Poll::Ready(())}).await;
            complete.resolve(Err(DataFlowError::Quarantined("later unknown fence".into())));
            assert!(matches!(drain.await,Err(DataFlowError::Quarantined(_))));
        });
    }
}

#[cfg(test)]
mod preparation_context_purpose_tests {
    use super::*;
    #[test]
    fn automatic_context_affiliation_is_only_for_bounded_physical_child() {
        for (purpose,operation,affiliated) in [
            (ForwardPurpose::Bounded,"submit_native_producer",true),
            (ForwardPurpose::Request,"submit_request_writer_v2",false),
            (ForwardPurpose::Publication(7),"submit_publication_fence_v1",false),
            (ForwardPurpose::Activation {parent:7,serving_request:8,epoch:9},"submit_publication_fence_v1",false),
        ] {
            let mut body=json!({"operation":"submit_native_producer","pages":[],"ranks":[{"participant":{"rank":0,"component":0}}]});
            purpose.configure(&mut body);
            assert_eq!(body["operation"],operation);
            assert_eq!(purpose.has_bounded_completion(),affiliated);
            assert!(body.get("publication_context").is_none());
            if matches!(purpose,ForwardPurpose::Request) {assert!(body.get("parent_operation").is_none());}
            if matches!(purpose,ForwardPurpose::Activation {..}) {assert_eq!(body["joined_completion"],true);}
        }
    }
}

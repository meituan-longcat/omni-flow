//! One request's submission boundary. This owns a reference to the MM context,
//! not completion evidence. It is retained by the original provider request.
use super::{RpcClient,resource_prepare::{PrepareRequest,PreparedResources},publication_context::NativePublicationContext};
use crate::{DataFlowError,Result,global_param::transfers::{PublicationRange,PublicationContextRef,PublicationAllocation,PublicationAllocationExpectation}};
use crate::service::{models::NativeKvConfig,resource_prepare::ResourcePublicationContext};
use std::sync::Arc;

pub struct NativePublicationOwner {
    client:std::sync::Weak<RpcClient>,request:u64,
    kv:Vec<NativeKvConfig>,
    submissions:Arc<omni_native_runtime::io::AsyncRwLock<()>>,
    state:omni_native_runtime::io::StateMutex<State>,
}
#[derive(Clone)]
struct ContextProjection {reference:PublicationContextRef,declaration:crate::global_param::transfers::PublicationContextDeclaration}
#[derive(Default)]
struct State {
    context:Option<ContextProjection>,
    // Independent business geometry declared before forward admission. Never
    // populated by the set of successfully observed publication receipts.
    expected:Vec<PublicationRange>,
    expected_allocations:Vec<PublicationAllocationExpectation>,
    closed:bool,
    ambiguous_prepare:bool,
}
fn invalid(message:&str)->DataFlowError {DataFlowError::Invalid(message.into())}
impl NativePublicationOwner {
    pub fn new(client:Arc<RpcClient>,request:u64,kv:Vec<NativeKvConfig>)->Result<Arc<Self>> {
        if request==0 || kv.is_empty() {return Err(invalid("publication owner requires original request and registered roster"));}
        Ok(Arc::new(Self {client:Arc::downgrade(&client),request,kv,submissions:Arc::new(omni_native_runtime::io::AsyncRwLock::new(())),state:omni_native_runtime::io::StateMutex::new(State::default())}))
    }
    pub fn request(&self)->u64 {self.request}
    pub fn uses_client(&self,client:&Arc<RpcClient>)->bool {self.client.ptr_eq(&Arc::downgrade(client))}
    pub async fn context(&self)->Result<Option<NativePublicationContext>> {
        self.state.lock_async().await.context.as_ref().map(|context|self.project(context)).transpose()
    }
    fn project(&self,context:&ContextProjection)->Result<NativePublicationContext> {
        NativePublicationContext::adopt(self.client()?,context.reference,context.declaration.clone())
    }
    fn client(&self)->Result<Arc<RpcClient>> {self.client.upgrade().ok_or_else(||invalid("original publication client retired"))}
    pub(super) fn validate_roster(&self,kv:&[NativeKvConfig])->Result<()> {
        if serde_json::to_value(&self.kv)?!=serde_json::to_value(kv)? {
            return Err(invalid("publication request registered roster changed"));
        }
        Ok(())
    }
    pub async fn prepare_async(self:&Arc<Self>,prepare:PrepareRequest)->Result<PreparedResources> {
        self.prepare_owned_async(prepare,None,None).await
    }
pub async fn prepare_checkpoint_async(self:&Arc<Self>,prepare:PrepareRequest,
    checkpoint:crate::service::resource_prepare::ResourceCheckpointPreparation)->Result<PreparedResources> {
    self.prepare_owned_async(prepare,None,Some(checkpoint)).await
}
pub(super) async fn prepare_input_async(&self,prepare:PrepareRequest,reserved:Option<(u64,u64,u64)>)->Result<PreparedResources> {
    self.prepare_owned_async(prepare,reserved,None).await
}

async fn prepare_owned_async(&self,mut prepare:PrepareRequest,reserved:Option<(u64,u64,u64)>,
    checkpoint:Option<crate::service::resource_prepare::ResourceCheckpointPreparation>)->Result<PreparedResources> {

        // Holding this native per-request gate makes final closure race-free
        // with accepted preparation. No process/global lock spans capacity IO.
        let client=self.client()?;
        let mut state=self.state.lock_async().await;
        if state.closed || state.ambiguous_prepare {return Err(invalid("publication request submissions are closed or preparation requires original-request cleanup"));}
        if prepare.publication_context.is_some() {return Err(invalid("publication request owns its original context declaration"));}
        prepare.publication_context=Some(match &state.context {
            Some(context)=>ResourcePublicationContext::Join {lane:self.project(context)?.lane(0)?},
            None=>{
                let reuse_prepare_kv=self.kv.len()==1 && prepare.kv.as_ref()==Some(&self.kv[0]);
                ResourcePublicationContext::CreateDeclared {
                    operation:client.next_operation_id(self.request)?,
                    kv:if reuse_prepare_kv {Vec::new()} else {self.kv.clone()},
                    worker_ranks:Vec::new(),
                    use_prepare_kv:reuse_prepare_kv,
                }
            },
        });
        state.ambiguous_prepare=true;
let prepared=if let Some(checkpoint)=checkpoint {
    super::resource_prepare::prepare_checkpoint_async(client.clone(),self.request,prepare,checkpoint).await?
} else if reserved.is_some() {
    super::resource_prepare::prepare_input_async(client.clone(),self.request,prepare,reserved).await?
} else {
    super::resource_prepare::prepare_async(client.clone(),self.request,prepare).await?
};
        let context=prepared.publication_context.clone().ok_or_else(||invalid("preparation omitted original publication context"))?;
        let reference=context.reference();
        if reference.request!=self.request || reference.owner!=client.owner()?
            || state.context.as_ref().is_some_and(|previous|previous.reference!=reference) {
            return Err(invalid("preparation returned a different original publication owner"));
        }
if state.context.is_none() {
    // The fixed startup roster is an independent expectation, including
    // aliases which remain unused or receive only scratch allocations.
    let controller=context.declaration().lanes.iter().find(|lane|lane.lane==0)
        .ok_or_else(||invalid("publication controller lane absent"))?;
    state.expected=controller.domains.iter().cloned().map(|domain|
        PublicationRange {domain,start:0,end:0}).collect();
}
state.context=Some(ContextProjection {reference,declaration:context.declaration().clone()});state.ambiguous_prepare=false;
        Ok(prepared)
    }
    pub async fn declare_expected(&self,reference:PublicationContextRef,ranges:Vec<PublicationRange>)->Result<()> {
        self.declare_expected_inner(reference,ranges,None).await
    }
    /// Independent content intent on the original allocation, recorded before
    /// forward. Distinct branches must not satisfy each other's obligations.
    pub async fn declare_allocation_expected(&self,reference:PublicationContextRef,allocation:PublicationAllocation,
        ranges:Vec<PublicationRange>)->Result<()> {
        if allocation.request!=self.request || allocation.operation==0 || ranges.is_empty() {
            return Err(invalid("publication expectation has no original allocation"));
        }
        self.declare_expected_inner(reference,ranges,Some(allocation)).await
    }
    async fn declare_expected_inner(&self,reference:PublicationContextRef,ranges:Vec<PublicationRange>,
        allocation:Option<PublicationAllocation>)->Result<()> {
        let mut state=self.state.lock_async().await;
        if state.closed {return Err(invalid("publication expectation declared after submission closure"));}
        let context=state.context.as_ref().ok_or_else(||invalid("publication expectation has no prepared context"))?;
        if context.reference!=reference {return Err(invalid("publication expectation belongs to another original context"));}
        let domains=context.declaration.lanes.iter().find(|lane|lane.lane==0)
            .ok_or_else(||invalid("publication controller lane absent"))?;
        if ranges.iter().any(|range|range.start>=range.end || !domains.domains.contains(&range.domain)) {
            return Err(invalid("publication expectation differs from canonical MM domain"));
        }
if let Some(allocation)=allocation {
    if let Some(original)=state.expected_allocations.iter_mut().find(|entry|entry.allocation==allocation) {
        original.ranges.extend(ranges.iter().cloned());
        merge_expected_ranges(&mut original.ranges);
    } else {
        let mut ranges=ranges.clone();merge_expected_ranges(&mut ranges);
        state.expected_allocations.push(PublicationAllocationExpectation {allocation,ranges});
        state.expected_allocations.sort_by_key(|entry|entry.allocation);
    }
}
// Replace a domain's initial empty expectation, never extend a real
// prefix back to zero merely because its alias was registered early.
state.expected.retain(|previous|previous.start!=previous.end ||
    !ranges.iter().any(|range|range.domain==previous.domain));
state.expected.extend(ranges);
merge_expected_ranges(&mut state.expected);
        Ok(())
    }
/// Accepted preparation retains this original-request boundary through
/// matching, native allocation and registration. It holds no state/IO lock.
pub async fn enter_submission_async(&self)->Result<tokio::sync::OwnedRwLockReadGuard<()>> {
    let guard=self.submissions.clone().read_owned().await;
    if self.state.lock_async().await.closed {return Err(invalid("publication request submissions are closed"));}
    Ok(guard)
}
pub async fn close_submissions_async(&self) {
    let _accepted=self.submissions.write().await;
    self.state.lock_async().await.closed=true;
}

    pub async fn finish_async(&self,failed:bool,cancelled:bool)->Result<()> {
        self.close_submissions_async().await;
        let mut state=self.state.lock_async().await;
        state.closed=true;
        let Some(context)=state.context.clone() else {
            if state.ambiguous_prepare {return Err(DataFlowError::Quarantined("preparation outcome requires original request drain".into()));}
            if state.expected.is_empty() {return Ok(());}
            return Err(invalid("publication expectations have no original context"));
        };
        let expected=state.expected.clone();
        // Keep submission closure even when observation fails or is cancelled.
        // MM retains all accepted work and is the sole physical drain authority.
        self.project(&context)?.finish_with_allocation_expectations_async(expected,state.expected_allocations.clone(),failed || state.ambiguous_prepare,cancelled).await?;
        Ok(())
    }
}

pub(super) async fn prepare_input_async(owner:Option<&Arc<NativePublicationOwner>>,client:Arc<RpcClient>,request:u64,
    prepare:PrepareRequest,reserved:Option<(u64,u64,u64)>)->Result<PreparedResources> {
    match owner {
        Some(owner)=>{
            if owner.request()!=request || !owner.uses_client(&client) {return Err(invalid("publication owner differs from original prepare request"));}
let mut prepared=owner.prepare_input_async(prepare,reserved).await?;
if let Some(lease)=&mut prepared.kv {
    Arc::get_mut(lease).ok_or_else(||invalid("prepared publication lease already shared"))?
        .publication_request_owner=Some(Arc::downgrade(owner));
}
Ok(prepared)
        },
        None=>super::resource_prepare::prepare_input_async(client,request,prepare,reserved).await,
    }
}

fn merge_expected_ranges(ranges:&mut Vec<PublicationRange>) {
    ranges.sort_by(|a,b|(&a.domain,a.start,a.end).cmp(&(&b.domain,b.start,b.end)));
    let mut merged:Vec<PublicationRange>=Vec::with_capacity(ranges.len());
    for range in ranges.drain(..) {
        if let Some(last)=merged.last_mut() {
            if last.domain==range.domain && range.start<=last.end {last.end=last.end.max(range.end);continue;}
        }
        merged.push(range);
    }
    *ranges=merged;
}

//! Opaque handle to one original request-owned persistent preload operation.
use super::RpcClient;
use crate::{global_param::transfers::PreloadTarget,types::{DataFlowError,Result},lifecycle::OwnerToken};
use serde_json::{Value,json};
use std::sync::Arc;
use omni_native_runtime::io::StateMutex;
use std::task::Poll;
use crate::{global_param::transfers::PreloadSourceAssignment,service::remote::PreloadAdmission};

/// Project the existing full producer receipt against its original declared
/// participant set. `expected` comes from the writer declaration, never from
/// discovered nonempty pages. This is routing data, not a new capability: the
/// source daemon still authenticates every producer/child before retaining IO.
pub fn produced_source_assignments(owner:OwnerToken,request:u64,operation:u64,
    expected:&[crate::global_param::request_refs::RankComponent],receipt:&Value)
    ->Result<Vec<(crate::global_param::transfers::PreloadProducer,PreloadSourceAssignment)>> {
    use crate::global_param::{request_refs::RankComponent,replicas::{PageIdentity,ReplicaKey},
        transfers::{PreloadProducer,PreloadSourceMember}};
    use std::collections::BTreeSet;
    let declared=expected.iter().copied().collect::<BTreeSet<_>>();
    if owner.epoch==0 || owner.id==0 || request==0 || operation==0 || declared.is_empty()
        || declared.len()!=expected.len() || declared.len()>crate::types::MAX_MODEL_COMPONENTS
        || receipt["state"]!="native_produced" || receipt["cancel_requested"]!=false {
        return Err(DataFlowError::Invalid("preload requires full live producer receipt and declared membership".into()));
    }
    let allocation_operation=receipt["allocation_operation"].as_u64().filter(|id|*id>0)
        .ok_or_else(||DataFlowError::Invalid("preload producer allocation identity absent".into()))?;
    let rows=receipt["pages"].as_array().filter(|rows|rows.len()<=1_048_576)
        .ok_or_else(||DataFlowError::Invalid("preload full producer pages absent or oversized".into()))?;
    let members=receipt["allocation_members"].as_array().filter(|members|members.len()==expected.len())
        .ok_or_else(||DataFlowError::Invalid("preload producer member coverage".into()))?;
    let mut seen=BTreeSet::new();let mut indices=BTreeSet::new();let mut result=Vec::with_capacity(members.len());
    for member in members {
        let participant:RankComponent=serde_json::from_value(member["participant"].clone())?;
        if !declared.contains(&participant) || !seen.insert(participant) {
            return Err(DataFlowError::Invalid("preload producer member coverage".into()));
        }
        let replica:ReplicaKey=serde_json::from_value(member["replica"].clone())?;replica.validate()?;
        let selected=member["page_indices"].as_array().filter(|selected|selected.len()<=rows.len())
            .ok_or_else(||DataFlowError::Invalid("preload member indices".into()))?;
        let mut pages=BTreeSet::new();
        for index in selected {
            let index=index.as_u64().and_then(|index|usize::try_from(index).ok()).filter(|index|*index<rows.len())
                .ok_or_else(||DataFlowError::Invalid("preload member page index".into()))?;
            if !indices.insert(index) {return Err(DataFlowError::Invalid("preload members repeat a producer row".into()));}
            let row=&rows[index];
            let physical:ReplicaKey=serde_json::from_value(row["replica"].clone())?;
            if physical!=replica {return Err(DataFlowError::Invalid("preload member replica differs from producer row".into()));}
            let page:PageIdentity=serde_json::from_value(row["page"].clone())?;page.validate()?;pages.insert(page);
        }
        let source=PreloadSourceMember::from_producer(owner,request,operation,participant,&replica)?;
        let assignment=PreloadSourceAssignment {source,pages:pages.into_iter().collect()};assignment.validate()?;
        result.push((PreloadProducer {request,operation,allocation_operation,group_operation:None,participant},assignment));
    }
    if indices.len()!=rows.len() {return Err(DataFlowError::Invalid("preload members omit produced rows".into()));}
    result.sort_unstable_by_key(|(producer,_)|producer.participant);
    Ok(result)
}

/// An immutable receiver installation addressed by its original operation even
/// if the install Future is cancelled or its acknowledgement is lost. The caller
/// supplies a dedicated admitted native request/child and retains this handle
/// before the first await. Request ownership remains in the native ledger.
pub struct NativePreloadBatch {
    inner:NativePreload,session:String,target:PreloadTarget,members:Vec<PreloadSourceAssignment>,
    child_parent:Option<u64>,submission:PreparedSubmission,
}
impl NativePreloadBatch {
    /// Pure local preparation, with no MM IO or second lifecycle registry.
    pub fn prepare(client:Arc<RpcClient>,request:u64,session:String,target:PreloadTarget,
        mut members:Vec<PreloadSourceAssignment>)->Result<Self> {
        target.validate()?;
        if session.is_empty() || session.len()>256 || members.is_empty() || members.len()>64 {
            return Err(DataFlowError::Invalid("preload batch installation identity or roster".into()));
        }
        let mut participants=std::collections::BTreeSet::new();
        for member in &members {member.validate()?;if !participants.insert(&member.source.participant) {
            return Err(DataFlowError::Invalid("duplicate assigned preload source".into()));
        }}
        // Match the receiver's unordered page membership contract. Validate
        // before sorting so duplicate pages remain errors, never silently lost.
        for member in &mut members {member.pages.sort_unstable();}
        let owner=client.owner()?;let operation=client.next_operation_id(request)?;
        Ok(Self {inner:NativePreload {client,owner,request,operation,closing:StateMutex::new(()),
            closed:parking_lot::Mutex::new(None)},session,target,members,
            child_parent:None,submission:PreparedSubmission::default()})
    }
    /// Use an already admitted dedicated child. Installation may fail before
    /// the operation exists; checked child retirement still seals admission and
    /// joins the original request fence without cancelling its parent/siblings.
    pub fn prepare_child(client:Arc<RpcClient>,parent:u64,request:u64,session:String,target:PreloadTarget,
        members:Vec<PreloadSourceAssignment>)->Result<Self> {
        if parent==0 || parent==request {return Err(DataFlowError::Invalid("preload receiver child identity".into()));}
        let mut receiver=Self::prepare(client,request,session,target,members)?;
        receiver.child_parent=Some(parent);Ok(receiver)
    }
    pub fn admission(&self)->PreloadAdmission {
        PreloadAdmission {owner:self.inner.owner,request:self.inner.request,operation:self.inner.operation}
    }
    /// Replays retain exactly the same operation and manifest; MM enforces the
    /// digest and generation. Never allocate another operation on a lost ACK.
    pub async fn install_async(&self)->Result<PreloadAdmission> {
        self.inner.client.owner()?;
        let _closing=self.inner.closing.lock_async().await;
        self.submission.start()?;
        let expected=self.admission();
        let response=self.inner.client.call_async(json!({"method":"transfer","request":{
            "operation":"install_preload_batch","owner":expected.owner,"request":expected.request,
            "preload_operation":expected.operation,"session":self.session,"target":self.target,"members":self.members}})).await?;
        let receiver:PreloadAdmission=serde_json::from_value(response.get("receiver").cloned().unwrap_or(Value::Null))
            .map_err(|_|DataFlowError::Invalid("preload installation receiver acknowledgement".into()))?;
        if receiver!=expected {return Err(DataFlowError::Stale("preload installation changed original admission".into()));}
        Ok(receiver)
    }
    fn complete_sources(&self,sources:&[NativePreloadBatchSource])->bool {
        let receiver=self.admission();
        let mut seen=std::collections::BTreeSet::new();
        sources.len()==self.members.len() && sources.iter().all(|source|
            source.receiver==receiver && source.session==self.session
                && source.target==self.target && self.members.contains(&source.assignment)
                && seen.insert(&source.assignment.source.participant))
    }
    /// The owner retains receiver and source handles before calling this
    /// future. Install the full receiver manifest before sending any source
    /// command; installation errors use the same physical cleanup as dispatch.
    /// Cancellation of this future still requires close_sources_async from the
    /// owning graph's retained cleanup path.
    pub async fn install_and_submit_sources_async(&self,sources:&[NativePreloadBatchSource])->Result<()> {
        if !self.complete_sources(sources) {
            self.close_sources_async(sources).await?;
            return Err(DataFlowError::Invalid("preload dispatch differs from complete assigned roster".into()));
        }
        if let Err(error)=self.install_async().await {
            self.close_sources_async(sources).await?;
            return Err(error);
        }
        self.submit_sources_async(sources).await
    }
    /// Submit the complete source projection concurrently. A pre-attachment
    /// rejection cannot notify the receiver over its source channel, so the
    /// owner explicitly revokes that batch and drains all attempted sources.
    /// Retain all handles if this Future is cancelled: the owning graph must
    /// still close them through its original physical-drain path.
    pub async fn submit_sources_async(&self,sources:&[NativePreloadBatchSource])->Result<()> {
        if !self.complete_sources(sources) {
            self.close_sources_async(sources).await?;
            return Err(DataFlowError::Invalid("preload dispatch differs from complete assigned roster".into()));
        }
        let limit=std::num::NonZeroUsize::new(sources.len()).unwrap();
        let results=omni_native_runtime::task::collect_bounded((0..sources.len()).map(|index|async move {
            let source=&sources[index];
            match source.submit_async().await {
                Ok(_)=>Ok(()),
                Err(error)=>{
                    self.submission.seal();
                    for source in sources {source.submission.seal();}
                    // Revoke every original child before waiting for sibling
                    // submit acknowledgements. An unattached source cannot be
                    // interrupted merely by closing the receiver's TCP side.
                    self.close_sources_async(sources).await?;
                    Err(error)
                },
            }
        }),limit).await;
        if results.iter().all(Result::is_ok) {return Ok(());}
        // Never stop cleanup at the first failure. Each original source must
        // be observed, and an unknown physical outcome takes precedence over
        // an ordinary admission failure. Handles remain available for retry.
        self.close_sources_async(sources).await?;
        for result in results {result?;}
        unreachable!("a failed submission was retained")
    }
    /// Join receiver and supplied source handles through their original native
    /// fences. Partial preparation is allowed: a missing source has no handle
    /// here and the receiver cancellation revokes its outstanding admission.
    /// Never close a handle belonging to another batch, even on malformed input.
    /// The graph owner must retain these handles until this future completes;
    /// dropping an observer does not establish physical retirement.
    pub async fn close_sources_async(&self,sources:&[NativePreloadBatchSource])->Result<()> {
        let receiver=self.admission();
        let belongs=|source:&NativePreloadBatchSource|
            source.receiver==receiver && source.session==self.session && source.target==self.target
                && self.members.contains(&source.assignment);
        let foreign=sources.iter().any(|source|!belongs(source));
        let owned=sources.iter().filter(|source|belongs(source)).collect::<Vec<_>>();
        self.submission.seal();
        for source in &owned {source.submission.seal();}
        // Poll receiver revocation and source cancellation concurrently. A
        // failed receiver observation must not suppress source drain, nor may
        // one stalled source prevent cancellation from reaching the receiver.
        let results=omni_native_runtime::task::collect_bounded((0..=owned.len()).map(|index| {
            let owned=&owned;
            async move {
                if index==0 {self.close_async().await}
                else {owned[index-1].close_async().await}
            }
        }),std::num::NonZeroUsize::new(owned.len()+1).unwrap()).await;
        let mut failure=None;
        for result in results {
            if let Err(error)=result {
                // Preserve a physically unknown outcome over a routine error.
                if failure.is_none() || matches!(&error,DataFlowError::Quarantined(_)) {failure=Some(error);}
            }
        }
        if let Some(error)=failure {return Err(error);}
        if foreign {return Err(DataFlowError::Invalid("preload cleanup contains a foreign source handle".into()));}
        Ok(())
    }
    pub async fn check_async(&self)->Result<Value> {self.inner.check_async().await}
    /// Observe the whole installed generation, including sources which failed
    /// before TCP attachment. Receiver-only observation cannot see those until
    /// collection timeout. The first observed failure revokes and physically
    /// drains all original handles before returning it to the graph owner.
    pub async fn check_sources_async(&self,sources:&[NativePreloadBatchSource])->Result<Value> {
        if !self.complete_sources(sources) {
            self.close_sources_async(sources).await?;
            return Err(DataFlowError::Invalid("preload observation differs from complete assigned roster".into()));
        }
        let results=omni_native_runtime::task::collect_bounded((0..=sources.len()).map(|index|async move {
            let inner=if index==0 {&self.inner} else {&sources[index-1].inner};
            // A healthy subscription remains live indefinitely. Inspect its
            // current ledger without waiting for terminal IO/closure; only
            // close_async joins the physical completion receipt.
            let result=inner.check_async().await;
            if result.is_err() {self.close_sources_async(sources).await?;}
            result
        }),std::num::NonZeroUsize::new(sources.len()+1).unwrap()).await;
        let mut receiver=None;let mut failure=None;
        for (index,result) in results.into_iter().enumerate() {
            match result {
                Ok(value) if index==0=>receiver=Some(value),
                Ok(_)=>{},
                Err(error)=>if failure.is_none() || matches!(&error,DataFlowError::Quarantined(_)) {failure=Some(error);},
            }
        }
        if let Some(error)=failure {return Err(error);}
        receiver.ok_or_else(||DataFlowError::Invalid("preload receiver observation absent".into()))
    }
    /// Clears collection and joins the original physical fence. A dedicated
    /// child is retired; otherwise only this operation is closed. Neither path
    /// grants write ownership to a new demand or releases parent/sibling scopes.
    pub async fn close_async(&self)->Result<Value> {
        self.inner.client.owner()?;
        self.submission.close_prepared(&self.inner,self.child_parent).await
    }
}

/// Local admission bookkeeping only. Atomic start/seal orders cancellation
/// before waiting on the RPC/drain mutex. MM remains the sole IO authority.
struct PreparedSubmission {
    state:std::sync::atomic::AtomicU8,
    child_release_started:std::sync::atomic::AtomicBool,
    child_release_lock:StateMutex<()>,
}
impl Default for PreparedSubmission {
    fn default()->Self {
        Self {
            state:std::sync::atomic::AtomicU8::new(0),
            child_release_started:std::sync::atomic::AtomicBool::new(false),
            child_release_lock:StateMutex::new(()),
        }
    }
}
impl PreparedSubmission {
    const STARTED:u8=1;
    const SEALED:u8=2;
    fn start(&self)->Result<()> {
        use std::sync::atomic::Ordering::{Acquire,AcqRel};
        self.state.try_update(AcqRel,Acquire,|state|if state&Self::SEALED!=0 {None} else {Some(state|Self::STARTED)})
            .map(|_|()).map_err(|_|DataFlowError::Stale("preload submission revoked".into()))
    }
    fn seal(&self) {self.state.fetch_or(Self::SEALED,std::sync::atomic::Ordering::AcqRel);}
    async fn close_prepared(&self,inner:&NativePreload,parent:Option<u64>)->Result<Value> {
        self.seal();
        // A submission may still hold `closing` while awaiting its data-lane
        // ACK. Revoke the dedicated child on the control lane first, so late
        // admission is rejected by the original MM request scope. The mutex
        // still joins the admitted submission before reporting completion.
        let release=self.release_child(inner,parent).await;
        if parent.is_some() && release.is_err() && !self.child_release_started.load(std::sync::atomic::Ordering::Acquire) {
            return release.map(|_|unreachable!());
        }
        let _closing=inner.closing.lock_async().await;
        let result=self.close_owned(inner,parent).await?;
        release?;
        Ok(result)
    }
    async fn release_child(&self,inner:&NativePreload,parent:Option<u64>)->Result<()> {
        let Some(parent)=parent else {return Ok(())};
        let _guard=self.child_release_lock.lock_async().await;
        if self.child_release_started.load(std::sync::atomic::Ordering::Acquire) {return Ok(());}
        self.child_release_started.store(true,std::sync::atomic::Ordering::Release);
        let outcome=inner.client.call_observed_async(json!({"method":"transfer","request":{
            "operation":"release_request","owner":inner.owner,"request":inner.request,
            "child":{"parent":parent,"operation":inner.operation}}})).await;
        if outcome.result.is_err() && outcome.progress==super::RpcCallProgress::ReplyDecoded {
            self.child_release_started.store(false,std::sync::atomic::Ordering::Release);
        }
        outcome.result.map(|_|())
    }
    // Receiver and source children use the same native family check and real
    // retirement fence, including rejection before operation admission.
    async fn close_owned(&self,inner:&NativePreload,parent:Option<u64>)->Result<Value> {
        if parent.is_none() {return self.close(inner).await;}
        self.seal();
        if let Some(status)=inner.closed.lock().as_ref() {
            return Ok(json!({"released":true,"operation":inner.operation,"status":status}));
        }
        // A missing release ACK does not revoke the original drain obligation.
        // Observe the native retirement ledger before returning that error;
        // cache only confirmed retirement and never replay the mutation.
        inner.client.wait_request_release_async(inner.owner,inner.request).await?;
        let status=json!({"state":"cancelled"});
        *inner.closed.lock()=Some(status.clone());
        Ok(json!({"released":true,"operation":inner.operation,"status":status}))
    }
    // Caller holds inner.closing across submission or physical drain.
    async fn close(&self,inner:&NativePreload)->Result<Value> {
        self.seal();
        if self.state.load(std::sync::atomic::Ordering::Acquire)&Self::STARTED==0 {
            // Only a never-submitted intent has no physical IO to join.
            let status=json!({"state":"cancelled"});
            *inner.closed.lock()=Some(status.clone());
            return Ok(json!({"released":true,"operation":inner.operation,"status":status}));
        }
        inner.close_locked_async().await
    }
}

/// Source-side owned intent for one immutable allocation projection. Retain
/// before awaiting submission so cancellation or a lost ACK drains the original
/// operation rather than creating another source stream.
pub struct NativePreloadBatchSource {
    inner:NativePreload,session:String,target:PreloadTarget,
    receiver:PreloadAdmission,assignment:PreloadSourceAssignment,
    child_parent:Option<u64>,submission:PreparedSubmission,
    producer:Option<crate::global_param::transfers::PreloadProducer>,
}
impl NativePreloadBatchSource {
    pub fn prepare(client:Arc<RpcClient>,request:u64,session:String,target:PreloadTarget,
        receiver:PreloadAdmission,mut assignment:PreloadSourceAssignment)->Result<Self> {
        target.validate()?;assignment.validate()?;
        assignment.pages.sort_unstable();
        if session.is_empty() || session.len()>256 || receiver.owner.epoch==0 || receiver.owner.id==0
            || receiver.request==0 || receiver.operation==0 || assignment.pages.iter().any(|page|
                page.revision.as_ref()!=target.revision || !target.parameters.iter().any(|p|p==page.parameter.as_ref())) {
            return Err(DataFlowError::Invalid("assigned preload source admission or projection".into()));
        }
        let owner=client.owner()?;let operation=client.next_operation_id(request)?;
        Ok(Self {inner:NativePreload {client,owner,request,operation,closing:StateMutex::new(()),
            closed:parking_lot::Mutex::new(None)},session,target,receiver,assignment,
            child_parent:None,submission:PreparedSubmission::default(),producer:None})
    }
    /// Caller admits the whole child family before submission. Close verifies
    /// this child/operation against the MM ledger, then joins request retirement
    /// even if submission was rejected before an operation record existed.
    pub fn prepare_child(client:Arc<RpcClient>,parent:u64,request:u64,session:String,target:PreloadTarget,
        receiver:PreloadAdmission,assignment:PreloadSourceAssignment)->Result<Self> {
        if parent==0 || parent==request {return Err(DataFlowError::Invalid("preload source child identity".into()));}
        let mut source=Self::prepare(client,request,session,target,receiver,assignment)?;
        source.child_parent=Some(parent);Ok(source)
    }
    /// Bind the child to a real completed producer. The daemon resolves this
    /// identity, checks the original allocation/member projection and retains
    /// its actual leases until receiver completion or physical cancellation.
    pub fn prepare_produced_child(client:Arc<RpcClient>,request:u64,session:String,target:PreloadTarget,
        receiver:PreloadAdmission,assignment:PreloadSourceAssignment,
        producer:crate::global_param::transfers::PreloadProducer)->Result<Self> {
        if producer.operation==0 || producer.allocation_operation==0 {
            return Err(DataFlowError::Invalid("preload original producer identity".into()));
        }
        let mut source=Self::prepare_child(client,producer.request,request,session,target,receiver,assignment)?;
        source.producer=Some(producer);Ok(source)
    }
    /// Replays use exactly the original operation and immutable projection.
    pub async fn submit_async(&self)->Result<Value> {
        self.inner.client.owner()?;
        let _closing=self.inner.closing.lock_async().await;
        self.submission.start()?;
        let response=self.inner.client.call_async(json!({"method":"transfer","request":{
            "operation":"submit_preload_batch_source","owner":self.inner.owner,"request":self.inner.request,
            "preload_operation":self.inner.operation,"session":self.session,"target":self.target,
            "receiver":self.receiver,"assignment":self.assignment,"producer":self.producer}})).await?;
        let status=self.inner.status_from(&response)?;
        let _=super::operations::operation_result(&status)?;
        Ok(status)
    }
    pub async fn check_async(&self)->Result<Value> {self.inner.check_async().await}
    /// Joins this operation, or retires its dedicated child, preserving siblings.
    pub async fn close_async(&self)->Result<Value> {
        self.inner.client.owner()?;
        self.submission.close_prepared(&self.inner,self.child_parent).await
    }
}

fn close_result(status:&Value)->Result<Poll<()>> {
    match super::operations::operation_result(status) {
        Ok(Poll::Pending)=>Ok(Poll::Pending),
        Err(DataFlowError::OperationFailed(_)|DataFlowError::Cancelled)=>Ok(Poll::Ready(())),
        // Expired is the scheduler's queue-expiry result, before physical IO.
        Err(DataFlowError::Transfer(_)) if status["state"]=="expired"=>Ok(Poll::Ready(())),
        Err(error)=>Err(error),
        Ok(Poll::Ready(_))=>Err(DataFlowError::Invalid("preload cancellation returned an unexpected state".into())),
    }
}

pub struct NativePreload {
    client:Arc<RpcClient>,owner:OwnerToken,request:u64,operation:u64,
    closing:StateMutex<()>,
    closed:parking_lot::Mutex<Option<Value>>,
}
impl NativePreload {
    pub fn new(client:Arc<RpcClient>,session:String,request:u64,target:PreloadTarget)->Result<Self> {
        omni_native_runtime::task::block_on(Self::new_async(client,session,request,target))
    }
    pub async fn new_async(client:Arc<RpcClient>,session:String,request:u64,target:PreloadTarget)->Result<Self> {
        target.validate()?;
        let owner=client.owner()?;
        let operation=client.next_operation_id(request)?;
        let response=client.call_async(json!({"method":"transfer","request":{"operation":"submit_preload","owner":owner,"request":request,
            "preload_operation":operation,"session":session,"target":target}})).await?;
        let handle=Self {client,owner,request,operation,closing:StateMutex::new(()),closed:parking_lot::Mutex::new(None)};
        let status=handle.status_from(&response)?;
        // This is a persistent subscription. Transport success, another
        // operation's receipt or an unrelated terminal result cannot admit it.
        // Failure/uncertainty stays owned by the original request's cleanup.
        match super::operations::operation_result(&status)? {
            Poll::Pending=>Ok(handle),
            Poll::Ready(_)=>Err(DataFlowError::Invalid("unexpected terminal preload admission receipt".into())),
        }
    }
    fn status_from(&self,response:&Value)->Result<Value> {
        response.get("operations").and_then(Value::as_array)
            .and_then(|rows|rows.iter().find(|row|row.get("operation").and_then(Value::as_u64)==Some(self.operation)))
            .and_then(|row|row.get("status")).cloned()
            .ok_or_else(||DataFlowError::Stale("preload operation disappeared".into()))
    }
    pub fn status(&self)->Result<Value> {
        omni_native_runtime::task::block_on(self.status_async())
    }
    pub async fn status_async(&self)->Result<Value> {
        self.client.owner()?; // Reject fork/closed owner before touching inherited locks.
        if let Some(value)=self.closed.lock().as_ref() {return Ok(value.clone());}
        let response=self.client.call_async(json!({"method":"observe_operations","owner":self.owner,"request":self.request,"operations":[self.operation],"wait_ms":null,"native_completion":false})).await?;
        self.status_from(&response)
    }
    pub fn check(&self)->Result<Value> {
        omni_native_runtime::task::block_on(self.check_async())
    }
    pub async fn check_async(&self)->Result<Value> {
        let status=self.status_async().await?;
        if status["state"]=="expired" {return Err(DataFlowError::Cancelled);}
        let _=super::operations::operation_result(&status)?;
        Ok(status)
    }
    pub fn close(&self)->Result<Value> {
        omni_native_runtime::task::block_on(self.close_async())
    }
    pub async fn close_async(&self)->Result<Value> {
        self.client.owner()?;
        let _closing=self.closing.lock_async().await;
        self.close_locked_async().await
    }
    // Caller holds closing across the full physical drain.
    async fn close_locked_async(&self)->Result<Value> {
        if let Some(status)=self.closed.lock().as_ref() {
            return Ok(json!({"released":true,"operation":self.operation,"status":status}));
        }
        // Speculation failures remain observable via check. Closing must join
        // the cancelled operation's real terminal ledger, not a signal ACK.
        let cancellation=self.client.call_async(json!({"method":"transfer","request":{"operation":"cancel_preload","owner":self.owner,"request":self.request,"preload_operation":self.operation}})).await;
        loop {
            let response=self.client.observe_operations_async(self.owner,self.request,&[self.operation]).await?;
            let status=self.status_from(&response)?;
            match close_result(&status)? {
                Poll::Ready(())=> {
                    *self.closed.lock()=Some(status.clone());
                    // A lost signal acknowledgement must not skip the native
                    // fence. Preserve that error after observing completion;
                    // only the actual terminal receipt can be cached.
                    cancellation?;
                    return Ok(json!({"released":true,"operation":self.operation,"status":status}));
                },
                Poll::Pending=>{},
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::global_param::transfers::TransferStatus;

    #[test]
    fn closing_prepared_batch_before_install_never_contacts_mm_or_allows_late_install() {
        use crate::service::protocol::owner_socket;
        use super::super::RpcLimits;
        use std::{io::{Read,Write},os::unix::net::UnixListener,thread,time::Duration};
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
        // Only the owner channel exists: a never-submitted operation has no IO
        // to drain, and must not require a control/observation endpoint.
        let listener=UnixListener::bind(owner_socket(&socket)).unwrap();
        let server=thread::spawn(move|| {
            let (mut stream,_)=listener.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
        let batch=NativePreloadBatch::prepare(client.clone(),1,"session".into(),PreloadTarget {placement:Default::default(),direction:Default::default(),
            role:"target".into(),endpoint:"127.0.0.1:1234".into(),parameters:vec!["kv".into()],revision:"v1".into()},
            vec![PreloadSourceAssignment {source:crate::global_param::transfers::PreloadSourceMember {
                participant:"source".into(),provider:"127.0.0.1:1235".into(),epoch:1},
                pages:vec![crate::global_param::replicas::PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s1".into(),component:"kv".into(),page_id:0}]}]).unwrap();
        let source=NativePreloadBatchSource::prepare(client.clone(),3,"session".into(),batch.target.clone(),
            batch.admission(),batch.members[0].clone()).unwrap();
        omni_native_runtime::task::block_on(async {
            assert_eq!(source.close_async().await.unwrap()["released"],true);
            assert!(matches!(source.submit_async().await,Err(DataFlowError::Stale(_))));
        });
        let attempted=NativePreloadBatch::prepare(client.clone(),2,"session".into(),batch.target.clone(),batch.members.clone()).unwrap();
        let (first,second,late,install_error,close_error)=omni_native_runtime::task::block_on(async {
            assert!(matches!(batch.submit_sources_async(&[]).await,Err(DataFlowError::Invalid(_))),
                "incomplete source roster must revoke the prepared receiver before dispatch");
            let install_error=attempted.install_async().await;
            let close_error=attempted.close_async().await;
            assert!(matches!(attempted.install_async().await,Err(DataFlowError::Stale(_))),
                "closing intent must seal installation even when MM drain is unavailable");
            (batch.close_async().await,batch.close_async().await,batch.install_async().await,install_error,close_error)
        });
        // Graph integration must use the shared owned native executor.
        // Exercise that boundary as well as direct block_on: borrowing an
        // iterator inside the dispatch Future must not make it non-Send.
        let owned=NativePreloadBatch::prepare(client.clone(),4,"session".into(),batch.target.clone(),batch.members.clone()).unwrap();
        let rejected=omni_native_runtime::task::block_on(omni_native_runtime::io::submit(async move {
            owned.install_and_submit_sources_async(&[]).await
        }).unwrap()).unwrap();
        assert!(matches!(rejected,Err(DataFlowError::Invalid(_))));
        client.close();server.join().unwrap();
        assert!(install_error.is_err());
        assert!(close_error.is_err(),"attempted installation must not bypass uncertain MM state");
        assert!(attempted.inner.closed.lock().is_none(),"no synthetic drain receipt after attempted installation");
        assert_eq!(first.unwrap()["released"],true);
        assert_eq!(second.unwrap()["released"],true);
        assert!(matches!(late,Err(DataFlowError::Stale(_))),"closed prepared handle must not install");
    }

    #[test]
    fn invalid_install_ack_still_cancels_original_operation_and_joins_terminal_receipt() {
        invalid_ack_drains_original(false,false,false);
    }

    #[test]
    fn invalid_source_ack_still_cancels_original_operation_and_joins_terminal_receipt() {
        invalid_ack_drains_original(true,false,false);
    }

    #[test]
    fn cancelled_source_submit_future_retains_original_physical_drain() {
        invalid_ack_drains_original(true,true,false);
    }

    #[test]
    fn cancelled_receiver_install_future_retains_original_physical_drain() {
        invalid_ack_drains_original(false,true,false);
    }

    #[test]
    fn lost_receiver_cancel_ack_still_joins_original_physical_fence() {
        invalid_ack_drains_original(false,false,true);
    }
    #[test]
    fn lost_source_cancel_ack_still_joins_original_physical_fence() {
        invalid_ack_drains_original(true,false,true);
    }

    #[test]
    fn child_close_revokes_a_live_submit_before_joining_its_ack() {
        use crate::service::protocol::{owner_socket,control_socket,observation_socket};
        use super::super::RpcLimits;
        use std::{io::{BufRead,BufReader,Read,Write},os::unix::net::UnixListener,thread,time::Duration};
        use std::sync::atomic::{AtomicBool,Ordering};
        for source_side in [false,true] {
            let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
            let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
            let data=UnixListener::bind(&socket).unwrap();
            let control=UnixListener::bind(control_socket(&socket)).unwrap();
            let observation=UnixListener::bind(observation_socket(&socket)).unwrap();
            let entered=Arc::new(AtomicBool::new(false));let revoked=Arc::new(AtomicBool::new(false));
            let owner_thread=thread::spawn(move|| {
                let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
                assert_eq!(stream.read(&mut [0]).unwrap(),0);
            });
            let (started,cancelled)=(entered.clone(),revoked.clone());
            let data_thread=thread::spawn(move|| {
                let (mut stream,_)=data.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut line=String::new();BufReader::new(stream.try_clone().unwrap()).read_line(&mut line).unwrap();
                let wire:Value=serde_json::from_str(&line).unwrap();
                assert_eq!(wire["request"]["request"],2);
                assert_eq!(wire["request"]["operation"],if source_side {"submit_preload_batch_source"}else{"install_preload_batch"});
                started.store(true,Ordering::Release);
                let deadline=std::time::Instant::now()+Duration::from_secs(5);
                while !cancelled.load(Ordering::Acquire) {
                    assert!(std::time::Instant::now()<deadline,"child release blocked behind live submission");
                    thread::sleep(Duration::from_millis(1));
                }
                // The original submit observer stays alive. Only revocation
                // makes its withheld response available; no Future is dropped.
                writeln!(stream,"{}",json!({"status":"ok","data":{}})).unwrap();
            });
            let control_thread=thread::spawn(move|| {
                let (mut stream,_)=control.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut line=String::new();BufReader::new(stream.try_clone().unwrap()).read_line(&mut line).unwrap();
                let wire:Value=serde_json::from_str(&line).unwrap();
                assert_eq!(wire["request"]["operation"],"release_request");
                assert_eq!(wire["request"]["request"],2);assert_eq!(wire["request"]["child"]["parent"],1);
                revoked.store(true,Ordering::Release);
                writeln!(stream,"{}",json!({"status":"ok","data":{"released":false}})).unwrap();
            });
            let observation_thread=thread::spawn(move|| {
                let mut peer=crate::sdk::observation_test_peer::Peer::accept(observation);

                for released in [false,true] {
                    let wire=peer.request();
                    assert_eq!(wire["method"],"observe_request_release");assert_eq!(wire["request"],2);
                    peer.reply(json!({"status":"ok","data":{"released":released}}));
                }
            });
            let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
            let target=PreloadTarget {placement:Default::default(),direction:Default::default(),role:"target".into(),endpoint:"127.0.0.1:1234".into(),parameters:vec!["kv".into()],revision:"v1".into()};
            let assignment=PreloadSourceAssignment {source:crate::global_param::transfers::PreloadSourceMember {participant:"empty".into(),provider:"127.0.0.1:1235".into(),epoch:1},pages:vec![]};
            let batch=NativePreloadBatch::prepare_child(client.clone(),1,2,"session".into(),target.clone(),vec![assignment.clone()]).unwrap();
            let source=NativePreloadBatchSource::prepare_child(client.clone(),1,2,"session".into(),target,
                PreloadAdmission {owner:OwnerToken {epoch:2,id:1},request:5,operation:1},assignment).unwrap();
            omni_native_runtime::task::block_on(async {
                let results=omni_native_runtime::task::collect_bounded((0..2).map(|index| {
                    let (batch,source,entered)=(&batch,&source,&entered);
                    async move {
                        if index==0 {
                            let result=if source_side {source.submit_async().await.map(|_|())}else{batch.install_async().await.map(|_|())};
                            assert!(result.is_err());
                        } else {
                            let deadline=std::time::Instant::now()+Duration::from_secs(5);
                            while !entered.load(Ordering::Acquire) {
                                assert!(std::time::Instant::now()<deadline);
                                omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
                            }
                            let result=if source_side {source.close_async().await}else{batch.close_async().await};
                            assert_eq!(result.unwrap()["released"],true);
                        }
                    }
                }),std::num::NonZeroUsize::new(2).unwrap()).await;
                assert_eq!(results.len(),2);
            });
            client.close();owner_thread.join().unwrap();data_thread.join().unwrap();control_thread.join().unwrap();observation_thread.join().unwrap();
        }
    }

    #[test]
    fn lost_child_release_ack_still_observes_retirement_without_replaying_release() {
        use crate::service::protocol::{owner_socket,control_socket,observation_socket};
        use super::super::RpcLimits;
        use std::{io::{BufRead,BufReader,Read,Write},os::unix::net::UnixListener,thread,time::Duration};
        for source_side in [false,true] {
            let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
            let owner=UnixListener::bind(owner_socket(&socket)).unwrap();
            let control=UnixListener::bind(control_socket(&socket)).unwrap();
            let observation=UnixListener::bind(observation_socket(&socket)).unwrap();
            let owner_thread=thread::spawn(move|| {
                let (mut stream,_)=owner.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
                assert_eq!(stream.read(&mut [0]).unwrap(),0);
            });
            let control_thread=thread::spawn(move|| {
                let (stream,_)=control.accept().unwrap();stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut line=String::new();BufReader::new(stream).read_line(&mut line).unwrap();
                let wire:Value=serde_json::from_str(&line).unwrap();
                assert_eq!(wire["request"]["operation"],"release_request");
                assert_eq!(wire["request"]["request"],2);
                assert_eq!(wire["request"]["child"]["parent"],1);
                // Release executed; its response was lost. Close the listener
                // as well so an accidental replay cannot succeed.
            });
            let observed=Arc::new(std::sync::atomic::AtomicUsize::new(0));let count=observed.clone();
            let observation_thread=thread::spawn(move|| {
                let mut peer=crate::sdk::observation_test_peer::Peer::accept(observation);

                for released in [false,true] {
                    let wire=peer.request();
                    assert_eq!(wire["method"],"observe_request_release");assert_eq!(wire["request"],2);
                    count.fetch_add(1,std::sync::atomic::Ordering::Release);
                    peer.reply(json!({"status":"ok","data":{"released":released}}));
                }
            });
            let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
            let target=PreloadTarget {placement:Default::default(),direction:Default::default(),role:"target".into(),endpoint:"127.0.0.1:1234".into(),parameters:vec!["kv".into()],revision:"v1".into()};
            let assignment=PreloadSourceAssignment {source:crate::global_param::transfers::PreloadSourceMember {participant:"empty".into(),provider:"127.0.0.1:1235".into(),epoch:1},pages:vec![]};
            omni_native_runtime::task::block_on(async {
                if source_side {
                    let source=NativePreloadBatchSource::prepare_child(client.clone(),1,2,"session".into(),target,
                        PreloadAdmission {owner:OwnerToken {epoch:2,id:1},request:5,operation:1},assignment).unwrap();
                    assert!(source.close_async().await.is_err());
                    assert_eq!(observed.load(std::sync::atomic::Ordering::Acquire),2);
                    assert!(source.inner.closed.lock().is_some());
                    assert_eq!(source.close_async().await.unwrap()["released"],true);
                    assert!(source.submit_async().await.is_err());
                } else {
                    let batch=NativePreloadBatch::prepare_child(client.clone(),1,2,"session".into(),target,vec![assignment]).unwrap();
                    assert!(batch.close_async().await.is_err());
                    assert_eq!(observed.load(std::sync::atomic::Ordering::Acquire),2);
                    assert!(batch.inner.closed.lock().is_some());
                    assert_eq!(batch.close_async().await.unwrap()["released"],true);
                    assert!(batch.install_async().await.is_err());
                }
            });
            client.close();control_thread.join().unwrap();observation_thread.join().unwrap();owner_thread.join().unwrap();
        }
    }

    fn invalid_ack_drains_original(source_side:bool,cancel_submit:bool,lose_cancel_ack:bool) {
        use crate::service::protocol::{owner_socket,control_socket,observation_socket};
        use super::super::RpcLimits;
        use std::{io::{BufRead,BufReader,Read,Write},os::unix::net::UnixListener,thread,time::Duration};
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
        let owner_listener=UnixListener::bind(owner_socket(&socket)).unwrap();
        let data=UnixListener::bind(&socket).unwrap();
        let control=UnixListener::bind(control_socket(&socket)).unwrap();
        let observation=UnixListener::bind(observation_socket(&socket)).unwrap();
        let owner_thread=thread::spawn(move|| {
            let (mut stream,_)=owner_listener.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
        let batch=NativePreloadBatch::prepare(client.clone(),1,"session".into(),PreloadTarget {placement:Default::default(),direction:Default::default(),
            role:"target".into(),endpoint:"127.0.0.1:1234".into(),parameters:vec!["kv".into()],revision:"v1".into()},
            vec![PreloadSourceAssignment {source:crate::global_param::transfers::PreloadSourceMember {
                participant:"source".into(),provider:"127.0.0.1:1235".into(),epoch:1},
                pages:vec![crate::global_param::replicas::PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s1".into(),component:"kv".into(),page_id:0}]}]).unwrap();
        let source=NativePreloadBatchSource::prepare(client.clone(),1,"session".into(),batch.target.clone(),
            batch.admission(),batch.members[0].clone()).unwrap();
        let operation=if source_side {source.inner.operation} else {batch.admission().operation};
        let submitted=Arc::new(std::sync::atomic::AtomicBool::new(false));
        let release_ack=Arc::new(std::sync::atomic::AtomicBool::new(false));
        let serve=|listener:UnixListener,expected:&'static str,replies:Vec<Value>| {
            let submitted=submitted.clone();let release_ack=release_ack.clone();
            thread::spawn(move|| {
            let (mut stream,_)=listener.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut reader=BufReader::new(stream.try_clone().unwrap());
            for reply in replies {
                let mut line=String::new();assert!(reader.read_line(&mut line).unwrap()>0);
                let request:Value=serde_json::from_str(&line).unwrap();
                if request["method"]=="transfer" {
                    assert_eq!(request["request"]["operation"],expected);
                    assert_eq!(request["request"]["preload_operation"],operation);
                } else {assert_eq!(request["method"],expected);}
                let admission=matches!(expected,"install_preload_batch"|"submit_preload_batch_source");
                if admission {
                    submitted.store(true,std::sync::atomic::Ordering::Release);
                    if cancel_submit {
                        let until=std::time::Instant::now()+Duration::from_secs(5);
                        while !release_ack.load(std::sync::atomic::Ordering::Acquire) {
                            assert!(std::time::Instant::now()<until,"cancel did not reach original operation");
                            thread::sleep(Duration::from_millis(1));
                        }
                    }
                } else if expected=="cancel_preload" {release_ack.store(true,std::sync::atomic::Ordering::Release);}
                if expected=="cancel_preload" && lose_cancel_ack {break;}
                let written=writeln!(stream,"{}",json!({"status":"ok","data":reply}));
                // Dropping the submission may close its data channel. The
                // separate cancellation/observation receipts remain mandatory.
                if !(admission && cancel_submit) {written.unwrap();}
            }
        })};
        // The MM received installation, but its ACK cannot establish admission.
        let install_thread=serve(data,if source_side {"submit_preload_batch_source"} else {"install_preload_batch"},vec![json!({})]);
        let cancel_thread=serve(control,"cancel_preload",vec![json!({})]);
        let observation_thread=crate::sdk::observation_test_peer::serve_replies(observation,"observe_operations",[TransferStatus::CancelRequested,TransferStatus::Cancelled]
            .into_iter().map(|status|json!({"operations":[{"operation":operation,"status":status}]})).collect());
        omni_native_runtime::task::block_on(async {
            if lose_cancel_ack {
                let submission=if source_side {source.submit_async().await.map(|_|())} else {batch.install_async().await.map(|_|())};
                assert!(submission.is_err());
                let closed=if source_side {source.close_async().await} else {batch.close_async().await};
                assert!(closed.is_err(),"lost cancellation acknowledgement must remain observable");
                let inner=if source_side {&source.inner} else {&batch.inner};
                assert_eq!(inner.closed.lock().as_ref().unwrap()["state"],"cancelled",
                    "cancel failure must not skip observation through CancelRequested to Cancelled");
                let repeated=if source_side {source.close_async().await} else {batch.close_async().await};
                assert_eq!(repeated.unwrap()["status"]["state"],"cancelled");
                return;
            }
            if cancel_submit {
                use std::future::Future;
                let mut pending=Box::pin(async {
                    if source_side {source.submit_async().await.map(|_|())}
                    else {batch.install_async().await.map(|_|())}
                });
                let until=std::time::Instant::now()+Duration::from_secs(5);
                loop {
                    std::future::poll_fn(|cx| {
                        assert!(pending.as_mut().poll(cx).is_pending(),"ACK must remain withheld");
                        Poll::Ready(())
                    }).await;
                    if submitted.load(std::sync::atomic::Ordering::Acquire) {break;}
                    assert!(std::time::Instant::now()<until,"submission never reached MM");
                    omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
                }
                drop(pending);
                let receipt=if source_side {source.close_async().await} else {batch.close_async().await};
                assert_eq!(receipt.unwrap()["status"]["state"],"cancelled");
                if source_side {assert!(matches!(source.submit_async().await,Err(DataFlowError::Stale(_))));}
                else {assert!(matches!(batch.install_async().await,Err(DataFlowError::Stale(_))));}
                return;
            }
            if source_side {
                assert!(matches!(source.submit_async().await,Err(DataFlowError::Stale(_))));
                assert!(source.inner.closed.lock().is_none());
                assert_eq!(source.close_async().await.unwrap()["status"]["state"],"cancelled");
                assert_eq!(source.close_async().await.unwrap()["status"]["state"],"cancelled");
                assert!(matches!(source.submit_async().await,Err(DataFlowError::Stale(_))));
                return;
            }
            assert!(matches!(batch.install_async().await,Err(DataFlowError::Invalid(_))));
            assert!(batch.inner.closed.lock().is_none());
            let receipt=batch.close_async().await.unwrap();
            assert_eq!(receipt["status"]["state"],"cancelled");
            assert_eq!(batch.close_async().await.unwrap()["status"]["state"],"cancelled");
            assert!(matches!(batch.install_async().await,Err(DataFlowError::Stale(_))));
        });
        client.close();install_thread.join().unwrap();cancel_thread.join().unwrap();
        observation_thread.join().unwrap();owner_thread.join().unwrap();
    }

    #[test]
    fn original_terminal_wire_status_preserves_unknown_io_on_close() {
        let wire=|status|serde_json::to_value(status).unwrap();
        let unknown=wire(TransferStatus::Failed {error:"physical fence unknown".into(),quarantined:true});
        assert!(matches!(close_result(&unknown),Err(DataFlowError::Quarantined(_))));
        let safe=wire(TransferStatus::Failed {error:"source rejected before IO".into(),quarantined:false});
        assert!(matches!(close_result(&safe),Ok(Poll::Ready(()))));
        for status in [TransferStatus::Queued,TransferStatus::Running,TransferStatus::CancelRequested] {
            assert!(matches!(close_result(&wire(status)),Ok(Poll::Pending)));
        }
        for status in [TransferStatus::Cancelled,TransferStatus::Expired] {
            assert!(matches!(close_result(&wire(status)),Ok(Poll::Ready(()))));
        }
        assert!(close_result(&json!({"state":"failed","error":"missing physical outcome"})).is_err());
        assert!(close_result(&wire(TransferStatus::NativeRead {cancel_requested:false})).is_err());
    }

    #[test]
    fn close_reobserves_quarantined_operation_and_only_caches_confirmed_drain() {
        use crate::service::protocol::{owner_socket,control_socket,observation_socket};
        use super::super::RpcLimits;
        use std::{io::{BufRead,BufReader,Read,Write},os::unix::net::UnixListener,thread,time::Duration};
        let dir=tempfile::tempdir().unwrap();let socket=dir.path().join("mm");
        let owner_listener=UnixListener::bind(owner_socket(&socket)).unwrap();
        let control=UnixListener::bind(control_socket(&socket)).unwrap();
        let observation=UnixListener::bind(observation_socket(&socket)).unwrap();
        let owner_thread=thread::spawn(move|| {
            let (mut stream,_)=owner_listener.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            writeln!(stream,"{}",json!({"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":crate::protocol::SERVICE_WIRE_REVISION}})).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(),0);
        });
        let serve=|listener:UnixListener,expected:&'static str,replies:Vec<Value>|thread::spawn(move|| {
            let (mut stream,_)=listener.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut reader=BufReader::new(stream.try_clone().unwrap());
            for reply in replies {
                let mut line=String::new();assert!(reader.read_line(&mut line).unwrap()>0);
                let request:Value=serde_json::from_str(&line).unwrap();
                let method=if request["method"]=="transfer" {&request["request"]["operation"]} else {&request["method"]};
                assert_eq!(method,expected);
                writeln!(stream,"{}",json!({"status":"ok","data":reply})).unwrap();
            }
        });
        let control_thread=serve(control,"cancel_preload",vec![json!({}),json!({})]);
        let observation_thread=crate::sdk::observation_test_peer::serve_replies(observation,"observe_operations",[true,false].into_iter().map(|quarantined|
            json!({"operations":[{"operation":7,"status":TransferStatus::Failed {error:"injected physical outcome".into(),quarantined}}]})).collect());
        let client=Arc::new(RpcClient::connect(&socket,RpcLimits::default()).unwrap());
        let preload=NativePreload {owner:client.owner().unwrap(),client:client.clone(),request:1,operation:7,
            closing:StateMutex::new(()),closed:parking_lot::Mutex::new(None)};
        omni_native_runtime::task::block_on(async {
            assert!(matches!(preload.close_async().await,Err(DataFlowError::Quarantined(_))));
            assert!(preload.closed.lock().is_none(),"unknown IO cannot cache a release receipt");
            assert_eq!(preload.close_async().await.unwrap()["released"],true);
            // Both listeners stop after two exchanges. A third close must use
            // only the confirmed receipt, never the first quarantine result.
            assert_eq!(preload.close_async().await.unwrap()["status"]["quarantined"],false);
        });
        client.close();control_thread.join().unwrap();observation_thread.join().unwrap();owner_thread.join().unwrap();
    }
}

#[cfg(test)]
#[path="preload_dispatch_tests.rs"]
mod dispatch_tests;

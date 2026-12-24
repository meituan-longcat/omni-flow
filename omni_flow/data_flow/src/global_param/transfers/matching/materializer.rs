//! Owned bridge for the selected resources missing from local storage. Native polling
//! performs no metadata publication; finish runs on the original IO worker.
use super::*;
use crate::{global_param::metadata::redis::PublishedReplica,lifecycle::RequestScope,memory::{ReadOutcome,ProducerOutcome}};
use std::{task::Poll,future::Future,pin::Pin};
pub type MaterializerFuture<'a,T> = Pin<Box<dyn Future<Output=Result<T>>+Send+'a>>;
#[derive(Clone)]
pub struct SequencePageTarget {
    pub page:PageIdentity,
    pub sources:Vec<PublishedReplica>,
    pub target:ReplicaKey,
    /// Optional valid-prefix byte bound (`0 < valid_bytes < allocation.bytes`)
    /// for partial token-major prefix-contiguous pages. `None` transfers the
    /// full physical page extent.
    pub valid_bytes:Option<usize>,
}
impl SequencePageTarget {
    /// Deduplicate `(page, source)` pairs across a slice of `SequencePageTarget`
    /// entries for bounded `RedisMetadata::acquire_batch_for` reader leasing.
    /// Shared across prefix discovery, KV sequence discovery, and preload.
    pub(crate) fn unique_source_leases<'a>(
        targets: impl IntoIterator<Item = &'a SequencePageTarget>,
    ) -> Vec<(PageIdentity, PublishedReplica)> {
        let mut unique = ahash::AHashSet::new();
        let mut result = Vec::new();
        for target in targets {
            for source in &target.sources {
                if unique.insert((&target.page, source.id.as_ref())) {
                    result.push((target.page.clone(), source.clone()));
                }
            }
        }
        result
    }
}
#[path="page_streams.rs"]
mod page_streams;
pub trait SequenceMaterializer:Send+Sync+'static {
    /// Optional read-only remote authority query; never creates a request or
    /// interprets missing metadata/connection failure as physical retirement.
    fn request_retired<'a>(&'a self,_endpoint:&'a str,_owner:crate::lifecycle::OwnerToken,_request:u64)->MaterializerFuture<'a,bool> {Box::pin(async {Ok(false)})}
    fn capacity_tickets(&self,_events:&crate::memory::CapacityEvents,_pages:&[SequencePageTarget])->Option<Vec<crate::memory::CapacityTicket>> {None}
    fn estimate(&self,pages:&[SequencePageTarget])->Result<usize> {
        pages.iter().flat_map(|page|&page.sources).try_fold(0usize,|total,source|total.checked_add(source.bytes.parse::<usize>().map_err(|_|DataFlowError::Invalid("materialization descriptor bytes".into()))?)
            .ok_or_else(||DataFlowError::Exhausted("materialization byte admission".into())))
    }
    fn prepare(self:Arc<Self>,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->Result<PreparedMaterialization> {
        let bytes=self.estimate(&pages)?;
        Ok(PreparedMaterialization::new(bytes,Box::pin(async move {self.begin(scope,pages).await})))
    }
    fn prepare_speculative(
        self: Arc<Self>,
        scope: Arc<RequestScope>,
        pages: Vec<SequencePageTarget>,
    ) -> Result<PreparedMaterialization> {
        self.prepare(scope, pages)
    }
    fn prepare_deferred(
        self: Arc<Self>,
        scope: Arc<RequestScope>,
        pages: Vec<SequencePageTarget>,
        _reservation: Arc<Mutex<crate::global_param::replicas::StagedIncomingReservation>>,
    ) -> Result<PreparedMaterialization> {
        self.prepare(scope, pages)
    }
    fn prepare_frozen(self:Arc<Self>,_scope:Arc<RequestScope>,_sources:Vec<crate::service::remote::FrozenRemoteSelector>,_bindings:Vec<FrozenLandingTarget>,
        _targets:crate::global_param::request_refs::RequestLandingTargets)->Result<PreparedMaterialization> {
        Err(DataFlowError::Invalid("materializer does not support frozen sources".into()))
    }
    fn begin(&self,scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->MaterializerFuture<'_,Box<dyn SequenceMaterialization>>;
    /// Land into the original request's authorized private slots. An opaque
    /// native capability replaces fresh canonical replica allocation; completion
    /// does not publish those mutable destinations as Ready cache entries.
    fn begin_into(&self,_scope:Arc<RequestScope>,_pages:Vec<SequencePageTarget>,
        _targets:crate::global_param::request_refs::RequestLandingTargets)->MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {
        Box::pin(async {Err(DataFlowError::Invalid("materializer does not support granted destinations".into()))})
    }
}
/// An unpolled IO plan. Shared consumers are fixed during preparation;
/// only the missing physical copy consumes a new scheduler byte charge.
pub struct PreparedMaterialization {
    bytes:usize,
    scope:Option<Arc<RequestScope>>,
    shared:Option<SharedCopies>,
    start:Option<MaterializerFuture<'static,Box<dyn SequenceMaterialization>>>}
impl PreparedMaterialization {
    pub fn new(bytes:usize,start:MaterializerFuture<'static,Box<dyn SequenceMaterialization>>)->Self {
        Self {bytes,scope:None,shared:None,start:Some(start)}
    }
    pub(crate) fn cache_fill(bytes:usize,scope:Arc<RequestScope>,shared:Vec<SequenceConsumer>,
        start:Option<MaterializerFuture<'static,Box<dyn SequenceMaterialization>>>)->Self {
        assert!(start.is_some() || bytes==0,"no new IO has no new byte charge");
        let shared=(!shared.is_empty()).then(||Arc::new(omni_native_runtime::io::StateMutex::new(
            JoinedCopy {scope:scope.clone(),consumers:shared,cancelled:false})));
        Self {bytes,scope:Some(scope),shared,start}
    }
    pub fn bytes(&self)->usize {self.bytes}
    pub(super) fn initial_bytes(&self)->usize {if self.shared.is_some() {0}else{self.bytes}}
    /// Existing copies progress before requesting capacity for missing pages.
    /// A prepared follower must not pin the last consumer behind its own byte
    /// wait after the initiating session exits.
    pub(super) async fn shared_ready(&mut self)->Result<bool> {
        let Some(shared)=&self.shared else {return Ok(true);};
        let mut shared=shared.lock_async().await;
        match shared.poll() {
            Poll::Pending=>Ok(false),
            Poll::Ready(ReadOutcome::Complete)=>shared.advance().await,
            Poll::Ready(ReadOutcome::Unknown(reason))=>Err(DataFlowError::Quarantined(reason)),
            Poll::Ready(ReadOutcome::FailedSafe(reason))=>Err(DataFlowError::Transfer(reason)),
            Poll::Ready(ReadOutcome::Cancelled)=>Err(DataFlowError::Cancelled)}
    }
    /// Park this original job in the existing native watcher. There is one
    /// consumer vector, borrowed by preparation and its physical wait fence.
    pub(super) async fn ready_or_watch(&mut self,scope:Arc<RequestScope>,
        events:&std::sync::OnceLock<Arc<native_fence::NativeFence>>,control:Option<Arc<preload_batch::Commands>>)->Result<bool> {
        match self.shared_ready().await {
            Ok(true)=>{
                if let Some(events)=events.get().filter(|events|events.has_prepared()) {
                    // This worker may observe completion before the watcher.
                    // Sample the same physical source before retiring it.
                    events.poll(false);events.retire_materialization()?;
                }
                Ok(true)
            },
            Ok(false)=>{
                let mut source=Some((self.shared.as_ref().expect("pending shared IO").clone(),control));
                let events=events.get_or_init(|| {let (copies,control)=source.take().unwrap();native_fence::NativeFence::prepared(scope,copies,control)});
                if let Some((copies,control))=source {events.reset_prepared(copies,control)?;}
                Ok(false)
            },
            Err(error)=>{if let Some(events)=events.get() {events.prepared_failure(&error);}Err(error)}}
    }
    pub fn start(self)->MaterializerFuture<'static,Box<dyn SequenceMaterialization>> {
        Box::pin(async move {self.start_with_charge(None).await.map(|(io,_)|io)})
    }
    pub(super) async fn start_admitted(self,shared:&Shared,id:u64)->Result<Arc<SequenceFence>> {
        let (io,charge)=self.start_admitted_io(shared,id).await?;
        Ok(SequenceFence::with_admission(io,charge))
    }
    pub(super) async fn start_admitted_io(self,shared:&Shared,id:u64)->Result<(Box<dyn SequenceMaterialization>,Option<ByteCharge>)> {
        let charge=shared.state.lock().jobs.get_mut(&id).expect("running materialization job").admission.take();
        if charge.as_ref().map_or(0,ByteCharge::bytes)!=self.bytes {
            return Err(DataFlowError::Invalid("materialization admission differs from prepared IO".into()));
        }
        self.start_with_charge(charge).await
    }
    async fn start_with_charge(self,charge:Option<ByteCharge>)->Result<(Box<dyn SequenceMaterialization>,Option<ByteCharge>)> {
        let Some(scope)=self.scope else {
            return start_with_admission(self.start.expect("private materialization future"),charge).await;
        };
        scope.check()?;
        let mut consumers=match self.shared {
            Some(shared)=>std::mem::take(&mut shared.lock_async().await.consumers),
            None=>Vec::new()};
        if let Some(start)=self.start {
            let (io,charge)=start_with_admission(start,charge).await?;
            let original=SequenceFence::with_admission(io,charge);
            consumers.push(original.consumer());original.attach_targets();
        }
        Ok((joined_copy(scope,consumers),None))
    }

}
async fn start_with_admission(start:MaterializerFuture<'_,Box<dyn SequenceMaterialization>>,mut charge:Option<ByteCharge>)
    ->Result<(Box<dyn SequenceMaterialization>,Option<ByteCharge>)> {
    if let Some(charge)=&mut charge {charge.arm();}
    match start.await {
        Ok(io)=>Ok((io,charge)),
        Err(error)=>{
            if !matches!(error,DataFlowError::Quarantined(_)) {if let Some(charge)=&mut charge {charge.fenced();}}
            Err(error)
        }}
}
pub trait SequenceMaterialization:Send {
    /// Cache fills can transfer cancellation from setup to native consumers.
    /// Private writes retain their original request scope and use the default.
    fn detach_initiator(&mut self) {}
    /// Only immutable cache fills expose their original allocated targets.
    /// Private writer destinations never join by content identity.
    /// Visit borrowed targets and notify waiters after all links are installed.
    /// The original batch owns these allocations; no descriptor list is copied.
    fn attach_shared_targets(&self,_attach:&dyn Fn(&Allocation)) {}
    fn poll(&mut self)->Poll<ReadOutcome>;
    /// Poll with a real task waker so async handshakes wake `NativeReady`
    /// immediately via the reactor rather than waiting for the 1ms sampler.
    /// Implementations that only support hardware query sampling inherit `poll()`.
    fn poll_with(&mut self, cx: &mut crate::memory::PollContext<'_>) -> Poll<ReadOutcome> { cx.sample(self.poll()) }
    fn cancel(&mut self);
    /// Called only after real Complete. Publish all targets Ready and retain
    /// their leases until this object drops after the checkpoint borrows them.
    fn finish(&mut self)->MaterializerFuture<'_,()>;
    /// Original-worker continuation after one real native fence. False means
    /// another bounded IO wave was installed; all target reservations remain
    /// owned by this same object and the same request operation.
    fn advance(&mut self)->MaterializerFuture<'_,bool> {Box::pin(async move {self.finish().await?;Ok(true)})}
}
pub(crate) fn joined_copy(scope:Arc<RequestScope>,consumers:Vec<SequenceConsumer>)->Box<dyn SequenceMaterialization> {
    Box::new(JoinedCopy {scope,consumers,cancelled:false})
}
// Per-request participation only. Original IO, result, slot protection and
// publication remain in the shared SequenceFence linked by the actual slots.
pub(super) type SharedCopies=Arc<omni_native_runtime::io::StateMutex<JoinedCopy>>;
pub(super) struct JoinedCopy {scope:Arc<RequestScope>,consumers:Vec<SequenceConsumer>,cancelled:bool}
impl SequenceMaterialization for JoinedCopy {
    fn cancel(&mut self) {self.cancelled=true;for consumer in &mut self.consumers {consumer.cancel();}}
    fn poll(&mut self)->Poll<ReadOutcome> {
        let mut cx = crate::memory::PollContext { waker: std::task::Waker::noop(), sampling: false };
        self.poll_with(&mut cx)
    }
    fn poll_with(&mut self, cx: &mut crate::memory::PollContext<'_>) -> Poll<ReadOutcome> {
        if self.scope.check().is_err() {self.cancel();}
        let mut pending=false;let mut failure=None;
        for consumer in &mut self.consumers {match consumer.poll_read_with(false, cx) {
            Poll::Pending=>pending=true,
            Poll::Ready(ReadOutcome::Unknown(reason))=>failure=Some(ReadOutcome::Unknown(reason)),
            Poll::Ready(outcome @ (ReadOutcome::FailedSafe(_)|ReadOutcome::Cancelled)) if failure.is_none()=>failure=Some(outcome),
            _=>{}}}
        if pending {return Poll::Pending;}
        Poll::Ready(if matches!(failure,Some(ReadOutcome::Unknown(_))) {failure.unwrap()}
            else if self.cancelled {ReadOutcome::Cancelled}else{failure.unwrap_or(ReadOutcome::Complete)})
    }
    fn finish(&mut self)->MaterializerFuture<'_,()> {Box::pin(async move {
        if self.advance().await? {Ok(())}else{Err(DataFlowError::Busy("shared copy has another physical wave".into()))}
    })}
    fn advance(&mut self)->MaterializerFuture<'_,bool> {Box::pin(async move {
        self.scope.check()?;if self.cancelled {return Err(DataFlowError::Cancelled);}
        let mut finished=true;
        for consumer in &self.consumers {finished &= consumer.fence()?.advance().await?;}
        Ok(finished)
    })}
}

// Physical completion and successful continuation are distinct. Keep both
// in the original IO owner so callers can retry reference installation without
// keeping their own completed flag or repeating publication.
enum SequenceProgress { Pending, Fenced(ReadOutcome), Finished }
pub(crate) struct SequenceFence {
    state:omni_native_runtime::io::StateMutex<(Box<dyn SequenceMaterialization>,SequenceProgress,Option<ByteCharge>)>,
    consumers:Mutex<(usize,bool)>,
    waiters:Arc<SequenceWaiters>,
    fanout_waker:std::task::Waker}
struct SequenceWaiters {
    waiters:Mutex<Vec<std::task::Waker>>}
impl SequenceWaiters {
    fn new()->Arc<Self> {Arc::new(Self {waiters:Mutex::new(Vec::new())})}
    fn register(&self, waker:&std::task::Waker) {
        if waker.will_wake(std::task::Waker::noop()) {return;}
        let mut waiters=self.waiters.lock();
        if !waiters.iter().any(|existing|existing.will_wake(waker)) {
            waiters.push(waker.clone());
        }
    }
    fn wake_all(&self) {
        let drained=std::mem::take(&mut *self.waiters.lock());
        for waker in drained {waker.wake();}
    }
}
impl std::task::Wake for SequenceWaiters {
    fn wake(self:Arc<Self>) {self.wake_all();}
    fn wake_by_ref(self:&Arc<Self>) {self.wake_all();}
}
/// A request owns only its participation in the original IO. It does not own
/// another completion result or a second physical task.
pub(crate) struct SequenceConsumer {fence:Arc<SequenceFence>,active:bool}
impl SequenceConsumer {
    pub fn fence(&self)->Result<&Arc<SequenceFence>> {
        if !self.active {return Err(DataFlowError::Cancelled);}
        Ok(&self.fence)
    }
    pub fn is_fence(&self,fence:&Arc<SequenceFence>)->bool {Arc::ptr_eq(&self.fence,fence)}
    fn leave(&mut self) {
        if !self.active {return;}
        self.active=false;let mut consumers=self.fence.consumers.lock();
        consumers.0=consumers.0.checked_sub(1).expect("sequence consumer leaves once");
        if consumers.0==0 {consumers.1=true;}
    }
    pub fn poll_read(&mut self,cancelled:bool)->Poll<ReadOutcome> {
        let mut cx = crate::memory::PollContext { waker: std::task::Waker::noop(), sampling: false };
        self.poll_read_with(cancelled, &mut cx)
    }
    pub(crate) fn poll_read_with(&mut self, cancelled: bool, cx: &mut crate::memory::PollContext<'_>) -> Poll<ReadOutcome> {
        if cancelled {self.leave();}
        let closing=self.fence.consumers.lock().1;
        self.fence.poll_read_with(closing, cx)
    }
    pub fn cancel(&mut self) {self.leave();}
    pub fn poll(&mut self,cancelled:bool)->Poll<ProducerOutcome> {self.poll_read(cancelled).map(producer_outcome)}
    pub(crate) fn poll_with(&mut self, cancelled: bool, cx: &mut crate::memory::PollContext<'_>) -> Poll<ProducerOutcome> {
        self.poll_read_with(cancelled, cx).map(producer_outcome)
    }

}
impl Drop for SequenceConsumer {fn drop(&mut self) {self.leave();}}
impl SequenceFence {
    pub fn new(io:Box<dyn SequenceMaterialization>)->Arc<Self> {Self::with_admission(io,None)}
    pub(crate) fn with_admission(mut io:Box<dyn SequenceMaterialization>,charge:Option<ByteCharge>)->Arc<Self> {
        io.detach_initiator();
        let waiters=SequenceWaiters::new();
        let fanout_waker=std::task::Waker::from(waiters.clone());
        Arc::new(Self {
            state:omni_native_runtime::io::StateMutex::new((io,SequenceProgress::Pending,charge)),
            consumers:Mutex::new((0,false)),
            waiters,
            fanout_waker})
    }
    pub(crate) fn attach_targets(self:&Arc<Self>) {
        // The first consumer is installed before publishing this weak link.
        let state=self.state.try_lock().expect("new copy owner");
        state.0.attach_shared_targets(&|target|target.content().bind_copy(self));
    }
    pub fn consumer(self:&Arc<Self>)->SequenceConsumer {
        let mut consumers=self.consumers.lock();
        let active=!consumers.1;
        if active {consumers.0=consumers.0.checked_add(1).expect("bounded native sequence consumers");}
        SequenceConsumer {fence:self.clone(),active}
    }
    fn poll_read_with(&self, cancelled: bool, cx: &mut crate::memory::PollContext<'_>) -> Poll<ReadOutcome> {
        self.waiters.register(cx.waker);
        let Some(mut state)=self.state.try_lock() else {cx.sampling = true; return Poll::Pending;};
        if matches!(state.1,SequenceProgress::Finished) {return Poll::Ready(ReadOutcome::Complete);}
        if cancelled {state.0.cancel();}
        let mut transitioned=false;
        if matches!(state.1,SequenceProgress::Pending) {
            let mut fanout_cx=crate::memory::PollContext {waker:&self.fanout_waker,sampling:false};
            match state.0.poll_with(&mut fanout_cx) {
                Poll::Pending=>{
                    cx.sampling |= fanout_cx.sampling;
                    return Poll::Pending;
                }
                Poll::Ready(outcome)=>{
                    state.1=SequenceProgress::Fenced(outcome);
                    transitioned=true;
                }
            }
        }
        if matches!(state.1,SequenceProgress::Fenced(ReadOutcome::Unknown(_))) {
            if let Some(charge)=state.2.take() {charge.quarantine();}
        }
        let ready=match &state.1 {
            SequenceProgress::Fenced(outcome)=>outcome.clone(),SequenceProgress::Finished=>ReadOutcome::Complete,
            SequenceProgress::Pending=>unreachable!("pending IO returned above")};
        drop(state);
        if transitioned {self.waiters.wake_all();}
        Poll::Ready(ready)
    }

    pub async fn advance(&self)->Result<bool> {
        let mut state=self.state.lock_async().await;
        match &state.1 {
            SequenceProgress::Finished=>Ok(true),
            SequenceProgress::Fenced(ReadOutcome::Complete)=>{
                match state.0.advance().await {
                    Ok(done)=>{
                        state.1=if done {SequenceProgress::Finished}else{SequenceProgress::Pending};
                        // finish has drained transforms/staging and published.
                        // Read-only target leases are not active IO budget.
                        let charge=if done {state.2.take().map(|mut charge|{charge.fenced();charge})}else{None};
                        drop(state);drop(charge);self.waiters.wake_all();Ok(done)
                    },
                    Err(error)=>{
                        // Every consumer observes one original continuation.
                        // Unknown cannot replay transforms/publication after a
                        // different session has already seen its failure.
                        let outcome=match &error {
                            DataFlowError::Quarantined(reason)=>Some(ReadOutcome::Unknown(reason.clone())),
                            DataFlowError::Cancelled=>Some(ReadOutcome::Cancelled),
                            DataFlowError::Busy(_)|DataFlowError::Capacity(_)|DataFlowError::DeviceCapacity(_)|DataFlowError::RemoteBusy(_)=>None,
                            _=>Some(ReadOutcome::FailedSafe(error.to_string()))};
                        if let Some(outcome)=outcome {state.1=SequenceProgress::Fenced(outcome);}
                        if matches!(state.1,SequenceProgress::Fenced(ReadOutcome::Unknown(_))) {
                            if let Some(charge)=state.2.take() {charge.quarantine();}
                        }
                        drop(state);
                        self.waiters.wake_all();
                        Err(error)
                    }}
            },
            SequenceProgress::Fenced(ReadOutcome::FailedSafe(reason))=>Err(DataFlowError::Transfer(reason.clone())),
            SequenceProgress::Fenced(ReadOutcome::Unknown(reason))=>Err(DataFlowError::Quarantined(reason.clone())),
            SequenceProgress::Fenced(ReadOutcome::Cancelled)=>Err(DataFlowError::Cancelled),
            SequenceProgress::Pending=>Err(DataFlowError::Busy("sequence IO not fenced".into()))}
    }
}

pub(super) fn producer_outcome(outcome:ReadOutcome)->ProducerOutcome {match outcome {
    ReadOutcome::Unknown(reason)=>ProducerOutcome::Unknown(reason),ReadOutcome::Cancelled=>ProducerOutcome::Cancelled,
    ReadOutcome::Complete|ReadOutcome::FailedSafe(_)=>ProducerOutcome::Complete}}

impl Drop for SequenceFence {
    fn drop(&mut self) {
        let mut state=self.state.try_lock().expect("last original IO owner");
        if !matches!(state.1,SequenceProgress::Pending|SequenceProgress::Fenced(ReadOutcome::Unknown(_))) {
            if let Some(charge)=&mut state.2 {charge.fenced();}
        }
        // Tuple destruction drops physical IO before returning its byte charge.
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use crate::{Transport,global_param::{local_transport::LocalTransport,replicas::ReplicaStore},
        service::remote::RemoteMaterializer,memory::{Location,StorageMedium}};
    use omni_native_runtime::task::block_on;

    async fn start(prepared:PreparedMaterialization,budget:&Arc<ByteBudget>,limit:usize)->Box<dyn SequenceMaterialization> {
        let charge=budget.reserve(prepared.bytes(),limit).expect("physical admission");
        let (io,remaining)=prepared.start_with_charge(Some(charge)).await.unwrap();
        assert!(remaining.is_none(),"remote owner takes original charge");io
    }

    #[test]
    fn prepared_partial_overlap_drives_orphaned_copy_before_waiting_for_new_budget() {block_on(async {
        let backend=Arc::new(LocalTransport::default());
        let source=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let mut target=source.clone();target.location.pool="target".into();
        for key in [&source,&target] {backend.register_location(key.location.clone(),3,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(backend.clone()));let budget=ByteBudget::new(store.capacity_events().unwrap());let mut pages=Vec::new();
        for id in 0..3 {
            let page=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id};
            let lease=store.initialize(&page,&source,&[id as u8;8]).await.unwrap();
            pages.push(SequencePageTarget {page,sources:vec![PublishedReplica::from_allocation(&source,lease.allocation()).unwrap()],target:target.clone(),valid_bytes:None});
        }
        let scope=|id|Arc::new(RequestScope::new(OwnerToken {epoch:1,id},1,Arc::new(AtomicBool::new(false))));
        let materializer=Arc::new(RemoteMaterializer::local(store.clone(),128).unwrap());
        let first_plan=materializer.clone().prepare(scope(1),pages[..2].to_vec()).unwrap();
        assert_eq!(first_plan.bytes(),16);
        let mut first=start(first_plan,&budget,16).await;
        let mut second=materializer.clone().prepare(scope(2),pages[1..].to_vec()).unwrap();
        assert_eq!(second.bytes(),8,"only one missing page needs new IO");
        assert_eq!(second.initial_bytes(),0,"joining cannot wait behind the charge it must finish");
        assert!(budget.reserve(8,16).is_none());
        first.cancel();drop(first); // preparation owns the last independent consumer
        assert_eq!(budget.active(),16);
        assert!(second.shared_ready().await.unwrap());
        assert_eq!(budget.active(),0,"physical finish returns budget even while target leases remain");
        let mut second=start(second,&budget,16).await;assert_eq!(budget.active(),8);
        let mut third=materializer.prepare(scope(3),pages[1..].to_vec()).unwrap();
        assert_eq!(third.bytes(),0,"a fully shared request never rebills the original batch");
        second.cancel();drop(second);
        assert!(third.shared_ready().await.unwrap());assert_eq!(budget.active(),0);
        let mut third=start(third,&budget,16).await;
        assert!(matches!(third.poll(),Poll::Ready(ReadOutcome::Complete)));third.finish().await.unwrap();
        for (id,page) in pages.iter().enumerate() {assert_eq!(store.acquire(&page.page,&target).unwrap().read().unwrap(),vec![id as u8;8]);}
        assert_eq!(budget.quarantined(),0);
    });}

    #[test]
    fn shared_charge_waits_for_last_cancel_and_real_fence() {block_on(async {
        struct Controlled {ready:Arc<AtomicBool>,unknown:bool,cancelled:bool}
        impl SequenceMaterialization for Controlled {
            fn poll(&mut self)->Poll<ReadOutcome> {
                if !self.ready.load(Ordering::Acquire) {return Poll::Pending;}
                Poll::Ready(if self.unknown {ReadOutcome::Unknown("DMA unknown".into())}
                    else if self.cancelled {ReadOutcome::Cancelled}else{ReadOutcome::Complete})
            }
            fn cancel(&mut self) {self.cancelled=true;}
            fn finish(&mut self)->MaterializerFuture<'_,()> {Box::pin(async {Ok(())})}
        }
        for unknown in [false,true] {
            let budget=ByteBudget::new(Arc::new(CapacityEvents::default()));let ready=Arc::new(AtomicBool::new(false));
            let io=Controlled {ready:ready.clone(),unknown,cancelled:false};
            let (io,charge)=start_with_admission(Box::pin(async move {Ok(Box::new(io) as Box<dyn SequenceMaterialization>)}),budget.reserve(8,8)).await.unwrap();
            let original=SequenceFence::with_admission(io,charge);
            let mut first=original.consumer();let mut second=original.consumer();drop(original);
            first.cancel();assert!(first.poll_read(false).is_pending());drop(first);
            assert_eq!(budget.active(),8);assert!(second.poll_read(false).is_pending());
            second.cancel();assert!(second.poll_read(false).is_pending());assert_eq!(budget.available(8),0);
            ready.store(true,Ordering::Release);assert!(second.poll_read(false).is_ready());
            assert_eq!(budget.quarantined(),if unknown {8}else{0},"Unknown is accounted while its original owner remains retained");drop(second);
            assert_eq!(budget.available(8),if unknown {0}else{8});
            assert_eq!(budget.quarantined(),if unknown {8}else{0});
        }
    });}

    struct WaitingCopy {ready:Arc<AtomicBool>,unknown:bool,cancelled:bool}
    impl SequenceMaterialization for WaitingCopy {
        fn poll(&mut self)->Poll<ReadOutcome> {
            if !self.ready.load(Ordering::Acquire) {return Poll::Pending;}
            Poll::Ready(if self.unknown {ReadOutcome::Unknown("unknown prepared copy".into())}
                else if self.cancelled {ReadOutcome::Cancelled}else{ReadOutcome::Complete})
        }
        fn cancel(&mut self) {self.cancelled=true;}
        fn finish(&mut self)->MaterializerFuture<'_,()> {Box::pin(async {Ok(())})}
    }

    #[test]
    fn prepared_wait_reuses_native_fence_and_one_consumer_vector() {block_on(async {
        for watcher_first in [false,true] {
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let gate=Arc::new(AtomicBool::new(false));
        let original=SequenceFence::new(Box::new(WaitingCopy {ready:gate.clone(),unknown:false,cancelled:false}));
        let mut initiator=original.consumer();
        let mut prepared=PreparedMaterialization::cache_fill(8,scope.clone(),vec![original.consumer()],
            Some(Box::pin(async {Ok(Box::new(WaitingCopy {ready:Arc::new(AtomicBool::new(true)),unknown:false,cancelled:false}) as Box<dyn SequenceMaterialization>)})));
        let events=std::sync::OnceLock::new();
        assert!(!prepared.ready_or_watch(scope.clone(),&events,None).await.unwrap());
        let fence=events.get().unwrap();assert!(fence.has_prepared());
        assert_eq!(original.consumers.lock().0,2,"watcher borrows the original prepared vector; it creates no consumer");
        for _ in 0..128 {assert!(!fence.ready(),"worker eligibility reads completion, never runs the waiting plan");}
        initiator.cancel();drop(initiator);fence.poll(false);assert!(!fence.ready());
        assert!(fence.retire_materialization().is_err());
        gate.store(true,Ordering::Release);
        if watcher_first {fence.poll(false);assert!(fence.ready());}
        else {assert!(!fence.ready(),"worker can observe completion before the watcher");}
        assert!(prepared.ready_or_watch(scope.clone(),&events,None).await.unwrap());
        assert!(!fence.has_prepared());assert_eq!(original.consumers.lock().0,1);
        let budget=ByteBudget::new(Arc::new(CapacityEvents::default()));
        let (io,charge)=prepared.start_with_charge(budget.reserve(8,8)).await.unwrap();assert!(charge.is_none());
        assert_eq!(budget.active(),8);
        fence.reset_sequence(SequenceFence::new(io)).unwrap();
        fence.poll(false);assert!(fence.ready());assert!(fence.advance_sequence().await.unwrap());
        assert_eq!(budget.active(),0);fence.retire_materialization().unwrap();
        }
    });}

    #[test]
    fn prepared_cancel_and_preload_eof_wait_for_real_io_and_keep_unknown() {block_on(async {
        use std::net::{TcpListener,TcpStream};
        for unknown in [false,true] {for eof in [false,true] {
            let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
            let gate=Arc::new(AtomicBool::new(false));let budget=ByteBudget::new(Arc::new(CapacityEvents::default()));
            let mut charge=budget.reserve(8,8).unwrap();charge.arm();
            let original=SequenceFence::with_admission(Box::new(WaitingCopy {ready:gate.clone(),unknown,cancelled:false}),Some(charge));
            let mut prepared=PreparedMaterialization::cache_fill(0,scope.clone(),vec![original.consumer()],None);drop(original);
            let events=std::sync::OnceLock::new();
            let listener=TcpListener::bind("127.0.0.1:0").unwrap();let peer=TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let channel=listener.accept().unwrap().0;
            let control=Arc::new(preload_batch::Commands::Stream(preload_control::Control::new(channel,scope.clone(),8,16384,
                Duration::from_secs(5),Box::new(||{})).unwrap()));
            assert!(!prepared.ready_or_watch(scope.clone(),&events,eof.then_some(control.clone())).await.unwrap());
            drop(peer);
            let fence=events.get().unwrap();fence.poll(!eof);
            assert!(!fence.ready());assert!(fence.retire_materialization().is_err());assert_eq!(budget.available(8),0);
            if eof {assert!(scope.check().is_err(),"native prepared polling must observe preload EOF");}
            gate.store(true,Ordering::Release);fence.poll(!eof);assert!(fence.ready());
            let error=prepared.ready_or_watch(scope,&events,None).await.unwrap_err();
            assert_eq!(matches!(error,DataFlowError::Quarantined(_)),unknown);
            assert_eq!(fence.retire_materialization().is_err(),unknown);
            drop(prepared);drop(events);
            assert_eq!(budget.available(8),if unknown {0}else{8});
            assert_eq!(budget.quarantined(),if unknown {8}else{0});
        }}
    });}

    #[test]
    fn starting_io_failure_and_unwind_preserve_physical_budget_boundary() {block_on(async {
        for unknown in [false,true] {
            let budget=ByteBudget::new(Arc::new(CapacityEvents::default()));
            let error=if unknown {DataFlowError::Quarantined("unknown".into())}else{DataFlowError::Transfer("safe".into())};
            assert!(start_with_admission(Box::pin(async move {Err(error)}),budget.reserve(8,8)).await.is_err());
            assert_eq!(budget.available(8),if unknown {0}else{8});
            assert_eq!(budget.quarantined(),if unknown {8}else{0});
        }
        let budget=ByteBudget::new(Arc::new(CapacityEvents::default()));
        let result=omni_native_runtime::task::catch_unwind(start_with_admission(Box::pin(async {panic!("after exposure")}),budget.reserve(8,8))).await;
        assert!(result.is_err());assert_eq!(budget.quarantined(),8);assert_eq!(budget.available(8),0);
    });}

    #[test]
    fn sequence_fence_fanout_waker_wakes_all_joined_consumers_without_noop_clobber() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        struct CountWaker(AtomicUsize);
        impl std::task::Wake for CountWaker {
            fn wake(self: Arc<Self>) { self.0.fetch_add(1, Ordering::SeqCst); }
            fn wake_by_ref(self: &Arc<Self>) { self.0.fetch_add(1, Ordering::SeqCst); }
        }
        struct SingleSlotIo {
            ready: Arc<AtomicBool>,
            slot: Arc<Mutex<Option<std::task::Waker>>>}
        impl SequenceMaterialization for SingleSlotIo {
            fn cancel(&mut self) {}
            fn poll(&mut self) -> Poll<ReadOutcome> {
                if self.ready.load(Ordering::Acquire) { Poll::Ready(ReadOutcome::Complete) } else { Poll::Pending }
            }
            fn poll_with(&mut self, cx: &mut crate::memory::PollContext<'_>) -> Poll<ReadOutcome> {
                if self.ready.load(Ordering::Acquire) {
                    return Poll::Ready(ReadOutcome::Complete);
                }
                *self.slot.lock() = Some(cx.waker.clone());
                Poll::Pending
            }
            fn finish(&mut self) -> MaterializerFuture<'_, ()> { Box::pin(async { Ok(()) }) }
        }
        let ready = Arc::new(AtomicBool::new(false));
        let slot = Arc::new(Mutex::new(None));
        let fence = SequenceFence::new(Box::new(SingleSlotIo { ready: ready.clone(), slot: slot.clone() }));
        let mut c1 = fence.consumer();
        let mut c2 = fence.consumer();
        let w1_count = Arc::new(CountWaker(AtomicUsize::new(0)));
        let w2_count = Arc::new(CountWaker(AtomicUsize::new(0)));
        let w1 = std::task::Waker::from(w1_count.clone());
        let w2 = std::task::Waker::from(w2_count.clone());
        let mut cx1 = crate::memory::PollContext { waker: &w1, sampling: false };
        let mut cx2 = crate::memory::PollContext { waker: &w2, sampling: false };
        assert!(c1.poll_read_with(false, &mut cx1).is_pending());
        assert!(c2.poll_read_with(false, &mut cx2).is_pending());
        // Interleaved noop poll must not overwrite the single underlying waker slot.
        assert!(c1.poll_read(false).is_pending());
        ready.store(true, Ordering::Release);
        slot.lock().take().expect("registered waker").wake();
        assert!(w1_count.0.load(Ordering::SeqCst) >= 1, "consumer 1 must wake");
        assert!(w2_count.0.load(Ordering::SeqCst) >= 1, "consumer 2 must wake");
    }
}

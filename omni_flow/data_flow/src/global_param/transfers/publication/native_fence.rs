//! One native producer lifetime shared by staging and joint publication jobs.
use super::*;
use crate::{global_param::request_refs::{RequestRankWrites,RankComponent},
    lifecycle::RequestScope,memory::{DeviceIpcDescriptor,ProducerOutcome}};
use std::{os::unix::net::UnixStream,task::Poll};

/// Exactly one physical obligation can be active in a fence. Source ownership
/// is retained through completion and removed only by take(), outside the lock.
enum Source {
    Computation(Arc<requests::serving_computation::ComputationFence>),
    HostReader(HeldHostReader),
    Ranks(RequestRankWrites),
    Reader(crate::global_param::request_refs::RequestDeviceRead),
    Pool(crate::memory::PoolGrant),
    Tensor(Arc<super::tensor_resources::TensorFence>),
    Remote(super::reader_remote::RemoteFence),
    TensorRemote(super::tensor_remote::TensorRemoteFence),
    Sequence(super::sequence_materializer::SequenceConsumer),
    Prepared {copies:super::sequence_materializer::SharedCopies,control:Option<Arc<super::preload_batch::Commands>>}}
struct State { source:Option<Source>, outcome:Option<ProducerOutcome> }

pub(super) struct NativeFence {
    scope:Arc<RequestScope>, state:Mutex<State>, ready:AtomicBool, rejected:AtomicBool, wake:Mutex<Option<std::task::Waker>>}
struct HeldHostReader {read:crate::memory::HostRead,leases:Option<Vec<Arc<crate::global_param::replicas::ReplicaLease>>>}
impl Drop for HeldHostReader {
    fn drop(&mut self) {if self.read.requires_quarantine() {if let Some(leases)=self.leases.take() {std::mem::forget(leases);}}}
}
struct WakeAfter<'a>(&'a NativeFence);
impl Drop for WakeAfter<'_> {fn drop(&mut self) {
    self.0.notify();
}}
impl NativeFence {
    pub(super) fn register_waker(&self,waker:&std::task::Waker) {
        let old={let mut current=self.wake.lock();
            if current.as_ref().is_some_and(|old|old.will_wake(waker)) {return;}
            current.replace(waker.clone())};
        // A foreign Waker destructor may reenter. Never run it under our lock.
        drop(old);
    }
    pub(super) fn notify(&self) {let wake=self.wake.lock().clone();if let Some(wake)=wake {wake.wake();}}
    fn with_source(scope:Arc<RequestScope>,source:Option<Source>)->Arc<Self> {
        let ready=source.is_none();
        Arc::new(Self {scope,state:Mutex::new(State {source,outcome:ready.then_some(ProducerOutcome::Complete)}),
            ready:AtomicBool::new(ready),rejected:AtomicBool::new(false),wake:Mutex::new(None)})
    }
    pub fn host_reader(scope:Arc<RequestScope>,leases:Vec<Arc<crate::global_param::replicas::ReplicaLease>>,read:crate::memory::HostRead)->Arc<Self> {
        Self::with_source(scope,Some(Source::HostReader(HeldHostReader {read,leases:Some(leases)})))
    }
    pub fn computation(scope:Arc<RequestScope>,computation:Arc<requests::serving_computation::ComputationFence>)->Arc<Self> {
        Self::with_source(scope,Some(Source::Computation(computation)))
    }
    pub fn new(scope:Arc<RequestScope>,ranks:Option<RequestRankWrites>)->Result<Arc<Self>> {
        if let Some(ranks)=&ranks {ranks.check_scope(&scope)?;}
        Ok(Self::with_source(scope,ranks.map(Source::Ranks)))
    }
    pub fn reader(scope:Arc<RequestScope>,reader:crate::global_param::request_refs::RequestDeviceRead)->Arc<Self> {
        Self::with_source(scope,Some(Source::Reader(reader)))
    }
    pub fn pool(scope:Arc<RequestScope>,pool:crate::memory::PoolGrant)->Arc<Self> {
        Self::with_source(scope,Some(Source::Pool(pool)))
    }
    pub fn tensor(scope:Arc<RequestScope>,tensor:Arc<super::tensor_resources::TensorFence>)->Arc<Self> {
        Self::with_source(scope,Some(Source::Tensor(tensor)))
    }
    pub fn remote(scope:Arc<RequestScope>,remote:super::reader_remote::RemoteFence)->Arc<Self> {
        Self::with_source(scope,Some(Source::Remote(remote)))
    }
    pub fn sequence(scope:Arc<RequestScope>,sequence:Arc<super::sequence_materializer::SequenceFence>)->Arc<Self> {
        Self::with_source(scope,Some(Source::Sequence(sequence.consumer())))
    }
    pub fn prepared(scope:Arc<RequestScope>,copies:super::sequence_materializer::SharedCopies,
        control:Option<Arc<super::preload_batch::Commands>>)->Arc<Self> {
        Self::with_source(scope,Some(Source::Prepared {copies,control}))
    }
    pub fn reset_prepared(&self,copies:super::sequence_materializer::SharedCopies,
        control:Option<Arc<super::preload_batch::Commands>>)->Result<()> {
        let _wake=WakeAfter(self);let mut state=self.state.lock();
        if let Some(ProducerOutcome::Unknown(reason))=&state.outcome {return Err(DataFlowError::Quarantined(reason.clone()));}
        if !self.ready() || state.source.as_ref().is_some_and(|source|
            !matches!(source,Source::Prepared {copies:current,..} if Arc::ptr_eq(current,&copies))) {
            return Err(DataFlowError::Busy("materialization preparation still owns its fence".into()));
        }
        state.source=Some(Source::Prepared {copies,control});state.outcome=None;self.ready.store(false,Ordering::Release);Ok(())
    }
    pub fn has_prepared(&self)->bool {matches!(self.state.lock().source,Some(Source::Prepared {..}))}
    pub fn prepared_failure(&self,error:&DataFlowError) {
        let DataFlowError::Quarantined(reason)=error else {return;};
        let mut state=self.state.lock();
        if matches!(state.source,Some(Source::Prepared {..})) {state.outcome=Some(ProducerOutcome::Unknown(reason.clone()));self.ready.store(true,Ordering::Release);}
    }
    pub fn reset_sequence(&self,sequence:Arc<super::sequence_materializer::SequenceFence>)->Result<()> {let _wake=WakeAfter(self);
        let mut state=self.state.lock();
        if state.source.is_some() || state.outcome.is_some() || !self.ready() {
            return Err(DataFlowError::Busy("native sequence phase has not drained".into()));
        }
        // IO may already be submitted. Cancellation must not discard its only
        // completion watcher while transitioning between waves.
        state.source=Some(Source::Sequence(sequence.consumer()));self.ready.store(false,Ordering::Release);Ok(())
    }
    /// The original job serializes continuations. Keep the sequence owned by
    /// this fence across async advancement, including newly submitted waves;
    /// the watcher never depends on a second IO pointer in the caller.
    /// A final Complete retains target leases until the owner calls take/drops.
    pub async fn advance_sequence(&self)->Result<bool> {
        let sequence={
            let state=self.state.lock();
            if !self.ready() {return Err(DataFlowError::Busy("native fence incomplete".into()));}
            match state.outcome.as_ref() {
                Some(ProducerOutcome::Unknown(reason))=>return Err(DataFlowError::Quarantined(reason.clone())),
                Some(ProducerOutcome::Cancelled)=>return Err(DataFlowError::Cancelled),
                Some(ProducerOutcome::Complete)=>(),
                None=>return Err(DataFlowError::Stale("native outcome already consumed".into()))}
            match &state.source {
                Some(Source::Sequence(sequence))=>sequence.fence()?.clone(),
                _=>return Err(DataFlowError::Invalid("not a sequence fence".into()))}
        };
        if self.rejected.load(Ordering::Acquire) {return Err(DataFlowError::Stale("native predecessor did not commit".into()));}
        self.scope.check()?;
        let done=match sequence.advance().await {
            Ok(done)=>done,
            Err(error)=>{
                if let DataFlowError::Quarantined(reason)=&error {
                    let mut state=self.state.lock();
                    state.outcome=Some(ProducerOutcome::Unknown(reason.clone()));
                }
                return Err(error);
            }};
        if !done {
            let mut state=self.state.lock();
            if !matches!(&state.source,Some(Source::Sequence(current)) if current.is_fence(&sequence)) {
                return Err(DataFlowError::Quarantined("sequence owner changed during continuation".into()));
            }
            state.outcome=None;self.ready.store(false,Ordering::Release);
            drop(state);self.notify();
        }
        Ok(done)
    }
    /// Release a physically fenced sequence after reference installation or
    /// safe abort. Cancellation does not revoke cleanup authority, while an
    /// unknown completion must retain the original source for quarantine.
    pub fn retire_materialization(&self)->Result<()> {
        let mut state=self.state.lock();
        if state.source.is_none() {return Ok(());}
        if !matches!(state.source,Some(Source::Sequence(_)|Source::Prepared {..})) {
            return Err(DataFlowError::Invalid("not a sequence fence".into()));
        }
        if !self.ready() {return Err(DataFlowError::Busy("native fence incomplete".into()));}
        match state.outcome.as_ref() {
            Some(ProducerOutcome::Unknown(reason))=>return Err(DataFlowError::Quarantined(reason.clone())),
            Some(ProducerOutcome::Complete|ProducerOutcome::Cancelled)=>(),
            None=>return Err(DataFlowError::Stale("native outcome absent".into()))}
        let source=state.source.take();state.outcome=None;
        drop(state);drop(source);Ok(())
    }
    pub fn has_sequence(&self)->bool {matches!(&self.state.lock().source,Some(Source::Sequence(_)))}
    pub fn tensor_remote(scope:Arc<RequestScope>,remote:super::tensor_remote::TensorRemoteFence)->Arc<Self> {
        Self::with_source(scope,Some(Source::TensorRemote(remote)))
    }
    pub fn export_remote(&self,channel:std::net::TcpStream)->Result<crate::memory::RemoteDescriptor> {let _wake=WakeAfter(self);
        self.scope.check()?;
        match self.state.lock().source.as_mut() {
            Some(Source::TensorRemote(remote))=>remote.export(channel),
            Some(Source::Remote(remote))=>remote.export(channel),
            _=>Err(DataFlowError::Invalid("not a remote source job".into()))}
    }
    pub fn export_pool(&self,channel:UnixStream)->Result<crate::memory::PoolDescriptor> {let _wake=WakeAfter(self);
        self.scope.check()?;
        if self.rejected.load(Ordering::Acquire) {return Err(DataFlowError::Cancelled);}
        match self.state.lock().source.as_mut() {
            Some(Source::Pool(pool))=>pool.export(channel),
            _=>Err(DataFlowError::Stale("not an active pool grant".into()))}
    }
    pub fn export_host(&self,participant:RankComponent,channel:UnixStream)->Result<crate::memory::HostIpcDescriptor> {let _wake=WakeAfter(self);
        struct Timing {start:Instant,mono:u64,locked:Option<Duration>,owner:u64,request:u64,participant:RankComponent}
        impl Drop for Timing {fn drop(&mut self) {if let Some(locked)=self.locked {
            eprintln!("[detail.mm.host_fence] owner={} request={} rank={} component={} begin_mono={:.9} lock_wait_ms={:.6} action_ms={:.6}",
                self.owner,self.request,self.participant.rank,self.participant.component,self.mono as f64/1e9,locked.as_secs_f64()*1000.,
                (self.start.elapsed()-locked).as_secs_f64()*1000.);
        }}}
        static DIAGNOSTICS:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
        // Declared before the state guard: diagnostic output runs unlocked.
        let mut timing=DIAGNOSTICS.get_or_init(||std::env::var("OMNI_FLOW_MM_RPC_DIAGNOSTICS").as_deref()==Ok("1"))
            .then(||Timing {start:Instant::now(),mono:crate::util::monotonic_ns(),locked:None,owner:self.scope.owner().id,request:self.scope.request(),participant});
        self.scope.check()?;
        if self.rejected.load(Ordering::Acquire) {return Err(DataFlowError::Cancelled);}
        let mut state=self.state.lock();
        if let Some(timing)=&mut timing {timing.locked=Some(timing.start.elapsed());}
        match state.source.as_mut() {
            Some(Source::Ranks(ranks))=>ranks.export_host(participant,channel),
            Some(Source::Tensor(tensor))=>tensor.export_host(participant,channel),
            source=>{
                if participant!=(RankComponent {rank:0,component:0}) {return Err(DataFlowError::Invalid("Host tensor participant must be 0:0".into()));}
                match source {
                    Some(Source::Reader(reader))=>reader.export_host(channel),
                    Some(Source::HostReader(reader))=>reader.read.export_ipc(channel),
                    _=>Err(DataFlowError::Invalid("job has no Host tensor grant".into()))}
            }}
    }
    pub(super) fn physical_participants(&self)->Result<Vec<RankComponent>> {
        self.scope.check()?;
        match self.state.lock().source.as_ref() {
            Some(Source::Ranks(ranks))=>Ok(ranks.physical_participants()),
            _=>Err(DataFlowError::Stale("request writer already drained".into()))}
    }
    pub fn ready(&self)->bool {self.ready.load(Ordering::Acquire)}
    // Rejection may arrive after the physical outcome was already Complete.
    // It revokes publication without changing that real completion evidence.
    pub fn publishable(&self)->bool {
        !self.rejected.load(Ordering::Acquire) && matches!(self.state.lock().outcome,Some(ProducerOutcome::Complete))
    }
    pub fn reject(&self) {let _wake=WakeAfter(self);self.rejected.store(true,Ordering::Release);}
    pub fn export(&self,participant:RankComponent,channel:UnixStream)->Result<DeviceIpcDescriptor> {let _wake=WakeAfter(self);
        self.scope.check()?;
        if self.rejected.load(Ordering::Acquire) {return Err(DataFlowError::Cancelled);}
        match self.state.lock().source.as_mut() {
            Some(Source::Tensor(tensor))=>tensor.export(participant,channel),
            Some(Source::Reader(reader))=>{
                if participant!=(RankComponent {rank:0,component:0}) {return Err(DataFlowError::Invalid("reader participant must be 0:0".into()));}
                reader.export(channel)
            },
            Some(Source::Ranks(ranks))=>ranks.export_ipc(participant,channel),
            _=>Err(DataFlowError::Stale("producer already drained or absent".into()))}
    }
    pub fn poll(&self,cancelled:bool) {
        let mut cx=crate::memory::PollContext {waker:std::task::Waker::noop(),sampling:false};self.poll_with(cancelled,&mut cx);
    }
    pub fn poll_with(&self,cancelled:bool,cx:&mut crate::memory::PollContext<'_>) {
        self.register_waker(cx.waker);
        if self.ready() {return;}
        let mut state=self.state.lock();
        // Another poll/take may have completed while this poll waited for the
        // lock. Never poll a consumed source or overwrite its terminal outcome.
        if self.ready() {return;}
        let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let cancelled=cancelled || self.rejected.load(Ordering::Acquire);
            match state.source.as_mut().expect("pending native source") {
                Source::Computation(computation)=>computation.poll(cancelled),
                Source::Sequence(sequence)=>sequence.poll_with(cancelled || self.scope.check().is_err(), cx),
                Source::Prepared {copies,control}=>{
                    let cancelled=cancelled || control.as_ref().is_some_and(|control|control.poll().is_err()) || self.scope.check().is_err();
                    match copies.try_lock() {
                        Some(mut copies)=>{if cancelled {copies.cancel();}copies.poll_with(cx).map(super::sequence_materializer::producer_outcome)},
                        None=>{cx.sampling = true; Poll::Pending}}
                },
                Source::TensorRemote(remote)=>remote.poll_with(cancelled,cx),
                Source::Remote(remote)=>remote.poll_with(cancelled,cx),
                Source::Tensor(tensor)=>tensor.poll_with(cancelled,cx),
                Source::Pool(pool)=>{if cancelled {pool.cancel();}pool.poll_with(cx)},
                Source::HostReader(reader)=>{if cancelled {reader.read.cancel();}reader.read.poll_with(cx)},
                Source::Reader(reader)=>{if cancelled {reader.cancel();}reader.poll_with(cx)},
                Source::Ranks(ranks)=>{if cancelled {ranks.cancel();}ranks.poll_with(cx)}}
        })).unwrap_or_else(|_|Poll::Ready(ProducerOutcome::Unknown("native event query unwound".into())));
        if let Poll::Ready(outcome)=outcome {
            if matches!(outcome,ProducerOutcome::Unknown(_)) {
                match state.source.as_mut() {
                    Some(Source::Reader(reader))=>reader.quarantine(),
                    Some(Source::Ranks(ranks))=>ranks.mark_quarantined(),
                    _=>()}
            }
            state.outcome=Some(outcome);self.ready.store(true,Ordering::Release);
        }
    }
    pub fn take(&self)->Result<Option<RequestRankWrites>> {
        let mut state=self.state.lock();
        if !self.ready() {return Err(DataFlowError::Busy("native fence incomplete".into()));}
        // Unknown is a retained physical obligation, not a consumed receipt.
        // Keep both source and outcome available to the original quarantined
        // job; neither retry nor cancellation can make this safe to retire.
        if let Some(ProducerOutcome::Unknown(reason))=&state.outcome {
            return Err(DataFlowError::Quarantined(reason.clone()));
        }
        let outcome=state.outcome.take().ok_or_else(||DataFlowError::Stale("native outcome already consumed".into()))?;
        let source=state.source.take();
        drop(state);
        // Physical cleanup may call foreign code or wait on a completion
        // channel. Keep every source destructor outside the fence state lock.
        let ranks=match source {
            Some(Source::Ranks(ranks))=>Some(ranks),
            Some(Source::Remote(mut remote))=>{remote.finish().map_err(|e|DataFlowError::Quarantined(e.to_string()))?;None},
            Some(Source::TensorRemote(mut remote))=>{remote.finish().map_err(|e|DataFlowError::Quarantined(e.to_string()))?;None},
            source=>{drop(source);None}};
        match outcome {
            ProducerOutcome::Unknown(reason)=>return Err(DataFlowError::Quarantined(reason)),
            ProducerOutcome::Cancelled=>return Err(DataFlowError::Cancelled),
            ProducerOutcome::Complete=>()}
        if self.rejected.load(Ordering::Acquire) {return Err(DataFlowError::Stale("native predecessor did not commit".into()));}
        self.scope.check()?;Ok(ranks)
    }
}

#[cfg(test)]mod tests {
    use super::*;
    use crate::{global_param::local_transport::LocalTransport,memory::{Location,StorageMedium,ImportedHostRead},global_param::replicas::ReplicaLease};
    fn fixture()->(Arc<ReplicaStore>,PageIdentity,ReplicaKey,Arc<RequestScope>) {
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let transport=Arc::new(LocalTransport::default());transport.register_location(key.location.clone(),4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport));let page=PageIdentity {parameter:"history".into(),revision:"r".into(),schema:"s".into(),component:"tokens".into(),page_id:1};
        drop(omni_native_runtime::task::block_on(store.initialize(&page,&key,&[9;8])).unwrap());
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));(store,page,key,scope)
    }
    #[test]
    fn physical_source_is_consumed_once_before_rearm_and_drops_outside_state_lock() {
        use super::super::sequence_materializer::{SequenceFence,SequenceMaterialization};
        use crate::memory::ReadOutcome;
        use std::sync::atomic::AtomicUsize;
        struct Probe {fence:Arc<Mutex<std::sync::Weak<NativeFence>>>,drops:Arc<AtomicUsize>,cancelled:bool}
        impl SequenceMaterialization for Probe {
            fn cancel(&mut self) {self.cancelled=true;}
            fn poll(&mut self)->Poll<ReadOutcome> {
                Poll::Ready(if self.cancelled {ReadOutcome::Cancelled} else {ReadOutcome::Complete})
            }
            fn finish(&mut self)->crate::global_param::transfers::sequence_materializer::MaterializerFuture<'_,()> {Box::pin(async {Ok(())})}
        }
        impl Drop for Probe {fn drop(&mut self) {
            if let Some(fence)=self.fence.lock().upgrade() {
                assert!(fence.state.try_lock().is_some(),"physical destructor runs outside fence state lock");
            }
            self.drops.fetch_add(1,Ordering::SeqCst);
        }}
        let (_,_,_,scope)=fixture();let owner=Arc::new(Mutex::new(std::sync::Weak::new()));
        let drops=Arc::new(AtomicUsize::new(0));
        let wave=||SequenceFence::new(Box::new(Probe {fence:owner.clone(),drops:drops.clone(),cancelled:false}));
        let fence=NativeFence::sequence(scope,wave());*owner.lock()=Arc::downgrade(&fence);
        assert!(matches!(fence.take(),Err(DataFlowError::Busy(_))));
        assert!(matches!(fence.reset_sequence(wave()),Err(DataFlowError::Busy(_))));
        fence.poll(false);assert!(fence.publishable());
        assert!(matches!(fence.reset_sequence(wave()),Err(DataFlowError::Busy(_))));
        assert!(fence.take().unwrap().is_none());assert!(!fence.publishable());
        assert_eq!(drops.load(Ordering::SeqCst),3);
        fence.poll(true);assert!(matches!(fence.take(),Err(DataFlowError::Stale(_))));
        fence.reset_sequence(wave()).unwrap();assert!(!fence.ready());
        fence.poll(true);assert!(fence.ready());assert!(!fence.publishable());
        assert!(matches!(fence.take(),Err(DataFlowError::Cancelled)));
        assert_eq!(drops.load(Ordering::SeqCst),4);
    }
    #[test]
    fn sequence_continuation_keeps_one_owner_across_waves_and_physical_failure() {
        use super::super::sequence_materializer::{SequenceFence,SequenceMaterialization,MaterializerFuture};
        use crate::memory::ReadOutcome;
        use std::sync::atomic::AtomicUsize;
        struct Waves {gate:Arc<AtomicBool>,drops:Arc<AtomicUsize>,owner:Arc<Mutex<std::sync::Weak<NativeFence>>>,
            mode:usize,wave:usize,cancelled:bool,_lease:Arc<ReplicaLease>}
        impl SequenceMaterialization for Waves {
            fn cancel(&mut self) {self.cancelled=true;}
            fn poll(&mut self)->Poll<ReadOutcome> {
                if !self.gate.load(Ordering::Acquire) {return Poll::Pending;}
                Poll::Ready(if self.mode==2 {ReadOutcome::Unknown("uncertain DMA".into())}
                    else if self.mode==3 {ReadOutcome::FailedSafe("confirmed failure".into())}
                    else if self.cancelled {ReadOutcome::Cancelled} else {ReadOutcome::Complete})
            }
            fn finish(&mut self)->MaterializerFuture<'_,()> {panic!("advance owns wave completion")}
            fn advance(&mut self)->MaterializerFuture<'_,bool> {Box::pin(async move {
                self.wave+=1;
                if self.wave==1 {self.gate.store(false,Ordering::Release);Ok(false)} else {Ok(true)}
            })}
        }
        impl Drop for Waves {fn drop(&mut self) {
            if let Some(owner)=self.owner.lock().upgrade() {assert!(owner.state.try_lock().is_some());}
            self.drops.fetch_add(1,Ordering::SeqCst);
        }}
        for mode in 0..4 {omni_native_runtime::task::block_on(async {
            let (store,page,key,scope)=fixture();let gate=Arc::new(AtomicBool::new(false));
            let drops=Arc::new(AtomicUsize::new(0));let owner=Arc::new(Mutex::new(std::sync::Weak::new()));
            let fence=NativeFence::sequence(scope.clone(),SequenceFence::new(Box::new(Waves {
                gate:gate.clone(),drops:drops.clone(),owner:owner.clone(),mode,wave:0,cancelled:false,_lease:Arc::new(store.acquire(&page,&key).unwrap())})));
            *owner.lock()=Arc::downgrade(&fence);
            assert!(fence.has_sequence());
            assert!(matches!(fence.advance_sequence().await,Err(DataFlowError::Busy(_))));
            assert!(matches!(fence.retire_materialization(),Err(DataFlowError::Busy(_))));
            gate.store(true,Ordering::Release);
            if mode==2 {scope.cancel();}
            fence.poll(mode==2);
            if mode==2 {assert!(matches!(fence.advance_sequence().await,Err(DataFlowError::Quarantined(_))));}
            else if mode==3 {assert!(matches!(fence.advance_sequence().await,Err(DataFlowError::Transfer(_))));}
            else {
                assert!(!fence.advance_sequence().await.unwrap());
                assert!(!fence.ready());assert!(fence.has_sequence());
                if mode==1 {scope.cancel();}
                fence.poll(mode==1);assert!(!fence.ready(),"cancel cannot fake physical completion");
                assert_eq!(drops.load(Ordering::SeqCst),0);
                gate.store(true,Ordering::Release);fence.poll(mode==1);
                if mode==1 {assert!(matches!(fence.advance_sequence().await,Err(DataFlowError::Cancelled)));}
                else {
                    assert!(fence.advance_sequence().await.unwrap());
                    assert_eq!(drops.load(Ordering::SeqCst),0,"completed target leases stay with original fence");
                    fence.take().unwrap();assert!(!fence.has_sequence());
                    assert!(matches!(fence.advance_sequence().await,Err(DataFlowError::Stale(_))));
                }
            }
            if mode==2 {
                // Generic completion and cancellation must preserve the same
                // unknown IO owner, not consume it before returning the error.
                for cancelled in [false,true] {
                    if cancelled {scope.cancel();}
                    fence.poll(cancelled);
                    assert!(matches!(fence.take(),Err(DataFlowError::Quarantined(_))));
                    assert!(matches!(fence.retire_materialization(),Err(DataFlowError::Quarantined(_))));
                    assert!(fence.has_sequence());assert_eq!(drops.load(Ordering::SeqCst),0);
                    assert!(matches!(store.evict(&page,&key).await,Err(DataFlowError::Busy(_))),
                        "unknown completion must keep the actual cached slot protected");
                }
            } else {
                fence.retire_materialization().unwrap();fence.retire_materialization().unwrap();
                assert!(!fence.has_sequence());assert_eq!(drops.load(Ordering::SeqCst),1);
            }
            drop(fence);assert_eq!(drops.load(Ordering::SeqCst),1);
        });}
    }
    #[test]
    fn completed_sequence_pins_target_through_reference_capacity_wait() {omni_native_runtime::task::block_on(async {
        use super::super::sequence_materializer::{SequenceFence,SequenceMaterialization,MaterializerFuture};
        use crate::{global_param::request_refs::GlobalRequestRefs,memory::ReadOutcome};
        struct HeldTarget(Arc<ReplicaLease>,Arc<std::sync::atomic::AtomicUsize>);
        impl SequenceMaterialization for HeldTarget {
            fn poll(&mut self)->Poll<ReadOutcome> {Poll::Ready(ReadOutcome::Complete)}
            fn cancel(&mut self) {}
            fn finish(&mut self)->MaterializerFuture<'_,()> {Box::pin(async move {
                self.1.fetch_add(1,Ordering::SeqCst);self.0.validate_read()
            })}
        }
        let (store,page,key,scope)=fixture();let mut other_page=page.clone();other_page.page_id=2;
        drop(store.initialize(&other_page,&key,&[3;8]).await.unwrap());
        let refs=GlobalRequestRefs::new_with_reference_limit(1,16,1,store.clone()).unwrap();
        refs.bind_owner(scope.owner(),Arc::new(AtomicBool::new(false))).unwrap();
        let blocker=Arc::new(RequestScope::new(scope.owner(),2,Arc::new(AtomicBool::new(false))));
        drop(refs.acquire_batch(&blocker,&[(other_page,key.clone())]).unwrap());
        let finishes=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let fence=NativeFence::sequence(scope.clone(),SequenceFence::new(Box::new(HeldTarget(Arc::new(store.acquire(&page,&key).unwrap()),finishes.clone()))));
        fence.poll(false);assert!(fence.advance_sequence().await.unwrap());
        let attempted=refs.acquire_common_prefix(&scope,&[vec![(page.clone(),key.clone())]]);
        let ticket=match attempted {Err(DataFlowError::DeviceCapacity(ticket))=>ticket,other=>panic!("expected reference capacity ticket, got {other:?}")};
        assert!(ticket.unchanged());
        for _ in 0..8 {assert!(fence.advance_sequence().await.unwrap());}
        assert_eq!(finishes.load(Ordering::SeqCst),1,"reference-only retries must not repeat publication");
        assert!(store.evict(&page,&key).await.is_err(),"completed IO must retain target while request references are full");
        blocker.cancel();refs.release_request(scope.owner(),2).unwrap();
        assert!(!ticket.unchanged(),"reference release must wake the parked installer");
        assert_eq!(refs.acquire_common_prefix(&scope,&[vec![(page.clone(),key.clone())]]).unwrap(),1);
        fence.retire_materialization().unwrap();
        assert!(store.evict(&page,&key).await.is_err(),"reference installation precedes fence release");
        assert_eq!(refs.borrow_batch(&scope,&[(page.clone(),key.clone())]).unwrap()[0].read().unwrap(),vec![9;8]);
        scope.cancel();refs.release_request(scope.owner(),scope.request()).unwrap();
        store.evict(&page,&key).await.unwrap();
    })}
    #[test]
    fn rejected_host_export_before_exposure_releases_original_replica_lease() {
        let (store,page,key,scope)=fixture();
        let leases=vec![Arc::new(store.acquire(&page,&key).unwrap())];
        let mut read=ReplicaLease::prepare_host_read(&leases).unwrap();
        read.cancel(); // The native grant rejected admission before exposing any view.
        let fence=NativeFence::host_reader(scope,leases,read);
        let (server,_client)=UnixStream::pair().unwrap();
        assert!(matches!(fence.export_host(RankComponent {rank:0,component:0},server),Err(DataFlowError::Cancelled)));
        drop(fence);
        omni_native_runtime::task::block_on(store.evict(&page,&key)).unwrap();
        assert!(store.acquire(&page,&key).is_err());
    }

    #[test]
    fn replacing_foreign_waker_drops_it_outside_the_fence_lock() {
        struct Reenter(std::sync::Weak<NativeFence>,Arc<AtomicBool>);
        impl std::task::Wake for Reenter {fn wake(self:Arc<Self>) {}}
        impl Drop for Reenter {fn drop(&mut self) {
            let fence=self.0.upgrade().unwrap();
            assert!(fence.wake.try_lock().is_some(),"Waker destructor called under fence lock");
            self.1.store(true,Ordering::Release);
        }}
        let (_,_,_,scope)=fixture();let fence=NativeFence::new(scope,None).unwrap();
        let dropped=Arc::new(AtomicBool::new(false));
        let waker=std::task::Waker::from(Arc::new(Reenter(Arc::downgrade(&fence),dropped.clone())));
        fence.register_waker(&waker);drop(waker);assert!(!dropped.load(Ordering::Acquire));
        fence.register_waker(std::task::Waker::noop());assert!(dropped.load(Ordering::Acquire));
    }
    #[test]
    fn host_socket_wait_has_no_timer_and_attach_close_wake_the_original_owner() {
        use std::sync::atomic::AtomicUsize;
        struct Count(AtomicUsize);impl std::task::Wake for Count {
            fn wake(self:Arc<Self>) {self.0.fetch_add(1,Ordering::SeqCst);}
        }
        let (store,page,key,scope)=fixture();let leases=vec![Arc::new(store.acquire(&page,&key).unwrap())];
        let read=ReplicaLease::prepare_host_read(&leases).unwrap();let fence=NativeFence::host_reader(scope.clone(),leases,read);
        let count=Arc::new(Count(AtomicUsize::new(0)));let waker=std::task::Waker::from(count.clone());
        let mut cx=crate::memory::PollContext {waker:&waker,sampling:false};
        fence.poll_with(false,&mut cx);assert!(!fence.ready());assert!(!cx.sampling);
        let (server,client)=UnixStream::pair().unwrap();let descriptor=fence.export_host(RankComponent {rank:0,component:0},server).unwrap();
        assert_eq!(count.0.load(Ordering::SeqCst),1,"attach wakes a waiter which had no socket yet");
        let mut imported=unsafe {ImportedHostRead::open(descriptor,client).unwrap()};
        fence.poll_with(false,&mut cx);assert!(!cx.sampling);assert!(!fence.ready());
        scope.cancel();fence.poll_with(true,&mut cx);assert!(!fence.ready());assert!(omni_native_runtime::task::block_on(store.evict(&page,&key)).is_err());
        let before=count.0.load(Ordering::SeqCst);unsafe {imported.close().unwrap();}
        let deadline=Instant::now()+Duration::from_secs(3);
        while count.0.load(Ordering::SeqCst)==before {assert!(Instant::now()<deadline,"completion lost wake");std::thread::yield_now();}
        fence.poll_with(true,&mut cx);assert!(fence.ready());assert!(!cx.sampling);
        assert!(matches!(fence.take(),Err(DataFlowError::Cancelled)));drop(fence);omni_native_runtime::task::block_on(store.evict(&page,&key)).unwrap();
    }
    #[test]
    fn cancellation_between_next_wave_submit_and_rearm_still_drains_real_host_grant() {
        use super::super::sequence_materializer::{SequenceFence,SequenceMaterialization};
        use crate::memory::{HostRead,ReadOutcome};
        struct Wave {read:HostRead,_leases:Vec<Arc<ReplicaLease>>}
        impl SequenceMaterialization for Wave {
            fn cancel(&mut self) {self.read.cancel();}
            fn poll(&mut self)->Poll<ReadOutcome> {self.read.poll().map(|outcome|match outcome {
                ProducerOutcome::Complete=>ReadOutcome::Complete,ProducerOutcome::Cancelled=>ReadOutcome::Cancelled,ProducerOutcome::Unknown(reason)=>ReadOutcome::Unknown(reason)})}
            fn finish(&mut self)->crate::global_param::transfers::sequence_materializer::MaterializerFuture<'_,()> {Box::pin(async {Ok(())})}
        }
        let (store,page,key,scope)=fixture();let events=NativeFence::new(scope.clone(),None).unwrap();events.take().unwrap();
        let leases=vec![Arc::new(store.acquire(&page,&key).unwrap())];let mut read=ReplicaLease::prepare_host_read(&leases).unwrap();
        let (server,client)=UnixStream::pair().unwrap();let descriptor=read.export_ipc(server).unwrap();let mut imported=unsafe {ImportedHostRead::open(descriptor,client).unwrap()};
        let wave=SequenceFence::new(Box::new(Wave {read,_leases:leases}));
        scope.cancel();events.reset_sequence(wave).unwrap();events.poll(true);assert!(!events.ready(),"cancel cannot complete the next real grant");
        assert!(omni_native_runtime::task::block_on(store.evict(&page,&key)).is_err());unsafe {imported.close().unwrap();}crate::memory::await_poll(||{events.poll(true);if events.ready() {Poll::Ready(())} else {Poll::Pending}});assert!(events.ready());
        assert!(matches!(events.take(),Err(DataFlowError::Cancelled)));drop(events);omni_native_runtime::task::block_on(store.evict(&page,&key)).unwrap();
    }
    #[test]fn allocation_retirement_after_real_complete_before_seal_does_not_wait_for_content_ids() {
        use crate::global_param::{request_refs::GlobalRequestRefs,replicas::AllocationPlan};
        let (store,_,key,_)=fixture();
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:16,max_active_bytes:64,aging_ms:100}).unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,16,store).unwrap());let owner=scheduler.open_owner().unwrap();
        scheduler.bind_owner_resources(owner,|closed|{refs.bind_owner(owner,closed)?;Ok(Arc::new(()))}).unwrap();
        scheduler.submit_allocation_request(owner,1,vec![(1,AllocationPlan {target:key,page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()})],refs.clone()).unwrap();
        let until=Instant::now()+Duration::from_secs(5);
        while !matches!(scheduler.poll_request(owner,1).unwrap()[0].status,TransferStatus::Prepared {..}) {assert!(Instant::now()<until);std::thread::yield_now();}
        scheduler.submit_native_producer(owner,1,2,ProducerPlan {allocation_operation:1,pages:vec![],ranks:vec![crate::global_param::request_refs::RankSelection {participant:RankComponent {rank:0,component:0},branch:0,indices:vec![0]}]},refs.clone()).unwrap();
        let (server,client)=UnixStream::pair().unwrap();let descriptor=scheduler.export_native_host(owner,1,2,RankComponent {rank:0,component:0},server).unwrap();
        let mut writer=unsafe {crate::memory::ImportedHostWrite::open(descriptor,client)}.unwrap();unsafe {writer.close().unwrap();}
        loop {let ready={let state=scheduler.shared.state.lock();let id=requests::operation_job(&state,owner,1,2).unwrap();
            state.jobs[&id].pending.as_ref().unwrap().plan.native_events().unwrap().ready()};
            if ready {break;}assert!(Instant::now()<until);std::thread::yield_now();}
        loop {match scheduler.release_prepared_allocation(owner,1,1,&refs) {Ok(())=>break,Err(DataFlowError::Busy(_))=>(),Err(e)=>panic!("{e}")}
            assert!(Instant::now()<until,"completed unsealed producer blocked retirement");std::thread::yield_now();}
        assert_eq!(refs.private_reserved_pages(),0);assert!(scheduler.request_scopes(&[(owner,1)]).unwrap()[0].check().is_ok());
        scheduler.close_owner(owner).unwrap();
    }
    #[test]fn growth_and_grant_rollover_use_original_scope_and_charge_only_delta() {
        use crate::global_param::{request_refs::{GlobalRequestRefs,RankSelection},replicas::AllocationPlan};
        let backend=Arc::new(LocalTransport::default());
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"growth".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(key.location.clone(),400,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend));
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:16,reserved_demand:1,max_records:32,max_active_bytes:3200,aging_ms:100}).unwrap();
        let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,32,400,store).unwrap());let owner=scheduler.open_owner().unwrap();
        scheduler.bind_owner_resources(owner,|closed|{refs.bind_owner(owner,closed)?;Ok(Arc::new(()))}).unwrap();
        let wait_for=|operation,predicate:&dyn Fn(&TransferStatus)->bool| {let until=Instant::now()+Duration::from_secs(5);
            while !scheduler.poll_request(owner,1).unwrap().iter().any(|r|r.operation==operation && predicate(&r.status)) {assert!(Instant::now()<until);std::thread::yield_now();}};
        let allocate=|operation,count| {scheduler.submit_allocation_request(owner,1,vec![(operation,AllocationPlan {target:key.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:count, cow_copy_bytes: Vec::new()})],refs.clone()).unwrap();
            wait_for(operation,&|s|matches!(s,TransferStatus::Prepared {..}));};
        allocate(1,300);
        let participant=RankComponent {rank:0,component:0};let mut imports=Vec::new();
        for (operation,allocation,indices) in [(2,1,(0..256).collect::<Vec<_>>()),(3,1,(256..300).collect())] {
            scheduler.submit_native_producer(owner,1,operation,ProducerPlan {allocation_operation:allocation,pages:vec![],ranks:vec![RankSelection {participant,branch:0,indices}]},refs.clone()).unwrap();
            let (server,client)=UnixStream::pair().unwrap();let descriptor=scheduler.export_native_host(owner,1,operation,participant,server).unwrap();
            imports.push(unsafe {crate::memory::ImportedHostWrite::open(descriptor,client)}.unwrap());
            scheduler.seal_native_producer_subset(owner,1,operation,vec![],vec![]).unwrap();
        }
        // A new allocation operation adds a delta, without mutating either
        // already-exported fixed grant or replacing the canonical request.
        allocate(4,100);assert_eq!(refs.private_reserved_pages(),400);
        allocate(4,100);assert_eq!(refs.private_reserved_pages(),400,"delta replay must not re-charge");
        assert!(scheduler.poll_request(owner,1).unwrap().iter().filter(|r|[2,3].contains(&r.operation)).all(|r|!matches!(r.status,TransferStatus::NativeProduced {..})));
        for writer in &mut imports {unsafe {writer.close().unwrap();}}
        for operation in [2,3] {wait_for(operation,&|s|matches!(s,TransferStatus::NativeProduced {..}));}
        scheduler.release_prepared_allocation(owner,1,1,&refs).unwrap();assert_eq!(refs.private_reserved_pages(),100);
        allocate(5,300);assert_eq!(refs.private_reserved_pages(),400);
        assert!(scheduler.request_scopes(&[(owner,1)]).unwrap()[0].check().is_ok());
        for operation in [4,5] {scheduler.release_prepared_allocation(owner,1,operation,&refs).unwrap();}
        assert_eq!(refs.private_reserved_pages(),0);scheduler.close_owner(owner).unwrap();
    }
    #[test]fn aligned_grant_rejects_missing_or_misaligned_components_before_any_pin() {
        use crate::global_param::{request_refs::{GlobalRequestRefs,RankSelection},replicas::AllocationPlan,allocation_group::{AllocationGroup,AllocationBranch}};
        use crate::Transport;
        let backend=Arc::new(LocalTransport::default());
        let keys:Vec<_>=["k","v"].into_iter().map(|pool|ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}}).collect();
        for key in &keys {backend.register_location(key.location.clone(),4,8).unwrap();}
        backend.bind_aligned_group(&keys.iter().map(|k|k.location.clone()).collect::<Vec<_>>()).unwrap();
        let store=Arc::new(ReplicaStore::new(backend));let refs=Arc::new(GlobalRequestRefs::new(1,32,store.clone()).unwrap());
        let scheduler=PhysicalTransfers::new(1,store,TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:64,aging_ms:100}).unwrap();
        let owner=scheduler.open_owner().unwrap();scheduler.bind_owner_resources(owner,|closed|{refs.bind_owner(owner,closed)?;Ok(Arc::new(()))}).unwrap();
        let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        scheduler.submit_allocation_groups(owner,1,vec![(1,AllocationGroup {persistent_workspace:false,reuse:None,aligned:true,branches:keys.iter().enumerate().map(|(branch,key)|AllocationBranch {branch:branch as u64,plan:AllocationPlan {target:key.clone(),page_bytes:8,read_pages:vec![].into(),cow_sources:vec![],scratch_pages:2, cow_copy_bytes: Vec::new()}}).collect()})],refs.clone()).unwrap();
        let until=Instant::now()+Duration::from_secs(5);
        while !matches!(scheduler.poll_request(owner,1).unwrap()[0].status,TransferStatus::PreparedGroup {..}) {assert!(Instant::now()<until);std::thread::yield_now();}
        let group=refs.borrow_allocation_group(&scope,1).unwrap();
        let selection=|branch,index|RankSelection {participant:RankComponent {rank:0,component:branch as u32},branch,indices:vec![index]};
        assert!(matches!(group.prepare_rank_writes(vec![selection(0,0)]),Err(DataFlowError::Invalid(_))));
        assert!(matches!(group.prepare_rank_writes(vec![selection(0,0),selection(1,1)]),Err(DataFlowError::Invalid(_))));
        // Every writer purpose rejects invalid coverage before native pins.
        let mut repeated=selection(0,0);repeated.indices.push(0);
        let mut empty=selection(0,0);empty.indices.clear();
        let invalid=vec![
            vec![], vec![empty.clone()],
            vec![empty,selection(1,0)],
            vec![selection(0,0),selection(0,0),selection(1,0)],
            vec![repeated,selection(1,0)],
            vec![selection(0,2),selection(1,2)],
            vec![selection(2,0)],
            vec![selection(0,0)],
            vec![selection(0,0),selection(1,1)],
        ];
        for selections in invalid {
            for purpose in 0..4 {
                let result=match purpose {
                    0=>group.prepare_rank_writes(selections.clone()),
                    1=>group.prepare_request_writes(selections.clone()),
                    _=>group.prepare_publication_fences(selections.clone(),purpose==3)};
                assert!(matches!(result,Err(DataFlowError::Invalid(_))));
            }
        }
        let mut complete=group.prepare_rank_writes(vec![selection(0,0),selection(1,0)]).unwrap();complete.cancel();
        assert_eq!(complete.poll(),std::task::Poll::Ready(crate::memory::ProducerOutcome::Cancelled));
        drop(complete);drop(group);scheduler.release_prepared_allocation(owner,1,1,&refs).unwrap();assert_eq!(refs.private_reserved_pages(),0);
        scheduler.close_owner(owner).unwrap();
    }
    #[test]
    fn rejected_unsealed_producer_uses_actual_completion_before_retirement() {
        use crate::global_param::{request_refs::{GlobalRequestRefs,RankSelection},replicas::AllocationPlan};
        for reject_before_close in [false,true] {
            let (store,_,key,_)=fixture();
            let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {
                workers:1,capacity:8,reserved_demand:1,max_records:32,max_active_bytes:64,aging_ms:100}).unwrap();
            let refs=Arc::new(GlobalRequestRefs::new(1,32,store).unwrap());let owner=scheduler.open_owner().unwrap();
            scheduler.bind_owner_resources(owner,|closed|{refs.bind_owner(owner,closed)?;Ok(Arc::new(()))}).unwrap();
            scheduler.submit_allocation_request(owner,1,vec![(1,AllocationPlan {target:key,page_bytes:8,
                read_pages:vec![].into(),cow_sources:vec![],scratch_pages:1, cow_copy_bytes: Vec::new()})],refs.clone()).unwrap();
            let until=Instant::now()+Duration::from_secs(5);
            while !matches!(scheduler.poll_request(owner,1).unwrap()[0].status,TransferStatus::Prepared {..}) {
                assert!(Instant::now()<until);std::thread::yield_now();
            }
            let pending=scheduler.prepare_staged_producer_work(owner,1,ProducerPlan {allocation_operation:1,pages:vec![],
                ranks:vec![RankSelection {participant:RankComponent {rank:0,component:0},branch:0,indices:vec![0]}]},refs.clone()).unwrap();
            let WorkPlan::Producer(work)=&pending.plan else {unreachable!()};
            assert!(work.pages.get().is_none());
            let (server,client)=UnixStream::pair().unwrap();
            let descriptor=work.events.export_host(RankComponent {rank:0,component:0},server).unwrap();
            let mut imported=unsafe {crate::memory::ImportedHostWrite::open(descriptor,client)}.unwrap();
            if reject_before_close {
                work.events.reject();work.events.poll(false);
                assert!(!work.events.ready());assert!(!pending.plan.native_ready());
                assert!(matches!(work.events.take(),Err(DataFlowError::Busy(_))),"rejection is not a physical fence");
            }
            unsafe {imported.close().unwrap();}
            while !work.events.ready() {
                work.events.poll(false);assert!(Instant::now()<until);std::thread::yield_now();
            }
            if !reject_before_close {
                assert!(work.events.publishable());
                assert!(!pending.plan.native_ready(),"unsealed successful producer waits for identity");
                work.events.reject();
            }
            assert!(work.scope.check().is_ok(),"dependency rejection must not require request cancellation");
            assert!(!work.events.publishable());
            assert!(pending.plan.native_ready(),"rejected completed producer must retire without a seal");
            assert!(matches!(work.events.take(),Err(DataFlowError::Stale(_)|DataFlowError::Cancelled)));
            drop(pending);
            scheduler.release_prepared_allocation(owner,1,1,&refs).unwrap();
            assert_eq!(refs.private_reserved_pages(),0);scheduler.close_owner(owner).unwrap();
        }
    }
    #[test]
    fn rejection_cannot_convert_unknown_external_completion_to_safe_retirement() {
        let (store,page,key,scope)=fixture();let leases=vec![Arc::new(store.acquire(&page,&key).unwrap())];
        let read=ReplicaLease::prepare_host_read(&leases).unwrap();let fence=NativeFence::host_reader(scope,leases,read);
        let (server,client)=UnixStream::pair().unwrap();
        fence.export_host(RankComponent {rank:0,component:0},server).unwrap();drop(client);
        fence.reject();fence.poll(false);
        assert!(fence.ready());assert!(!fence.publishable());
        for _ in 0..2 {assert!(matches!(fence.take(),Err(DataFlowError::Quarantined(_))));}
        assert!(omni_native_runtime::task::block_on(store.evict(&page,&key)).is_err());
        drop(fence);assert_eq!(store.snapshot(&page).unwrap()[0].readers,1);
    }
    #[test]fn held_host_reader_cancel_waits_for_actual_mapping_close() {
        let (store,page,key,scope)=fixture();let leases=vec![Arc::new(store.acquire(&page,&key).unwrap())];
        let read=ReplicaLease::prepare_host_read(&leases).unwrap();let fence=NativeFence::host_reader(scope.clone(),leases,read);
        let (server,client)=UnixStream::pair().unwrap();let descriptor=fence.export_host(RankComponent {rank:0,component:0},server).unwrap();
        let mut imported=unsafe {ImportedHostRead::open(descriptor,client).unwrap()};
        scope.cancel();fence.poll(true);assert!(!fence.ready());assert!(omni_native_runtime::task::block_on(store.evict(&page,&key)).is_err());
        unsafe {assert_eq!(*(imported.views().unwrap()[0].address as *const u8),9);imported.close().unwrap();}
        crate::memory::await_poll(||{fence.poll(true);if fence.ready() {Poll::Ready(())} else {Poll::Pending}});assert!(fence.ready());assert!(matches!(fence.take(),Err(DataFlowError::Cancelled)));
        omni_native_runtime::task::block_on(store.evict(&page,&key)).unwrap();
    }
    #[test]fn held_host_reader_eof_preserves_real_replica_reader_and_other_pages_progress() {
        let (store,page,key,scope)=fixture();let leases=vec![Arc::new(store.acquire(&page,&key).unwrap())];
        let read=ReplicaLease::prepare_host_read(&leases).unwrap();let fence=NativeFence::host_reader(scope,leases,read);
        let (server,client)=UnixStream::pair().unwrap();drop(fence.export_host(RankComponent {rank:0,component:0},server).unwrap());drop(client);
        fence.poll(false);assert!(matches!(fence.take(),Err(DataFlowError::Quarantined(_))));drop(fence);
        assert_eq!(store.snapshot(&page).unwrap()[0].readers,1);assert!(omni_native_runtime::task::block_on(store.evict(&page,&key)).is_err());
        let mut other=page.clone();other.page_id=2;drop(omni_native_runtime::task::block_on(store.initialize(&other,&key,&[5;8])).unwrap());omni_native_runtime::task::block_on(store.evict(&other,&key)).unwrap();
    }
    #[test]
    fn sequence_consumers_isolate_first_cancel_and_share_one_publication() {omni_native_runtime::task::block_on(async {
        use super::super::sequence_materializer::{SequenceFence,SequenceMaterialization,MaterializerFuture};
        use crate::memory::ReadOutcome;
        struct Copy {held:Arc<ReplicaLease>,done:Arc<AtomicBool>,cancelled:Arc<AtomicBool>,finishes:Arc<std::sync::atomic::AtomicUsize>}
        impl SequenceMaterialization for Copy {
            fn poll(&mut self)->Poll<ReadOutcome> {if self.done.load(Ordering::Acquire) {Poll::Ready(ReadOutcome::Complete)}else{Poll::Pending}}
            fn cancel(&mut self) {self.cancelled.store(true,Ordering::Release);}
            fn finish(&mut self)->MaterializerFuture<'_,()> {Box::pin(async move {
                self.held.validate_read()?;self.finishes.fetch_add(1,Ordering::SeqCst);Ok(())
            })}
        }
        let (store,page,key,first_scope)=fixture();
        let second_scope=Arc::new(RequestScope::new(first_scope.owner(),2,Arc::new(AtomicBool::new(false))));
        let done=Arc::new(AtomicBool::new(false));let cancelled=Arc::new(AtomicBool::new(false));
        let finishes=Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let copy=SequenceFence::new(Box::new(Copy {held:Arc::new(store.acquire(&page,&key).unwrap()),done:done.clone(),cancelled:cancelled.clone(),finishes:finishes.clone()}));
        let first=NativeFence::sequence(first_scope.clone(),copy.clone());
        let second=NativeFence::sequence(second_scope,copy.clone());drop(copy);
        first_scope.cancel();first.poll(false);second.poll(false);
        assert!(!cancelled.load(Ordering::Acquire));assert!(!first.ready());assert!(!second.ready());
        assert!(store.evict(&page,&key).await.is_err());
        done.store(true,Ordering::Release);second.poll(false);
        assert!(second.advance_sequence().await.unwrap());
        first.poll(true);assert!(matches!(first.advance_sequence().await,Err(DataFlowError::Cancelled)));
        first.retire_materialization().unwrap();assert!(store.evict(&page,&key).await.is_err());
        assert!(second.advance_sequence().await.unwrap());assert_eq!(finishes.load(Ordering::Acquire),1);
        second.retire_materialization().unwrap();store.evict(&page,&key).await.unwrap();
    });}
    #[test]
    fn last_sequence_consumer_cancels_but_still_requires_real_drain() {omni_native_runtime::task::block_on(async {
        use super::super::sequence_materializer::{SequenceFence,SequenceMaterialization,MaterializerFuture};
        use crate::memory::ReadOutcome;
        struct Copy {done:Arc<AtomicBool>,cancelled:Arc<AtomicBool>,unknown:bool}
        impl SequenceMaterialization for Copy {
            fn poll(&mut self)->Poll<ReadOutcome> {
                if !self.done.load(Ordering::Acquire) {return Poll::Pending;}
                Poll::Ready(if self.unknown {ReadOutcome::Unknown("unconfirmed DMA".into())}else{ReadOutcome::Cancelled})
            }
            fn cancel(&mut self) {self.cancelled.store(true,Ordering::Release);}
            fn finish(&mut self)->MaterializerFuture<'_,()> {Box::pin(async {panic!("cancelled copy cannot publish")})}
        }
        for unknown in [false,true] {
            let (_,_,_,scope)=fixture();let other=Arc::new(RequestScope::new(scope.owner(),2,Arc::new(AtomicBool::new(false))));
            let done=Arc::new(AtomicBool::new(false));let cancelled=Arc::new(AtomicBool::new(false));
            let copy=SequenceFence::new(Box::new(Copy {done:done.clone(),cancelled:cancelled.clone(),unknown}));
            let first=NativeFence::sequence(scope.clone(),copy.clone());let second=NativeFence::sequence(other,copy.clone());
            first.poll(true);assert!(!cancelled.load(Ordering::Acquire));
            second.poll(true);assert!(cancelled.load(Ordering::Acquire));
            assert!(!first.ready());assert!(!second.ready());assert!(first.retire_materialization().is_err());
            // Closing the last consumer cannot be undone by a late subscriber.
            let late=NativeFence::sequence(scope,copy);late.poll(false);assert!(!late.ready());
            done.store(true,Ordering::Release);
            for fence in [&first,&second,&late] {
                fence.poll(false);assert!(fence.ready());assert!(fence.advance_sequence().await.is_err());
                if unknown {assert!(matches!(fence.retire_materialization(),Err(DataFlowError::Quarantined(_))));assert!(fence.has_sequence());}
                else {fence.retire_materialization().unwrap();}
            }
        }
    });}

    #[test]
    fn shared_continuation_failure_is_terminal_and_unknown_cannot_retire() {omni_native_runtime::task::block_on(async {
        use super::super::sequence_materializer::{SequenceFence,SequenceMaterialization,MaterializerFuture};
        use crate::memory::ReadOutcome;
        struct Failing {calls:Arc<std::sync::atomic::AtomicUsize>,unknown:bool}
        impl SequenceMaterialization for Failing {
            fn poll(&mut self)->Poll<ReadOutcome> {Poll::Ready(ReadOutcome::Complete)}
            fn cancel(&mut self) {}
            fn finish(&mut self)->MaterializerFuture<'_,()> {Box::pin(async move {
                self.calls.fetch_add(1,Ordering::AcqRel);
                if self.unknown {Err(DataFlowError::Quarantined("unconfirmed target copy".into()))}
                else {Err(DataFlowError::Transfer("confirmed failed copy".into()))}
            })}
        }
        for unknown in [false,true] {
            let calls=Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let sequence=SequenceFence::new(Box::new(Failing {calls:calls.clone(),unknown}));
            let scopes=(1..=2).map(|id|Arc::new(RequestScope::new(OwnerToken {epoch:1,id},1,Arc::new(AtomicBool::new(false)))));
            let fences=scopes.map(|scope|NativeFence::sequence(scope,sequence.clone())).collect::<Vec<_>>();
            for fence in &fences {fence.poll(false);assert!(fence.ready());}
            for fence in &fences {
                let error=fence.advance_sequence().await.unwrap_err();
                assert_eq!(matches!(error,DataFlowError::Quarantined(_)),unknown);
                assert_eq!(fence.retire_materialization().is_err(),unknown);
            }
            assert_eq!(calls.load(Ordering::Acquire),1,"another consumer must not repeat a failed continuation");
        }
    });}

    #[test]
    fn shared_real_cache_fill_survives_initiator_exit_and_retains_one_target() {omni_native_runtime::task::block_on(async {
        use super::super::sequence_materializer::{SequenceFence,SequenceMaterializer,SequencePageTarget};
        use crate::{Transport,global_param::{local_transport::LocalTransport,replicas::ReplicaStore,
            metadata::redis::PublishedReplica},service::remote::RemoteMaterializer,memory::{Location,StorageMedium}};
        let transport=Arc::new(LocalTransport::default());
        let source=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"source".into(),
            storage:StorageMedium::Host {numa:None,pinned:false}}};
        let mut target=source.clone();target.location.pool="target".into();
        for key in [&source,&target] {transport.register_location(key.location.clone(),1,8).unwrap();}
        let store=Arc::new(ReplicaStore::new(transport.clone()));let page=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:7};
        let lease=store.initialize(&page,&source,&[7;8]).await.unwrap();
        let published=PublishedReplica::from_allocation(&source,lease.allocation()).unwrap();drop(lease);
        let first_scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let second_scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:2},1,Arc::new(AtomicBool::new(false))));
        let materializer=RemoteMaterializer::local(store.clone(),64).unwrap();
        let targets=vec![SequencePageTarget {page:page.clone(),sources:vec![published],target:target.clone(),valid_bytes:None}];
        let first_io=materializer.begin(first_scope.clone(),targets.clone()).await.unwrap();
        // The target pool is already full. Joining must use its original slot
        // and physical copy instead of allocating or replaying source IO.
        assert_eq!(transport.pool_usage(&target.location).unwrap().available,0);
        let second_io=materializer.begin(second_scope.clone(),targets).await.unwrap();
        let first=NativeFence::sequence(first_scope.clone(),SequenceFence::new(first_io));
        let second=NativeFence::sequence(second_scope,SequenceFence::new(second_io));first_scope.cancel();
        first.poll(false);second.poll(false);assert!(second.ready());
        assert!(second.advance_sequence().await.unwrap());
        assert!(matches!(first.advance_sequence().await,Err(DataFlowError::Cancelled)));
        assert_eq!(store.acquire(&page,&target).unwrap().read().unwrap(),vec![7;8]);
        assert_eq!(transport.pool_usage(&target.location).unwrap().available,0);
        first.retire_materialization().unwrap();assert!(store.evict(&page,&target).await.is_err());
        assert!(second.advance_sequence().await.unwrap());second.retire_materialization().unwrap();
        store.evict(&page,&target).await.unwrap();assert_eq!(transport.pool_usage(&target.location).unwrap().available,1);
    });}

}

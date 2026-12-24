//! Coalesced scheduling hints for the canonical pending queue/job table.
//! No IO, resource ownership, executor, or completion state lives here. All
//! wakeups still use CapacityEvents, shared with admission/cancel/capacity.
use super::*;
use std::{sync::Weak,task::{Wake,Waker}};

#[derive(Default)]
struct Ready {ids:BTreeSet<u64>,overflow:bool}
pub(super) struct NativeReady {ready:Mutex<Ready>,events:Arc<CapacityEvents>,limit:usize}
struct WakeJob {id:u64,ready:Weak<NativeReady>}
impl Wake for WakeJob {
    fn wake(self:Arc<Self>) {self.wake_by_ref();}
    fn wake_by_ref(self:&Arc<Self>) {if let Some(ready)=self.ready.upgrade() {ready.enqueue(self.id);}}
}
impl NativeReady {
    pub fn new(events:Arc<CapacityEvents>,limit:usize)->Arc<Self> {
        Arc::new(Self {ready:Mutex::new(Ready::default()),events,limit})
    }
    pub fn waker(self:&Arc<Self>,id:u64)->Waker {Waker::from(Arc::new(WakeJob {id,ready:Arc::downgrade(self)}))}
    pub fn register(self:&Arc<Self>,id:u64,fence:&native_fence::NativeFence) {
        // Install before enqueue: attach/rearm/cancel can race either step;
        // the unconditional first observation covers notifications before it.
        fence.register_waker(&self.waker(id));self.enqueue(id);
    }
    fn enqueue(&self,id:u64) {
        let mut ready=self.ready.lock();
        // Late wakes can outlive a removed job. Bound even that case by the
        // existing record budget; overflow requests one authoritative rescan.
        let changed=if ready.ids.contains(&id) || ready.overflow {false}
            else if ready.ids.len()==self.limit {ready.overflow=true;true}
            else {ready.ids.insert(id);true};
        drop(ready);if changed {self.events.notify();}
    }
    pub fn take(&self)->(BTreeSet<u64>,bool) {
        let ready=std::mem::take(&mut *self.ready.lock());(ready.ids,ready.overflow)
    }
}

fn completed_event_still_current(job:&Job,observed:&Arc<native_fence::NativeFence>)->bool {
    job.pending.as_ref().is_some_and(|pending|
        pending.plan.native_events().is_some_and(|current|Arc::ptr_eq(&current,observed) && current.ready())
        && (job.cancelled() || pending.plan.native_ready()))
}

pub(super) async fn watch(shared: Arc<Shared>) {
    let mut sampling=BTreeSet::new();
    let mut sample_at=None;
    loop {
        let observed=shared.events.observe();
        if shared.stopping_hint.load(Ordering::Acquire) {
            let state=shared.state.lock();
            if state.stopping && state.active==0 && state.queue.is_empty() {return;}
        }
        let (mut ids,overflow)=shared.native_ready.take();
        if sample_at.is_some_and(|at|Instant::now()>=at) {
            ids.append(&mut sampling);sample_at=None;
        }
        poll_ready(&shared,ids,overflow,&mut sampling);
        if sampling.is_empty() {sample_at=None;}
        else if sample_at.is_none() {sample_at=Some(Instant::now()+Duration::from_millis(1));}
        shared.events.wait_until_async(observed,sample_at).await;
    }
}

/// Snapshot only hinted jobs; IO polling and wake callbacks run outside state.
pub(super) fn poll_ready(shared:&Shared,mut ids:BTreeSet<u64>,overflow:bool,sampling:&mut BTreeSet<u64>)->usize {
    if ids.is_empty() && !overflow {return 0;}
    let work={
        let state=shared.state.lock();
        if overflow {ids.extend(state.queue.native.iter().copied());}
        ids.into_iter().filter_map(|id| {
            sampling.remove(&id);
            if !state.queue.native.contains(&id) {return None;}
            let job=state.jobs.get(&id)?;
            job.pending.as_ref()?.plan.native_events().map(|events|(id,events,job.cancelled()))
        }).collect::<Vec<_>>()
    };
    let polled=work.len();
    let mut completed=Vec::new();
    for (id,work,cancelled) in work {
        let waker=shared.native_ready.waker(id);
        let mut cx=crate::memory::PollContext {waker:&waker,sampling:false};
        work.poll_with(cancelled,&mut cx);
        if work.ready() {completed.push((id,work));}
        else if cx.sampling {sampling.insert(id);}
    }
    if !completed.is_empty() {
        let mut points=Vec::new();
        let mut state=shared.state.lock();
        for (id,observed) in completed {
            let remove=state.jobs.get(&id).is_none_or(|job|completed_event_still_current(job,&observed));
            if remove {
                if crate::diagnostics::enabled() {
                    if let Some(point)=requests::diagnostic_point(&state,id) {points.push(point);}
                }
                state.clear_native(id);
            }
        }
        drop(state);shared.events.notify();
        for point in points {point.record("mm.native.ready",true);}
    }
    polled
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::atomic::AtomicUsize,thread};

    #[test]
    fn coalesces_wakes_bounds_stale_hints_and_does_not_starve_high_ids() {
        let ready=NativeReady::new(Arc::new(CapacityEvents::default()),8);
        let low=ready.waker(1);
        for _ in 0..1000 {low.wake_by_ref();}
        for id in 2..=8 {ready.waker(id).wake();}
        let (ids,overflow)=ready.take();assert_eq!(ids,(1..=8).collect());assert!(!overflow);
        for id in 1..=1000 {ready.waker(id).wake();}
        let (ids,overflow)=ready.take();assert_eq!(ids.len(),8);assert!(overflow);
        assert!(ready.take().0.is_empty());
        // A stale callback owns no scheduler or IO resources.
        let weak=Arc::downgrade(&ready);drop(ready);assert!(weak.upgrade().is_none());low.wake();
    }

    #[test]
    fn concurrent_take_and_wake_never_lose_a_notification() {
        let ready=NativeReady::new(Arc::new(CapacityEvents::default()),1);
        let published=Arc::new(AtomicUsize::new(0));let acknowledged=Arc::new(AtomicUsize::new(0));
        let waker=ready.waker(1);let sent=published.clone();let seen=acknowledged.clone();
        let worker=thread::spawn(move ||for n in 1..=10_000 {
            sent.store(n,Ordering::Release);waker.wake_by_ref();
            while seen.load(Ordering::Acquire)<n {thread::yield_now();}
        });
        let until=Instant::now()+Duration::from_secs(10);
        while acknowledged.load(Ordering::Acquire)<10_000 {
            if !ready.take().0.is_empty() {acknowledged.store(published.load(Ordering::Acquire),Ordering::Release);}
            assert!(Instant::now()<until,"wake/take race lost progress");thread::yield_now();
        }
        worker.join().unwrap();
    }

    fn fixture(count:usize)->(Arc<Shared>,Vec<Arc<native_fence::NativeFence>>) {
        use crate::{global_param::{local_transport::LocalTransport,replicas::ReplicaLease},
            lifecycle::RequestScope,memory::{Location,StorageMedium}};
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        let backend=Arc::new(LocalTransport::default());backend.register_location(key.location.clone(),4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend));let page=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"c".into(),page_id:1};
        drop(omni_native_runtime::task::block_on(store.initialize(&page,&key,&[1;8])).unwrap());
        let scope=Arc::new(RequestScope::new(OwnerToken {epoch:1,id:1},1,Arc::new(AtomicBool::new(false))));
        let fences:Vec<_>=(0..count).map(|_| {
            let leases=vec![Arc::new(store.acquire(&page,&key).unwrap())];
            let read=ReplicaLease::prepare_host_read(&leases).unwrap();
            native_fence::NativeFence::host_reader(scope.clone(),leases,read)
        }).collect();
        let events=store.capacity_events().unwrap();let ready=NativeReady::new(events.clone(),count.max(1));
        let bytes=ByteBudget::new(events.clone());
        let jobs=fences.iter().enumerate().map(|(i,fence)| {
            let mut job=Job::new(Pending {plan:WorkPlan::Reader(reader::ReaderWork {events:fence.clone(),pool:false,pool_location:None}),
                bytes:8,waiting_for:None,after:Vec::new(),frontier:Vec::new()},Instant::now(),None,false);
            job.admission=Some(bytes.reserve(8,count*8).unwrap());
            ready.register(i as u64,fence);(i as u64,job)
        }).collect();
        let runnable_hint=Arc::new(AtomicUsize::new(0));
        let native_obligations_hint=Arc::new(AtomicUsize::new(0));
        let shared=Arc::new(Shared {tier_routes:Mutex::new(None),preload_receiver_capacity:std::sync::OnceLock::new(),peer_sessions:std::sync::OnceLock::new(),peer_page_lookup:std::sync::OnceLock::new(),owner_drain_stats:requests::OwnerDrainStats::default(),native_ready:ready,events,store,
            limits:TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:count.max(8),max_active_bytes:count*8,aging_ms:100},
            state:Mutex::new(State {next_owner:1,owners:HashMap::new(),requests:0,closing:VecDeque::new(),
                next:count as u64,jobs,queue:PendingQueue {runnable:BTreeSet::new(),native:(0..count as u64).collect(),runnable_hint:Some(runnable_hint.clone()),progress:None},active:0,progress:None,executing_ids:BTreeSet::new(),bytes,
                background:0,pages:HashSet::new(),targets:HashMap::new(),stopping:false,
                preload_sessions:HashMap::new(),preload_receivers:BTreeSet::new(),native_obligations:BTreeSet::new(),native_obligations_hint:Some(native_obligations_hint.clone()),idle_scan:None,idle_scan_fast:None,continuation_deferred:[false;256],multistage_prepares:HashMap::with_hasher(ahash::RandomState::new())}),idle_rev_all:AtomicU64::new(u64::MAX),idle_deadline_all_ns:AtomicU64::new(0),idle_rev_fast:AtomicU64::new(u64::MAX),idle_deadline_fast_ns:AtomicU64::new(0),cached_capacity_hint:Mutex::new(None),runnable_hint,native_obligations_hint,stopping_hint:AtomicBool::new(false),progress:Arc::new(TransferProgressMirror::default()),scanning_all:AtomicBool::new(false),scanning_fast:AtomicBool::new(false),scan_bounced_all:AtomicBool::new(false),scan_bounced_fast:AtomicBool::new(false),owner_ready:omni_native_runtime::io::Notify::new()});
        (shared,fences)
    }
    #[test]
    fn retirement_excludes_only_known_unrelated_parked_pool_mappings() {
        use crate::memory::{Location,StorageMedium};
        let (shared,_fences)=fixture(1);
        let old=Location {endpoint:"local".into(),epoch:1,pool:"old".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        let new=Location {pool:"new".into(),..old.clone()};
        let mut state=shared.state.lock();
        assert!(state.blocks_pool_retirement(&[new.clone()])); // ordinary reader
        let WorkPlan::Reader(work)=&mut state.jobs.get_mut(&0).unwrap().pending.as_mut().unwrap().plan else {unreachable!()};
        work.pool=true;work.pool_location=Some(old.clone());
        assert!(!state.blocks_pool_retirement(&[new.clone()]));
        assert!(state.blocks_pool_retirement(&[old]));
        state.active=1;assert!(state.blocks_pool_retirement(&[new.clone()]));state.active=0;
        state.bytes.reserve(1,usize::MAX).unwrap().quarantine();assert!(state.blocks_pool_retirement(&[new.clone()]));
        for id in state.queue.native.clone() {state.clear_native(id);}assert!(state.blocks_pool_retirement(&[new]));
    }

    #[test]
    fn completed_reader_burst_does_not_reoccupy_execution_admission() {
        let (shared,fences)=fixture(32);
        {
            let mut state=shared.state.lock();
            assert_eq!(state.admission_load(),0);
            // Unexposed reads can physically close on cancellation. Poll the
            // real fences, keeping their jobs queued until the worker drains.
            for job in state.jobs.values_mut() {job.cancel();}
        }
        step(&shared,&mut BTreeSet::new());
        assert!(fences.iter().all(|fence|fence.ready()));
        let state=shared.state.lock();
        assert!(state.queue.native.is_empty());
        assert_eq!(state.queue.len(),32);
        assert_eq!(state.jobs.len(),32,"completed IO must still retain its job until retirement");
        assert_eq!(state.admission_load(),0,"reader retirement cannot reject unrelated new work");
    }

    #[test]
    fn selection_skips_older_unready_fence_and_rechecks_before_launch() {
        use crate::{global_param::request_refs::RankComponent,memory::ImportedHostRead};
        use std::os::unix::net::UnixStream;
        let (shared,fences)=fixture(2);let mut sampling=BTreeSet::new();
        let mut imported=Vec::new();
        for fence in &fences {
            let (server,client)=UnixStream::pair().unwrap();
            let descriptor=fence.export_host(RankComponent {rank:0,component:0},server).unwrap();
            imported.push(unsafe {ImportedHostRead::open(descriptor,client).unwrap()});
        }
        unsafe {imported[1].close().unwrap();}
        let until=Instant::now()+Duration::from_secs(3);
        while !fences[1].ready() {step(&shared,&mut sampling);assert!(Instant::now()<until);thread::yield_now();}
        // Exercise a candidate not yet parked by the watcher. Queue membership
        // alone must never authorize launching its unfinished physical IO.
        shared.state.lock().clear_native(0);
        let selected=worker::take(&shared).unwrap().unwrap();
        assert_eq!(selected.iter().map(|(id,_)|*id).collect::<Vec<_>>(),vec![1]);
        assert!(!fences[0].ready());
        assert!(worker::take(&shared).is_err());
        shared.state.lock().park_native(0);
        unsafe {imported[0].close().unwrap();}
        while !fences[0].ready() {step(&shared,&mut sampling);assert!(Instant::now()<until);thread::yield_now();}
        let selected=worker::take(&shared).unwrap().unwrap();
        assert_eq!(selected.iter().map(|(id,_)|*id).collect::<Vec<_>>(),vec![0]);
    }

    #[test]
    fn passive_native_jobs_keep_deadlines_dependencies_and_physical_cancellation() {
        let (shared,fences)=fixture(8);
        {
            let mut state=shared.state.lock();
            assert!(state.maintenance_queue().is_empty());
            state.jobs.get_mut(&1).unwrap().deadline=Some(Instant::now()-Duration::from_millis(1));
            state.park_native(1);
            state.jobs.get_mut(&2).unwrap().pending.as_mut().unwrap().after=vec![0];
            state.park_native(2);
            assert_eq!(state.maintenance_queue(),vec![1,2]);
            state.jobs.get_mut(&0).unwrap().cancel();
        }
        assert!(worker::take(&shared).is_err());
        {
            let state=shared.state.lock();
            assert!(state.jobs[&1].cancelled(),"deadline must cancel parked native IO");
            assert!(state.jobs[&2].pending.as_ref().unwrap().after.is_empty(),"dependency failure must be propagated");
            assert!(state.queue.native.contains(&1),"timeout is not a physical completion");
            assert!(!state.jobs[&1].releasable());
        }
        let mut sampling=BTreeSet::new();
        step(&shared,&mut sampling);
        assert!(fences[1].ready(),"unexposed cancelled read may physically drain");
        let state=shared.state.lock();
        assert!(!state.queue.native.contains(&1));
        assert!(!state.native_obligations.contains(&1));
    }

    #[test]
    fn maintenance_snapshot_merges_live_native_obligations_in_queue_order() {
        let (shared,_fences)=fixture(6);let mut state=shared.state.lock();
        state.clear_native(1);state.clear_native(4);
        state.jobs.get_mut(&2).unwrap().deadline=Some(Instant::now());state.park_native(2);
        state.jobs.get_mut(&5).unwrap().pending.as_mut().unwrap().after=vec![0];state.park_native(5);
        assert_eq!(state.maintenance_queue(),vec![1,2,4,5]);
        state.queue.remove(&2);
        assert_eq!(state.maintenance_queue(),vec![1,4,5],"stale native obligations cannot resurrect retired work");
    }

    #[test]
    #[ignore="local dispatch-snapshot allocation A/B, no model inference"]
    fn maintenance_snapshot_abba() {
        use std::hint::black_box;
        for count in [766,4096] {
            for runnable in [8,count] {
                let (shared,_fences)=fixture(count);
                let mut state=shared.state.lock();
                for id in 0..runnable as u64 {state.clear_native(id);}
                let queued=state.queue.iter().copied().collect::<BTreeSet<_>>();
                // Same flat snapshot as the synchronized upstream baseline.
                let baseline=|state:&State| {
                    let mut ids=queued.difference(&state.queue.native).copied()
                        .chain(state.native_obligations.intersection(&queued).copied()).collect::<Vec<_>>();
                    ids.sort_unstable();ids.dedup();ids
                };
                assert_eq!(state.maintenance_queue(),baseline(&state));
                for candidate in [false,true,true,false] {
                    let start=Instant::now();
                    for _ in 0..2000 {
                        if candidate {drop(black_box(state.maintenance_queue()));}
                        else {drop(black_box(baseline(&state)));}
                    }
                    println!("maintenance_snapshot jobs={count} runnable={runnable} candidate={candidate} ns={}",start.elapsed().as_nanos()/2000);
                }
            }
        }
    }

    #[test]
    #[ignore="explicit release-mode passive native scheduling A/B benchmark"]
    fn passive_native_scheduling_abba() {
        use std::hint::black_box;
        for count in [766,4096] {
            let (shared,_fences)=fixture(count);
            for candidate in [false,true,true,false] {
                // Conservatively indexing every parked job recreates the old
                // maintenance scans without changing job/fence ownership.
                {let mut state=shared.state.lock();
                 state.native_obligations=if candidate {BTreeSet::new()} else {state.queue.native.clone()};
                 shared.native_obligations_hint.store(state.native_obligations.len(),Ordering::Release);}
                let start=Instant::now();
                for _ in 0..2000 {
                    shared.events.notify();
                    assert!(black_box(worker::take(&shared)).is_err());
                }
                println!("passive={count} candidate={candidate} take_ns={}",start.elapsed().as_nanos()/2000);
            }
        }
    }

    fn step(shared:&Shared,sampling:&mut BTreeSet<u64>)->usize {
        let (ids,overflow)=shared.native_ready.take();poll_ready(shared,ids,overflow,sampling)
    }

    #[test]
    fn idle_sockets_only_poll_the_hinted_job_cancel_and_rearm_keep_real_fence() {
        use crate::{global_param::{request_refs::RankComponent,transfers::sequence_materializer::{SequenceFence,SequenceMaterialization}},memory::{ImportedHostRead,ReadOutcome}};
        use std::{os::unix::net::UnixStream,task::Poll};
        let (shared,fences)=fixture(128);let mut sampling=BTreeSet::new();
        assert_eq!(step(&shared,&mut sampling),128);assert!(sampling.is_empty());
        for _ in 0..100 {shared.events.notify();assert_eq!(step(&shared,&mut sampling),0);}
        let (server,client)=UnixStream::pair().unwrap();
        let descriptor=fences[57].export_host(RankComponent {rank:0,component:0},server).unwrap();
        let mut imported=unsafe {ImportedHostRead::open(descriptor,client).unwrap()};
        assert_eq!(step(&shared,&mut sampling),1);assert!(sampling.is_empty());
        shared.state.lock().jobs.get_mut(&57).unwrap().cancel();
        assert_eq!(step(&shared,&mut sampling),1);assert!(!fences[57].ready());
        unsafe {imported.close().unwrap();}
        let until=Instant::now()+Duration::from_secs(3);
        while !fences[57].ready() {step(&shared,&mut sampling);assert!(Instant::now()<until);thread::yield_now();}
        assert!(matches!(fences[57].take(),Err(DataFlowError::Cancelled)));
        assert!(!shared.state.lock().queue.native.contains(&57));
        struct Phase(Arc<AtomicUsize>);
        impl SequenceMaterialization for Phase {
            fn poll(&mut self)->Poll<ReadOutcome> {self.0.fetch_add(1,Ordering::SeqCst);Poll::Pending}
            fn cancel(&mut self) {}
            fn finish(&mut self)->crate::global_param::transfers::sequence_materializer::MaterializerFuture<'_,()> {Box::pin(async {Ok(())})}
        }
        let queries=Arc::new(AtomicUsize::new(0));
        fences[57].reset_sequence(SequenceFence::new(Box::new(Phase(queries.clone())))).unwrap();
        shared.state.lock().park_native(57);shared.native_ready.register(57,&fences[57]);
        assert_eq!(step(&shared,&mut sampling),1);assert_eq!(sampling,BTreeSet::from([57]));
        for _ in 0..100 {shared.events.notify();assert_eq!(step(&shared,&mut sampling),0);}
        assert_eq!(queries.load(Ordering::SeqCst),1,"unrelated events cannot force hardware queries");
        assert_eq!(poll_ready(&shared,std::mem::take(&mut sampling),false,&mut sampling),1);
        assert_eq!(queries.load(Ordering::SeqCst),2);
        // Removed jobs and callbacks from old phases cannot poll arbitrary IO.
        shared.state.lock().remove_job(57);fences[57].notify();assert_eq!(step(&shared,&mut sampling),0);
        assert!(sampling.is_empty());
    }

    #[test]
    fn overflow_rescans_canonical_membership_and_stale_wakes_are_harmless() {
        let (shared,fences)=fixture(8);let mut sampling=BTreeSet::new();step(&shared,&mut sampling);
        for id in 100..200 {shared.native_ready.waker(id).wake();}
        assert_eq!(step(&shared,&mut sampling),8);assert!(sampling.is_empty());
        shared.state.lock().remove_job(4);fences[4].notify();assert_eq!(step(&shared,&mut sampling),0);
    }

    #[test]
    #[ignore="local A/B microbenchmark; no model/GPU inference"]
    fn high_fanout_idle_and_sparse_ready_abba() {
        struct AllEvents(Arc<CapacityEvents>);
        impl std::task::Wake for AllEvents {fn wake(self:Arc<Self>) {self.0.notify();}fn wake_by_ref(self:&Arc<Self>) {self.0.notify();}}
        use std::{io::Write,os::unix::net::UnixStream};
        use crate::global_param::request_refs::RankComponent;
        let (shared,fences)=fixture(4096);let mut sampling=BTreeSet::new();
        let mut clients=Vec::new();
        for fence in &fences {
            let (server,client)=UnixStream::pair().unwrap();
            drop(fence.export_host(RankComponent {rank:0,component:0},server).unwrap());clients.push(client);
        }
        let global=std::task::Waker::from(Arc::new(AllEvents(shared.events.clone())));
        let baseline=|| {
            let work={let state=shared.state.lock();state.queue.native.iter().filter_map(|id| {
                let job=&state.jobs[id];job.pending.as_ref()?.plan.native_events().map(|f|(*id,f,job.cancelled()))
            }).collect::<Vec<_>>()};
            let n=work.len();let mut cx=crate::memory::PollContext {waker:&global,sampling:false};
            for (_,f,cancelled) in work {f.poll_with(cancelled,&mut cx);assert!(!f.ready());}
            assert!(!cx.sampling);n
        };
        for active in [0,4] {
            for (run,candidate) in [false,true,true,false].into_iter().enumerate() {
                if candidate {for (id,f) in fences.iter().enumerate() {shared.native_ready.register(id as u64,f);}step(&shared,&mut sampling);}
                else {baseline();}
                let start=Instant::now();let mut polls=0;
                for _ in 0..1000 {
                    shared.events.notify();for f in fences.iter().take(active) {f.notify();}
                    polls+=if candidate {step(&shared,&mut sampling)} else {baseline()};
                }
                eprintln!("native_ready_abba fanout=4096 active={active} run={run} candidate={candidate} us_per_turn={:.3} polls={polls}",start.elapsed().as_secs_f64()*1000.0);
                assert_eq!(polls,1000*if candidate {active} else {4096});
            }
        }
        // No mapping was created by this harness. Confirm each real socket
        // close protocol and drain its IO before releasing the retained leases.
        for client in &mut clients {client.write_all(b"D").unwrap();}
        let until=Instant::now()+Duration::from_secs(10);
        for fence in &fences {
            while !fence.ready() {fence.poll(false);assert!(Instant::now()<until);thread::yield_now();}
            fence.take().unwrap();
        }
    }
}

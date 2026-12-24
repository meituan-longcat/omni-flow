//! Owned completion observers for the scheduler's existing native tasks.
//! Task futures retain Shared and their original IO owners. Observers never
//! abort them, infer physical completion, or block the native task executor.
use super::*;
use omni_native_runtime::{promise::{promise,Promise}, task::Task};
use std::{future::Future,pin::Pin,task::Poll};

#[derive(Default)]
pub(super) struct TaskDrains {pending:Vec<Option<Promise<Result<()>>>>,failure:Option<String>}
impl TaskDrains {
    pub fn start(&mut self,work:impl Future<Output=Result<()>>+Send+'static)->Result<()> {
        let (done,completion)=promise();
        Task::try_spawn_background(async move {done.resolve(work.await);})
            .map_err(|error|DataFlowError::Invalid(error.into()))?;
        self.pending.push(Some(completion));Ok(())
    }
    pub async fn wait(&mut self)->Result<()> {
        std::future::poll_fn(|cx| {
            let mut pending=false;
            // Poll all observers, not sequentially: a failed watcher must be
            // reported even if a worker is still awaiting that watcher's IO.
            for slot in &mut self.pending {
                let Some(task)=slot.as_mut() else {continue;};
                let result=match Pin::new(task).poll(cx) {Poll::Pending=>{pending=true;continue;},Poll::Ready(result)=>result};
                *slot=None;
                match result {
                    Some(Ok(()))=>(),
                    Some(Err(error))=>{self.failure.get_or_insert_with(||format!("physical background drain failed: {error}"));},
                    None=>{self.failure.get_or_insert_with(||"physical background task ended without a completion receipt".into());}}
            }
            if let Some(error)=&self.failure {return Poll::Ready(Err(DataFlowError::Quarantined(error.clone())));}
            if pending {Poll::Pending} else {Poll::Ready(Ok(()))}
        }).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::{Context,Waker};
    #[test]
    fn cancelled_shutdown_observer_retains_pending_task_and_repeated_waits() {
        let (done,completion)=promise();let mut tasks=TaskDrains {pending:vec![Some(completion)],failure:None};
        let mut cx=Context::from_waker(Waker::noop());
        {let mut wait=Box::pin(tasks.wait());assert!(wait.as_mut().poll(&mut cx).is_pending());}
        assert!(tasks.pending[0].is_some());done.resolve(Ok(()));
        {let mut wait=Box::pin(tasks.wait());assert!(matches!(wait.as_mut().poll(&mut cx),Poll::Ready(Ok(()))));}
        assert!(tasks.pending[0].is_none());
        assert!(matches!(Box::pin(tasks.wait()).as_mut().poll(&mut cx),Poll::Ready(Ok(()))));
    }
    #[test]
    fn failed_later_task_is_reported_without_waiting_for_an_unresolved_first_task() {
        let (_first,first)=promise();let (failed,later)=promise();drop(failed);
        let mut tasks=TaskDrains {pending:vec![Some(first),Some(later)],failure:None};
        let mut cx=Context::from_waker(Waker::noop());
        assert!(matches!(Box::pin(tasks.wait()).as_mut().poll(&mut cx),Poll::Ready(Err(DataFlowError::Quarantined(_)))));
        assert!(tasks.pending[0].is_some());assert!(tasks.pending[1].is_none());
        assert!(matches!(Box::pin(tasks.wait()).as_mut().poll(&mut cx),Poll::Ready(Err(DataFlowError::Quarantined(_)))));
    }
    #[test]
    fn explicit_background_io_failure_is_not_reported_as_success() {
        let (done,completion)=promise();done.resolve(Err(DataFlowError::Busy("cleanup metadata unavailable".into())));
        let mut tasks=TaskDrains {pending:vec![Some(completion)],failure:None};
        let mut cx=Context::from_waker(Waker::noop());
        assert!(matches!(Box::pin(tasks.wait()).as_mut().poll(&mut cx),Poll::Ready(Err(DataFlowError::Quarantined(message))) if message.contains("cleanup metadata unavailable")));
    }

    async fn host_fixture()->(PhysicalTransfers,crate::memory::ImportedHostRead,Arc<ReplicaStore>,PageIdentity,ReplicaKey,std::sync::Weak<crate::global_param::local_transport::LocalTransport>) {
        use crate::{global_param::{local_transport::LocalTransport,replicas::ReplicaLease,request_refs::RankComponent},memory::{Location,StorageMedium}};
        let backend=Arc::new(LocalTransport::default());let weak=Arc::downgrade(&backend);
        let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
        backend.register_location(key.location.clone(),4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(backend));let page=PageIdentity {parameter:"shutdown".into(),revision:"r".into(),schema:"s".into(),component:"c".into(),page_id:1};
        drop(store.initialize(&page,&key,&[9;8]).await.unwrap());
        let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:16,max_active_bytes:64,aging_ms:100}).unwrap();
        let owner=scheduler.open_owner().unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        let leases=vec![Arc::new(store.acquire(&page,&key).unwrap())];let read=ReplicaLease::prepare_host_read(&leases).unwrap();
        let fence=native_fence::NativeFence::host_reader(scope,leases,read);
        scheduler.submit_request_work(owner,1,"shutdown_host",vec![(1,())],|_|Ok(vec![Pending {
            plan:WorkPlan::Reader(reader::ReaderWork {events:fence,pool:false,pool_location:None}),bytes:8,waiting_for:None,after:vec![],frontier:vec![]
        }])).unwrap();
        let (server,client)=std::os::unix::net::UnixStream::pair().unwrap();
        let descriptor=scheduler.export_native_host(owner,1,1,RankComponent {rank:0,component:0},server).unwrap();
        let imported=unsafe {crate::memory::ImportedHostRead::open(descriptor,client).unwrap()};
        (scheduler,imported,store,page,key,weak)
    }
    #[test]
    fn reader_release_waits_for_physical_close_without_cancelling_request() {
        omni_native_runtime::task::block_on(omni_native_runtime::io::observe(async {
            let (scheduler,mut imported,store,page,key,_)=host_fixture().await;
            let owner=OwnerToken {epoch:1,id:1};
            let scope=scheduler.existing_request_scope(owner,1).unwrap();
            {
                let mut cx=Context::from_waker(Waker::noop());
                let mut release=Box::pin(scheduler.release_native_readers_and_wait(owner,1,&[1]));
                assert!(release.as_mut().poll(&mut cx).is_pending());
                assert!(release.as_mut().poll(&mut cx).is_pending());
            }
            scope.check().unwrap();
            assert!(store.evict(&page,&key).await.is_err());
            unsafe {assert_eq!(*(imported.views().unwrap()[0].address as *const u8),9);imported.close_async().await.unwrap();}
            scheduler.release_native_readers_and_wait(owner,1,&[1]).await.unwrap();
            scheduler.release_native_readers_and_wait(owner,1,&[1]).await.unwrap();
            scope.check().unwrap();store.evict(&page,&key).await.unwrap();
            scheduler.shutdown().await.unwrap();
        },Some(Duration::from_secs(5)))).unwrap().expect("reader release test stalled");
    }
    #[test]
    fn reader_release_batch_preflight_unknown_id_does_not_revoke_valid_reader() {
        omni_native_runtime::task::block_on(omni_native_runtime::io::observe(async {
            let (scheduler,mut imported,_,_,key,_)=host_fixture().await;
            let owner=OwnerToken {epoch:1,id:1};
            assert!(scheduler.release_native_readers(owner,1,vec![1,999]).is_err());
            scheduler.submit_pool_mappings(owner,1,vec![(2,key.location)]).unwrap();
            assert!(matches!(scheduler.release_native_readers(owner,1,vec![1,2]),Err(DataFlowError::Invalid(_))));
            {
                let state=scheduler.shared.state.lock();
                assert!(!state.jobs.values().any(|job|job.cancelled()));
            }
            unsafe {imported.close_async().await.unwrap();}
            scheduler.release_native_readers_and_wait(owner,1,&[1]).await.unwrap();
            scheduler.shutdown().await.unwrap();
        },Some(Duration::from_secs(5)))).unwrap().expect("reader release test stalled");
    }
    #[test]
    fn reader_release_unknown_completion_preserves_pin() {
        omni_native_runtime::task::block_on(omni_native_runtime::io::observe(async {
            let (scheduler,imported,store,page,key,_)=host_fixture().await;
            let owner=OwnerToken {epoch:1,id:1};
            drop(imported);
            let result=scheduler.release_native_readers_and_wait(owner,1,&[1]).await;
            assert!(matches!(result,Err(DataFlowError::Quarantined(_))),"{result:?}");
            assert!(store.evict(&page,&key).await.is_err());
            assert!(scheduler.shutdown().await.is_err());
        },Some(Duration::from_secs(5)))).unwrap().expect("reader release test stalled");
    }
    #[test]
    fn dropping_scheduler_on_native_task_retains_shared_until_real_host_close() {
        let (scheduler,mut imported,store,page,key,_)=omni_native_runtime::task::block_on(host_fixture());
        let shared=Arc::downgrade(&scheduler.shared);let (sent,done)=std::sync::mpsc::channel();
        Task::try_spawn_background(async move {drop(scheduler);sent.send(()).unwrap();}).unwrap();
        done.recv_timeout(Duration::from_secs(3)).expect("Drop blocked the native executor");
        assert!(shared.upgrade().is_some(),"pending physical read lost its Shared owner");
        omni_native_runtime::task::block_on(async {assert!(store.evict(&page,&key).await.is_err());unsafe {imported.close_async().await.unwrap();}});
        let until=Instant::now()+Duration::from_secs(3);
        while shared.upgrade().is_some() {assert!(Instant::now()<until,"real close did not drain shutdown tasks");std::thread::yield_now();}
        omni_native_runtime::task::block_on(store.evict(&page,&key)).unwrap();
    }
    #[test]
    fn host_shutdown_cancelled_observer_can_resume_and_complete_twice() {
        omni_native_runtime::task::block_on(async {
            let (scheduler,mut imported,store,page,key,_)=host_fixture().await;
            let mut cx=Context::from_waker(Waker::noop());
            {let mut wait=Box::pin(scheduler.shutdown());assert!(wait.as_mut().poll(&mut cx).is_pending());}
            assert!(store.evict(&page,&key).await.is_err());
            unsafe {imported.close_async().await.unwrap();}
            let result=omni_native_runtime::io::observe(async move {
                scheduler.shutdown().await.unwrap();scheduler.shutdown().await.unwrap();
            },Some(Duration::from_secs(3))).await.unwrap();
            assert!(result.is_some(),"resumed shutdown stalled");store.evict(&page,&key).await.unwrap();
        });
    }
    #[test]
    fn unknown_host_shutdown_reports_quarantine_and_keeps_transport_pins() {
        omni_native_runtime::task::block_on(async {
            let (scheduler,imported,store,page,key,transport)=host_fixture().await;
            drop(imported); // EOF is not the physical close protocol.
            let result=omni_native_runtime::io::observe(async move {scheduler.shutdown().await},Some(Duration::from_secs(3))).await.unwrap();
            assert!(matches!(result,Some(Err(DataFlowError::Quarantined(_)))));
            assert!(store.evict(&page,&key).await.is_err());drop(store);
            assert!(transport.upgrade().is_some(),"unknown read released actual backing/transport");
        });
    }
    #[test]
    fn ordinary_completion_does_not_trigger_owner_drain_and_spurious_wakes_keep_sweep_deadline() {
        omni_native_runtime::task::block_on(async {
            use crate::{global_param::local_transport::LocalTransport,memory::{Location,StorageMedium}};
            let backend=Arc::new(LocalTransport::default());
            let key=|pool:&str|ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:pool.into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            let source=key("source");let target=key("target");
            for key in [&source,&target] {backend.register_location(key.location.clone(),32,8).unwrap();}
            let store=Arc::new(ReplicaStore::new(backend));let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:128,max_active_bytes:256,aging_ms:100}).unwrap();
            // Start the shared IO observer before measuring ordinary work.
            omni_native_runtime::io::sleep(Duration::from_millis(5)).await.unwrap();
            let start=Instant::now();
            for id in 0..32 {
                let page=PageIdentity {parameter:"owner-wake".into(),revision:"r".into(),schema:"s".into(),component:"c".into(),page_id:id};
                drop(store.initialize(&page,&source,&[7;8]).await.unwrap());
                scheduler.copy(TransferPlan {page,source:source.clone(),target:target.clone(),kind:TransferKind::Demand,retire_source:false,queue_timeout:None}).await.unwrap();
            }
            let stats=&scheduler.shared.owner_drain_stats;
            eprintln!("owner-drain normal32 elapsed_us={} completion_signals={} wakes={} sweeps={}",start.elapsed().as_micros(),stats.completion_signals.load(Ordering::Relaxed),stats.wakes.load(Ordering::Relaxed),stats.sweeps.load(Ordering::Relaxed));
            assert_eq!(stats.completion_signals.load(Ordering::Relaxed),0);
            let before=stats.sweeps.load(Ordering::Relaxed);let start=Instant::now();let mut notifications=0;
            while start.elapsed()<Duration::from_millis(110) {
                scheduler.shared.owner_ready.notify_one();notifications+=1;
                omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
            }
            let sweeps=stats.sweeps.load(Ordering::Relaxed)-before;
            eprintln!("owner-drain spurious110ms notifications={notifications} sweeps={sweeps}");
            assert!(sweeps>=1 && sweeps<=4,"stale notifications accelerated or postponed the 50 ms sweep: {sweeps}");
            let owner=scheduler.open_owner().unwrap();
            scheduler.bind_owner_resources(owner,|_|Ok(Arc::new(()))).unwrap();
            scheduler.close_owner(owner).unwrap();
            let shared=scheduler.shared.clone();
            assert!(omni_native_runtime::io::observe(async move {
                loop {
                    let revision=shared.events.observe();
                    if shared.owner_drain_stats.owner_turns.load(Ordering::Relaxed)>0 {break;}
                    shared.events.wait_changed_async(revision).await;
                }
            },Some(Duration::from_secs(1))).await.unwrap().is_some());
            scheduler.shutdown().await.unwrap();
        });
    }
    #[test]
    fn shutdown_receipt_requires_every_original_staging_group_to_be_reclaimed() {
        omni_native_runtime::task::block_on(async {
            use crate::{global_param::local_transport::LocalTransport,memory::{Location,StorageMedium},transport::Transport};
            let backend=Arc::new(LocalTransport::default());
            let key=ReplicaKey {layout:"rows".into(),location:Location {endpoint:"local".into(),epoch:1,pool:"terminal".into(),
                storage:StorageMedium::Host {numa:None,pinned:false}}};
            backend.register_location(key.location.clone(),17,8).unwrap();
            let store=Arc::new(ReplicaStore::new(backend.clone()));
            let scheduler=PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,reserved_demand:1,
                max_records:16,max_active_bytes:64,aging_ms:100}).unwrap();
            let owner=scheduler.open_owner().unwrap();
            let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
            let allocations=backend.allocate_replicas(&key.location,8,17).unwrap();
            for (index,allocation) in allocations.iter().enumerate() {
                assert!(matches!(backend.write_replica(allocation,&[7;8]),crate::memory::Completion::Complete));
                let page=PageIdentity {parameter:"cache".into(),revision:"r".into(),schema:"s".into(),component:"rows".into(),page_id:index as u64};
                drop(store.adopt_staged_dedup(&[(page,key.clone(),allocation.clone())],"0123456789abcdef0123456789abcdef",
                    Arc::downgrade(&scope),|indices|assert_eq!(indices,&[0])).await.unwrap());
            }
            assert_eq!(backend.pool_usage(&key.location).unwrap().available,0);
            scheduler.shutdown().await.unwrap();
            assert_eq!(backend.pool_usage(&key.location).unwrap().available,17,"shutdown falsely acknowledged a partial cleanup sweep");
            scheduler.shutdown().await.unwrap();
        });
    }

}

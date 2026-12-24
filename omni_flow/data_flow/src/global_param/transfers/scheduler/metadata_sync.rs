//! MM-wide reporting uses the physical job ledger, not a per-DP worker.
use super::*;
use crate::global_param::metadata::redis::RedisMetadata;

pub(super) struct MetadataSync {
    submitted:Instant,
    metadata:RedisMetadata,
    refresh:bool,
    refresh_hosts:bool}

impl PhysicalTransfers {
    /// Called by the MM maintenance trigger, never from a running transfer.
    /// A transfer under announcement backpressure drains its own metadata IO
    /// inline: it must not wait on a child job needing its worker permit.
    pub(crate) async fn sync_metadata(self:&Arc<Self>,metadata:RedisMetadata,refresh:bool,refresh_hosts:bool)->Result<bool> {
        let scheduler=self.clone();
        // Cancelling an observer cannot abandon an admitted job/result record.
        // This owned Future only observes the existing ledger, never executes IO.
        omni_native_runtime::io::submit(async move {
            scheduler.sync_metadata_owned(metadata,refresh,refresh_hosts).await
        })?.await.ok_or_else(||DataFlowError::Metadata("metadata sync observer stopped".into()))?
    }
    async fn sync_metadata_owned(&self,metadata:RedisMetadata,refresh:bool,refresh_hosts:bool)->Result<bool> {
        let mut pending=vec![Pending {plan:WorkPlan::MetadataSync(MetadataSync {submitted:Instant::now(),metadata,refresh,refresh_hosts}),
            bytes:0,waiting_for:None,after:vec![],frontier:vec![]}];
        let token=self.enqueue(&mut self.shared.state.lock(),&mut pending,true)?.remove(0);
        self.shared.events.notify();
        loop {
            let observed=self.shared.events.observe();
            {
                let mut state=self.shared.state.lock();
                let job=&state.jobs[&token.id];
                let status=job.status();
                if status.has_result() {
                    if job.releasable() {state.remove_job(token.id);}
                    drop(state);self.shared.events.notify();
                    return match status {
                        TransferStatus::MetadataSynced {pending}=>Ok(pending),
                        other=>Err(DataFlowError::Metadata(format!("MM metadata sync: {other:?}")))};
                }
            }
            self.shared.events.wait_changed_async(observed).await;
        }
    }
}

pub(super) async fn run(shared:&Shared,mut wave:Vec<(u64,Pending)>)->worker::Finished {
    let (id,pending)=wave.pop().unwrap();
    if !shared.state.lock().jobs.get_mut(&id).unwrap().admit_publication() {
        return vec![(id,pending,Event::AbortConfirmed,None)];
    }
    let WorkPlan::MetadataSync(work)=&pending.plan else {unreachable!()};
    let result=omni_native_runtime::task::catch_unwind(async {
        let trace=std::env::var_os("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS").as_deref()==Some(std::ffi::OsStr::new("1"));
        let started=Instant::now();let queue_ms=work.submitted.elapsed().as_secs_f64()*1000.0;
        // Attempt independent streams even if one fails. Dirty mutations remain
        // owned by metadata until exact acknowledgements permit their removal.
        // Local publication is already atomic in the original MM authority.
        // There is no replica/directory writeback or refresh to schedule.
        // Keep host lease cleanup, reclaim maintenance and the same drain ledger.
        let local=work.metadata.is_local();
        let sessions=if local {Ok(false)}else{work.metadata.sync_session_updates().await};
        let session_end=Instant::now();
        let directory=if local {Ok(false)}else{work.metadata.sync_directory_updates().await};
        let directory_end=Instant::now();
        let refresh=if !local && work.refresh {work.metadata.refresh_directory().await} else {Ok(())};
        let refresh_end=Instant::now();
        let hosts=if work.refresh_hosts {work.metadata.refresh_session_hosts_with_interval(Duration::from_millis(500)).await} else {Ok(())};
        let hosts_end=Instant::now();
        let expired_handoffs = shared.store.expire_handoff_protections(Instant::now());
        let expired_staged_res = shared.store.expire_staged_reservations(crate::global_param::replicas::staged_stream_ttl());
        let expired_staged_src = shared.store.expire_staged_sources(crate::global_param::replicas::staged_stream_ttl());
        if expired_handoffs > 0 || expired_staged_res > 0 || expired_staged_src > 0 {
            shared.events.notify();
        }
        shared.store.maintain_reclaim_indexes_bounded(Some(2)).await;
        if trace {eprintln!("[ttft.v2.metadata.sync] queue_ms={queue_ms:.3} session_ms={:.3} directory_ms={:.3} refresh_ms={:.3} hosts_ms={:.3} reclaim_index_ms={:.3}",
            (session_end-started).as_secs_f64()*1000.0,(directory_end-session_end).as_secs_f64()*1000.0,
            (refresh_end-directory_end).as_secs_f64()*1000.0,(hosts_end-refresh_end).as_secs_f64()*1000.0,
            hosts_end.elapsed().as_secs_f64()*1000.0);}
        refresh?;hosts?;
        Ok(sessions? | directory?)
    }).await.unwrap_or_else(|_|Err(DataFlowError::Metadata("metadata sync unwound; announcements remain replayable".into())));
    let (event,outcome)=match result {
        Ok(pending)=>(Event::CommitConfirmed,Outcome::MetadataSynced(pending)),
        Err(error)=>(Event::AbortConfirmed,Outcome::from_error(error))};
    vec![(id,pending,event,Some(outcome))]
}

#[cfg(test)]
#[path="../../../../tests/support/redis.rs"]
mod fixture;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::global_param::{local_transport::LocalTransport,metadata::redis::{PublishedReplica,MatchingConfig}};

    fn scheduler()->Arc<PhysicalTransfers> {
        let store=Arc::new(ReplicaStore::new(Arc::new(LocalTransport::default())));
        Arc::new(PhysicalTransfers::new(1,store,TransferLimits {workers:1,capacity:8,reserved_demand:1,
            max_records:16,max_active_bytes:64,aging_ms:100}).unwrap())
    }
    fn row(id:u64)->(PageIdentity,PublishedReplica) {
        (PageIdentity {parameter:"tensor".into(),revision:"r".repeat(64).into(),schema:"s".repeat(64).into(),
            component:"whole".into(),page_id:id},
        PublishedReplica {id:format!("replica-{}",id%2).into(),provider:"local".into(),epoch:"1".into(),
            layout:"whole".into(),generation:"1".into(),slot:(id/2).to_string(),bytes:"8".into(),state:"ready".into()})
    }
    #[test]
    fn local_maintenance_has_no_global_writeback_and_preserves_shutdown() {
        omni_native_runtime::task::block_on(async {
            let metadata=RedisMetadata::new_local("local-maintenance").unwrap();
            let scheduler=scheduler();
            assert!(!scheduler.sync_metadata(metadata.clone(),true,true).await.unwrap());
            assert_eq!(metadata.session_metadata_publication_diagnostics()["sync_attempts"],0);
            assert!(scheduler.shared.state.lock().jobs.is_empty());
            scheduler.shutdown().await.unwrap();
            assert!(matches!(scheduler.sync_metadata(metadata,true,true).await,Err(DataFlowError::Stopping)));
        });
    }
    #[test]
    fn one_mm_reports_multiple_replica_domains_in_bounded_waves_and_retries_errors() {
        omni_native_runtime::task::block_on(async {
            let server=fixture::Server::new();
            let metadata=RedisMetadata::new(&server.url,"mm-report",1,Duration::from_secs(1)).unwrap();
            metadata.set_matching(MatchingConfig::default()).unwrap();
            let scheduler=scheduler();
            let wave_cap = (crate::global_param::limits::DEFAULT_INVENTORY_LIMIT as u64) * 4;
            let rows=(0..wave_cap+100).map(row).collect::<Vec<_>>();
            for batch in rows.chunks(128) {metadata.publish_ready_batch(batch).await.unwrap();}
            let key=metadata.page_keys(&rows[0].0).unwrap()[2].clone();
            redis::cmd("SET").arg(&key).arg("wrong-type").query::<()>(&mut server.raw()).unwrap();
            assert!(scheduler.sync_metadata(metadata.clone(),false,false).await.is_err());
            assert!(scheduler.shared.state.lock().jobs.is_empty(),"failed sync must release its queue record");
            redis::cmd("DEL").arg(&key).query::<()>(&mut server.raw()).unwrap();
            assert!(scheduler.sync_metadata(metadata.clone(),false,false).await.unwrap());
            assert!(!scheduler.sync_metadata(metadata.clone(),true,true).await.unwrap());
            for (page,expected) in &rows {
                let key=metadata.page_keys(page).unwrap()[2].clone();
                let mut stored:std::collections::BTreeMap<String,String>=redis::cmd("HGETALL").arg(key).query(&mut server.raw()).unwrap();
                assert_eq!(stored.remove("__ledger").as_deref(),Some("0"));assert_eq!(stored.len(),1);
                assert_eq!(PublishedReplica::decode_stored(&*expected.id,stored.values().next().unwrap()).unwrap(),*expected);
            }
            let state=scheduler.shared.state.lock();
            assert!(state.jobs.is_empty());assert!(state.queue.is_empty());assert_eq!(state.background,0);
            drop(state);scheduler.shutdown().await.unwrap();
        });
    }

    #[test]
    fn admitted_reporting_allows_shutdown_but_still_requires_physical_drain() {
        omni_native_runtime::task::block_on(omni_native_runtime::io::observe(async {
            let server=fixture::Server::new();
            let metadata=RedisMetadata::new(&server.url,"shutdown-report",1,Duration::from_secs(2)).unwrap();
            metadata.set_matching(MatchingConfig::default()).unwrap();
            metadata.publish_ready_batch(&[row(0)]).await.unwrap();
            redis::cmd("CLIENT").arg("PAUSE").arg(300).arg("WRITE").query::<()>(&mut server.raw()).unwrap();
            let scheduler=scheduler();let observer=scheduler.clone();let pending=metadata.clone();
            let task=omni_native_runtime::io::submit(async move {observer.sync_metadata(pending,false,false).await}).unwrap();
            omni_native_runtime::io::timeout(Duration::from_secs(3),async {
                loop {
                    if scheduler.shared.state.lock().jobs.values().any(|job|job.progress()==Progress::MetadataPending) {break;}
                    omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
                }
            }).await.unwrap();
            assert!(scheduler.active());assert!(!scheduler.blocks_shutdown());
            scheduler.shutdown().await.unwrap();
            // Stop may cancel the observer's result; accepted Redis IO must
            // nonetheless have completed before the physical drain returns.
            let _=task.await;
            let key=metadata.page_keys(&row(0).0).unwrap()[2].clone();
            assert_eq!(redis::cmd("HLEN").arg(key).query::<usize>(&mut server.raw()).unwrap(),2);
            assert!(!scheduler.active());
        },None)).unwrap().unwrap();
    }

    #[test]
    fn stopped_mm_rejects_reporting_without_consuming_pending_announcements() {
        omni_native_runtime::task::block_on(async {
            let server=fixture::Server::new();
            let metadata=RedisMetadata::new(&server.url,"stopped-report",1,Duration::from_secs(1)).unwrap();
            metadata.set_matching(MatchingConfig::default()).unwrap();
            metadata.publish_ready_batch(&[row(0)]).await.unwrap();
            let stopped=scheduler();stopped.shutdown().await.unwrap();
            assert!(matches!(stopped.sync_metadata(metadata.clone(),false,false).await,Err(DataFlowError::Stopping)));
            assert!(stopped.shared.state.lock().jobs.is_empty());
            let live=scheduler();assert!(!live.sync_metadata(metadata.clone(),false,false).await.unwrap());
            let key=metadata.page_keys(&row(0).0).unwrap()[2].clone();
            assert_eq!(redis::cmd("HLEN").arg(key).query::<usize>(&mut server.raw()).unwrap(),2);
            live.shutdown().await.unwrap();
        });
    }

    #[test]
    fn single_worker_copy_drains_reporting_backpressure_without_child_jobs() {
        omni_native_runtime::task::block_on(omni_native_runtime::io::observe(async {
            use crate::{Transport,memory::{Location,StorageMedium}};
            let server=fixture::Server::new();
            let metadata=Arc::new(RedisMetadata::new(&server.url,"copy-report",1,Duration::from_secs(1)).unwrap());
            metadata.set_matching(MatchingConfig {max_pending_announcements:Some(1),..Default::default()}).unwrap();
            let backend=Arc::new(LocalTransport::default());
            let source=ReplicaKey {layout:"whole".into(),location:Location {endpoint:"local".into(),epoch:1,
                pool:"source-replica".into(),storage:StorageMedium::Host {numa:None,pinned:false}}};
            let target=ReplicaKey {location:Location {pool:"target-replica".into(),..source.location.clone()},..source.clone()};
            for key in [&source,&target] {backend.register_location(key.location.clone(),4,8).unwrap();}
            let held=backend.allocate_replicas(&target.location,8,1).unwrap();
            let store=Arc::new(ReplicaStore::with_metadata(backend.clone(),Some(metadata.clone())));let page=row(0).0;
            metadata.configure(&page,vec!["whole".into()],vec![vec!["whole".into()]]).await.unwrap();
            metadata.heartbeat(&page,"local",1,60_000).await.unwrap();
            let source_slot=store.initialize(&page,&source,&[7;8]).await.unwrap().allocation().slot;
            let scheduler=Arc::new(PhysicalTransfers::new(1,store.clone(),TransferLimits {workers:1,capacity:8,
                reserved_demand:1,max_records:16,max_active_bytes:64,aging_ms:100}).unwrap());
            let allocation=omni_native_runtime::io::timeout(Duration::from_secs(3),scheduler.copy(TransferPlan {
                page:page.clone(),source:source.clone(),target:target.clone(),kind:TransferKind::Demand,
                retire_source:false,queue_timeout:None})).await.unwrap().unwrap();
            assert_ne!(source_slot,allocation.slot,"copy must not require equal slot indices across owners");
            assert_eq!(store.acquire(&page,&target).unwrap().read().unwrap(),vec![7;8]);
            assert!(!scheduler.sync_metadata((*metadata).clone(),false,false).await.unwrap());
            let key=metadata.page_keys(&page).unwrap()[2].clone();
            assert_eq!(redis::cmd("HLEN").arg(key).query::<usize>(&mut server.raw()).unwrap(),3);
            assert!(scheduler.shared.state.lock().jobs.is_empty());
            backend.free_replicas(&held).unwrap();scheduler.shutdown().await.unwrap();
        },None)).unwrap().unwrap();
    }

    #[test]
    fn cancelled_sync_observer_does_not_abandon_io_or_job_record() {
        omni_native_runtime::task::block_on(omni_native_runtime::io::observe(async {
            use std::{future::Future,task::{Context,Waker}};
            let server=fixture::Server::new();
            let metadata=RedisMetadata::new(&server.url,"cancel-report",1,Duration::from_secs(2)).unwrap();
            metadata.set_matching(MatchingConfig::default()).unwrap();
            metadata.publish_ready_batch(&[row(0)]).await.unwrap();
            redis::cmd("CLIENT").arg("PAUSE").arg(200).arg("WRITE").query::<()>(&mut server.raw()).unwrap();
            let scheduler=scheduler();
            let mut observer=Box::pin(scheduler.sync_metadata(metadata.clone(),false,false));
            assert!(observer.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
            // Wait for actual admission, then cancel only the external observer.
            omni_native_runtime::io::timeout(Duration::from_secs(3),async {
                while scheduler.shared.state.lock().next==1 {omni_native_runtime::task::yield_once().await;}
            }).await.unwrap();
            drop(observer);
            omni_native_runtime::io::timeout(Duration::from_secs(3),async {
                loop {
                    let observed=scheduler.shared.events.observe();
                    if scheduler.shared.state.lock().jobs.is_empty() {break;}
                    scheduler.shared.events.wait_changed_async(observed).await;
                }
            }).await.unwrap();
            let key=metadata.page_keys(&row(0).0).unwrap()[2].clone();
            assert_eq!(redis::cmd("HLEN").arg(key).query::<usize>(&mut server.raw()).unwrap(),2);
            scheduler.shutdown().await.unwrap();
        },None)).unwrap().unwrap();
    }
}

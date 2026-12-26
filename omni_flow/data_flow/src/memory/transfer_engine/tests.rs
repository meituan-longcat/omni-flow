use super::*;
use abi::faults::{self, Fault};
#[path = "../../../tests/support/redis.rs"]
mod redis_fixture;
#[path = "../../../tests/support/redis_proxy.rs"]
mod redis_proxy;
#[path="device_tests.rs"]
mod device_tests;
fn fault_engine(fault: Fault) -> (NativeEngine, Arc<faults::Counters>) {
    let (api, handle, counters) = faults::api(fault);
    (NativeEngine { inner: Arc::new(Inner { api, handle, calls: Mutex::new(()), poisoned: AtomicBool::new(false), endpoint: "fixture".into(), protocol:Protocol::Rdma, segments: Mutex::default(), host_numa_cursor: AtomicUsize::new(0) }) }, counters)
}

#[test]
fn parse_online_numa_nodes_handles_single_ranges_lists_and_fallback() {
    assert_eq!(parse_online_numa_nodes("0\n"), vec![0]);
    assert_eq!(parse_online_numa_nodes("0-1\n"), vec![0, 1]);
    assert_eq!(parse_online_numa_nodes("0-3,8,10-11"), vec![0, 1, 2, 3, 8, 10, 11]);
    assert_eq!(parse_online_numa_nodes(""), vec![0]);
    assert_eq!(parse_online_numa_nodes("invalid"), vec![0]);
}

struct PublishedFixture {
    _server: redis_fixture::Server,
    metadata: Arc<crate::global_param::metadata::redis::RedisMetadata>,
    source: transport::MooncakeTransport,
    target: transport::MooncakeTransport,
    copies: Vec<crate::global_param::transfers::published_read::PublishedCopy>,
    counters: Arc<faults::Counters>}
impl PublishedFixture {
    fn new(fault: Fault) -> Self {
        let server = redis_fixture::Server::new(); let url = server.url.clone();
        Self::with_server(fault, server, &url)
    }
    fn with_server(fault: Fault, server: redis_fixture::Server, url: &str) -> Self {
        use crate::{Transport, memory::{Location, StorageMedium}, global_param::{replicas::{PageIdentity, ReplicaKey},
            metadata::redis::{RedisMetadata, PublishedReplica}, transfers::published_read::PublishedCopy}};
        let metadata = Arc::new(RedisMetadata::new(url, "published-fault", 1, Duration::from_millis(300)).unwrap());
        metadata.enable_strict_for_testing();
        let make = |name: &str, fault| {
            let (engine, counters) = fault_engine(fault);
            let transport = transport::MooncakeTransport::new(engine, name.into(), 1, Duration::from_secs(1)).unwrap();
            let key = ReplicaKey { location: Location { endpoint: name.into(), epoch: 1, pool: "host".into(),
                storage: StorageMedium::Host { numa: None, pinned: false } }, layout: "tp1".into() };
            transport.register_location(key.location.clone(), 2, 8).unwrap();
            let pages = transport.allocate_replicas(&key.location, 8, 2).unwrap();
            (transport, key, pages, counters)
        };
        let (source, key, sources, _) = make("source", Fault::None);
        let (target, _, targets, counters) = make("target", fault);
        let copies: Vec<_> = sources.into_iter().zip(targets).enumerate().map(|(id, (source, target))|
            PublishedCopy { page: PageIdentity { parameter: "kv".into(), revision: "v1".into(), schema: "s1".into(),
                component: "kv".into(), page_id: id as u64 }, source_key: key.clone(), source, target }).collect();
        omni_native_runtime::task::block_on(metadata.configure(&copies[0].page, vec!["tp1".into()], vec![vec!["tp1".into()]])).unwrap();
        omni_native_runtime::task::block_on(metadata.heartbeat(&copies[0].page, "source", 1, 60_000)).unwrap();
        let rows: Vec<_> = copies.iter().map(|copy| (copy.page.clone(),
            PublishedReplica::from_allocation(&copy.source_key, &copy.source).unwrap())).collect();
        omni_native_runtime::task::block_on(metadata.publish_ready_batch(&rows)).unwrap();
        Self { _server: server, metadata, source, target, copies, counters }
    }
    fn prepare(&self) -> crate::global_param::transfers::published_read::PublishedRead {
        omni_native_runtime::task::block_on(crate::global_param::transfers::published_read::PublishedRead::prepare(
            self.metadata.clone(), &self.source, &self.target, &self.copies)).unwrap()
    }
    fn withdrawal(&self) -> crate::types::Result<()> {
        use crate::global_param::metadata::redis::PublishedReplica;
        omni_native_runtime::task::block_on(self.metadata.withdraw_batch(&self.copies.iter().map(|copy| (copy.page.clone(),
            vec![PublishedReplica::from_allocation(&copy.source_key, &copy.source).unwrap()])).collect::<Vec<_>>()))
    }
}

#[test]
fn published_read_cancel_before_submit_releases_only_on_explicit_metadata_lane() {
    use crate::{Transport, memory::ReadOutcome, global_param::transfers::published_read::LeaseRelease};
    use std::task::Poll;
    let fixture = PublishedFixture::new(Fault::None);
    let mut operation = fixture.prepare();
    assert!(omni_native_runtime::task::block_on(operation.release_sources()).is_err());
    assert!(omni_native_runtime::task::block_on(operation.reconcile_sources()).is_err());
    assert!(fixture.withdrawal().is_err());
    assert!(fixture.source.free_replica(&fixture.copies[0].source).is_err());
    operation.cancel(); operation.submit();
    assert_eq!(operation.poll(), Poll::Ready(ReadOutcome::Cancelled));
    assert!(fixture.withdrawal().is_err());
    omni_native_runtime::task::block_on(operation.release_sources()).unwrap(); omni_native_runtime::task::block_on(operation.release_sources()).unwrap();
    assert_eq!(operation.lease_release(), &LeaseRelease::Released);
    fixture.withdrawal().unwrap();
    assert_eq!(fixture.counters.submits.load(Ordering::SeqCst), 0);
}

#[test]
fn published_read_unknown_or_abandoned_io_never_unlocks_sources() {
    use crate::{Transport, memory::ReadOutcome};
    use std::task::Poll;
    for fault in [Fault::Submit, Fault::Query, Fault::Short, Fault::Free, Fault::Pending] {
        let fixture = PublishedFixture::new(fault);
        let mut operation = fixture.prepare(); operation.submit(); operation.cancel();
        let result = operation.poll();
        if matches!(fault, Fault::Pending) { assert!(result.is_pending()); }
        else { assert!(matches!(result, Poll::Ready(ReadOutcome::Unknown(_)))); }
        assert!(omni_native_runtime::task::block_on(operation.release_sources()).is_err());
        assert!(omni_native_runtime::task::block_on(operation.reconcile_sources()).is_err());
        drop(operation);
        assert!(fixture.withdrawal().is_err());
        assert!(fixture.source.free_replica(&fixture.copies[0].source).is_err());
        assert_eq!(fixture.counters.submits.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn published_read_metadata_failure_is_not_retried_by_poll_or_release() {
    use crate::{memory::ReadOutcome, global_param::transfers::published_read::LeaseRelease};
    use std::task::Poll;
    let fixture = PublishedFixture::new(Fault::None);
    let mut operation = fixture.prepare(); operation.submit();
    assert_eq!(operation.poll(), Poll::Ready(ReadOutcome::Complete));
    assert_eq!(fixture.counters.frees.load(Ordering::SeqCst), 1);
    let keys = fixture.metadata.page_keys(&fixture.copies[1].page).unwrap();
    let _: () = redis::cmd("HSET").arg(&keys[3]).arg("__schema").arg("bad").query(&mut fixture._server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(operation.release_sources()).is_err());
    assert!(matches!(operation.lease_release(), LeaseRelease::Unconfirmed(_)));
    let _: () = redis::cmd("HSET").arg(&keys[3]).arg("__schema").arg("1").query(&mut fixture._server.raw()).unwrap();
    assert_eq!(operation.poll(), Poll::Ready(ReadOutcome::Complete));
    assert!(omni_native_runtime::task::block_on(operation.release_sources()).is_err());
    assert!(fixture.withdrawal().is_err());
    assert_eq!(fixture.counters.frees.load(Ordering::SeqCst), 1);
    omni_native_runtime::task::block_on(operation.reconcile_sources()).unwrap();
    assert_eq!(operation.lease_release(), &LeaseRelease::Released);
    fixture.withdrawal().unwrap();
}

#[test]
fn published_read_recovers_lost_release_ack_without_resubmitting_native_io() {
    use crate::{memory::ReadOutcome, global_param::transfers::published_read::LeaseRelease};
    use redis_proxy::{Proxy, DropReply};
    use std::task::Poll;
    for fault in [DropReply::BeforeApply, DropReply::AfterApply, DropReply::DelayedApply] {
        let server = redis_fixture::Server::new(); let proxy = Proxy::new(&server.url);
        let fixture = PublishedFixture::with_server(Fault::None, server, &proxy.url);
        let mut operation = fixture.prepare(); operation.submit();
        assert_eq!(operation.poll(), Poll::Ready(ReadOutcome::Complete));
        proxy.arm(fault);
        assert!(omni_native_runtime::task::block_on(operation.release_sources()).is_err());
        assert_eq!(proxy.dropped(), 1);
        assert!(matches!(operation.lease_release(), LeaseRelease::Unconfirmed(_)));
        assert_eq!(operation.poll(), Poll::Ready(ReadOutcome::Complete));
        assert!(omni_native_runtime::task::block_on(operation.release_sources()).is_err()); // ordinary API still does not retry
        omni_native_runtime::task::block_on(operation.reconcile_sources()).unwrap(); omni_native_runtime::task::block_on(operation.reconcile_sources()).unwrap();
        if matches!(fault, DropReply::DelayedApply) { assert_eq!(proxy.deliver_delayed(), vec![false]); }
        assert_eq!(operation.lease_release(), &LeaseRelease::Released);
        fixture.withdrawal().unwrap();
        assert_eq!(fixture.counters.submits.load(Ordering::SeqCst), 1);
        assert_eq!(fixture.counters.queries.load(Ordering::SeqCst), 1);
        assert_eq!(fixture.counters.frees.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn published_read_stale_metadata_drops_prepared_pins_without_native_submission() {
    use crate::{Transport, global_param::transfers::published_read::PublishedRead};
    let fixture = PublishedFixture::new(Fault::None);
    fixture.withdrawal().unwrap();
    assert!(omni_native_runtime::task::block_on(PublishedRead::prepare(fixture.metadata.clone(), &fixture.source, &fixture.target, &fixture.copies)).is_err());
    fixture.source.free_replicas(&fixture.copies.iter().map(|copy| copy.source.clone()).collect::<Vec<_>>()).unwrap();
    fixture.target.free_replicas(&fixture.copies.iter().map(|copy| copy.target.clone()).collect::<Vec<_>>()).unwrap();
    assert_eq!(fixture.counters.submits.load(Ordering::SeqCst), 0);
}

#[test]
fn published_read_fanout_shares_one_reader_but_fences_all_targets() {
    use crate::memory::ReadOutcome;
    use std::task::Poll;
    let mut fixture = PublishedFixture::new(Fault::None);
    fixture.copies[1].page = fixture.copies[0].page.clone();
    fixture.copies[1].source = fixture.copies[0].source.clone();
    let mut operation = fixture.prepare();
    let keys = fixture.metadata.page_keys(&fixture.copies[0].page).unwrap();
    let count: usize = redis::cmd("HLEN").arg(&keys[3]).query(&mut fixture._server.raw()).unwrap();
    assert_eq!(count, 2, "one schema field and one shared-source reader");
    operation.submit();
    assert_eq!(operation.poll(), Poll::Ready(ReadOutcome::Complete));
    assert_eq!(fixture.counters.submits.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.counters.queries.load(Ordering::SeqCst), 2);
    omni_native_runtime::task::block_on(operation.release_sources()).unwrap();
    let count: usize = redis::cmd("HLEN").arg(&keys[3]).query(&mut fixture._server.raw()).unwrap();
    assert_eq!(count, 1);
}
#[test]
fn local_copy_bypasses_native_submit_and_rejects_poisoned_storage() {
    // Native submission would fail with this fixture; a local copy must not
    // enter that path or poison otherwise valid registered storage.
    let (engine,_) = fault_engine(Fault::Submit);
    let source=engine.allocate_host(8).unwrap();let target=engine.allocate_host(8).unwrap();
    source.write(0,&[7;8]).unwrap();source.copy_local_to(&target).unwrap();
    assert_eq!(target.read().unwrap(),vec![7;8]);
    source.copy_local_to(&source).unwrap();
    assert!(source.copy_local_to(&engine.allocate_host(4).unwrap()).is_err());
    source.export_read().unwrap().quarantine();
    assert!(source.copy_local_to(&target).is_err());
}
#[test]
fn uncertain_native_outcomes_never_unregister_or_destroy() {
    for fault in [Fault::Submit, Fault::Query, Fault::Pending, Fault::Short, Fault::Free] {
        let (engine, counters) = fault_engine(fault);
        let target = engine.allocate_host(8).unwrap(); let source = [1u8; 8];
        // Fault fixture never dereferences the source; it remains alive
        // regardless, and no real DMA is represented by this unit test.
        let completion = unsafe { engine.read_batch(&target, "peer", &[ReadSpan {
            local_offset: 0, remote_address: source.as_ptr() as u64, bytes: 8}], Duration::from_millis(1)) };
        assert!(matches!(completion, Completion::Unknown(_)));
        assert!(!engine.healthy()); assert!(target.read().is_err()); assert!(engine.allocate_host(8).is_err());
        drop(target); drop(engine);
        assert_eq!(counters.unregisters.load(Ordering::SeqCst), 0);
        assert_eq!(counters.destroys.load(Ordering::SeqCst), 0);
        assert_eq!(counters.frees.load(Ordering::SeqCst), usize::from(matches!(fault, Fault::Free)));
    }
}
#[test]
fn registration_and_unregistration_failures_retain_native_ownership() {
    let (engine, counters) = fault_engine(Fault::Register);
    assert!(engine.allocate_host(8).is_err()); drop(engine);
    assert_eq!(counters.destroys.load(Ordering::SeqCst), 0);
    let (engine, counters) = fault_engine(Fault::Unregister);
    drop(engine.allocate_host(8).unwrap()); assert!(!engine.healthy()); drop(engine);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst), 1);
    assert_eq!(counters.destroys.load(Ordering::SeqCst), 0);
}
#[test]
fn confirmed_completion_releases_batch_then_buffer_then_engine() {
    let (engine, counters) = fault_engine(Fault::None);
    let target = engine.allocate_host(8).unwrap(); let source = [1u8; 8];
    let completion = unsafe { engine.read_batch(&target, "peer", &[ReadSpan {
        local_offset: 0, remote_address: source.as_ptr() as u64, bytes: 8}], Duration::from_secs(1)) };
    assert!(matches!(completion, Completion::Complete));
    assert_eq!(counters.frees.load(Ordering::SeqCst), 1);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst), 0);
    drop(target); assert_eq!(counters.unregisters.load(Ordering::SeqCst), 1);
    drop(engine); assert_eq!(counters.destroys.load(Ordering::SeqCst), 1);
}
#[test]
fn deferred_batch_cleanup_after_confirmed_task_completion_stays_healthy() {
    let (engine, counters) = fault_engine(Fault::FreeDeferred);
    let target = engine.allocate_host(8).unwrap();
    let source = [1u8; 8];
    let completion = unsafe {
        engine.read_batch(
            &target,
            "peer",
            &[ReadSpan { local_offset: 0, remote_address: source.as_ptr() as u64, bytes: 8 }],
            Duration::from_millis(50),
        )
    };
    assert!(matches!(completion, Completion::Complete));
    assert!(engine.healthy());
    assert_eq!(counters.frees.load(Ordering::SeqCst), 1);
    drop(target);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst), 1);
    drop(engine);
    assert_eq!(counters.destroys.load(Ordering::SeqCst), 1);
}
#[test]
fn whole_batch_is_validated_before_any_native_submit() {
    let mut spans = vec![ReadSpan { local_offset: 0, remote_address: 64, bytes: 8 }, ReadSpan { local_offset: 8, remote_address: 128, bytes: 8 }];
    assert!(validate_spans(16, &spans).is_ok());
    spans[1].local_offset = 7; assert!(validate_spans(16, &spans).is_err());
    spans[1].local_offset = 9; assert!(validate_spans(16, &spans).is_err());
    spans[1].local_offset = 8; spans[1].remote_address = u64::MAX; assert!(validate_spans(16, &spans).is_err());
    assert!(validate_spans(16, &[]).is_err());
}

#[test]
fn submit_poll_is_nonblocking_and_terminal_polls_do_not_repeat_native_work() {
    use std::task::Poll;
    let (engine, counters) = fault_engine(Fault::PendingOnce);
    let target = engine.allocate_host(16).unwrap();
    let source = [1u8; 16];
    let spans = [
        ReadSpan { local_offset: 0, remote_address: source.as_ptr() as u64, bytes: 8 },
        ReadSpan { local_offset: 8, remote_address: source.as_ptr() as u64 + 8, bytes: 8 },
    ];
    let mut operation = unsafe { engine.submit_read(&target, "peer", &spans) }.unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(counters.queries.load(Ordering::SeqCst), 0);
    assert!(matches!(operation.poll(), Poll::Pending));
    assert_eq!(counters.frees.load(Ordering::SeqCst), 0, "one pending span must prevent batch release");
    assert!(matches!(unsafe { engine.submit_read(&target, "peer", &spans) }, Err(Completion::FailedSafe(_))));
    let other = engine.allocate_host(8).unwrap();
    other.write(0, &[2; 8]).unwrap(); drop(other);
    assert!(matches!(operation.poll(), Poll::Ready(Completion::Complete)));
    assert!(matches!(operation.poll(), Poll::Ready(Completion::Complete)));
    assert!(matches!(operation.quarantine("late cancel".into()), Completion::Complete));
    assert!(engine.healthy());
    target.write(0, &[4; 8]).unwrap(); // terminal poll released the target guard
    assert_eq!(counters.submits.load(Ordering::SeqCst), 1);
    assert_eq!(counters.queries.load(Ordering::SeqCst), 3);
    assert_eq!(counters.frees.load(Ordering::SeqCst), 1);
    drop(operation); drop(target); drop(engine);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst), 2);
    assert_eq!(counters.destroys.load(Ordering::SeqCst), 1);
}

#[test]
fn dropping_pending_native_handle_is_quarantine_not_abort() {
    let (engine, counters) = fault_engine(Fault::Pending);
    let target = engine.allocate_host(8).unwrap(); let source = [1u8; 8];
    let mut operation = unsafe { engine.submit_read(&target, "peer", &[ReadSpan {
        local_offset: 0, remote_address: source.as_ptr() as u64, bytes: 8}]) }.unwrap_or_else(|e| panic!("{e:?}"));
    assert!(matches!(operation.poll(), std::task::Poll::Pending));
    drop(operation);
    assert!(target.read().is_err()); assert!(target.write(0, &[1; 8]).is_err());
    assert!(!engine.healthy()); drop(target); drop(engine);
    assert_eq!(counters.submits.load(Ordering::SeqCst), 1);
    assert_eq!(counters.frees.load(Ordering::SeqCst), 0);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst), 0);
    assert_eq!(counters.destroys.load(Ordering::SeqCst), 0);
}

#[test]
fn invalid_submit_batch_never_touches_the_engine() {
    let (engine, counters) = fault_engine(Fault::None);
    let target = engine.allocate_host(8).unwrap(); let source = [1u8; 8];
    assert!(matches!(unsafe { engine.submit_read(&target, "peer", &[ReadSpan {
        local_offset: 1, remote_address: source.as_ptr() as u64, bytes: 8}]) }, Err(Completion::FailedSafe(_))));
    assert_eq!(counters.submits.load(Ordering::SeqCst), 0);
    assert_eq!(counters.queries.load(Ordering::SeqCst), 0);
    assert!(engine.healthy()); target.write(0, &[1; 8]).unwrap();
}

#[test]
fn owned_exports_allow_shared_reads_but_exclude_writes_and_outlive_facades() {
    let (engine, counters) = fault_engine(Fault::None);
    let source = engine.allocate_host(8).unwrap();
    let export = source.export_read().unwrap();
    let other = source.export_read().unwrap();
    assert!(source.write(0, &[1; 8]).is_err());
    assert_eq!(source.read().unwrap(), vec![0; 8]);
    let target = engine.allocate_host(8).unwrap();
    assert!(target.copy_local_to(&source).is_err());
    source.copy_local_to(&target).unwrap();
    drop(source); drop(target); drop(engine); drop(other);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst), 1);
    std::thread::spawn(move || { assert_eq!(export.len(), 8); drop(export); }).join().unwrap();
    assert_eq!(counters.unregisters.load(Ordering::SeqCst), 2);
    assert_eq!(counters.destroys.load(Ordering::SeqCst), 1);
}

#[test]
fn multi_target_batch_is_one_submission_and_can_move_to_another_worker() {
    let (engine, counters) = fault_engine(Fault::PendingOnce);
    let targets = [engine.allocate_host(8).unwrap(), engine.allocate_host(8).unwrap()];
    let spans = [TargetReadSpan { target: 0, local_offset: 0, remote_address: 64, bytes: 8, remote_region: None },
        TargetReadSpan { target: 1, local_offset: 0, remote_address: 128, bytes: 8, remote_region: None }];
    // Mock never dereferences these source addresses; no actual remote DMA.
    let mut operation = unsafe { engine.submit_targets(&targets, "peer", &spans) }.unwrap();
    assert!(targets[0].read().is_err());
    assert!(targets[1].write(0, &[0; 8]).is_err());
    assert!(matches!(operation.poll(), std::task::Poll::Pending));
    drop(targets); drop(engine);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst), 0);
    std::thread::spawn(move || {
        assert!(matches!(operation.poll(), std::task::Poll::Ready(Completion::Complete)));
    }).join().unwrap();
    assert_eq!(counters.submits.load(Ordering::SeqCst), 1);
    assert_eq!(counters.frees.load(Ordering::SeqCst), 1);
    assert_eq!(counters.unregisters.load(Ordering::SeqCst), 2);
    assert_eq!(counters.destroys.load(Ordering::SeqCst), 1);
}

#[test]
fn multi_target_preflight_rolls_back_on_late_bounds_alias_or_foreign_engine() {
    let (engine, counters) = fault_engine(Fault::None);
    let (foreign, _) = fault_engine(Fault::None);
    let first = engine.allocate_host(8).unwrap();
    let second = engine.allocate_host(8).unwrap();
    let spans = [TargetReadSpan { target: 0, local_offset: 0, remote_address: 64, bytes: 8, remote_region: None },
        TargetReadSpan { target: 1, local_offset: 0, remote_address: 128, bytes: 8, remote_region: None }];
    for targets in [vec![first.clone(), first.clone()], vec![first.clone(), foreign.allocate_host(8).unwrap()]] {
        assert!(matches!(unsafe { engine.submit_targets(&targets, "peer", &spans) }, Err(Completion::FailedSafe(_))));
        first.write(0, &[0; 8]).unwrap();
    }
    let mut invalid = spans; invalid[1].local_offset = 1;
    assert!(matches!(unsafe { engine.submit_targets(&[first.clone(), second.clone()], "peer", &invalid) }, Err(Completion::FailedSafe(_))));
    first.write(0, &[0; 8]).unwrap(); second.write(0, &[0; 8]).unwrap();
    assert_eq!(counters.submits.load(Ordering::SeqCst), 0);
    assert_eq!(counters.frees.load(Ordering::SeqCst), 0);
}

fn physical(engine: NativeEngine, name: &str) -> (transport::MooncakeTransport, Vec<crate::memory::Allocation>) {
    use crate::{Transport, memory::{Location, StorageMedium}};
    let transport = transport::MooncakeTransport::new(engine, name.into(), 1, Duration::from_secs(1)).unwrap();
    let location = Location { endpoint: name.into(), epoch: 1, pool: "host".into(),
        storage: StorageMedium::Host { numa: None, pinned: false } };
    transport.register_location(location.clone(), 2, 8).unwrap();
    let pages = transport.allocate_replicas(&location, 8, 2).unwrap();
    (transport, pages)
}

#[test]
fn physical_cancel_before_submit_releases_both_sides_without_native_work() {
    use crate::{Transport, memory::ReadOutcome};
    let (source_engine, _) = fault_engine(Fault::None);
    let (target_engine, counters) = fault_engine(Fault::None);
    let (source, s) = physical(source_engine, "source");
    let (target, t) = physical(target_engine, "target");
    let mut operation = target.prepare_registered_read(&source, &[(s[0].clone(), t[0].clone())]).unwrap();
    assert!(source.free_replica(&s[0]).is_err()); assert!(target.free_replica(&t[0]).is_err());
    operation.cancel(); operation.submit();
    assert_eq!(operation.poll(), std::task::Poll::Ready(ReadOutcome::Cancelled));
    source.free_replicas(&s).unwrap(); target.free_replicas(&t).unwrap();
    assert_eq!(counters.submits.load(Ordering::SeqCst), 0);
}

#[test]
fn physical_preflight_and_prepared_drop_release_without_poison_or_submission() {
    use crate::Transport;
    let (source_engine, _) = fault_engine(Fault::None);
    let (target_engine, counters) = fault_engine(Fault::None);
    let (source, s) = physical(source_engine, "source");
    let (target, t) = physical(target_engine, "target");
    let mut forged = t[1].clone(); forged.generation += 1;
    assert!(target.prepare_registered_read(&source, &[(s[0].clone(), t[0].clone()), (s[1].clone(), forged)]).is_err());
    assert!(matches!(source.write_replica(&s[0], &[1; 8]), Completion::Complete));
    assert!(matches!(target.write_replica(&t[0], &[2; 8]), Completion::Complete));
    assert!(target.prepare_registered_read(&source, &[(s[0].clone(), t[0].clone()), (s[1].clone(), t[0].clone())]).is_err());
    let mut operation = target.prepare_registered_read(&source, &[(s[0].clone(), t[0].clone())]).unwrap();
    assert_eq!(operation.poll(), std::task::Poll::Pending, "poll must not cause submission");
    drop(operation);
    assert!(source.healthy()); assert!(target.healthy());
    source.free_replicas(&s).unwrap(); target.free_replicas(&t).unwrap();
    assert_eq!(counters.submits.load(Ordering::SeqCst), 0);
}

#[test]
fn physical_completed_result_is_stable_after_late_cancel_and_repeated_submit() {
    use crate::{Transport, memory::ReadOutcome};
    let (source_engine, _) = fault_engine(Fault::None);
    let (target_engine, counters) = fault_engine(Fault::None);
    let (source, s) = physical(source_engine, "source");
    let (target, t) = physical(target_engine, "target");
    let mut operation = target.prepare_registered_read(&source, &[(s[0].clone(), t[0].clone())]).unwrap();
    operation.submit(); operation.submit();
    assert_eq!(operation.poll(), std::task::Poll::Ready(ReadOutcome::Complete));
    operation.cancel(); operation.submit();
    assert_eq!(operation.poll(), std::task::Poll::Ready(ReadOutcome::Complete));
    source.free_replicas(&s).unwrap(); target.free_replicas(&t).unwrap();
    assert_eq!(counters.submits.load(Ordering::SeqCst), 1);
    assert_eq!(counters.frees.load(Ordering::SeqCst), 1);
}

#[test]
fn physical_inflight_cancel_drains_before_unpin_and_never_reports_complete() {
    use crate::{Transport, memory::ReadOutcome};
    let (source_engine, _) = fault_engine(Fault::None);
    let (target_engine, counters) = fault_engine(Fault::PendingOnce);
    let (source, s) = physical(source_engine, "source");
    let (target, t) = physical(target_engine, "target");
    let mut operation = target.prepare_registered_read(&source, &[(s[0].clone(), t[0].clone()), (s[0].clone(), t[1].clone())]).unwrap();
    operation.submit(); operation.cancel();
    assert!(source.free_replica(&s[0]).is_err()); assert!(target.free_replicas(&t).is_err());
    assert_eq!(operation.poll(), std::task::Poll::Pending);
    assert!(source.free_replica(&s[0]).is_err()); assert!(target.free_replicas(&t).is_err());
    assert_eq!(operation.poll(), std::task::Poll::Ready(ReadOutcome::Cancelled));
    operation.cancel(); operation.submit();
    assert_eq!(operation.poll(), std::task::Poll::Ready(ReadOutcome::Cancelled));
    source.free_replicas(&s).unwrap(); target.free_replicas(&t).unwrap();
    assert_eq!(counters.submits.load(Ordering::SeqCst), 1);
    assert_eq!(counters.frees.load(Ordering::SeqCst), 1);
}

#[test]
fn physical_unknown_and_abandonment_retain_source_and_target_backings() {
    use crate::{Transport, memory::ReadOutcome};
    for fault in [Fault::Submit, Fault::Query, Fault::Free, Fault::Pending] {
        let (source_engine, sc) = fault_engine(Fault::None);
        let (target_engine, tc) = fault_engine(fault);
        let (source, s) = physical(source_engine, "source");
        let (target, t) = physical(target_engine, "target");
        let mut operation = target.prepare_registered_read(&source, &[(s[0].clone(), t[0].clone())]).unwrap();
        operation.submit(); operation.cancel();
        if matches!(fault, Fault::Pending) { assert_eq!(operation.poll(), std::task::Poll::Pending); }
        else { assert!(matches!(operation.poll(), std::task::Poll::Ready(ReadOutcome::Unknown(_)))); }
        drop(operation);
        assert!(!source.healthy()); assert!(!target.healthy());
        assert!(source.free_replica(&s[0]).is_err()); assert!(target.free_replica(&t[0]).is_err());
        drop(source); drop(target);
        assert_eq!(sc.unregisters.load(Ordering::SeqCst), 0);
        assert_eq!(tc.unregisters.load(Ordering::SeqCst), 0);
        assert_eq!(sc.destroys.load(Ordering::SeqCst), 0);
        assert_eq!(tc.destroys.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn physical_operation_outlives_both_pool_facades_and_releases_after_worker_handoff() {
    use crate::memory::ReadOutcome;
    let (source_engine, sc) = fault_engine(Fault::None);
    let (target_engine, tc) = fault_engine(Fault::None);
    let (source, s) = physical(source_engine, "source");
    let (target, t) = physical(target_engine, "target");
    let mut operation = target.prepare_registered_read(&source, &[(s[0].clone(), t[0].clone())]).unwrap();
    operation.submit(); drop(source); drop(target);
    assert_eq!(sc.unregisters.load(Ordering::SeqCst), 0); assert_eq!(tc.unregisters.load(Ordering::SeqCst), 0);
    std::thread::spawn(move || {
        assert_eq!(operation.poll(), std::task::Poll::Ready(ReadOutcome::Complete));
    }).join().unwrap();
    // One native registration now owns each whole memfd pool; page/range views
    // retain it without additional SDK registrations.
    assert_eq!(sc.unregisters.load(Ordering::SeqCst), 1); assert_eq!(tc.unregisters.load(Ordering::SeqCst), 1);
    assert_eq!(sc.destroys.load(Ordering::SeqCst), 1); assert_eq!(tc.destroys.load(Ordering::SeqCst), 1);
}

#[test]
fn registered_subranges_share_registration_but_not_access_pins() {
    let (engine,counts)=fault_engine(Fault::None);let whole=engine.allocate_host(64).unwrap();
    let a=whole.slice(0,17).unwrap();let b=whole.slice(32,17).unwrap();let overlap=whole.slice(8,17).unwrap();
    a.write(0,&[11;17]).unwrap();let exported=a.export_read().unwrap();
    assert!(a.write(0,&[12;17]).is_err());assert!(overlap.write(0,&[13;17]).is_err());
    b.write(0,&[19;17]).unwrap();assert_eq!(b.read().unwrap(),vec![19;17]);
    assert!(whole.slice(63,2).is_err());drop(exported);a.copy_local_to(&b).unwrap();assert_eq!(b.read().unwrap(),vec![11;17]);
    drop(whole);drop(a);drop(overlap);assert_eq!(counts.unregisters.load(Ordering::SeqCst),0);
    drop(b);assert_eq!(counts.unregisters.load(Ordering::SeqCst),1);
}

#[test]
fn subrange_write_and_read_into_check_exact_accessed_span() {
    let (engine, _counts) = fault_engine(Fault::None);
    let whole = engine.allocate_host(128).unwrap();
    let first_half = whole.slice(0, 64).unwrap();
    let write_pin = first_half.pin(crate::core::memory::Access::Write).unwrap();
    whole.write(64, &[42; 32]).unwrap();
    let mut read_back = [0u8; 32];
    whole.read_into(64, &mut read_back).unwrap();
    assert_eq!(read_back, [42; 32]);
    assert!(matches!(whole.write(32, &[7; 32]), Err(DataFlowError::Busy(_))));
    assert!(matches!(whole.read_into(63, &mut [0u8; 2]), Err(DataFlowError::Busy(_))));
    drop(write_pin);
    whole.write(0, &[9; 64]).unwrap();
}

#[test]
fn remote_source_eof_quarantines_exact_range_without_poisoning_independent_slots() {
    use crate::Transport;
    use std::net::{TcpListener,TcpStream};
    use crate::memory::ProducerOutcome;
    let (engine,counts)=fault_engine(Fault::None);let (transport,pages)=physical(engine,"eof");
    let listener=TcpListener::bind("127.0.0.1:0").unwrap();let receiver=TcpStream::connect(listener.local_addr().unwrap()).unwrap();let (sender,_)=listener.accept().unwrap();
    let mut source=transport.prepare_remote_source(&pages[..1]).unwrap();source.export(sender).unwrap();drop(receiver);
    let deadline=std::time::Instant::now()+Duration::from_secs(1);
    loop {match source.poll(){std::task::Poll::Ready(ProducerOutcome::Unknown(_))=>break,std::task::Poll::Pending=>assert!(std::time::Instant::now()<deadline),other=>panic!("{other:?}")}}
    assert!(matches!(transport.free_replicas(&pages[..1]),Err(DataFlowError::Quarantined(_))));
    assert!(matches!(transport.write_replica(&pages[1],&[93;8]),Completion::Complete));
    assert_eq!(transport.read_replica(&pages[1]).unwrap(),vec![93;8]);transport.free_replicas(&pages[1..]).unwrap();
    drop(source);drop(transport);assert_eq!(counts.unregisters.load(Ordering::SeqCst),0);assert_eq!(counts.destroys.load(Ordering::SeqCst),0);
}

#[test]
fn registered_copy_backing_rejects_allocation_and_retains_failed_unregister() {
    use crate::{Transport,memory::{Location,StorageMedium,PhysicalPoolConfig}};
    let binding=crate::memory::CopyBackingBinding {deployment_id:"deployment".into(),group_id:"group".into(),layout_id:"layout".into(),master_endpoint:"master".into(),master_epoch:1};
    for fault in [Fault::None,Fault::Unregister] {
        let (engine,counters)=fault_engine(fault);
        let transport=transport::MooncakeTransport::new(engine,"member".into(),1,Duration::from_secs(1)).unwrap();
        let location=Location {endpoint:"member".into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}};
        transport.register_copy_backing(location.clone(),2,8,PhysicalPoolConfig::Host,binding.clone()).unwrap();
        assert!(transport.remote_direct(&location).unwrap());
        assert!(transport.allocate_replica(&location,8).is_err());
        assert!(transport.pool_usage(&location).is_err());
        if matches!(fault,Fault::None) {transport.retire_pool(&location).unwrap();}
        else {
            assert!(transport.retire_pool(&location).is_err());
            assert!(transport.retire_pool(&location).is_err());
            assert!(transport.register_copy_backing(location,2,8,PhysicalPoolConfig::Host,binding.clone()).is_err());
        }
        assert_eq!(counters.unregisters.load(Ordering::SeqCst),1);
    }
}

#[test]
fn rdma_wr_coalescing_merges_interleaved_same_mr_runs_and_enforces_mr_and_size_bounds() {
    use super::read::{coalesce_read_spans, CoalescedReadWr, RdmaCoalescePolicy, ResolvedReadSpan};

    // Simulate column-major prefix load: 2 layers (distinct MRs: 10/100 and 20/200),
    // 3 contiguous 4 KiB pages each, arriving interleaved (p0_l0, p0_l1, p1_l0, p1_l1, p2_l0, p2_l1).
    let interleaved = vec![
        ResolvedReadSpan { local_region: 10, remote_region: Some(100), local_address: 0x1000, remote_address: 0x5000, bytes: 4096 },
        ResolvedReadSpan { local_region: 20, remote_region: Some(200), local_address: 0x8000, remote_address: 0x9000, bytes: 4096 },
        ResolvedReadSpan { local_region: 10, remote_region: Some(100), local_address: 0x2000, remote_address: 0x6000, bytes: 4096 },
        ResolvedReadSpan { local_region: 20, remote_region: Some(200), local_address: 0x9000, remote_address: 0xA000, bytes: 4096 },
        ResolvedReadSpan { local_region: 10, remote_region: Some(100), local_address: 0x3000, remote_address: 0x7000, bytes: 4096 },
        ResolvedReadSpan { local_region: 20, remote_region: Some(200), local_address: 0xA000, remote_address: 0xB000, bytes: 4096 },
    ];
    let merged = coalesce_read_spans(
        &interleaved,
        RdmaCoalescePolicy { enabled: true, max_wr_bytes: 16 * 1024 * 1024 },
    );
    assert_eq!(
        merged,
        vec![
            CoalescedReadWr { local_address: 0x1000, remote_address: 0x5000, bytes: 12288 },
            CoalescedReadWr { local_address: 0x8000, remote_address: 0x9000, bytes: 12288 },
        ]
    );

    // Max WR byte cap splits large contiguous runs to preserve multi-NIC striping.
    let capped = coalesce_read_spans(
        &interleaved,
        RdmaCoalescePolicy { enabled: true, max_wr_bytes: 8192 },
    );
    assert_eq!(
        capped,
        vec![
            CoalescedReadWr { local_address: 0x1000, remote_address: 0x5000, bytes: 8192 },
            CoalescedReadWr { local_address: 0x3000, remote_address: 0x7000, bytes: 4096 },
            CoalescedReadWr { local_address: 0x8000, remote_address: 0x9000, bytes: 8192 },
            CoalescedReadWr { local_address: 0xA000, remote_address: 0xB000, bytes: 4096 },
        ]
    );

    // Different local MR, different remote MR, or missing remote_region (None) MUST NEVER coalesce.
    let unsafe_neighbors = vec![
        ResolvedReadSpan { local_region: 10, remote_region: Some(100), local_address: 0x1000, remote_address: 0x5000, bytes: 4096 },
        ResolvedReadSpan { local_region: 11, remote_region: Some(100), local_address: 0x2000, remote_address: 0x6000, bytes: 4096 },
        ResolvedReadSpan { local_region: 10, remote_region: Some(101), local_address: 0x2000, remote_address: 0x6000, bytes: 4096 },
        ResolvedReadSpan { local_region: 10, remote_region: None, local_address: 0x3000, remote_address: 0x7000, bytes: 4096 },
        ResolvedReadSpan { local_region: 10, remote_region: None, local_address: 0x4000, remote_address: 0x8000, bytes: 4096 },
    ];
    let unmerged = coalesce_read_spans(
        &unsafe_neighbors,
        RdmaCoalescePolicy { enabled: true, max_wr_bytes: 0 },
    );
    assert_eq!(unmerged.len(), 5);

    // Disabled policy preserves 1-to-1 input ordering without sorting or merging.
    let disabled = coalesce_read_spans(
        &interleaved,
        RdmaCoalescePolicy { enabled: false, max_wr_bytes: 0 },
    );
    assert_eq!(disabled.len(), 6);
    assert_eq!(disabled[0].local_address, 0x1000);
    assert_eq!(disabled[1].local_address, 0x8000);
}

//! Explicit native gate: --features native-transfer-tests. Missing SDK fails;
//! never replaces the real engine with a Python extension.
#![cfg(feature = "native-transfer-tests")]
use omni_flow_data_flow_v2::{transfer_engine::{NativeEngine, Protocol, ReadSpan}, global_param::replicas::Completion};
use std::{path::PathBuf, thread, time::Duration};
#[path = "support/redis.rs"]
mod redis_fixture;
#[path = "support/redis_proxy.rs"]
mod redis_proxy;
#[path = "support/disposable_child.rs"]
mod disposable_child;

fn selected_protocol() -> Protocol {
    match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref() {
        Ok("rdma") => Protocol::Rdma, Ok("tcp") => Protocol::Tcp,
        _ => panic!("explicit tcp or rdma protocol required; no implicit fallback")}
}

#[test]
fn request_registered_host_file_batch_publishes_real_redis_once() {
    // Tests the registered same-host shortcut, not a remote RDMA copy. Other
    // tests in this gate exercise real cross-engine/cross-process native reads.
    use omni_flow_data_flow_v2::{transfer_engine::transport::MooncakeTransport,
        types::TransferKind,
        memory::{Location, StorageMedium, FileDurability}, global_param::{
            metadata::redis::{RedisMetadata, PublishedReplica}, replicas::{PageIdentity, ReplicaKey, ReplicaStore},
            transfers::{PhysicalTransfers,TransferLimits,TransferPlan,TransferStatus}}};
    use std::sync::Arc;
    let server = redis_fixture::Server::new();
    let metadata = Arc::new(RedisMetadata::new(&server.url, "native-journal-copy", 2, Duration::from_secs(2)).unwrap());
    let library = PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host = std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let native = NativeEngine::new(&library, &host, 0, selected_protocol()).unwrap();
    let transport = Arc::new(MooncakeTransport::new(native, "journal-provider".into(), 1, Duration::from_secs(10)).unwrap());
    let source = ReplicaKey { location: Location { endpoint: "journal-provider".into(), epoch: 1, pool: "host".into(),
        storage: StorageMedium::Host { numa: None, pinned: false } }, layout: "tp1".into() };
    let target = ReplicaKey { location: Location { pool: "ssd".into(),
        storage: StorageMedium::File { volume: "test".into() }, ..source.location.clone() }, layout: "tp1".into() };
    let dir = tempfile::tempdir().unwrap();
    let bytes = 65536;
    transport.register_location(source.location.clone(), 3, bytes).unwrap();
    transport.register_file_location(target.location.clone(), &dir.path().join("pages"), 3, bytes, FileDurability::SyncData).unwrap();
    let store = Arc::new(ReplicaStore::with_metadata(transport, Some(metadata.clone())));let copies: Vec<_> = (1..=3).map(|id| (id,TransferPlan {
        page: PageIdentity { parameter: "kv".into(), revision: "r1".into(), schema: "s1".into(), component: "kv".into(), page_id: id },
        source: source.clone(), target: target.clone(),kind:TransferKind::Demand,retire_source:false,queue_timeout:None })).collect();
    omni_native_runtime::task::block_on(metadata.configure(&copies[0].1.page, vec!["tp1".into()], vec![vec!["tp1".into()]])).unwrap();
    omni_native_runtime::task::block_on(metadata.heartbeat(&copies[0].1.page, "journal-provider", 1, 60_000)).unwrap();
    for (operation,copy) in &copies { drop(omni_native_runtime::task::block_on(store.initialize(&copy.page, &source, &vec![*operation as u8; bytes])).unwrap()); }
    let plans=||copies.iter().map(|(id,copy)|(*id,TransferPlan {page:copy.page.clone(),source:copy.source.clone(),target:copy.target.clone(),
        kind:TransferKind::Demand,retire_source:false,queue_timeout:None})).collect();
    let limits=TransferLimits {workers:2,capacity:16,reserved_demand:2,max_records:64,max_active_bytes:16*bytes,aging_ms:1000};
    let scheduler=PhysicalTransfers::new(7,store.clone(),limits.clone()).unwrap();let owner=scheduler.open_owner().unwrap();
    scheduler.submit_request(owner,1,plans()).unwrap();
    let deadline=std::time::Instant::now()+Duration::from_secs(10);
    loop {
        let reports=scheduler.poll_request(owner,1).unwrap();
        if reports.iter().all(|r|matches!(r.status,TransferStatus::Complete {..})) {break;}
        assert!(!reports.iter().any(|r|matches!(r.status,TransferStatus::Failed {..})),"{reports:?}");
        assert!(std::time::Instant::now()<deadline,"native request copy did not complete: {reports:?}");thread::yield_now();
    }
    for (operation,copy) in &copies {
        let lease = store.acquire(&copy.page, &target).unwrap();
        assert_eq!(lease.read().unwrap(), vec![*operation as u8; bytes]);
        let expected = PublishedReplica::from_allocation(&target, lease.allocation()).unwrap();
        let raw: String = redis::cmd("HGET").arg(&metadata.page_keys(&copy.page).unwrap()[2]).arg(expected.id.as_ref())
            .query(&mut server.raw()).unwrap();
        assert_eq!(PublishedReplica::decode_stored(&expected.id,&raw).unwrap(), expected);
        drop(lease);
        omni_native_runtime::task::block_on(store.evict(&copy.page, &source)).unwrap();
        omni_native_runtime::task::block_on(store.evict(&copy.page, &target)).unwrap();
        assert!(store.acquire(&copy.page, &target).is_err());
    }
    // Same-process retry needs neither its now-evicted source nor republication.
    for _ in 0..3 {assert!(scheduler.submit_request(owner,1,plans()).unwrap().iter().all(|r|matches!(r.status,TransferStatus::Complete {..})));}
    scheduler.close_owner(owner).unwrap();
    let empty = Arc::new(ReplicaStore::new(Arc::new(omni_flow_data_flow_v2::global_param::local_transport::LocalTransport::default())));
    let fresh=PhysicalTransfers::new(8,empty.clone(),limits).unwrap();
    assert!(fresh.poll_request(owner,1).is_err(), "old MM owner cannot route to a fresh process");
    assert!(empty.acquire(&copies[0].1.page, &target).is_err(), "receipt cannot reconstruct a capability");
}

#[test]
fn published_native_batch_blocks_real_eviction_until_fence_and_redis_release() {
    use omni_flow_data_flow_v2::{Transport, transfer_engine::transport::MooncakeTransport,
        memory::{Location, StorageMedium, ReadOutcome}, global_param::{
            metadata::redis::RedisMetadata, replicas::{PageIdentity, ReplicaKey, ReplicaStore},
            transfers::published_read::{PublishedRead, PublishedCopy, LeaseRelease}}};
    use std::{sync::Arc, task::Poll};
    fn assert_send<T: Send>() {} assert_send::<PublishedRead>();
    let server = redis_fixture::Server::new();
    let proxy = redis_proxy::Proxy::new(&server.url);
    let metadata = Arc::new(RedisMetadata::new(&proxy.url, "native-published", 2, Duration::from_millis(300)).unwrap());
    let library = PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host = std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let bytes = 65536;
    let make = |name: &str| {
        let engine = NativeEngine::new(&library, &host, 0, selected_protocol()).unwrap();
        let transport = Arc::new(MooncakeTransport::new(engine, name.into(), 1, Duration::from_secs(10)).unwrap());
        let key = ReplicaKey { location: Location { endpoint: name.into(), epoch: 1, pool: "host".into(),
            storage: StorageMedium::Host { numa: None, pinned: false } }, layout: "tp1".into() };
        transport.register_location(key.location.clone(), 4, bytes).unwrap();
        (transport, key)
    };
    let (source, key) = make("source"); let (target, target_key) = make("target");
    let store = ReplicaStore::with_metadata(source.clone(), Some(metadata.clone()));let pages: Vec<_> = (0..4).map(|id| PageIdentity { parameter: "kv".into(), revision: "r1".into(),
        schema: "s1".into(), component: "kv".into(), page_id: id }).collect();
    omni_native_runtime::task::block_on(metadata.configure(&pages[0], vec!["tp1".into()], vec![vec!["tp1".into()]])).unwrap();
    omni_native_runtime::task::block_on(metadata.heartbeat(&pages[0], "source", 1, 60_000)).unwrap();
    let targets = target.allocate_replicas(&target_key.location, bytes, pages.len()).unwrap();
    let payloads: Vec<_> = (0..4).map(|id| (0..bytes).map(|i| ((i + id) % 251) as u8).collect::<Vec<_>>()).collect();
    let copies: Vec<_> = pages.iter().zip(&targets).zip(&payloads).map(|((page, target), data)| {
        let lease = omni_native_runtime::task::block_on(store.initialize(page, &key, data)).unwrap();
        PublishedCopy { page: page.clone(), source_key: key.clone(), source: lease.allocation().clone(), target: target.clone() }
    }).collect();
    for mode in 0..6 {
        let mut operation = omni_native_runtime::task::block_on(PublishedRead::prepare(metadata.clone(), &source, &target, &copies)).unwrap();
        assert!(omni_native_runtime::task::block_on(operation.release_sources()).is_err());
        assert!(omni_native_runtime::task::block_on(operation.reconcile_sources()).is_err());
        for page in &pages { assert!(omni_native_runtime::task::block_on(store.evict(page, &key)).is_err()); }
        if mode == 0 { operation.cancel(); }
        operation.submit();
        if mode == 1 { operation.cancel(); }
        let watchdog = std::time::Instant::now();
        let result = loop {
            if let Poll::Ready(outcome) = operation.poll() { break outcome; }
            assert!(watchdog.elapsed() < Duration::from_secs(10), "test watchdog; Drop must retain leases");
            thread::yield_now();
        };
        assert_eq!(result, if mode < 2 { ReadOutcome::Cancelled } else { ReadOutcome::Complete });
        // Even native completion alone cannot authorize physical eviction.
        for page in &pages { assert!(omni_native_runtime::task::block_on(store.evict(page, &key)).is_err()); }
        if mode >= 3 {
            proxy.arm(match mode { 3 => redis_proxy::DropReply::BeforeApply,
                4 => redis_proxy::DropReply::AfterApply, _ => redis_proxy::DropReply::DelayedApply });
            assert!(omni_native_runtime::task::block_on(operation.release_sources()).is_err());
            assert_eq!(proxy.dropped(), mode - 2);
            assert!(matches!(operation.lease_release(), LeaseRelease::Unconfirmed(_)));
            assert!(omni_native_runtime::task::block_on(operation.release_sources()).is_err()); // no implicit retry
            omni_native_runtime::task::block_on(operation.reconcile_sources()).unwrap(); omni_native_runtime::task::block_on(operation.reconcile_sources()).unwrap();
            if mode == 5 { assert_eq!(proxy.deliver_delayed(), vec![false]); }
        } else { omni_native_runtime::task::block_on(operation.release_sources()).unwrap(); }
        omni_native_runtime::task::block_on(operation.release_sources()).unwrap();
        assert_eq!(operation.lease_release(), &LeaseRelease::Released);
        for page in &pages {
            let count: usize = redis::cmd("HLEN").arg(&metadata.page_keys(page).unwrap()[3]).query(&mut server.raw()).unwrap();
            assert_eq!(count, 1, "only persistent ledger schema remains");
        }
        if mode > 0 {
            for (allocation, data) in targets.iter().zip(&payloads) { assert_eq!(&target.read_replica(allocation).unwrap(), data); }
        }
    }
    for page in &pages { omni_native_runtime::task::block_on(store.evict(page, &key)).unwrap(); }
    target.free_replicas(&targets).unwrap();
}

#[test]
fn physical_owned_batch_holds_both_pools_through_cancel_and_worker_handoff() {
    use omni_flow_data_flow_v2::{Transport, transfer_engine::transport::MooncakeTransport,
        memory::{Location, StorageMedium, RegisteredRead, ReadOutcome}};
    use std::task::Poll;
    fn drain(mut operation: RegisteredRead) -> ReadOutcome {
        let start = std::time::Instant::now();
        loop {
            if let Poll::Ready(outcome) = operation.poll() { return outcome; }
            assert!(start.elapsed() < Duration::from_secs(10), "test watchdog; Drop must quarantine, not free");
            thread::yield_now();
        }
    }
    let library = PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host = std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let size = 65536;
    let create = |name: &str| {
        let engine = NativeEngine::new(&library, &host, 0, selected_protocol()).unwrap();
        let transport = std::sync::Arc::new(MooncakeTransport::new(engine, name.into(), 1, Duration::from_secs(10)).unwrap());
        let location = Location { endpoint: name.into(), epoch: 1, pool: "pages".into(),
            storage: StorageMedium::Host { numa: None, pinned: false } };
        transport.register_location(location.clone(), 8, size).unwrap();
        let pages = transport.allocate_replicas(&location, size, 8).unwrap();
        (transport, pages)
    };
    let (source, s) = create("source"); let (target, t) = create("target");
    let bytes: Vec<_> = (0..8).map(|page| (0..size).map(|i| ((i + page) % 251) as u8).collect::<Vec<_>>()).collect();
    for (page, data) in s.iter().zip(&bytes) {
        assert!(matches!(source.write_replica(page, data), Completion::Complete));
    }
    let copies: Vec<_> = s.iter().cloned().zip(t.iter().cloned()).collect();
    for cancelled in [false, true] {
        let mut operation = target.prepare_registered_read(&source, &copies).unwrap();
        operation.submit();
        if cancelled { operation.cancel(); }
        assert!(source.free_replicas(&s).is_err()); assert!(target.free_replicas(&t).is_err());
        assert!(matches!(source.write_replica(&s[0], &bytes[0]), Completion::FailedSafe(_)));
        assert!(target.read_replica(&t[0]).is_err());
        let outcome = thread::spawn(move || drain(operation)).join().unwrap();
        assert_eq!(outcome, if cancelled { ReadOutcome::Cancelled } else { ReadOutcome::Complete });
        for (page, data) in t.iter().zip(&bytes) { assert_eq!(&target.read_replica(page).unwrap(), data); }
    }
    let mut operation = target.prepare_registered_read(&source, &copies).unwrap();
    operation.submit(); drop(source); drop(target);
    assert_eq!(thread::spawn(move || drain(operation)).join().unwrap(), ReadOutcome::Complete);
}

#[test]
fn registered_batch_slots_and_file_staging_use_the_same_capability_contract() {
    use omni_flow_data_flow_v2::{Transport, transfer_engine::transport::MooncakeTransport,
        global_param::{FileDurability, replicas::{Location, StorageMedium}}};
    let library = PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host = std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let protocol = selected_protocol();
    let native = NativeEngine::new(&library, &host, 0, protocol).unwrap();
    let t = std::sync::Arc::new(MooncakeTransport::new(native, "provider".into(), 9, Duration::from_secs(10)).unwrap());
    let host = Location { endpoint: "provider".into(), epoch: 9, pool: "host".into(),
        storage: StorageMedium::Host { numa: None, pinned: false } };
    let file = Location { pool: "ssd".into(), storage: StorageMedium::File { volume: "test".into() }, ..host.clone() };
    let dir = tempfile::tempdir().unwrap();
    let size = 1024 * 1024 + 17;
    t.register_location(host.clone(), 3, size).unwrap();
    t.register_file_location(file.clone(), &dir.path().join("pages"), 1, size, FileDurability::SyncData).unwrap();
    let pages = t.allocate_replicas(&host, size, 2).unwrap();
    assert!(t.allocate_replicas(&host, size, 2).is_err());
    let last = t.allocate_replica(&host, size).unwrap();
    let disk = t.allocate_replica(&file, size).unwrap();
    let bytes: Vec<_> = (0..size).map(|i| (i % 251) as u8).collect();
    assert!(matches!(t.write_replica(&pages[0], &bytes), Completion::Complete));
    assert!(matches!(omni_native_runtime::task::block_on(t.clone().copy_replicas_async(vec![(pages[0].clone(),disk.clone())])), Completion::Complete));
    assert!(matches!(omni_native_runtime::task::block_on(t.clone().copy_replicas_async(vec![(disk.clone(),pages[1].clone())])), Completion::Complete));
    assert_eq!(t.read_replica(&pages[1]).unwrap(), bytes);
    let mut forged = pages[0].clone(); forged.slot = pages[1].slot;
    assert!(t.read_replica(&forged).is_err());
    assert!(t.free_replicas(&[last.clone(), forged]).is_err());
    assert!(matches!(omni_native_runtime::task::block_on(t.clone().copy_replicas_async(vec![(pages[1].clone(),last.clone())])), Completion::Complete));
    assert_eq!(t.read_replica(&last).unwrap(), bytes);
    assert!(matches!(omni_native_runtime::task::block_on(t.clone().copy_replicas_async((&[
        (pages[0].clone(), pages[1].clone()), (pages[0].clone(), last.clone()),
    ]).to_vec())), Completion::Complete));
    assert_eq!(t.read_replica(&last).unwrap(), bytes);
    assert_eq!(t.read_replica(&pages[1]).unwrap(), bytes);
    t.free_replicas(&pages).unwrap(); t.free_replica(&last).unwrap(); t.free_replica(&disk).unwrap();
    let current = t.allocate_replicas(&host, size, 3).unwrap();
    assert!(t.free_replica(&pages[0]).is_err());
    t.free_replicas(&current).unwrap();
    let outcomes = t.allocate_requests(&host, size, &[2, 2, 1]).unwrap();
    assert_eq!(outcomes[0].as_ref().unwrap().len(), 2);
    assert!(outcomes[1].is_err());
    assert_eq!(outcomes[2].as_ref().unwrap().len(), 1);
    let allocations: Vec<_> = outcomes.into_iter().filter_map(Result::ok).flatten().collect();
    t.free_replicas(&allocations).unwrap();
}

#[test]
fn native_scheduler_waits_for_registered_host_and_file_capacity() {
    use omni_flow_data_flow_v2::{Transport, transfer_engine::transport::MooncakeTransport,
        types::TransferKind, memory::{Location, StorageMedium, FileDurability},
        global_param::{replicas::{ReplicaStore, ReplicaKey, PageIdentity},
            transfers::{PhysicalTransfers, TransferLimits, TransferPlan, TransferStatus}}};
    use std::{sync::Arc, time::Instant};
    let library = PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host = std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let native = NativeEngine::new(&library, &host, 0, selected_protocol()).unwrap();
    let transport = Arc::new(MooncakeTransport::new(native, "capacity".into(), 1, Duration::from_secs(10)).unwrap());
    let host = ReplicaKey { layout: "tp1".into(), location: Location { endpoint: "capacity".into(), epoch: 1,
        pool: "host".into(), storage: StorageMedium::Host { numa: None, pinned: false } } };
    let file = ReplicaKey { location: Location { pool: "ssd".into(), storage: StorageMedium::File { volume: "test".into() },
        ..host.location.clone() }, ..host.clone() };
    let dir = tempfile::tempdir().unwrap();
    transport.register_location(host.location.clone(), 1, 8).unwrap();
    transport.register_file_location(file.location.clone(), &dir.path().join("pages"), 1, 8, FileDurability::SyncData).unwrap();
    let store = Arc::new(ReplicaStore::new(transport.clone()));let scheduler = PhysicalTransfers::new(1, store.clone(), TransferLimits { workers: 2, capacity: 4,
        reserved_demand: 1, max_records: 8, max_active_bytes: 32, aging_ms: 1000 }).unwrap();
    for (index, (source, target)) in [(&host,&file), (&file,&host)].into_iter().enumerate() {
        let page = PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: index as u64 };
        drop(omni_native_runtime::task::block_on(store.initialize(&page, source, &[11;8])).unwrap());
        let blocker = transport.allocate_replica(&target.location, 8).unwrap();
        let token = scheduler.submit(TransferPlan { page: page.clone(), source: source.clone(), target: target.clone(),
            kind: TransferKind::Demand, retire_source: false, queue_timeout: None }).unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while !matches!(scheduler.status(token).unwrap(), TransferStatus::WaitingCapacity) {
            assert!(Instant::now() < until, "native pool did not reach capacity wait"); thread::yield_now();
        }
        transport.free_replica(&blocker).unwrap();
        loop {
            match scheduler.status(token).unwrap() {
                TransferStatus::Complete { .. } => break,
                TransferStatus::Queued | TransferStatus::WaitingCapacity | TransferStatus::Running => (),
                other => panic!("unexpected native copy outcome: {other:?}")}
            assert!(Instant::now() < until, "native free did not wake scheduler"); thread::yield_now();
        }
        assert_eq!(store.acquire(&page, target).unwrap().read().unwrap(), vec![11;8]);
        scheduler.forget(token).unwrap(); omni_native_runtime::task::block_on(store.evict(&page, source)).unwrap(); omni_native_runtime::task::block_on(store.evict(&page, target)).unwrap();
    }
}

#[test]
fn native_transport_is_used_by_the_physical_registry() {
    use omni_flow_data_flow_v2::{transfer_engine::transport::MooncakeTransport, transport::Transport,
        global_param::replicas::{ReplicaStore, PageIdentity, ReplicaKey, Location, StorageMedium}};
    use std::sync::Arc;
    let library = PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required"));
    let host = std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let protocol = selected_protocol();
    let native = NativeEngine::new(&library, &host, 0, protocol).unwrap();
    let transport = Arc::new(MooncakeTransport::new(native, "provider".into(), 9, Duration::from_secs(10)).unwrap());
    let key = |pool: &str| ReplicaKey { location: Location { endpoint: "provider".into(), epoch: 9, pool: pool.into(),
        storage: StorageMedium::Host { numa: None, pinned: false } }, layout: "tp1".into() };
    let source = key("source"); let target = key("target");
    transport.register_location(source.location.clone(), 4, 8).unwrap();
    transport.register_location(target.location.clone(), 4, 8).unwrap();
    let store = ReplicaStore::new(transport.clone());
    let page = PageIdentity { parameter: "kv".into(), revision: "v1".into(), schema: "s1".into(), component: "kv".into(), page_id: 1 };
    let initialized = omni_native_runtime::task::block_on(store.initialize(&page, &source, &[1,2,3,4,5,6,7,8])).unwrap();
    let stale = initialized.allocation().clone(); drop(initialized);
    let copied = omni_native_runtime::task::block_on(store.copy(&page, &source, &target)).unwrap(); assert_eq!(copied.read().unwrap(), vec![1,2,3,4,5,6,7,8]);
    omni_native_runtime::task::block_on(store.evict(&page, &source)).unwrap(); assert!(transport.read_replica(&stale).is_err());
    assert!(matches!(omni_native_runtime::task::block_on(store.evict(&page, &target)),
        Err(omni_flow_data_flow_v2::DataFlowError::Busy(_))));
    let target_allocation=copied.allocation().clone();
    drop(copied);
    // Without Redis metadata this local store has no durable-replica floor;
    // its physical reader lease is the eviction fence under test.
    omni_native_runtime::task::block_on(store.evict(&page, &target)).unwrap();
    assert!(transport.read_replica(&target_allocation).is_err());
}

#[test]
fn native_separate_processes_hold_source_until_completion() {
    use std::{io::{BufRead, BufReader, Write}, process::{Command, Stdio}};
    let library = std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required");
    let host = std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let protocol = match selected_protocol() { Protocol::Tcp => "tcp", Protocol::Rdma => "rdma" }.to_owned();
    let binary = env!("CARGO_BIN_EXE_omni-data-flow-v2-transfer-probe");
    let mut source = disposable_child::spawn(Command::new(binary).args(["source", &library, &host, &protocol])
        .stdin(Stdio::piped()).stdout(Stdio::piped())).unwrap();
    let mut output = BufReader::new(source.0.stdout.take().unwrap());
    let mut descriptor = String::new(); output.read_line(&mut descriptor).unwrap();
    assert!(!descriptor.is_empty(), "source initialization failed");
    let mut reader = disposable_child::spawn(Command::new(binary).args(["read", &library, &host, &protocol])
        .stdin(Stdio::piped()).stdout(Stdio::piped())).unwrap();
    reader.0.stdin.take().unwrap().write_all(descriptor.as_bytes()).unwrap();
    let mut receipt = String::new(); BufReader::new(reader.0.stdout.take().unwrap()).read_line(&mut receipt).unwrap();
    assert!(reader.0.wait().unwrap().success());
    let receipt: serde_json::Value = serde_json::from_str(&receipt).unwrap();
    assert_eq!(receipt["native_completed"], true); assert_eq!(receipt["bytes_equal"], true);
    source.0.stdin.take().unwrap().write_all(b"complete\n").unwrap();
    let mut released = String::new(); output.read_line(&mut released).unwrap();
    assert_eq!(serde_json::from_str::<serde_json::Value>(&released).unwrap()["released"], true);
    assert!(source.0.wait().unwrap().success());
}

#[test]
fn native_concurrent_batched_reads_preserve_bytes() {
    let library = PathBuf::from(std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("set standalone Mooncake v0.3.14 C library"));
    let host = std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let protocol = selected_protocol();
    let source_engine = NativeEngine::new(&library, &host, 0, protocol).unwrap();
    let target_engine = NativeEngine::new(&library, &host, 0, protocol).unwrap();
    let bytes: Vec<_> = (0..1024 * 1024).map(|i| (i % 251) as u8).collect();
    let source = source_engine.allocate_host(bytes.len()).unwrap(); source.write(0, &bytes).unwrap();
    let export = source.export_read().unwrap();
    let address = export.address(); let peer = export.endpoint().to_owned();
    let workers: Vec<_> = (0..8).map(|_| {
        let engine = target_engine.clone(); let peer = peer.clone(); let expected = bytes.clone();
        thread::spawn(move || -> std::result::Result<(), String> {
            let target = engine.allocate_host(expected.len()).map_err(|e| e.to_string())?;
            let spans: Vec<_> = (0..16).map(|part| ReadSpan {
                local_offset: part * 65536, remote_address: address + (part * 65536) as u64, bytes: 65536}).collect();
            for _ in 0..8 {
                // Reuse the target only after proven completion, and overwrite it
                // so every round must actually copy (not merely inspect old bytes).
                target.write(0, &vec![0;expected.len()]).map_err(|e| e.to_string())?;
                // Parent retains the source export until every worker has joined;
                // any uncertain result quarantines the source before it is dropped.
                let mut operation = unsafe { engine.submit_read(&target, &peer, &spans) }
                    .map_err(|outcome| format!("{outcome:?}"))?;
                let watchdog = std::time::Instant::now();
                loop {
                    match operation.poll() {
                        std::task::Poll::Ready(Completion::Complete) => break,
                        std::task::Poll::Ready(other) => return Err(format!("{other:?}")),
                        std::task::Poll::Pending => ()}
                    // Test watchdog only; the submit/poll API has no single deadline.
                    if watchdog.elapsed() >= Duration::from_secs(10) {
                        return Err(format!("{:?}", operation.quarantine("test watchdog expired".into())));
                    }
                    thread::yield_now();
                }
                drop(operation);
                if target.read().map_err(|e| e.to_string())? != expected { return Err("native byte mismatch".into()); }
            }
            Ok(())
        })
    }).collect();
    let results: Vec<_> = workers.into_iter().map(|worker| worker.join()).collect();
    if results.iter().any(|result| !matches!(result, Ok(Ok(())))) {
        export.quarantine(); panic!("native transfer gate failed: {results:?}");
    }
    drop(export);
    assert_eq!(source.read().unwrap(), bytes);
}

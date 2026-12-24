//! Real Redis and physical Host pools; failures are injected at native IO boundaries.
use omni_flow_data_flow_v2::{Transport,types::{DataFlowError,Result},lifecycle::{OwnerToken,RequestScope},
    core::layout::{LayoutSpec,TensorSchema,DType,Codec},global_param::{
    local_transport::LocalTransport,metadata::redis::{RedisMetadata,MatchingConfig,MatchPolicy,PublishedReplica,SessionSubscriber},
    replicas::*,request_refs::GlobalRequestRefs,transfers::*},memory::ReadOutcome};
use std::{sync::{Arc,atomic::{AtomicUsize,Ordering}},time::{Duration,Instant},task::Poll};
#[path="support/redis.rs"] mod fixture;
fn page(id:u64)->PageIdentity {PageIdentity {parameter:"kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:id}}

#[test]
fn resource_recomputability_does_not_set_matching_completeness() {
    let server=fixture::Server::new();
    let metadata=RedisMetadata::new(&server.url,"policy-failure",1,Duration::from_secs(1)).unwrap();
    metadata.set_matching(MatchingConfig::default()).unwrap();
    // Rejected before Redis IO; retrying with the real policy must still work.
    assert!(omni_native_runtime::task::block_on(metadata.extend_complete_layout_group(&page(0),vec![])).is_err());
    assert!(!metadata.match_policy("kv").require_complete);
    omni_native_runtime::task::block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
    assert!(!metadata.match_policy("kv").require_complete);
    assert!(metadata.optional_match_failure("kv",&DataFlowError::NotFound("missing".into())));
}

#[test]
fn configured_matching_is_independent_of_resource_recomputability() {
    let server=fixture::Server::new();
    let metadata=RedisMetadata::new(&server.url,"policy-floor",1,Duration::from_secs(1)).unwrap();
    metadata.set_matching(MatchingConfig {parameters:std::collections::HashMap::from([
        ("kv".into(),MatchPolicy {require_complete:false,remote_min_blocks:100,..Default::default()}),
    ]),..Default::default()}).unwrap();
    omni_native_runtime::task::block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
    let policy=metadata.match_policy("kv");
    assert!(!policy.require_complete);
    assert_eq!(policy.remote_min_blocks,100);
    assert!(metadata.optional_match_failure("kv",&DataFlowError::Transfer("fetch failed".into())));
}

fn submit_prefix_variant(scheduler:&PhysicalTransfers,owner:OwnerToken,groups:Vec<Vec<(PageIdentity,ReplicaKey)>>,
    refs:Arc<GlobalRequestRefs>,metadata:Arc<RedisMetadata>,materializer:Option<Arc<dyn SequenceMaterializer>>,compact:bool)->Result<Vec<OperationReport>> {
    if compact {
        let ids=groups[0].iter().map(|(page,_)|page.page_id).collect::<Vec<_>>();
        assert!(groups.iter().all(|group|group.iter().map(|(page,_)|page.page_id).eq(ids.iter().copied())));
        let templates=groups.into_iter().map(|group|group.into_iter().next().unwrap()).collect();
        scheduler.submit_prefix_match_compact(owner,1,1,templates,ids,refs,metadata,materializer)
    } else {scheduler.submit_prefix_match(owner,1,1,groups,refs,metadata,materializer)}
}

#[test]
fn evicted_prefix_returns_availability() {
    for compact in [false,true] {
        let server=fixture::Server::new();
        let metadata=Arc::new(RedisMetadata::new(&server.url,"evicted-read",1,Duration::from_secs(1)).unwrap());
        metadata.set_matching(MatchingConfig::default()).unwrap();
        omni_native_runtime::task::block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
        omni_native_runtime::task::block_on(metadata.heartbeat(&page(0),"a",1,60000)).unwrap();
        let transport=Arc::new(LocalTransport::for_endpoint("a",1).unwrap());
        transport.register_location(key("a").location,2,8).unwrap();
        let store=Arc::new(ReplicaStore::with_metadata(transport,Some(metadata.clone())));
        drop(omni_native_runtime::task::block_on(store.initialize(&page(0),&key("a"),&[7;8])).unwrap());
        omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).unwrap();
        let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,8,store).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        submit_prefix_variant(&scheduler,owner,vec![vec![(page(0),key("a"))]],refs,metadata,None,compact).unwrap();
        let status=wait(&scheduler,owner);
        assert!(matches!(status,TransferStatus::PrefixMatched {pages:0,..}),"{status:?}");
        scheduler.release_request(owner,1).unwrap();
    }
}
#[test]
fn local_prefix_reads_original_slots_without_a_metadata_replica() {
    for compact in [false,true] {
        // Deliberately no resource catalog or metadata publication: only the
        // original slot is Ready. A metadata query would require that catalog.
        let metadata=Arc::new(RedisMetadata::new_local("slot-prefix").unwrap());
        metadata.set_matching(MatchingConfig::default()).unwrap();
        let transport=Arc::new(LocalTransport::for_endpoint("a",1).unwrap());
        transport.register_location(key("a").location,4,8).unwrap();
        let store=Arc::new(ReplicaStore::new(transport));drop(omni_native_runtime::task::block_on(store.initialize(&page(0),&key("a"),&[7;8])).unwrap());
        let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,8,store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        submit_prefix_variant(&scheduler,owner,vec![vec![(page(0),key("a")),(page(1),key("a"))]],refs,metadata,None,compact).unwrap();
        let status=wait(&scheduler,owner);
        assert!(matches!(status,TransferStatus::PrefixMatched {pages:1,..}),"{status:?}");
        // Matching owns a real reader until request retirement, not a snapshot
        // of the slot number which eviction could reuse underneath the caller.
        assert!(omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).is_err());
        scheduler.release_request(owner,1).unwrap();
        omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).unwrap();
    }
}

#[test]
fn prefix_discovery_ignores_stale_self_mm_redis_descriptor_when_local_replica_evicted() {
    struct CaptureSources {
        store: Arc<ReplicaStore>,
        seen_providers: Arc<parking_lot::Mutex<Vec<String>>>,
    }
    struct PublishIo {
        store: Arc<ReplicaStore>,
        pages: Vec<SequencePageTarget>,
    }
    impl SequenceMaterialization for PublishIo {
        fn poll(&mut self) -> Poll<ReadOutcome> { Poll::Ready(ReadOutcome::Complete) }
        fn cancel(&mut self) {}
        fn finish(&mut self) -> MaterializerFuture<'_, ()> {
            Box::pin(async move {
                for item in &self.pages {
                    drop(self.store.initialize(&item.page, &item.target, &[9u8; 8]).await?);
                }
                Ok(())
            })
        }
    }
    impl SequenceMaterializer for CaptureSources {
        fn begin(&self, _scope: Arc<RequestScope>, pages: Vec<SequencePageTarget>) -> MaterializerFuture<'_, Box<dyn SequenceMaterialization>> {
            let store = self.store.clone();
            let seen = self.seen_providers.clone();
            Box::pin(async move {
                for item in &pages {
                    for src in &item.sources {
                        seen.lock().push(src.provider.clone());
                    }
                }
                Ok(Box::new(PublishIo { store, pages }) as Box<dyn SequenceMaterialization>)
            })
        }
    }
    let server = fixture::Server::new();
    let metadata = metadata(&server, MatchPolicy { require_complete: false, remote_min_blocks: 0, ..Default::default() });
    let (store, transport) = store_transport();
    let mut stale_host = key("a");
    stale_host.location.pool = "host-evicted".into();
    transport.register_location(stale_host.location.clone(), 4, 8).unwrap();
    // Initialize page(0) on local `stale_host`, publish its descriptor to Redis,
    // then evict it locally without withdrawing from Redis (simulating async
    // withdrawal lag). Also publish a live remote peer "remote" descriptor.
    let lease = omni_native_runtime::task::block_on(store.initialize(&page(0), &stale_host, &[1u8; 8])).unwrap();
    let stale_desc = PublishedReplica::from_allocation(&stale_host, lease.allocation()).unwrap();
    drop(lease);
    omni_native_runtime::task::block_on(metadata.heartbeat(&page(0), "a", 1, 60000)).unwrap();
    omni_native_runtime::task::block_on(metadata.heartbeat(&page(0), "remote", 1, 60000)).unwrap();
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(0), &stale_desc)).unwrap();
    omni_native_runtime::task::block_on(store.evict(&page(0), &stale_host)).unwrap();
    let remote_store = store_transport().0;
    let remote_desc = row(&remote_store, 0, "remote");
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(0), &remote_desc)).unwrap();

    let scheduler = scheduler(store.clone());
    let owner = scheduler.open_owner().unwrap();
    let refs = Arc::new(GlobalRequestRefs::new(1, 64, store.clone()).unwrap());
    scheduler.bind_global_references(owner, refs.clone()).unwrap();
    let seen_providers = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let target_key = key("a");
    scheduler
        .submit_prefix_match_compact_striped(
            owner,
            1,
            1,
            vec![(page(0), target_key)],
            None,
            vec![0],
            None,
            true,
            refs,
            metadata,
            Some(Arc::new(CaptureSources { store, seen_providers: seen_providers.clone() })),
        )
        .unwrap();
    let status = wait(&scheduler, owner);
    assert!(
        matches!(status, TransferStatus::PrefixMatched { pages: 1, .. }),
        "expected remote fallback to match 1 page, got {status:?}"
    );
    assert_eq!(*seen_providers.lock(), vec!["remote".to_string()], "stale self-MM Redis row must be filtered out");
}

fn key(endpoint:&str)->ReplicaKey {ReplicaKey {layout:"whole".into(),location:Location {endpoint:endpoint.into(),epoch:1,pool:"host".into(),storage:StorageMedium::Host {numa:None,pinned:false}}}}
fn metadata(server:&fixture::Server,policy:MatchPolicy)->Arc<RedisMetadata> {
    let metadata=Arc::new(RedisMetadata::new(&server.url,"relaxed",2,Duration::from_millis(100)).unwrap());
    metadata.set_matching(MatchingConfig {parameters:std::collections::HashMap::from([("kv".into(),policy)]),..Default::default()}).unwrap();
    omni_native_runtime::task::block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();metadata
}
fn scheduler(store:Arc<ReplicaStore>)->PhysicalTransfers {PhysicalTransfers::new(1,store,TransferLimits {workers:1,capacity:8,reserved_demand:1,max_records:64,max_active_bytes:65536,aging_ms:100}).unwrap()}
fn store()->Arc<ReplicaStore> {store_transport().0}
fn store_transport()->(Arc<ReplicaStore>,Arc<LocalTransport>) {store_transport_with_capacity(16)}
fn store_transport_with_capacity(capacity:usize)->(Arc<ReplicaStore>,Arc<LocalTransport>) {
    let transport=Arc::new(LocalTransport::for_endpoint("a",1).unwrap());
    transport.register_location(key("a").location,capacity,8).unwrap();
    let store=Arc::new(ReplicaStore::new(transport.clone()));store.register_component_layout("whole".into(),"kv".into(),LayoutSpec {version:2,
        sub_axes:vec![vec!["k".into()]],slice_axes:vec![vec!["h".into()]],
        tensor:TensorSchema {page_size:1,mid_shape:vec![],post_shape:vec![8],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}}).unwrap();(store,transport)
}
fn subscriber(endpoint:&str,owner:OwnerToken,request:u64)->SessionSubscriber {SessionSubscriber {endpoint:endpoint.into(),epoch:owner.epoch,owner:owner.id,request,role:"compute".into(),ipc:"/tmp/mm".into()}}
fn row(store:&ReplicaStore,id:u64,endpoint:&str)->PublishedReplica {
    if endpoint=="a" {let lease=omni_native_runtime::task::block_on(store.initialize(&page(id),&key(endpoint),&[id as u8;8])).unwrap();return PublishedReplica::from_allocation(&key(endpoint),lease.allocation()).unwrap();}
    let transport=LocalTransport::for_endpoint(endpoint,1).unwrap();transport.register_location(key(endpoint).location,1,8).unwrap();
    let allocation=transport.allocate_replica(&key(endpoint).location,8).unwrap();PublishedReplica::from_allocation(&key(endpoint),&allocation).unwrap()
}
fn wait(scheduler:&PhysicalTransfers,owner:OwnerToken)->TransferStatus {
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {let status=scheduler.poll_request(owner,1).unwrap().remove(0).status;
        if !matches!(status,TransferStatus::Queued|TransferStatus::Running|TransferStatus::WaitingCapacity|TransferStatus::WaitingDependencies|TransferStatus::CancelRequested) {return status;}
        assert!(Instant::now()<deadline,"operation did not complete: {status:?}");std::thread::yield_now();
    }
}
#[test]
fn local_publication_and_eviction_do_not_wait_for_redis_and_sync_reconciles() {
    let mut server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();let first=row(&store,0,"a");
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(0),&first)).unwrap();
    let count:usize=redis::cmd("HLEN").arg(&metadata.page_keys(&page(0)).unwrap()[2]).query(&mut server.raw()).unwrap();assert_eq!(count,0);
    assert_eq!(omni_native_runtime::task::block_on(metadata.query_ready_batch(&[page(0)])).unwrap(),vec![vec![first.clone()]]);
    omni_native_runtime::task::block_on(metadata.sync_directory()).unwrap();assert_eq!(redis::cmd("HLEN").arg(&metadata.page_keys(&page(0)).unwrap()[2]).query::<usize>(&mut server.raw()).unwrap(),2);
    omni_native_runtime::task::block_on(metadata.withdraw_batch(&[(page(0),vec![first])])).unwrap();assert!(omni_native_runtime::task::block_on(metadata.query_ready_batch(&[page(0)])).unwrap()[0].is_empty());
    omni_native_runtime::task::block_on(metadata.sync_directory()).unwrap();assert_eq!(redis::cmd("HLEN").arg(&metadata.page_keys(&page(0)).unwrap()[2]).query::<usize>(&mut server.raw()).unwrap(),0);
    server.stop();let second=row(&store,1,"a");omni_native_runtime::task::block_on(metadata.publish_ready(&page(1),&second)).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.sync_directory()).is_err());
}

#[test]
fn large_cold_directory_lookup_preserves_order_duplicates_misses_and_errors() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());
    let expected=row(&store(),0,"remote");
    let present=[0,255,256,511,519];
    for id in present {
        redis::cmd("HSET").arg(&metadata.page_keys(&page(id)).unwrap()[2]).arg("__ledger").arg("0").arg(&*expected.id)
            .arg(expected.encode_stored().unwrap()).query::<()>(&mut server.raw()).unwrap();
    }
    let mut pages=(0..520).rev().map(page).collect::<Vec<_>>();pages.extend([page(255),page(520),page(256)]);
    let rows=omni_native_runtime::task::block_on(metadata.query_ready_batch(&pages)).unwrap();
    assert_eq!(rows.len(),pages.len());
    for (page,rows) in pages.iter().zip(rows) {
        assert_eq!(rows,if present.contains(&page.page_id) {vec![expected.clone()]} else {vec![]});
    }
    redis::cmd("HSET").arg(&metadata.page_keys(&page(512)).unwrap()[2]).arg(&*expected.id)
        .arg("invalid JSON").query::<()>(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.query_current_ready(None,&[page(512)])).is_err(),
        "a malformed later reply must not be converted to a cache miss");
}
#[test]
fn background_refresh_sees_remote_changes_and_old_withdrawal_cannot_delete_new_generation() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();let first=row(&store,0,"a");
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(0),&first)).unwrap();omni_native_runtime::task::block_on(metadata.sync_directory()).unwrap();
    let mut replacement=first.clone();replacement.generation="99".into();
    redis::cmd("HSET").arg(&metadata.page_keys(&page(0)).unwrap()[2]).arg(&*replacement.id).arg(replacement.encode_stored().unwrap()).query::<()>(&mut server.raw()).unwrap();
    omni_native_runtime::task::block_on(metadata.withdraw_batch(&[(page(0),vec![first])])).unwrap();omni_native_runtime::task::block_on(metadata.sync_directory()).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(metadata.query_ready_batch(&[page(0)])).unwrap()[0],vec![replacement]);
}
#[test]
fn directory_withdrawal_matches_strict_lua_descriptor_encoding() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();let first=row(&store,0,"a");
    let key=metadata.page_keys(&page(0)).unwrap()[2].clone();
    let encoded=first.encode_stored().unwrap();
    // Staged publications encode descriptors with Redis cjson, not serde.
    redis::cmd("EVAL").arg("redis.call('HSET',KEYS[1],'__ledger','0',ARGV[1],cjson.encode(cjson.decode(ARGV[2])));return 1")
        .arg(1).arg(&key).arg(&*first.id).arg(&encoded).query::<usize>(&mut server.raw()).unwrap();
    omni_native_runtime::task::block_on(metadata.withdraw_batch(&[(page(0),vec![first])])).unwrap();omni_native_runtime::task::block_on(metadata.sync_directory()).unwrap();
    assert_eq!(redis::cmd("HLEN").arg(&key).query::<usize>(&mut server.raw()).unwrap(),0);
}
#[test]
fn independent_publication_coalesces_withdrawal_and_recreation() {
    use omni_flow_data_flow_v2::global_param::metadata::{ReplicaMetadata,Publication};
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());
    omni_native_runtime::task::block_on(metadata.heartbeat(&page(0),"a",1,60000)).unwrap();
    let (store,transport)=store_transport();let first=row(&store,0,"a");
    let page_key=metadata.page_keys(&page(0)).unwrap()[2].clone();
    // A previously committed descriptor uses Redis cjson encoding.
    redis::cmd("EVAL").arg("redis.call('HSET',KEYS[1],'__ledger','0',ARGV[1],cjson.encode(cjson.decode(ARGV[2])));return 1")
        .arg(1).arg(&page_key).arg(&*first.id).arg(first.encode_stored().unwrap()).query::<usize>(&mut server.raw()).unwrap();
    omni_native_runtime::task::block_on(metadata.withdraw_batch(&[(page(0),vec![first])])).unwrap();
    let allocation=transport.allocate_replica(&key("a").location,8).unwrap();
    let request=Publication {pages:vec![(page(0),key("a"),allocation.clone())]};
    let results=omni_native_runtime::task::block_on(metadata.publish_requests(&[request])).unwrap();assert_eq!(results.len(),1);assert!(results[0].is_ok(),"{:?}",results);
    let latest=PublishedReplica::from_allocation(&key("a"),&allocation).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(metadata.query_ready_batch(&[page(0)])).unwrap()[0],vec![latest]);
    while omni_native_runtime::task::block_on(metadata.sync_directory_updates()).unwrap() {}
    let observer=RedisMetadata::new(&server.url,"relaxed",1,Duration::from_secs(1)).unwrap();
    observer.set_matching(MatchingConfig::default()).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(observer.query_ready_batch(&[page(0)])).unwrap()[0],
        vec![PublishedReplica::from_allocation(&key("a"),&allocation).unwrap()]);
}
#[test]
fn directory_sync_bounds_commands_when_one_page_has_many_replicas() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();let first=row(&store,0,"a");
    for index in 0..257 {
        let mut replica=first.clone();replica.id=format!("{:04x}",index).into();
        omni_native_runtime::task::block_on(metadata.publish_ready(&page(0),&replica)).unwrap();
    }
    while omni_native_runtime::task::block_on(metadata.sync_directory_updates()).unwrap() {}
    assert_eq!(redis::cmd("HLEN").arg(&metadata.page_keys(&page(0)).unwrap()[2]).query::<usize>(&mut server.raw()).unwrap(),258);
}
#[test]
fn subscribing_does_not_claim_and_takeover_releases_only_host_protection() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();let scheduler=scheduler(store.clone());
    let owner=scheduler.open_owner().unwrap();let scopes=scheduler.request_scopes(&[(owner,1),(owner,2)]).unwrap();
    let a=subscriber("a",owner,1);let b=subscriber("a",owner,2);
    for endpoint in ["a","b"] {omni_native_runtime::task::block_on(metadata.heartbeat_mm(endpoint,1,60000)).unwrap();}
    for id in 0..2 {row(&store,id,"a");}
    omni_native_runtime::task::block_on(metadata.subscribe_request_session("s",&a,&scopes[0])).unwrap();omni_native_runtime::task::block_on(metadata.subscribe_request_session("s",&b,&scopes[1])).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap().is_empty());
    metadata.note_session_pages("s",&scopes[0],&store,[page(0)]).unwrap();omni_native_runtime::task::block_on(metadata.activate_session_service("s",&a,&scopes[0],&store,"service-a")).unwrap();
    metadata.note_session_pages("s",&scopes[0],&store,[page(1)]).unwrap();
    assert!(omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).is_err());assert!(omni_native_runtime::task::block_on(store.evict(&page(1),&key("a"))).is_err());
    // Repeated subscription must preserve the primary marker.
    omni_native_runtime::task::block_on(metadata.subscribe_session("s",&a)).unwrap();assert_eq!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap(),vec![a.clone()]);
    let actual_reader=store.acquire(&page(0),&key("a")).unwrap();
    omni_native_runtime::task::block_on(metadata.activate_session_service("s",&b,&scopes[1],&store,"service-b")).unwrap();omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap(),vec![b]);
    omni_native_runtime::task::block_on(store.evict(&page(1),&key("a"))).unwrap();assert!(omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).is_err());drop(actual_reader);omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).unwrap();
}
#[test]
fn cancellation_invalidates_primary_and_unprotects_pages() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();let scheduler=scheduler(store.clone());
    let owner=scheduler.open_owner().unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);let a=subscriber("a",owner,1);
    omni_native_runtime::task::block_on(metadata.heartbeat_mm("a",1,60000)).unwrap();row(&store,0,"a");metadata.note_session_pages("s",&scope,&store,[page(0)]).unwrap();
    omni_native_runtime::task::block_on(metadata.activate_session_service("s",&a,&scope,&store,"service-a")).unwrap();scheduler.cancel_request(owner,1).unwrap();omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
    omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).unwrap();
    scheduler.release_request(owner,1).unwrap();omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap().is_empty());
}
#[test]
fn fresh_primary_routes_cached_blocks_and_removal_invalidates_routing() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();let scheduler=scheduler(store.clone());
    let owner=scheduler.open_owner().unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    for endpoint in ["a","b"] {let row=row(&store,0,endpoint);omni_native_runtime::task::block_on(metadata.heartbeat_mm(endpoint,1,60000)).unwrap();omni_native_runtime::task::block_on(metadata.publish_ready(&page(0),&row)).unwrap();}
    let a=subscriber("a",owner,1);omni_native_runtime::task::block_on(metadata.activate_session_service("s",&a,&scope,&store,"service-a")).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(metadata.query_session_ready("s",&[page(0)])).unwrap()[0].iter().map(|r|r.provider.as_str()).collect::<Vec<_>>(),vec!["a"]);
    omni_native_runtime::task::block_on(metadata.unsubscribe_session("s",&a)).unwrap();assert!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap().is_empty());
    assert!(omni_native_runtime::task::block_on(metadata.query_session_ready("s",&[page(0)])).unwrap()[0].is_empty(),"retired service must not route to old subscribed MMs");
}
struct Failure {calls:Arc<AtomicUsize>,outcome:Option<ReadOutcome>}
struct FailedIo(ReadOutcome);
impl SequenceMaterialization for FailedIo {fn poll(&mut self)->Poll<ReadOutcome> {Poll::Ready(self.0.clone())}fn cancel(&mut self) {}fn finish(&mut self)->MaterializerFuture<'_, ()> { Box::pin(async move {panic!("a failed read cannot publish")}) }}
impl SequenceMaterializer for Failure {
    fn begin(&self,_scope:Arc<RequestScope>,_pages:Vec<SequencePageTarget>)->MaterializerFuture<'_, Box<dyn SequenceMaterialization>> { Box::pin(async move {
        self.calls.fetch_add(1,Ordering::Relaxed);
        match &self.outcome {Some(outcome)=>Ok(Box::new(FailedIo(outcome.clone())) as Box<dyn SequenceMaterialization>),None=>Err(DataFlowError::Transfer("source went away before admission".into()))}
    }) }
}
fn prefix(policy:MatchPolicy,outcome:Option<ReadOutcome>,compact:bool)->(TransferStatus,usize) {
    let server=fixture::Server::new();let metadata=metadata(&server,policy);let store=store();row(&store,0,"a");
    omni_native_runtime::task::block_on(metadata.heartbeat(&page(0),"remote",1,60000)).unwrap();
    for id in 1..3 {let row=row(&store,id,"remote");omni_native_runtime::task::block_on(metadata.publish_ready(&page(id),&row)).unwrap();}
    let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,64,store).unwrap());scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let calls=Arc::new(AtomicUsize::new(0));
    submit_prefix_variant(&scheduler,owner,vec![(0..3).map(|id|(page(id),key("a"))).collect()],refs,metadata,
        Some(Arc::new(Failure {calls:calls.clone(),outcome})),compact).unwrap();
    let status=wait(&scheduler,owner);(status,calls.load(Ordering::Relaxed))
}
#[test]
fn demand_matching_ignores_preload_threshold_and_safe_failure_keeps_local_prefix() {
    for compact in [false,true] {
    let (status,calls)=prefix(MatchPolicy {require_complete:false,remote_min_blocks:2,..Default::default()},None,compact);
    assert!(matches!(status,TransferStatus::PrefixMatched {pages:1,..}));assert_eq!(calls,4);
    for outcome in [None,Some(ReadOutcome::FailedSafe("source unavailable".into()))] {
        let (status,calls)=prefix(MatchPolicy {require_complete:false,remote_min_blocks:1,..Default::default()},outcome,compact);
        assert!(matches!(status,TransferStatus::PrefixMatched {pages:1,..}),"{status:?}");assert_eq!(calls,4);
    }}
}
#[test]
fn required_parameter_failure_is_reported_and_unknown_dma_never_becomes_a_cache_miss() {
    for compact in [false,true] {
    let (status,calls)=prefix(MatchPolicy {require_complete:true,remote_min_blocks:100,..Default::default()},None,compact);
    assert!(matches!(status,TransferStatus::Failed {quarantined:false,..}),"{status:?}");assert_eq!(calls,1);
    let (status,calls)=prefix(MatchPolicy::default(),Some(ReadOutcome::Unknown("DMA completion unknown".into())),compact);
    assert!(matches!(status,TransferStatus::Failed {quarantined:true,..}),"{status:?}");assert_eq!(calls,1);
    }
}

#[test]
fn request_scoped_require_complete_fails_closed_on_transfer_error_without_local_fallback() {
    for outcome in [None, Some(ReadOutcome::FailedSafe("pd peer transfer dropped".into()))] {
        let server = fixture::Server::new();
        let metadata = metadata(&server, MatchPolicy { require_complete: false, remote_min_blocks: 0, ..Default::default() });
        let store = store();
        row(&store, 0, "a");
        omni_native_runtime::task::block_on(metadata.heartbeat(&page(0), "remote", 1, 60000)).unwrap();
        for id in 1..3 {
            let r = row(&store, id, "remote");
            omni_native_runtime::task::block_on(metadata.publish_ready(&page(id), &r)).unwrap();
        }
        let scheduler = scheduler(store.clone());
        let owner = scheduler.open_owner().unwrap();
        let refs = Arc::new(GlobalRequestRefs::new(1, 64, store).unwrap());
        scheduler.bind_global_references(owner, refs.clone()).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        scheduler
            .submit_prefix_match_compact_striped(
                owner,
                1,
                1,
                vec![(page(0), key("a"))],
                None,
                vec![0, 1, 2],
                None,
                true,
                refs,
                metadata,
                Some(Arc::new(Failure { calls: calls.clone(), outcome })),
            )
            .unwrap();
        let status = wait(&scheduler, owner);
        assert!(
            matches!(status, TransferStatus::Failed { quarantined: false, .. }),
            "request-scoped require_complete must fail closed on transfer failure instead of local_prefix fallback, got {status:?}"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 4, "must attempt bounded rediscover retries (1 + 3) before failing closed");
    }
}

#[test]
fn request_scoped_require_complete_fails_closed_on_not_found_without_local_fallback() {
    struct NotFoundMaterializer {
        calls: Arc<AtomicUsize>,
    }
    impl SequenceMaterializer for NotFoundMaterializer {
        fn begin(
            &self,
            _scope: Arc<RequestScope>,
            _pages: Vec<SequencePageTarget>,
        ) -> MaterializerFuture<'_, Box<dyn SequenceMaterialization>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move { Err(DataFlowError::NotFound("evicted remote replica".into())) })
        }
    }
    let server = fixture::Server::new();
    let metadata = metadata(
        &server,
        MatchPolicy {
            require_complete: false,
            remote_min_blocks: 0,
            ..Default::default()
        },
    );
    let store = store();
    row(&store, 0, "a");
    omni_native_runtime::task::block_on(metadata.heartbeat(&page(0), "remote", 1, 60000)).unwrap();
    for id in 1..3 {
        let r = row(&store, id, "remote");
        omni_native_runtime::task::block_on(metadata.publish_ready(&page(id), &r)).unwrap();
    }
    let scheduler = scheduler(store.clone());
    let owner = scheduler.open_owner().unwrap();
    let refs = Arc::new(GlobalRequestRefs::new(1, 64, store).unwrap());
    scheduler.bind_global_references(owner, refs.clone()).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    scheduler
        .submit_prefix_match_compact_striped(
            owner,
            1,
            1,
            vec![(page(0), key("a"))],
            None,
            vec![0, 1, 2],
            None,
            true,
            refs,
            metadata,
            Some(Arc::new(NotFoundMaterializer { calls: calls.clone() })),
        )
        .unwrap();
    let status = wait(&scheduler, owner);
    assert!(
        matches!(status, TransferStatus::Failed { quarantined: false, .. }),
        "request-scoped require_complete must fail closed when evicted exact replica has no alternate, got {status:?}"
    );
    assert_eq!(
        calls.load(Ordering::Relaxed),
        1,
        "exact evicted replica must not be blindly retried when no alternate replica exists"
    );
}

#[test]
fn rediscover_excludes_failed_remote_source_and_succeeds_via_alternate_replica() {
    struct FailFirstReplica {
        bad_provider: String,
        store: Arc<ReplicaStore>,
        attempts: Arc<AtomicUsize>,
    }
    struct MaterializeOk {
        store: Arc<ReplicaStore>,
        pages: Vec<SequencePageTarget>,
    }
    impl SequenceMaterialization for MaterializeOk {
        fn poll(&mut self) -> Poll<ReadOutcome> { Poll::Ready(ReadOutcome::Complete) }
        fn cancel(&mut self) {}
        fn finish(&mut self) -> MaterializerFuture<'_, ()> {
            Box::pin(async move {
                for p in &self.pages {
                    let copy_src = key("a");
                    self.store.copy(&p.page, &copy_src, &p.target).await?;
                }
                Ok(())
            })
        }
    }
    impl SequenceMaterializer for FailFirstReplica {
        fn begin(
            &self,
            _scope: Arc<RequestScope>,
            pages: Vec<SequencePageTarget>,
        ) -> MaterializerFuture<'_, Box<dyn SequenceMaterialization>> {
            self.attempts.fetch_add(1, Ordering::Relaxed);
            let hit_bad = pages.iter().any(|p| p.sources.iter().any(|s| s.provider == self.bad_provider));
            let store = self.store.clone();
            Box::pin(async move {
                if hit_bad {
                    return Err(DataFlowError::NotFound("source replica".into()));
                }
                Ok(Box::new(MaterializeOk { store, pages }) as Box<dyn SequenceMaterialization>)
            })
        }
    }

    let server = fixture::Server::new();
    let metadata = metadata(&server, MatchPolicy { require_complete: false, remote_min_blocks: 0, ..Default::default() });
    let (store, transport) = store_transport();
    let mut target = key("a");
    target.location.pool = "target".into();
    transport.register_location(target.location.clone(), 16, 8).unwrap();
    // Put page 0 and page 1 locally in pool "a" so MaterializeOk can copy page 1 into "target".
    let local0 = row(&store, 0, "a");
    let _local1 = row(&store, 1, "a");
    omni_native_runtime::task::block_on(store.copy(&page(0), &key("a"), &target)).unwrap();
    let _ = local0;

    // Publish two remote replicas for page 1: "remote-a" (fails with NotFound) and "remote-b" (healthy).
    omni_native_runtime::task::block_on(metadata.heartbeat(&page(0), "remote-a", 1, 60000)).unwrap();
    omni_native_runtime::task::block_on(metadata.heartbeat(&page(0), "remote-b", 1, 60000)).unwrap();
    let mut bad_row = row(&store, 1, "remote-a");
    let mut good_row = row(&store, 1, "remote-b");
    // Ensure distinct replica ids so Redis stores both in the same page hash.
    assert_ne!(bad_row.id, good_row.id);
    bad_row.generation = "10".into();
    good_row.generation = "10".into();
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(1), &bad_row)).unwrap();
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(1), &good_row)).unwrap();

    let scheduler = scheduler(store.clone());
    let owner = scheduler.open_owner().unwrap();
    let refs = Arc::new(GlobalRequestRefs::new(1, 64, store.clone()).unwrap());
    scheduler.bind_global_references(owner, refs.clone()).unwrap();
    let attempts = Arc::new(AtomicUsize::new(0));
    let mat = Arc::new(FailFirstReplica {
        bad_provider: "remote-a".into(),
        store,
        attempts: attempts.clone(),
    });
    scheduler
        .submit_prefix_match_compact_striped(
            owner,
            1,
            1,
            vec![(page(0), target)],
            None,
            vec![0, 1],
            None,
            true,
            refs,
            metadata,
            Some(mat),
        )
        .unwrap();
    let status = wait(&scheduler, owner);
    assert!(
        matches!(status, TransferStatus::PrefixMatched { pages: 2, .. }),
        "rediscover must exclude the failed remote source and succeed via the alternate replica, got {status:?}"
    );
    assert!(
        attempts.load(Ordering::Relaxed) <= 2,
        "expected at most 2 materializer attempts (initial + 1 failover), got {}",
        attempts.load(Ordering::Relaxed)
    );
}

#[test]
fn request_scoped_require_complete_bypasses_stale_advisory_directory_cache_miss() {
    let server = fixture::Server::new();
    let metadata = metadata(&server, MatchPolicy { require_complete: false, remote_min_blocks: 0, ..Default::default() });
    let (store, transport) = store_transport();
    let mut target = key("a");
    target.location.pool = "target".into();
    transport.register_location(target.location.clone(), 16, 8).unwrap();

    let _local0 = row(&store, 0, "a");
    let _local1 = row(&store, 1, "a");
    omni_native_runtime::task::block_on(store.copy(&page(0), &key("a"), &target)).unwrap();

    // Prime the advisory directory cache with an empty lookup for page 1 so
    // `cached.contains(&page(1))` is true with `remote_loaded=true` and zero rows.
    let initial = omni_native_runtime::task::block_on(metadata.query_ready_batch(&[page(1)])).unwrap();
    assert!(initial[0].is_empty());

    // Another MM publishes page 1 directly to Redis (unseen by our advisory cache).
    let publisher = Arc::new(RedisMetadata::new(&server.url, "relaxed", 2, Duration::from_secs(60)).unwrap());
    omni_native_runtime::task::block_on(publisher.heartbeat(&page(0), "remote-peer", 1, 60000)).unwrap();
    let remote1 = row(&store, 1, "remote-peer");
    omni_native_runtime::task::block_on(publisher.publish_ready(&page(1), &remote1)).unwrap();
    omni_native_runtime::task::block_on(publisher.sync_directory()).unwrap();

    // Request-scoped require_complete=true MUST refresh the stale cached miss
    // authoritatively from Redis and match both columns instead of truncating at 1.
    let scheduler = scheduler(store.clone());
    let owner = scheduler.open_owner().unwrap();
    let refs = Arc::new(GlobalRequestRefs::new(1, 64, store.clone()).unwrap());
    scheduler.bind_global_references(owner, refs.clone()).unwrap();
    scheduler
        .submit_prefix_match_compact_striped(
            owner,
            1,
            1,
            vec![(page(0), target)],
            None,
            vec![0, 1],
            None,
            true,
            refs,
            metadata,
            Some(Arc::new(LocalCopies { store })),
        )
        .unwrap();
    let status = wait(&scheduler, owner);
    assert!(
        matches!(status, TransferStatus::PrefixMatched { pages: 2, .. }),
        "request-scoped require_complete must refresh stale cached misses from Redis, got {status:?}"
    );
}

struct LocalCopy {store:Arc<ReplicaStore>,pages:Vec<SequencePageTarget>}
impl SequenceMaterialization for LocalCopy {
    fn poll(&mut self)->Poll<ReadOutcome> {Poll::Ready(ReadOutcome::Complete)}
    fn cancel(&mut self) {}
    fn finish(&mut self)->MaterializerFuture<'_, ()> { Box::pin(async move {
        for page in &self.pages {self.store.copy(&page.page,&key("a"),&page.target).await?;}Ok(())
    }) }
}
struct LocalCopies {store:Arc<ReplicaStore>}
impl SequenceMaterializer for LocalCopies {
    fn begin(&self,_scope:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->MaterializerFuture<'_, Box<dyn SequenceMaterialization>> { Box::pin(async move {
        Ok(Box::new(LocalCopy {store:self.store.clone(),pages}) as Box<dyn SequenceMaterialization>)
    }) }
}
#[test]
fn local_other_pool_survives_directory_eviction_and_redis_failure_without_remote_threshold() {
    let mut server=fixture::Server::new();
    let metadata=Arc::new(RedisMetadata::new(&server.url,"local-sources",2,Duration::from_millis(100)).unwrap());
    metadata.set_matching(MatchingConfig {max_cached_pages:1,parameters:std::collections::HashMap::from([("kv".into(),MatchPolicy {require_complete:false,remote_min_blocks:8,..Default::default()})]),..Default::default()}).unwrap();
    omni_native_runtime::task::block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
    let (store,transport)=store_transport();let mut target=key("a");target.location.pool="target".into();
    transport.register_location(target.location.clone(),16,8).unwrap();
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(0),&row(&store,0,"a"))).unwrap();omni_native_runtime::task::block_on(metadata.sync_directory()).unwrap();
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(1),&row(&store,1,"a"))).unwrap(); // evicts page 0 from the one-page hint cache
    server.stop();
    let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,32,store.clone()).unwrap());scheduler.bind_global_references(owner,refs.clone()).unwrap();
    scheduler.submit_prefix_match(owner,1,1,vec![vec![(page(0),target.clone())]],refs,metadata,
        Some(Arc::new(LocalCopies {store:store.clone()}))).unwrap();
    let status=wait(&scheduler,owner);
    assert!(matches!(status,TransferStatus::PrefixMatched {pages:1,..}),"{status:?}");
    assert_eq!(store.acquire(&page(0),&target).unwrap().allocation().bytes,8);
}

#[test]
fn subscription_handoff_flushes_announcements_and_bypasses_cached_miss() {
    let server=fixture::Server::new();let publisher=metadata(&server,MatchPolicy::default());
    let receiver=metadata(&server,MatchPolicy::default());let store=store();let ready=row(&store,0,"a");
    assert!(omni_native_runtime::task::block_on(receiver.query_ready_batch(&[page(0)])).unwrap()[0].is_empty());
    omni_native_runtime::task::block_on(publisher.publish_ready(&page(0),&ready)).unwrap();
    while omni_native_runtime::task::block_on(publisher.sync_directory_updates()).unwrap() {}
    assert_eq!(omni_native_runtime::task::block_on(receiver.query_ready_batch(&[page(0)])).unwrap()[0],vec![ready.clone()],"ordinary lookup must bypass cached empty miss for zero-miss PD");
    assert_eq!(omni_native_runtime::task::block_on(receiver.query_current_ready(None,&[page(0)])).unwrap()[0],vec![ready]);
}

#[test]
fn pp_primary_mms_are_discovered_together_and_cancel_independently() {
        let server=fixture::Server::new();
        let metadata=Arc::new(RedisMetadata::new(&server.url,"pp-hosts",4,Duration::from_secs(2)).unwrap());
        metadata.set_matching(MatchingConfig::default()).unwrap();
        let make=|endpoint:&str| {
            let transport=Arc::new(LocalTransport::for_endpoint(endpoint,1).unwrap());
            transport.register_location(key(endpoint).location,4,8).unwrap();
            let store=Arc::new(ReplicaStore::new(transport));store
        };
        let a_store=make("a");let b_store=make("b");let scheduler=scheduler(a_store.clone());
        let owner=scheduler.open_owner().unwrap();let scopes=scheduler.request_scopes(&[(owner,1),(owner,2)]).unwrap();
        let a=subscriber("a",owner,1);let b=subscriber("b",owner,2);
        let layer0=PageIdentity {component:"layer0".into(),..page(0)};
        let layer1=PageIdentity {component:"layer1".into(),..page(0)};
        for (store,endpoint,page,scope,subscriber) in [(&a_store,"a",&layer0,&scopes[0],&a),(&b_store,"b",&layer1,&scopes[1],&b)] {
            omni_native_runtime::task::block_on(metadata.configure(page,vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
            omni_native_runtime::task::block_on(metadata.heartbeat(page,endpoint,1,60000)).unwrap();omni_native_runtime::task::block_on(metadata.heartbeat_mm(endpoint,1,60000)).unwrap();
            let lease=omni_native_runtime::task::block_on(store.initialize(page,&key(endpoint),&[42;8])).unwrap();
            omni_native_runtime::task::block_on(metadata.publish_ready(page,&PublishedReplica::from_allocation(&key(endpoint),lease.allocation()).unwrap())).unwrap();
            drop(lease);
            metadata.note_session_pages("pp",scope,store,[page.clone()]).unwrap();
            omni_native_runtime::task::block_on(metadata.activate_session_service("pp",subscriber,scope,store,"pp-instance-1")).unwrap();
        }
        omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
        assert_eq!(omni_native_runtime::task::block_on(metadata.primary_subscribers("pp")).unwrap().len(),2);
        assert!(omni_native_runtime::task::block_on(a_store.evict(&layer0,&key("a"))).is_err());assert!(omni_native_runtime::task::block_on(b_store.evict(&layer1,&key("b"))).is_err());
        // A downstream MM discovers both sources through the existing registry,
        // without an explicit upstream endpoint list or a cached host shortcut.
        let downstream=RedisMetadata::new(&server.url,"pp-hosts",4,Duration::from_secs(2)).unwrap();
        downstream.set_matching(MatchingConfig::default()).unwrap();
        let pages=[layer0.clone(),layer1.clone()];
        while omni_native_runtime::task::block_on(metadata.sync_directory_updates()).unwrap() {}
        for rows in [omni_native_runtime::task::block_on(downstream.query_session_ready("pp",&pages)).unwrap(),omni_native_runtime::task::block_on(downstream.query_current_ready(Some("pp"),&pages)).unwrap()] {
            assert_eq!(rows[0].iter().map(|r|r.provider.as_str()).collect::<Vec<_>>(),vec!["a"]);
            assert_eq!(rows[1].iter().map(|r|r.provider.as_str()).collect::<Vec<_>>(),vec!["b"]);
        }
        scheduler.cancel_request(owner,2).unwrap();omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
        omni_native_runtime::task::block_on(b_store.evict(&layer1,&key("b"))).unwrap();assert!(omni_native_runtime::task::block_on(a_store.evict(&layer0,&key("a"))).is_err());
        scheduler.release_request(owner,2).unwrap();omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
        assert_eq!(omni_native_runtime::task::block_on(metadata.primary_subscribers("pp")).unwrap(),vec![a]);
        let rows=omni_native_runtime::task::block_on(downstream.query_current_ready(Some("pp"),&pages)).unwrap();
        assert!(rows[1].is_empty());assert_eq!(rows[0].len(),1);
        scheduler.cancel_request(owner,1).unwrap();scheduler.release_request(owner,1).unwrap();omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
        assert!(omni_native_runtime::task::block_on(metadata.primary_subscribers("pp")).unwrap().is_empty());omni_native_runtime::task::block_on(a_store.evict(&layer0,&key("a"))).unwrap();
}

#[test]
fn service_master_retires_all_members_and_old_generation_cannot_rejoin() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());
    let store=store();let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
    let scopes=scheduler.request_scopes(&[(owner,1),(owner,2),(owner,3)]).unwrap();
    let master=subscriber("a",owner,1);let worker=subscriber("b",owner,2);let next=subscriber("b",owner,3);
    for endpoint in ["a","b"] {omni_native_runtime::task::block_on(metadata.heartbeat_mm(endpoint,1,60000)).unwrap();}
    omni_native_runtime::task::block_on(metadata.activate_session_service("s",&master,&scopes[0],&store,"old")).unwrap();
    omni_native_runtime::task::block_on(metadata.activate_session_service("s",&worker,&scopes[1],&store,"old")).unwrap();
    let service=omni_native_runtime::task::block_on(metadata.session_service("s")).unwrap().unwrap();assert_eq!(service.master,master);assert_eq!(service.state,"active");
    assert!(omni_native_runtime::task::block_on(metadata.retire_session_service("s",&worker,"old")).is_err(),"member may not clean the whole service");
    assert_eq!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap().len(),2);
    omni_native_runtime::task::block_on(metadata.activate_session_service("s",&next,&scopes[2],&store,"new")).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap(),vec![next.clone()]);
    assert!(omni_native_runtime::task::block_on(metadata.claim_primary_service("s",&worker,"old")).is_err(),"delayed old member cannot reclaim new service");
    assert!(omni_native_runtime::task::block_on(metadata.retire_session_service("s",&master,"old")).is_err(),"old master cannot retire the new service");
    omni_native_runtime::task::block_on(metadata.retire_session_service("s",&next,"new")).unwrap();omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap().is_empty());
    assert_eq!(omni_native_runtime::task::block_on(metadata.session_service("s")).unwrap().unwrap().state,"retired");
    assert!(omni_native_runtime::task::block_on(metadata.claim_primary_service("s",&next,"new")).is_err());
}

#[test]
fn cancelling_master_cleans_live_pp_workers_and_dead_master_is_fenced() {
    for disconnect in [false,true] {
        let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());
        let store=store();let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
        let scopes=scheduler.request_scopes(&[(owner,1),(owner,2)]).unwrap();
        let master=subscriber("a",owner,1);let worker=subscriber("b",owner,2);
        for endpoint in ["a","b"] {omni_native_runtime::task::block_on(metadata.heartbeat_mm(endpoint,1,60000)).unwrap();}
        row(&store,0,"a");metadata.note_session_pages("s",&scopes[1],&store,[page(0)]).unwrap();
        omni_native_runtime::task::block_on(metadata.activate_session_service("s",&master,&scopes[0],&store,"pp")).unwrap();
        omni_native_runtime::task::block_on(metadata.activate_session_service("s",&worker,&scopes[1],&store,"pp")).unwrap();
        assert!(omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).is_err());
        if disconnect {
            // Source of truth is the live MM epoch, not a surviving subscriber.
            let registry=format!("{}:mm",metadata.page_keys(&page(0)).unwrap()[0].split(":page:").next().unwrap());
            // Use the actual namespace registry key rather than timing a TTL.
            let keys:Vec<String>=redis::cmd("KEYS").arg("*:mm").query(&mut server.raw()).unwrap();
            assert_eq!(keys.len(),1,"fixture has one MM authority: {registry}");
            redis::cmd("HDEL").arg(&keys[0]).arg("a").query::<()>(&mut server.raw()).unwrap();
        } else {scheduler.cancel_request(owner,1).unwrap();scheduler.release_request(owner,1).unwrap();}
        omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
        assert!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap().is_empty());
        assert_eq!(omni_native_runtime::task::block_on(metadata.session_service("s")).unwrap().unwrap().state,"retired");
        omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).unwrap();
        assert!(scopes[1].check().is_ok(),"metadata retirement does not forge cancellation of remote IO");
    }
}


#[test]
fn full_directory_queue_drains_in_bounded_waves_before_accepting_more_publications() {
    let server=fixture::Server::new();
    let metadata=RedisMetadata::new(&server.url,"bounded-directory",1,Duration::from_secs(1)).unwrap();
    metadata.set_matching(MatchingConfig {max_cached_pages:2,..Default::default()}).unwrap();
    omni_native_runtime::task::block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
    let replica=row(&store(),0,"remote");
    let rows=(0..9).map(|id|(page(id),replica.clone())).collect::<Vec<_>>();
    // One valid publication can be larger than the configured pending cache.
    omni_native_runtime::task::block_on(metadata.publish_ready_batch(&rows)).unwrap();
    while omni_native_runtime::task::block_on(metadata.sync_directory_updates()).unwrap() {}
    let found=omni_native_runtime::task::block_on(metadata.query_ready_batch_authoritative(&rows.iter().map(|(p,_)|p.clone()).collect::<Vec<_>>())).unwrap();
    for ((_,r),got) in rows.iter().zip(found) {assert_eq!(got,vec![r.clone()]);}
    omni_native_runtime::task::block_on(metadata.withdraw_batch(&rows.iter().map(|(p,r)|(p.clone(),vec![r.clone()])).collect::<Vec<_>>())).unwrap();
    omni_native_runtime::task::block_on(metadata.sync_directory()).unwrap();
    for (p,_) in rows {assert_eq!(redis::cmd("HLEN").arg(&metadata.page_keys(&p).unwrap()[2]).query::<usize>(&mut server.raw()).unwrap(),0);}
}

#[test]
fn directory_overflow_flush_failure_preserves_pending_announcements_for_retry() {
    let server=fixture::Server::new();
    let metadata=RedisMetadata::new(&server.url,"failed-directory",1,Duration::from_secs(1)).unwrap();
    metadata.set_matching(MatchingConfig {max_cached_pages:1,..Default::default()}).unwrap();
    omni_native_runtime::task::block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
    let replica=row(&store(),0,"remote");
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(0),&replica)).unwrap();
    let first_key=metadata.page_keys(&page(0)).unwrap()[2].clone();
    redis::cmd("SET").arg(&first_key).arg("wrong-type").query::<()>(&mut server.raw()).unwrap();
    // Updating an existing dirty key at capacity must stay local even when
    // Redis cannot accept a flush. The latest generation survives later retry.
    let mut replacement=replica.clone();replacement.generation="2".into();
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(0),&replacement)).unwrap();
    assert!(matches!(omni_native_runtime::task::block_on(metadata.publish_ready(&page(1),&replica)),Err(DataFlowError::Metadata(_))));
    redis::cmd("DEL").arg(&first_key).query::<()>(&mut server.raw()).unwrap();
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(1),&replica)).unwrap();omni_native_runtime::task::block_on(metadata.sync_directory()).unwrap();
    for id in [0,1] {assert_eq!(redis::cmd("HLEN").arg(&metadata.page_keys(&page(id)).unwrap()[2]).query::<usize>(&mut server.raw()).unwrap(),2);}
    assert_eq!(omni_native_runtime::task::block_on(metadata.query_ready_batch_authoritative(&[page(0)])).unwrap()[0],vec![replacement]);
}

#[test]
fn admitted_service_continues_without_reclaiming_a_later_stage() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());
    let store=store();let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
    let scopes=scheduler.request_scopes(&[(owner,1),(owner,2),(owner,3)]).unwrap();
    let a=subscriber("a",owner,1);let b=subscriber("a",owner,2);let c=subscriber("a",owner,3);
    omni_native_runtime::task::block_on(metadata.heartbeat_mm("a",1,60000)).unwrap();
    omni_native_runtime::task::block_on(metadata.ensure_session_service("s",&a,&scopes[0],&store,"first")).unwrap();
    omni_native_runtime::task::block_on(metadata.ensure_session_service("s",&b,&scopes[1],&store,"second")).unwrap();
    // Several page chains can interleave with another stage's initial prepare.
    // A continuation neither reclaims routing nor resurrects old protections.
    omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
    for _ in 0..32 {omni_native_runtime::task::block_on(metadata.ensure_session_service("s",&a,&scopes[0],&store,"first")).unwrap();}
    assert_eq!(omni_native_runtime::task::block_on(metadata.primary_subscribers("s")).unwrap(),vec![b]);
    assert!(omni_native_runtime::task::block_on(metadata.activate_session_service("s",&a,&scopes[0],&store,"first")).is_err());
    assert!(omni_native_runtime::task::block_on(metadata.ensure_session_service("s",&c,&scopes[2],&store,"first")).is_err());
    assert!(omni_native_runtime::task::block_on(metadata.ensure_session_service("s",&a,&scopes[0],&store,"changed")).is_err());
    scheduler.cancel_request(owner,1).unwrap();omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.ensure_session_service("s",&a,&scopes[0],&store,"first")).is_err());
}

#[test]
fn activation_subscribes_atomically_and_keeps_cancellation_cleanup() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());
    let store=store();let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
    let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    let subscriber=subscriber("a",owner,1);omni_native_runtime::task::block_on(metadata.heartbeat_mm("a",1,60000)).unwrap();
    let eval_calls=|| {
        let info:String=redis::cmd("INFO").arg("commandstats").query(&mut server.raw()).unwrap();
        info.lines().filter_map(|line| {
            line.strip_prefix("cmdstat_eval:calls=").or_else(|| line.strip_prefix("cmdstat_evalsha:calls="))
        }).map(|rest| rest.split(',').next().unwrap().parse::<u64>().unwrap()).sum::<u64>()
    };
    let before=eval_calls();
    // The former explicit subscribe + claim sequence is the IO control.
    for _ in 0..32 {
        omni_native_runtime::task::block_on(metadata.subscribe_request_session("control",&subscriber,&scope)).unwrap();
        omni_native_runtime::task::block_on(metadata.claim_primary_service("control",&subscriber,"service")).unwrap();
    }
    assert_eq!(eval_calls()-before,64);
    let before=eval_calls();
    for _ in 0..32 {
        omni_native_runtime::task::block_on(metadata.activate_session_service("candidate",&subscriber,&scope,&store,"service")).unwrap();
    }
    assert_eq!(eval_calls()-before,32);
    assert_eq!(omni_native_runtime::task::block_on(metadata.session_subscribers("candidate")).unwrap(),vec![subscriber.clone()]);
    assert_eq!(omni_native_runtime::task::block_on(metadata.primary_subscribers("candidate")).unwrap(),vec![subscriber]);
    scheduler.cancel_request(owner,1).unwrap();scheduler.release_request(owner,1).unwrap();
    omni_native_runtime::task::block_on(metadata.cleanup_request_subscriptions()).unwrap();omni_native_runtime::task::block_on(metadata.refresh_session_hosts()).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.session_subscribers("candidate")).unwrap().is_empty());
    assert!(omni_native_runtime::task::block_on(metadata.primary_subscribers("candidate")).unwrap().is_empty());
    for _ in 0..2 {omni_native_runtime::task::block_on(metadata.cleanup_request_subscriptions()).unwrap();}
    assert!(omni_native_runtime::task::block_on(metadata.session_subscribers("control")).unwrap().is_empty());
}

#[test]
#[ignore = "local prefix discovery benchmark; run explicitly without model CI"]
fn large_cold_prefix_discovery_preserves_complete_prefix() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();
    row(&store,0,"a");row(&store,1,"a");
    for pages in [256,1024,4096] {for trial in 0..3 {
        let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,8192,store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        let groups=vec![(0..pages).map(|id|(page(id),key("a"))).collect()];
        let started=Instant::now();
        scheduler.submit_prefix_match(owner,1,1,groups,refs.clone(),metadata.clone(),None).unwrap();
        let reports=omni_native_runtime::task::block_on(scheduler.wait_request_selected(owner,1,&[1])).unwrap();
        let elapsed=started.elapsed();
        assert!(matches!(reports[0].status,TransferStatus::PrefixMatched {pages:2,..}));
        assert_eq!(refs.held_references(),2);
        eprintln!("prefix_discovery pages={pages} trial={trial} elapsed_ms={:.3}",elapsed.as_secs_f64()*1000.0);
        scheduler.close_owner(owner).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        while refs.held_references()!=0 {
            assert!(Instant::now()<deadline,"owner resources did not drain");
            std::thread::sleep(Duration::from_millis(1));
        }
    }}
}

#[test]
fn relaxed_prefix_groups_all_missing_targets_without_losing_local_hits() {
    for compact in [false,true] {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());
    let (store,transport)=store_transport();
    let mut targets=Vec::new();
    for pool in ["left","right"] {
        let mut target=key("a");target.location.pool=pool.into();
        transport.register_location(target.location.clone(),8,8).unwrap();targets.push(target);
    }
    row(&store,0,"a");row(&store,1,"a");
    omni_native_runtime::task::block_on(store.copy(&page(0),&key("a"),&targets[0])).unwrap();
    let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,64,store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let groups=targets.iter().map(|target|(0..3).map(|id|(page(id),target.clone())).collect()).collect();
    submit_prefix_variant(&scheduler,owner,groups,refs.clone(),metadata,
        Some(Arc::new(LocalCopies {store:store.clone()})),compact).unwrap();
    assert!(matches!(wait(&scheduler,owner),TransferStatus::PrefixMatched {pages:2,..}));
    assert_eq!(refs.held_references(),4);
    for target in &targets {for id in 0..2 {
        assert_eq!(store.acquire(&page(id),target).unwrap().read().unwrap(),vec![id as u8;8]);
    }}
    scheduler.close_owner(owner).unwrap();
    }
}

#[test]
fn relaxed_prefix_waves_return_available_columns_for_consumer_validation() {
    for compact in [false,true] {for width in [1,2] {for required in [false,true] {
        let server=fixture::Server::new();
        let metadata=metadata(&server,MatchPolicy {require_complete:required,remote_min_blocks:0,..Default::default()});
        let (store,transport)=store_transport_with_capacity(320);
        let mut targets=Vec::new();
        for i in 0..width {
            let mut target=key("a");target.location.pool=format!("target-{i}");
            transport.register_location(target.location.clone(),320,8).unwrap();targets.push(target);
        }
        for id in 0..300 {row(&store,id,"a");}
        let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,2048,store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        let groups=targets.iter().map(|target|(0..301).map(|id|(page(id),target.clone())).collect()).collect();
        submit_prefix_variant(&scheduler,owner,groups,refs.clone(),metadata,
            Some(Arc::new(LocalCopies {store:store.clone()})),compact).unwrap();
        let status=wait(&scheduler,owner);
        assert!(matches!(status,TransferStatus::PrefixMatched {pages:300,..}),"{status:?}");
        assert_eq!(refs.held_references(),300*width);
        for target in &targets {for id in [0,127,128,255,256,299] {
            assert_eq!(store.acquire(&page(id),target).unwrap().read().unwrap(),vec![id as u8;8]);
        }}
        scheduler.close_owner(owner).unwrap();
    }}}
}

#[test]
fn directory_backlog_progress_is_bounded_and_failure_keeps_pending_updates() {
    let server=fixture::Server::new();
    let metadata=RedisMetadata::new(&server.url,"directory-progress",1,Duration::from_secs(1)).unwrap();
    metadata.set_matching(MatchingConfig::default()).unwrap();
    omni_native_runtime::task::block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
    let replica=row(&store(),0,"remote");
    // Exceed two bounded sync waves (accounting for 4x group-directory wave cap)
    // so failure/retry still proves incremental progress.
    let wave_cap = (omni_flow_data_flow_v2::global_param::limits::DEFAULT_INVENTORY_LIMIT as u64) * 4;
    let rows=(0..wave_cap*2+200).map(|id|(page(id),replica.clone())).collect::<Vec<_>>();
    for batch in rows.chunks(128) {
        omni_native_runtime::task::block_on(metadata.publish_ready_batch(batch)).unwrap();
    }
    let bad=metadata.page_keys(&page(0)).unwrap()[2].clone();
    redis::cmd("SET").arg(&bad).arg("wrong-type").query::<()>(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.sync_directory_updates()).is_err());
    redis::cmd("DEL").arg(&bad).query::<()>(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.sync_directory_updates()).unwrap());
    assert!(omni_native_runtime::task::block_on(metadata.sync_directory_updates()).unwrap());
    assert!(!omni_native_runtime::task::block_on(metadata.sync_directory_updates()).unwrap());
    assert!(!omni_native_runtime::task::block_on(metadata.sync_directory_updates()).unwrap());
    let found=omni_native_runtime::task::block_on(metadata.query_ready_batch_authoritative(&rows.iter().map(|(p,_)|p.clone()).collect::<Vec<_>>())).unwrap();
    for ((_,r),got) in rows.into_iter().zip(found) {assert_eq!(got,vec![r]);}
}


#[test]
fn pending_replica_replacement_and_withdrawal_override_stale_source_hints() {
    let mut server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());
    let store=store();let first=row(&store,0,"a");let mut next=first.clone();next.generation="2".into();
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(0),&first)).unwrap();
    while omni_native_runtime::task::block_on(metadata.sync_directory_updates()).unwrap() {}
    omni_native_runtime::task::block_on(metadata.withdraw_batch(&[(page(0),vec![first.clone()])])).unwrap();
    omni_native_runtime::task::block_on(metadata.publish_ready(&page(0),&next)).unwrap();
    server.stop();
    let sources=omni_native_runtime::task::block_on(metadata.resolve_ready_sources(None,&[page(0)],vec![vec![first.clone()]])).unwrap();
    assert_eq!(sources,vec![vec![next.clone()]],"pending local replacement must supersede the old metadata hint without Redis");
    omni_native_runtime::task::block_on(metadata.withdraw_batch(&[(page(0),vec![next.clone()])])).unwrap();
    assert!(omni_native_runtime::task::block_on(metadata.resolve_ready_sources(None,&[page(0)],vec![vec![next]])).is_err(),
        "an explicitly withdrawn hint must not masquerade as a source when discovery is unavailable");
}

#[test]
fn completed_prefix_io_survives_reference_capacity_resume_and_cancel() {
    for cancel in [false,true] {
        let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());
        let (store,transport)=store_transport();let mut target=key("a");target.location.pool="target".into();
        transport.register_location(target.location.clone(),16,8).unwrap();
        row(&store,0,"a");row(&store,1,"a");
        let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
        let refs=Arc::new(GlobalRequestRefs::new_with_reference_limit(1,16,1,store.clone()).unwrap());
        scheduler.bind_global_references(owner,refs.clone()).unwrap();
        let holding_owner=scheduler.open_owner().unwrap();
        scheduler.bind_global_references(holding_owner,refs.clone()).unwrap();
        let held=scheduler.request_scopes(&[(holding_owner,2)]).unwrap().remove(0);
        let borrowed=refs.acquire_batch(&held,&[(page(1),key("a"))]).unwrap();
        scheduler.submit_prefix_match(owner,1,1,vec![vec![(page(0),target.clone())]],refs.clone(),metadata,
            Some(Arc::new(LocalCopies {store:store.clone()}))).unwrap();
        let deadline=Instant::now()+Duration::from_secs(5);
        loop {
            let status=scheduler.poll_request(owner,1).unwrap().remove(0).status;
            if matches!(status,TransferStatus::WaitingCapacity) && store.acquire(&page(0),&target).is_ok() {break;}
            assert!(matches!(status,TransferStatus::Queued|TransferStatus::Running|TransferStatus::WaitingCapacity),"{status:?}");
            assert!(Instant::now()<deadline,"completed prefix did not park: {status:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(refs.held_references(),1);
        if cancel {scheduler.cancel_request(owner,1).unwrap();}
        else {scheduler.close_owner(holding_owner).unwrap();drop(borrowed);}
        let status=wait(&scheduler,owner);
        if cancel {assert!(matches!(status,TransferStatus::Cancelled),"{status:?}");}
        else {assert!(matches!(status,TransferStatus::PrefixMatched {pages:1,..}),"{status:?}");}
        assert_eq!(refs.held_references(),1,"cancel must retain the other owner's reader; resume must install exactly one reader");
        scheduler.close_owner(owner).unwrap();
    }
}

struct RetryingWaves {
    copy:LocalCopy,polls:Arc<AtomicUsize>,advances:Arc<AtomicUsize>}
impl SequenceMaterialization for RetryingWaves {
    fn poll(&mut self)->Poll<ReadOutcome> {self.polls.fetch_add(1,Ordering::SeqCst);Poll::Ready(ReadOutcome::Complete)}
    fn cancel(&mut self) {}
    fn finish(&mut self)->MaterializerFuture<'_,()> {self.copy.finish()}
    fn advance(&mut self)->MaterializerFuture<'_,bool> {Box::pin(async move {
        match self.advances.fetch_add(1,Ordering::SeqCst) {
            0=>Err(DataFlowError::Capacity("next wave temporarily full".into())),
            1=>Ok(false),
            2=>{self.copy.finish().await?;Ok(true)},
            _=>panic!("completed materializer advanced twice")}
    })}
}
struct RetryingCopies {store:Arc<ReplicaStore>,polls:Arc<AtomicUsize>,advances:Arc<AtomicUsize>}
impl SequenceMaterializer for RetryingCopies {
    fn begin(&self,_:Arc<RequestScope>,pages:Vec<SequencePageTarget>)->MaterializerFuture<'_,Box<dyn SequenceMaterialization>> {Box::pin(async move {
        Ok(Box::new(RetryingWaves {copy:LocalCopy {store:self.store.clone(),pages},polls:self.polls.clone(),advances:self.advances.clone()}) as Box<dyn SequenceMaterialization>)
    })}
}
#[test]
fn prefix_advance_capacity_retry_preserves_wave_fences() {
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy {require_complete:true,..Default::default()});
    let (store,transport)=store_transport();let mut target=key("a");target.location.pool="target".into();
    transport.register_location(target.location.clone(),16,8).unwrap();row(&store,0,"a");
    // A capacity suspension requires a real subsequent pool event. Keep the
    // target arena occupied until the scheduler has recorded its wait tickets.
    let held=transport.allocate_replicas(&target.location,8,16).unwrap();
    let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
    let refs=Arc::new(GlobalRequestRefs::new(1,16,store.clone()).unwrap());
    scheduler.bind_global_references(owner,refs.clone()).unwrap();
    let polls=Arc::new(AtomicUsize::new(0));let advances=Arc::new(AtomicUsize::new(0));
    scheduler.submit_prefix_match(owner,1,1,vec![vec![(page(0),target)]],refs,metadata,
        Some(Arc::new(RetryingCopies {store,polls:polls.clone(),advances:advances.clone()}))).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let status=scheduler.poll_request(owner,1).unwrap().remove(0).status;
        if matches!(status,TransferStatus::WaitingCapacity) && advances.load(Ordering::SeqCst)==1 {break;}
        assert!(Instant::now()<deadline,"capacity suspension was not observed: {status:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    transport.free_replicas(&held).unwrap();
    let status=wait(&scheduler,owner);
    assert!(matches!(status,TransferStatus::PrefixMatched {pages:1,..}),"{status:?}");
    assert_eq!(polls.load(Ordering::SeqCst),2,"each physical wave must be fenced once");
    assert_eq!(advances.load(Ordering::SeqCst),3,"retry only the incomplete logical advance");
    scheduler.close_owner(owner).unwrap();
}

fn catalog_store(metadata:Arc<RedisMetadata>)->ReplicaStore {
    ReplicaStore::with_metadata(Arc::new(LocalTransport::for_endpoint("receiver",1).unwrap()),Some(metadata))
}
fn catalog_spec()->LayoutSpec {LayoutSpec {version:2,
    sub_axes:vec![vec!["k".into()]],slice_axes:vec![vec!["h".into()]],
    tensor:TensorSchema {page_size:1,mid_shape:vec![],post_shape:vec![8],dtype:DType::U8,dummy_prefix_rows:0,sliding_window:None},codec:Codec::L1Block {}}}
#[test]
fn typed_catalog_discovers_independent_source_components_and_reuses_warm_registry() {
    use omni_native_runtime::task::block_on;
    let mut server=fixture::Server::new();let publisher=metadata(&server,MatchPolicy::default());
    let consumer=Arc::new(RedisMetadata::new(&server.url,"relaxed",2,Duration::from_millis(100)).unwrap());
    let receiver=catalog_store(consumer);let spec=catalog_spec();
    let mut specs=std::collections::BTreeMap::new();
    let mut pages=Vec::new();let mut rows=Vec::new();
    for (component,layout) in [("first","source-subset-a"),("second","source-subset-b")] {
        let mut p=page(17);p.component=component.into();
        receiver.register_component_layout("whole".into(),component.into(),spec.clone()).unwrap();
        specs.insert((layout.into(),component.into()),spec.clone());
        let mut row=row(&store(),17,"remote");row.layout=layout.into();
        assert!(receiver.select_reshard_sources(&p,&key("receiver"),&[row.clone()]).unwrap().is_none());
        pages.push(p);rows.push(vec![row]);
    }
    block_on(publisher.register_typed_layouts(&page(0),&specs)).unwrap();
    let queries=pages.iter().zip(&rows).map(|(p,s)|(p,s.as_slice())).collect::<Vec<_>>();
    block_on(receiver.ensure_source_layouts(&queries)).unwrap();
    for (p,s) in &queries {
        assert_eq!(receiver.select_reshard_sources(p,&key("receiver"),s).unwrap(),Some(s.to_vec()));
        let mut invalid=s.to_vec();invalid[0].bytes="7".into();
        assert!(receiver.select_reshard_sources(p,&key("receiver"),&invalid).unwrap().is_none());
    }
    server.stop();
    block_on(receiver.ensure_source_layouts(&queries)).unwrap();
}
#[test]
fn typed_catalog_conflict_is_atomic_and_unknown_or_other_scope_stays_unknown() {
    use omni_native_runtime::task::block_on;
    let server=fixture::Server::new();let publisher=metadata(&server,MatchPolicy::default());
    let spec=catalog_spec();
    block_on(publisher.register_typed_layouts(&page(0),&std::collections::BTreeMap::from([
        (("z-existing".into(),"kv".into()),spec.clone())]))).unwrap();
    let mut changed=spec.clone();changed.tensor.post_shape=vec![16];
    assert!(block_on(publisher.register_typed_layouts(&page(0),&std::collections::BTreeMap::from([
        (("a-new".into(),"kv".into()),spec.clone()),(("z-existing".into(),"kv".into()),changed)]))).is_err());
    let receiver=catalog_store(publisher);
    for (layout,revision) in [("a-new","r"),("unknown","r"),("z-existing","another-revision")] {
        let mut p=page(1);p.revision=revision.into();
        let mut row=row(&store(),1,"remote");row.layout=layout.into();
        block_on(receiver.ensure_source_layouts(&[(&p,&[row])])).unwrap();
        assert!(receiver.component_layout(layout,"kv").is_err());
    }
    let mut row=row(&store(),1,"remote");row.layout="z-existing".into();
    block_on(receiver.ensure_source_layouts(&[(&page(1),&[row])])).unwrap();
    assert_eq!(receiver.component_layout("z-existing","kv").unwrap(),spec);
}

#[test]
fn compact_prefix_redis_keeps_partial_local_pins_and_real_retirement() {
    for width in [1,2] {
        let server=fixture::Server::new();
        let metadata=Arc::new(RedisMetadata::new(&server.url,"compact-strict",4,Duration::from_secs(2)).unwrap());
        metadata.set_matching(MatchingConfig::default()).unwrap();
        omni_native_runtime::task::block_on(metadata.configure(&page(0),vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
        let (store,transport)=store_transport();let mut templates=Vec::new();
        let spec=store.component_layout("whole","kv").unwrap();
        for index in 0..width {
            let mut target=key("a");target.location.pool=format!("strict-target-{index}");
            transport.register_location(target.location.clone(),4,8).unwrap();
            let mut source=page(0);source.component=format!("strict-component-{index}").into();
            store.register_component_layout("whole".into(),source.component.to_string(),spec.clone()).unwrap();
            drop(omni_native_runtime::task::block_on(store.initialize(&source,&target,&[17;8])).unwrap());
            templates.push((source,target));
        }
        let scheduler=scheduler(store.clone());let owner=scheduler.open_owner().unwrap();
        let refs=Arc::new(GlobalRequestRefs::new(1,64,store.clone()).unwrap());scheduler.bind_global_references(owner,refs.clone()).unwrap();
        scheduler.submit_prefix_match_compact(owner,1,1,templates.clone(),vec![0,1,2],refs.clone(),metadata,None).unwrap();
        assert!(matches!(wait(&scheduler,owner),TransferStatus::PrefixMatched {pages:1,..}));
        assert_eq!(refs.held_references(),width);
        for (source,target) in &templates {assert!(omni_native_runtime::task::block_on(store.evict(source,target)).is_err());}
        scheduler.release_request(owner,1).unwrap();assert_eq!(refs.held_references(),0);
        for (source,target) in &templates {omni_native_runtime::task::block_on(store.evict(source,target)).unwrap();}
        scheduler.close_owner(owner).unwrap();
    }
}

#[test]
fn lazy_request_retention_materializes_once_for_live_hosts_and_keeps_real_protection() {
    use omni_flow_data_flow_v2::global_param::metadata::ReplicaMetadata;
    let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();let scheduler=scheduler(store.clone());
    let owner=scheduler.open_owner().unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
    row(&store,0,"a");omni_native_runtime::task::block_on(metadata.heartbeat_mm("a",1,60000)).unwrap();
    let mut calls=0;
    metadata.retain_request_pages_lazy(&scope,&store,1,&mut ||{calls+=1;vec![page(0)]}).unwrap();assert_eq!(calls,0);
    // A host created after the prior operation must be observed immediately.
    for name in ["first","second"] {
        metadata.note_session_pages(name,&scope,&store,std::iter::empty::<PageIdentity>()).unwrap();
        omni_native_runtime::task::block_on(metadata.activate_session_service(name,&subscriber("a",owner,1),&scope,&store,"service")).unwrap();
    }
    metadata.retain_request_pages_lazy(&scope,&store,1,&mut ||{calls+=1;vec![page(0)]}).unwrap();assert_eq!(calls,1);
    assert!(omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).is_err());
    assert_eq!(metadata.release_request_cache_protection("first",&scope).unwrap(),1);
    assert!(omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).is_err());
    assert_eq!(metadata.release_request_cache_protection("second",&scope).unwrap(),1);
    let reader=store.acquire(&page(0),&key("a")).unwrap();
    assert!(omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).is_err());drop(reader);
    omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).unwrap();
    scheduler.cancel_request(owner,1).unwrap();
    assert!(matches!(metadata.retain_request_pages_lazy(&scope,&store,1,&mut ||{calls+=1;vec![page(0)]}),Err(DataFlowError::Cancelled)));
    assert_eq!(calls,2);
}
#[test]
fn lazy_request_retention_serializes_concurrent_primary_activation_on_original_host() {
    use omni_flow_data_flow_v2::global_param::metadata::ReplicaMetadata;
    for cancel in [false,true] {
        let server=fixture::Server::new();let metadata=metadata(&server,MatchPolicy::default());let store=store();let scheduler=scheduler(store.clone());
        let owner=scheduler.open_owner().unwrap();let scope=scheduler.request_scopes(&[(owner,1)]).unwrap().remove(0);
        row(&store,0,"a");omni_native_runtime::task::block_on(metadata.heartbeat_mm("a",1,60000)).unwrap();
        metadata.note_session_pages("race",&scope,&store,std::iter::empty::<PageIdentity>()).unwrap();
        let (entered_tx,entered_rx)=std::sync::mpsc::sync_channel(1);let (resume_tx,resume_rx)=std::sync::mpsc::sync_channel(1);
        std::thread::scope(|threads| {
            let worker_metadata=metadata.clone();let worker_scope=scope.clone();let worker_store=store.clone();
            let task=threads.spawn(move || {
                let mut calls=0;
                let outcome=worker_metadata.retain_request_pages_lazy(&worker_scope,&worker_store,1,&mut ||{
                    calls+=1;entered_tx.send(()).unwrap();resume_rx.recv_timeout(Duration::from_secs(5)).unwrap();vec![page(0)]
                });
                assert_eq!(calls,1);outcome
            });
            entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            if cancel {scheduler.cancel_request(owner,1).unwrap();} else {
                omni_native_runtime::task::block_on(metadata.activate_session_service("race",&subscriber("a",owner,1),&scope,&store,"service")).unwrap();
            }
            resume_tx.send(()).unwrap();let outcome=task.join().unwrap();
            if cancel {assert!(matches!(outcome,Err(DataFlowError::Cancelled)));} else {
                outcome.unwrap();assert!(omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).is_err());
                assert_eq!(metadata.release_request_cache_protection("race",&scope).unwrap(),1);
            }
        });
        omni_native_runtime::task::block_on(store.evict(&page(0),&key("a"))).unwrap();
    }
}

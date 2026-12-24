//! Real isolated Redis; cleanup invalidates metadata, never frees physical IO.
use omni_flow_data_flow_v2::{Transport, global_param::{local_transport::LocalTransport,
    metadata::{ReplicaMetadata, redis::{RedisMetadata, PublishedReplica}}, replicas::*}};
use std::{sync::{Arc, Barrier}, thread, time::Duration};
#[path = "support/redis.rs"] mod fixture;
#[path = "support/redis_proxy.rs"] #[allow(dead_code)] mod proxy;
use fixture::Server;
fn page(id: u64) -> PageIdentity {
    PageIdentity { parameter: "kv".into(), revision: "r".into(), schema: "s".into(), component: "kv".into(), page_id: id }
}
fn metadata(server: &Server) -> RedisMetadata {
    let meta = RedisMetadata::new(&server.url,"cleanup",4,Duration::from_millis(300)).unwrap();
    omni_native_runtime::task::block_on(meta.configure(&page(1),vec!["tp1".into()],vec![vec!["tp1".into()]])).unwrap(); meta
}
fn descriptor(provider: &str, epoch: u64) -> PublishedReplica {
    let transport = LocalTransport::for_endpoint(provider,epoch).unwrap();
    let location = Location { endpoint: provider.into(), epoch, pool: "host".into(),
        storage: StorageMedium::Host { numa: None, pinned: false } };
    transport.register_location(location.clone(),1,8).unwrap();
    let allocation = transport.allocate_replica(&location,8).unwrap();
    PublishedReplica::from_allocation(&ReplicaKey { location, layout:"tp1".into() },&allocation).unwrap()
}
fn publish(meta: &RedisMetadata, row: &PublishedReplica, pages: &[PageIdentity]) {
    omni_native_runtime::task::block_on(meta.heartbeat(&pages[0],&row.provider,row.epoch.parse().unwrap(),60000)).unwrap();
    omni_native_runtime::task::block_on(meta.publish_ready_batch(&pages.iter().map(|p|(p.clone(),row.clone())).collect::<Vec<_>>())).unwrap();
    while omni_native_runtime::task::block_on(meta.sync_directory_updates()).unwrap() {}
}
fn expire(server: &Server, meta: &RedisMetadata, provider: &str, epoch: u64) {
    expire_resource(server, meta, &page(1), provider, epoch);
}
fn expire_resource(server: &Server, meta: &RedisMetadata, resource: &PageIdentity, provider: &str, epoch: u64) {
    let _: () = redis::cmd("HSET").arg(&meta.resource_keys(resource).unwrap()[1]).arg(provider)
        .arg(serde_json::json!({"epoch":epoch.to_string(),"expires":0}).to_string()).query(&mut server.raw()).unwrap();
}

fn sweep_namespace(meta: &RedisMetadata) -> (u64, u64) {
    let mut cursor = 0; let mut removed = 0; let mut failures = 0;
    for _ in 0..1000 {
        let result = omni_native_runtime::task::block_on(meta.sweep_namespace_step(cursor, 1)).unwrap();
        cursor = result.cursor; removed += result.cleanup.removed; failures += result.failures;
        if cursor == 0 { return (removed, failures); }
    }
    panic!("namespace scan did not complete");
}

#[test]
fn namespace_scan_discovers_unconfigured_resources_without_crossing_namespace_boundaries() {
    let server = Server::new(); let namespace = "tenant*?[\"/雪";
    let meta = RedisMetadata::new(&server.url, namespace, 2, Duration::from_millis(300)).unwrap();
    let row = descriptor("dead", 1); let mut pages = Vec::new();
    for n in 0..12 {
        let mut resource = page(1); resource.parameter = format!("model-{}", n % 3).into();
        resource.revision = format!("revision-{}", n % 2).into(); resource.schema = format!("schema-{n}").into();
        omni_native_runtime::task::block_on(meta.configure(&resource, vec!["tp1".into()], vec![vec!["tp1".into()]])).unwrap();
        let batch: Vec<_> = (0..36).map(|id| PageIdentity { page_id: id,
            component: if id % 2 == 0 { "history".into() } else { "kv".into() }, ..resource.clone() }).collect();
        publish(&meta, &row, &batch); expire_resource(&server, &meta, &resource, "dead", 1);
        pages.extend(batch);
    }
    let other = RedisMetadata::new(&server.url, &format!("{namespace}-other"), 1, Duration::from_millis(300)).unwrap();
    omni_native_runtime::task::block_on(other.configure(&page(1), vec!["tp1".into()], vec![vec!["tp1".into()]])).unwrap();
    publish(&other, &row, &[page(1)]); expire(&server, &other, "dead", 1);
    assert_eq!(sweep_namespace(&meta), (432, 0));
    for page in pages { assert!(!exists(&server, &meta, &page, &row)); }
    assert!(exists(&server, &other, &page(1), &row));
    assert_eq!(sweep_namespace(&meta), (0, 0));
}

#[test]
fn corrupt_resource_or_noncanonical_key_does_not_starve_other_resources() {
    let server = Server::new(); let meta = metadata(&server); let row = descriptor("dead", 1);
    publish(&meta, &row, &[page(1)]); expire(&server, &meta, "dead", 1);
    let mut bad = page(1); bad.parameter = "bad-config".into();
    omni_native_runtime::task::block_on(meta.configure(&bad, vec!["tp1".into()], vec![vec!["tp1".into()]])).unwrap();
    publish(&meta, &row, &[bad.clone()]); expire_resource(&server, &meta, &bad, "dead", 1);
    let config = meta.resource_keys(&bad).unwrap()[0].clone();
    let saved: String = redis::cmd("GET").arg(&config).query(&mut server.raw()).unwrap();
    let _: () = redis::cmd("SET").arg(&config).arg("malformed").query(&mut server.raw()).unwrap();
    let malformed = format!("{}00", meta.page_keys(&page(1)).unwrap()[2]);
    let _: () = redis::cmd("SET").arg(&malformed).arg("do-not-delete").query(&mut server.raw()).unwrap();
    let (removed, failures) = sweep_namespace(&meta);
    assert_eq!(removed, 1); assert!(failures >= 2);
    assert!(exists(&server, &meta, &bad, &row));
    assert_eq!(redis::cmd("GET").arg(&malformed).query::<String>(&mut server.raw()).unwrap(), "do-not-delete");
    let _: () = redis::cmd("SET").arg(&config).arg(saved).query(&mut server.raw()).unwrap();
    assert_eq!(sweep_namespace(&meta), (1, 1), "retry failed resource on a later cycle");
    assert!(!exists(&server, &meta, &bad, &row));
}

#[test]
fn global_scan_preserves_live_readers_and_new_incarnations() {
    let server = Server::new(); let meta = metadata(&server);
    let old = descriptor("restarted", 1); let new = descriptor("restarted", 2); let live = descriptor("live", 1);
    publish(&meta, &old, &[page(1)]); expire(&server, &meta, "restarted", 1);
    publish(&meta, &new, &[page(1)]); publish(&meta, &live, &[page(1)]);
    let new_read = omni_native_runtime::task::block_on(meta.acquire(&page(1), &new)).unwrap(); let live_read = omni_native_runtime::task::block_on(meta.acquire(&page(1), &live)).unwrap();
    assert_eq!(sweep_namespace(&meta), (1, 0));
    assert!(exists(&server, &meta, &page(1), &new)); assert!(exists(&server, &meta, &page(1), &live));
    omni_native_runtime::task::block_on(meta.release(&new_read)).unwrap(); omni_native_runtime::task::block_on(meta.release(&live_read)).unwrap();
}

#[test]
fn global_scan_reply_loss_advances_then_retries_without_deleting_a_replacement() {
    for fault in [proxy::DropReply::BeforeApply, proxy::DropReply::AfterApply, proxy::DropReply::DelayedApply] {
        let server = Server::new(); let meta = metadata(&server); let old = descriptor("old", 1);
        publish(&meta, &old, &[page(1)]); expire(&server, &meta, "old", 1);
        let proxy = proxy::Proxy::for_operation(&server.url, "cleanup_dead");
        let client = RedisMetadata::new(&proxy.url, "cleanup", 1, Duration::from_millis(300)).unwrap();
        proxy.arm(fault);
        let (_, failures) = sweep_namespace(&client);
        assert_eq!(failures, 1); assert_eq!(proxy.dropped(), 1);
        sweep_namespace(&client);
        assert!(!exists(&server, &meta, &page(1), &old));
        let replacement = descriptor("old", 2); publish(&meta, &replacement, &[page(1)]);
        if matches!(fault, proxy::DropReply::DelayedApply) { assert_eq!(proxy.deliver_delayed(), vec![true]); }
        assert_eq!(sweep_namespace(&client), (0, 0));
        assert!(exists(&server, &meta, &page(1), &replacement));
    }
}
fn exists(_server: &Server, meta: &RedisMetadata, page: &PageIdentity, row: &PublishedReplica) -> bool {
    omni_native_runtime::task::block_on(meta.query_ready_batch_authoritative(std::slice::from_ref(page)))
        .unwrap()
        .into_iter()
        .next()
        .is_some_and(|rows| rows.iter().any(|item| item == row))
}

#[test]
fn dead_last_copy_and_only_its_readers_are_removed_without_resurrection() {
    let server=Server::new(); let meta=metadata(&server);
    let dead=descriptor("same-ip:old-port",1); let live=descriptor("same-ip:live-port",1);
    publish(&meta,&dead,&[page(1),page(2)]); publish(&meta,&live,&[page(1)]);
    expire(&server,&meta,&dead.provider,1);
    let result=omni_native_runtime::task::block_on(meta.cleanup_dead_batch(&[page(1),page(2)],2000)).unwrap();
    assert_eq!((result.removed,result.readers,result.fenced),(2,0,1));
    assert!(!exists(&server,&meta,&page(2),&dead),"last lost copy is not protected as live data");
    assert!(exists(&server,&meta,&page(1),&live));
    assert!(omni_native_runtime::task::block_on(meta.heartbeat(&page(1),&dead.provider,1,60000)).is_err());
    assert_eq!(omni_native_runtime::task::block_on(meta.cleanup_dead_batch(&[page(1),page(2)],2000)).unwrap().removed,0);
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1),&dead.provider,2,60000)).unwrap();
}

#[test]
fn stale_scan_preserves_new_epoch_at_same_endpoint() {
    let server=Server::new(); let meta=metadata(&server);
    let old=descriptor("same-endpoint",1); publish(&meta,&old,&[page(1)]);
    expire(&server,&meta,&old.provider,1);
    let new=descriptor("same-endpoint",2); publish(&meta,&new,&[page(1)]);
    let held=omni_native_runtime::task::block_on(meta.acquire(&page(1),&new)).unwrap();
    let result=omni_native_runtime::task::block_on(meta.cleanup_dead_batch(&[page(1)],1)).unwrap();
    assert_eq!((result.removed,result.fenced),(1,0));
    assert!(exists(&server,&meta,&page(1),&new));
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1),&new.provider,2,60000)).unwrap(); omni_native_runtime::task::block_on(meta.release(&held)).unwrap();
}

#[test]
fn grace_and_renewal_are_rechecked_in_redis_before_deletion() {
    let server=Server::new(); let meta=metadata(&server); let row=descriptor("peer",1);
    publish(&meta,&row,&[page(1)]);
    let now: (u64,u64)=redis::cmd("TIME").query(&mut server.raw()).unwrap();
    let _: ()=redis::cmd("HSET").arg(&meta.resource_keys(&page(1)).unwrap()[1]).arg(&row.provider)
        .arg(serde_json::json!({"epoch":"1","expires":now.0*1000+now.1/1000}).to_string()).query(&mut server.raw()).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(meta.cleanup_dead_batch(&[page(1)],600000)).unwrap().removed,0);
    expire(&server,&meta,&row.provider,1);
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1),&row.provider,1,60000)).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(meta.cleanup_dead_batch(&[page(1)],1)).unwrap().removed,0);
}

#[test]
fn malformed_second_page_or_missing_heartbeat_never_partially_cleans_first() {
    for fault in 0..4 {
        let server=Server::new(); let meta=metadata(&server); let row=descriptor("dead",1);
        publish(&meta,&row,&[page(1),page(2)]); expire(&server,&meta,&row.provider,1);
        let keys=meta.page_keys(&page(2)).unwrap();
        let cmd=match fault {
            0=>{let mut c=redis::cmd("HSET");c.arg(&keys[2]).arg(&*row.id).arg("bad-json");c},
            1=>{let mut c=redis::cmd("HSET");c.arg(&keys[3]).arg("__schema").arg("bad");c},
            2=>{let mut c=redis::cmd("PEXPIRE");c.arg(&keys[2]).arg(60000);c},
            _=>{let mut c=redis::cmd("HDEL");c.arg(&keys[1]).arg(&row.provider);c}};
        let _:redis::Value=cmd.query(&mut server.raw()).unwrap();
        assert!(omni_native_runtime::task::block_on(meta.cleanup_dead_batch(&[page(1),page(2)],1)).is_err());
        assert!(exists(&server,&meta,&page(1),&row));
        if fault!=3 {omni_native_runtime::task::block_on(meta.heartbeat(&page(1),&row.provider,1,60000)).unwrap();}
    }
}

#[test]
fn concurrent_mm_cleanup_is_idempotent_without_distributed_work_locks() {
    let server=Server::new(); let meta=Arc::new(metadata(&server)); let row=descriptor("dead",1);
    publish(&meta,&row,&[page(1),page(2)]); expire(&server,&meta,&row.provider,1);
    let barrier=Arc::new(Barrier::new(2));
    let threads:Vec<_>=(0..2).map(|_|{let meta=meta.clone();let barrier=barrier.clone();thread::spawn(move||{
        barrier.wait();omni_native_runtime::task::block_on(meta.cleanup_dead_batch(&[page(1),page(2)],1)).unwrap().removed
    })}).collect();
    assert_eq!(threads.into_iter().map(|t|t.join().unwrap()).sum::<u64>(),2);
}

#[test]
fn cleanup_reply_loss_can_repeat_without_touching_other_providers() {
    for fault in [proxy::DropReply::BeforeApply,proxy::DropReply::AfterApply,proxy::DropReply::DelayedApply] {
        let server=Server::new(); let meta=metadata(&server); let dead=descriptor("dead",1);let live=descriptor("live",1);
        publish(&meta,&dead,&[page(1)]);publish(&meta,&live,&[page(1)]);expire(&server,&meta,&dead.provider,1);
        let proxy=proxy::Proxy::for_operation(&server.url,"cleanup_dead");
        let client=RedisMetadata::new(&proxy.url,"cleanup",1,Duration::from_millis(300)).unwrap();
        // Establish the connection before injecting the EVAL reply failure.
        omni_native_runtime::task::block_on(client.heartbeat(&page(1),&live.provider,1,60000)).unwrap();
        proxy.arm(fault);assert!(omni_native_runtime::task::block_on(client.cleanup_dead_batch(&[page(1)],1)).is_err());
        assert_eq!(proxy.dropped(),1);
        omni_native_runtime::task::block_on(client.cleanup_dead_batch(&[page(1)],1)).unwrap();
        assert!(!exists(&server,&meta,&page(1),&dead));assert!(exists(&server,&meta,&page(1),&live));
        if matches!(fault,proxy::DropReply::DelayedApply) {
            let replacement=descriptor("dead",2);publish(&meta,&replacement,&[page(1)]);
            assert_eq!(proxy.deliver_delayed(),vec![true]);
            assert!(exists(&server,&meta,&page(1),&replacement));
        }
    }
}

#[test]
fn incremental_scan_covers_components_and_does_not_cross_resource_namespace() {
    let server=Server::new(); let meta=metadata(&server);let row=descriptor("dead",1);
    let pages:Vec<_>=(1..=180).map(|id|{let mut p=page(id);if id%2==0 {p.component="history".into();}p}).collect();
    publish(&meta,&row,&pages);expire(&server,&meta,&row.provider,1);
    let other=RedisMetadata::new(&server.url,"other",1,Duration::from_millis(300)).unwrap();
    omni_native_runtime::task::block_on(other.configure(&page(1),vec!["tp1".into()],vec![vec!["tp1".into()]])).unwrap();publish(&other,&row,&[page(1)]);
    let mut cursor=0;let mut removed=0;
    for _ in 0..1000 {
        let result=omni_native_runtime::task::block_on(meta.sweep_dead_step(&page(1),cursor,1)).unwrap();cursor=result.0;removed+=result.1.removed;
        if cursor==0 {break;}
    }
    assert_eq!(cursor,0);assert_eq!(removed,180);assert!(exists(&server,&other,&page(1),&row));
}

#[test]
fn namespace_scan_sweeps_all_gpage_hash_buckets_with_independent_cursor() {
    let server = Server::new();
    let meta = metadata(&server);
    let transport = LocalTransport::for_endpoint("dead-gpage", 1).unwrap();
    let loc_k = Location {
        endpoint: "dead-gpage".into(),
        epoch: 1,
        pool: "gpool-k".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    let loc_v = Location {
        endpoint: "dead-gpage".into(),
        epoch: 1,
        pool: "gpool-v".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    let total_pages: usize = 512;
    transport.register_location(loc_k.clone(), total_pages, 8).unwrap();
    transport.register_location(loc_v.clone(), total_pages, 8).unwrap();
    meta.register_aligned_pool_group(&[loc_k.clone(), loc_v.clone()]);
    let key_k = ReplicaKey { location: loc_k.clone(), layout: "tp1".into() };
    let key_v = ReplicaKey { location: loc_v.clone(), layout: "tp1".into() };
    let allocs_k = transport.allocate_replicas(&loc_k, 8, total_pages).unwrap();
    let allocs_v = transport.allocate_replicas(&loc_v, 8, total_pages).unwrap();
    let mut batch = Vec::with_capacity(total_pages * 2);
    for idx in 0..total_pages {
        let mut pk = page(idx as u64 + 1);
        pk.component = "layer.0.k".into();
        let mut pv = page(idx as u64 + 1);
        pv.component = "layer.0.v".into();
        batch.push((pk, key_k.clone(), allocs_k[idx].clone()));
        batch.push((pv, key_v.clone(), allocs_v[idx].clone()));
    }
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1), "dead-gpage", 1, 60000)).unwrap();
    for chunk in batch.chunks(128) {
        omni_native_runtime::task::block_on(meta.publish_batch(chunk)).unwrap();
    }
    while omni_native_runtime::task::block_on(meta.sync_directory_updates()).unwrap() {}
    let before_gpages: Vec<String> = redis::cmd("KEYS")
        .arg("*:gpage:*")
        .query(&mut server.raw())
        .unwrap();
    assert_eq!(before_gpages.len(), total_pages, "aligned publish must populate :gpage: keys");
    expire(&server, &meta, "dead-gpage", 1);
    let (removed, failures) = sweep_namespace(&meta);
    assert_eq!(failures, 0);
    assert_eq!(removed, total_pages as u64, "every :gpage: bucket must be swept");
    let remaining_gpages: Vec<String> = redis::cmd("KEYS")
        .arg("*:gpage:*")
        .query(&mut server.raw())
        .unwrap();
    assert!(
        remaining_gpages.is_empty(),
        "leftover :gpage: keys after full sweep: {}",
        remaining_gpages.len()
    );
}

#[test]
fn group_directory_oom_rolls_back_rgroups_without_poisoning_local_cache() {
    let server = Server::new();
    let meta = metadata(&server);
    let transport = LocalTransport::for_endpoint("oom-node", 1).unwrap();
    let loc_k = Location {
        endpoint: "oom-node".into(),
        epoch: 1,
        pool: "oom-k".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    let loc_v = Location {
        endpoint: "oom-node".into(),
        epoch: 1,
        pool: "oom-v".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    transport.register_location(loc_k.clone(), 4, 8).unwrap();
    transport.register_location(loc_v.clone(), 4, 8).unwrap();
    meta.register_aligned_pool_group(&[loc_k.clone(), loc_v.clone()]);
    let key_k = ReplicaKey { location: loc_k.clone(), layout: "tp1".into() };
    let key_v = ReplicaKey { location: loc_v.clone(), layout: "tp1".into() };
    let allocs_k = transport.allocate_replicas(&loc_k, 8, 2).unwrap();
    let allocs_v = transport.allocate_replicas(&loc_v, 8, 2).unwrap();
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1), "oom-node", 1, 60000)).unwrap();

    // Force Redis under `noeviction` OOM before `:rgroups` is registered.
    let mut raw = server.raw();
    let _: () = redis::cmd("CONFIG")
        .arg("SET")
        .arg("maxmemory-policy")
        .arg("noeviction")
        .query(&mut raw)
        .unwrap();
    let _: () = redis::cmd("SET")
        .arg("oom-filler")
        .arg("x".repeat(256 * 1024))
        .query(&mut raw)
        .unwrap();
    let _: () = redis::cmd("CONFIG")
        .arg("SET")
        .arg("maxmemory")
        .arg("1024")
        .query(&mut raw)
        .unwrap();

    let mut pk = page(100);
    pk.component = "layer.0.k".into();
    let mut pv = page(100);
    pv.component = "layer.0.v".into();
    omni_native_runtime::task::block_on(meta.publish_batch(&[
        (pk.clone(), key_k.clone(), allocs_k[0].clone()),
        (pv.clone(), key_v.clone(), allocs_v[0].clone()),
    ]))
    .unwrap();
    let err = omni_native_runtime::task::block_on(meta.sync_directory_updates())
        .expect_err("sync under maxmemory must fail with OOM");
    let msg = err.to_string();
    assert!(
        msg.contains("OOM") || msg.contains("maxmemory"),
        "unexpected error under OOM: {msg}"
    );
    let rgroups_after_oom: Vec<String> = redis::cmd("KEYS")
        .arg("*:rgroups")
        .query(&mut raw)
        .unwrap();
    assert!(
        rgroups_after_oom.is_empty(),
        "failed :rgroups registration must not leave partial catalog keys"
    );

    // Lift maxmemory limit and retry: because `registered_groups` was NOT
    // poisoned by the OOM failure, retry resends `spec` and succeeds cleanly.
    let _: () = redis::cmd("DEL").arg("oom-filler").query(&mut raw).unwrap();
    let _: () = redis::cmd("CONFIG")
        .arg("SET")
        .arg("maxmemory")
        .arg("0")
        .query(&mut raw)
        .unwrap();
    while omni_native_runtime::task::block_on(meta.sync_directory_updates()).unwrap() {}
    let gpages: Vec<String> = redis::cmd("KEYS")
        .arg("*:gpage:*")
        .query(&mut raw)
        .unwrap();
    assert_eq!(gpages.len(), 1);
    let found = omni_native_runtime::task::block_on(meta.query_ready_batch(&[pk])).unwrap();
    assert_eq!(found[0].len(), 1);
}

#[test]
fn bucketed_group_directory_oom_rolls_back_and_saves_memory_over_gpage() {
    let server = Server::new();
    let meta = metadata(&server);
    meta.set_group_bucket_count(32).unwrap();
    let transport = LocalTransport::for_endpoint("oom-gb-node", 1).unwrap();
    let loc_k = Location {
        endpoint: "oom-gb-node".into(),
        epoch: 1,
        pool: "oom-gb-k".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    let loc_v = Location {
        endpoint: "oom-gb-node".into(),
        epoch: 1,
        pool: "oom-gb-v".into(),
        storage: StorageMedium::Host { numa: None, pinned: false },
    };
    let total_pages = 2048usize;
    transport.register_location(loc_k.clone(), total_pages + 4, 8).unwrap();
    transport.register_location(loc_v.clone(), total_pages + 4, 8).unwrap();
    meta.register_aligned_pool_group(&[loc_k.clone(), loc_v.clone()]);
    let key_k = ReplicaKey { location: loc_k.clone(), layout: "tp1".into() };
    let key_v = ReplicaKey { location: loc_v.clone(), layout: "tp1".into() };
    let allocs_k = transport.allocate_replicas(&loc_k, 8, total_pages + 2).unwrap();
    let allocs_v = transport.allocate_replicas(&loc_v, 8, total_pages + 2).unwrap();
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1), "oom-gb-node", 1, 60000)).unwrap();

    // 1) Force OOM during first bucketed registration: `:rgroups` must roll back cleanly.
    let mut raw = server.raw();
    let _: () = redis::cmd("CONFIG").arg("SET").arg("maxmemory-policy").arg("noeviction").query(&mut raw).unwrap();
    let _: () = redis::cmd("SET").arg("oom-filler").arg("x".repeat(256 * 1024)).query(&mut raw).unwrap();
    let _: () = redis::cmd("CONFIG").arg("SET").arg("maxmemory").arg("1024").query(&mut raw).unwrap();

    let mut pk0 = page(1);
    pk0.component = "layer.0.k".into();
    let mut pv0 = page(1);
    pv0.component = "layer.0.v".into();
    omni_native_runtime::task::block_on(meta.publish_batch(&[
        (pk0.clone(), key_k.clone(), allocs_k[0].clone()),
        (pv0.clone(), key_v.clone(), allocs_v[0].clone()),
    ]))
    .unwrap();
    let err = omni_native_runtime::task::block_on(meta.sync_directory_updates())
        .expect_err("bucketed sync under maxmemory must fail with OOM");
    let msg = err.to_string();
    assert!(msg.contains("OOM") || msg.contains("maxmemory"), "unexpected OOM error: {msg}");
    let rgroups_after_oom: Vec<String> = redis::cmd("KEYS").arg("*:rgroups").query(&mut raw).unwrap();
    assert!(rgroups_after_oom.is_empty(), "bucketed OOM must roll back __buckets/__seq/gid cleanly");

    // 2) Lift maxmemory and publish 2,048 logical pages; measure real Redis memory delta.
    let _: () = redis::cmd("DEL").arg("oom-filler").query(&mut raw).unwrap();
    let _: () = redis::cmd("CONFIG").arg("SET").arg("maxmemory").arg("0").query(&mut raw).unwrap();
    while omni_native_runtime::task::block_on(meta.sync_directory_updates()).unwrap() {}
    let mut batch = Vec::with_capacity(total_pages * 2);
    for idx in 1..total_pages {
        let pid = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).max(2);
        let mut pk = page(pid);
        pk.component = "layer.0.k".into();
        let mut pv = page(pid);
        pv.component = "layer.0.v".into();
        batch.push((pk, key_k.clone(), allocs_k[idx].clone()));
        batch.push((pv, key_v.clone(), allocs_v[idx].clone()));
    }
    for chunk in batch.chunks(128) {
        omni_native_runtime::task::block_on(meta.publish_batch(chunk)).unwrap();
    }
    while omni_native_runtime::task::block_on(meta.sync_directory_updates()).unwrap() {}
    let gb_keys: Vec<String> = redis::cmd("KEYS").arg("*:gb:*").query(&mut raw).unwrap();
    assert_eq!(gb_keys.len(), 32);
    let mut total_bucket_bytes: usize = 0;
    for key in &gb_keys {
        let usage: usize = redis::cmd("MEMORY").arg("USAGE").arg(key).query(&mut raw).unwrap();
        let encoding: String = redis::cmd("OBJECT").arg("ENCODING").arg(key).query(&mut raw).unwrap();
        assert_eq!(encoding, "listpack", "bucket {key} must stay listpack encoded");
        total_bucket_bytes += usage;
    }
    let bytes_per_page = total_bucket_bytes as f64 / total_pages as f64;
    assert!(
        bytes_per_page > 10.0 && bytes_per_page < 48.0,
        "bucketed :gb: (64 pages/bucket, R=1) should be 10..48 B/page (vs ~290 B/page legacy :gpage:), measured {bytes_per_page:.1} B/page"
    );
    eprintln!("[bucketed_group_directory_memory] pages={total_pages} buckets=32 total_bytes={total_bucket_bytes} measured_bytes_per_page={bytes_per_page:.1}");
}

#[test]
fn bucketed_group_cleanup_handles_large_bucket_without_lua_unpack_overflow() {
    let server = Server::new();
    let dead_meta = metadata(&server);
    dead_meta.set_group_bucket_count(1).unwrap();
    let live_meta = metadata(&server);
    live_meta.set_group_bucket_count(1).unwrap();
    let cleaner = metadata(&server);
    cleaner.set_group_bucket_count(1).unwrap();

    let dead_total = 4_500usize;
    let dead_transport = LocalTransport::for_endpoint("dead-node", 1).unwrap();
    let live_transport = LocalTransport::for_endpoint("live-node", 1).unwrap();
    let dead_k = ReplicaKey {
        layout: "tp1".into(),
        location: Location { endpoint: "dead-node".into(), epoch: 1, pool: "gpu0.k".into(), storage: StorageMedium::Host { numa: None, pinned: false } },
    };
    let dead_v = ReplicaKey {
        layout: "tp1".into(),
        location: Location { endpoint: "dead-node".into(), epoch: 1, pool: "gpu0.v".into(), storage: StorageMedium::Host { numa: None, pinned: false } },
    };
    let live_k = ReplicaKey {
        layout: "tp1".into(),
        location: Location { endpoint: "live-node".into(), epoch: 1, pool: "gpu0.k".into(), storage: StorageMedium::Host { numa: None, pinned: false } },
    };
    let live_v = ReplicaKey {
        layout: "tp1".into(),
        location: Location { endpoint: "live-node".into(), epoch: 1, pool: "gpu0.v".into(), storage: StorageMedium::Host { numa: None, pinned: false } },
    };
    dead_transport.register_location(dead_k.location.clone(), dead_total + 4, 8).unwrap();
    dead_transport.register_location(dead_v.location.clone(), dead_total + 4, 8).unwrap();
    live_transport.register_location(live_k.location.clone(), 16, 8).unwrap();
    live_transport.register_location(live_v.location.clone(), 16, 8).unwrap();
    dead_meta.register_aligned_pool_group(&[dead_k.location.clone(), dead_v.location.clone()]);
    live_meta.register_aligned_pool_group(&[live_k.location.clone(), live_v.location.clone()]);
    let dead_allocs_k = dead_transport.allocate_replicas(&dead_k.location, 8, dead_total).unwrap();
    let dead_allocs_v = dead_transport.allocate_replicas(&dead_v.location, 8, dead_total).unwrap();
    let live_allocs_k = live_transport.allocate_replicas(&live_k.location, 8, 5).unwrap();
    let live_allocs_v = live_transport.allocate_replicas(&live_v.location, 8, 5).unwrap();

    let mk = |pid: u64, comp: &str| {
        let mut p = page(pid);
        p.component = comp.into();
        p
    };

    omni_native_runtime::task::block_on(async {
        dead_meta.heartbeat(&mk(1, "k"), "dead-node", 1, 100).await.unwrap();
        live_meta.heartbeat(&mk(1, "k"), "live-node", 1, 60_000).await.unwrap();
        for start in (0..dead_total).step_by(64) {
            let end = (start + 64).min(dead_total);
            let mut batch = Vec::with_capacity((end - start) * 2);
            for idx in start..end {
                let pid = (idx + 1) as u64;
                batch.push((mk(pid, "k"), dead_k.clone(), dead_allocs_k[idx].clone()));
                batch.push((mk(pid, "v"), dead_v.clone(), dead_allocs_v[idx].clone()));
            }
            dead_meta.publish_batch(&batch).await.unwrap();
            while dead_meta.sync_directory_updates().await.unwrap() {}
        }
        let mut live_batch = Vec::new();
        for idx in 0..5 {
            let pid = (idx + 1) as u64;
            live_batch.push((mk(pid, "k"), live_k.clone(), live_allocs_k[idx].clone()));
            live_batch.push((mk(pid, "v"), live_v.clone(), live_allocs_v[idx].clone()));
        }
        live_meta.publish_batch(&live_batch).await.unwrap();
        while live_meta.sync_directory_updates().await.unwrap() {}

        // Retire dead-node by advancing its epoch to 2 so all 4,500 epoch=1 entries become dead in ONE :gb:0 bucket.
        dead_meta.heartbeat(&mk(1, "k"), "dead-node", 2, 60_000).await.unwrap();

        let mut cursor = 0u64;
        let mut removed = 0u64;
        for _ in 0..32 {
            let prog = cleaner.sweep_namespace_step(cursor, 1).await.unwrap();
            assert_eq!(prog.failures, 0, "chunked group_cleanup.lua must not hit Lua unpack overflow");
            removed += prog.cleanup.removed;
            cursor = prog.cursor;
            if cursor == 0 {
                break;
            }
        }
        assert_eq!(removed, dead_total as u64);
        let surviving = cleaner.query_ready_batch_authoritative(&[mk(1, "k"), mk(5, "k"), mk(4500, "k")]).await.unwrap();
        assert_eq!(surviving[0].len(), 1);
        assert_eq!(surviving[0][0].provider, "live-node");
        assert_eq!(surviving[1].len(), 1);
        assert!(surviving[2].is_empty());
    });
}


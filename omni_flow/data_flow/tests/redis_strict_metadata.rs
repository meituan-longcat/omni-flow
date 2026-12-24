//! Requires a real, isolated redis-server process. No shared Redis URL or
//! production database is used. Override REDIS_SERVER_BIN for CI installations.
use omni_flow_data_flow_v2::Transport;
use omni_flow_data_flow_v2::global_param::{FileDurability, local_transport::LocalTransport,
    metadata::redis::{RedisMetadata, PublishedReplica}, replicas::*};
use std::{sync::{Arc, Barrier}, thread, time::Duration};
#[path = "support/redis.rs"]
mod redis_fixture;
#[path = "support/redis_proxy.rs"]
mod redis_proxy;
use redis_fixture::Server;

impl Server {
    fn meta(&self, namespace: &str) -> Arc<RedisMetadata> {
        let meta = RedisMetadata::new(&self.url, namespace, 4, Duration::from_millis(300)).unwrap();
        meta.enable_strict_for_testing();
        Arc::new(meta)
    }
}
fn page(page_id: u64) -> PageIdentity {
    PageIdentity { parameter: "kv".into(), revision: "v1".into(), schema: "s1".into(), component: "kv".into(), page_id }
}

#[test]
fn mm_epoch_batch_only_resolves_live_existing_registry_identities() {
    let server=Server::new();let meta=server.meta("mm-epoch-batch");
    omni_native_runtime::task::block_on(meta.heartbeat_mm("live",u64::MAX-2,60_000)).unwrap();
    omni_native_runtime::task::block_on(meta.heartbeat_mm("expired",7,1)).unwrap();
    thread::sleep(Duration::from_millis(3));
    assert_eq!(omni_native_runtime::task::block_on(meta.mm_epochs(&["live".into(),"missing".into(),"expired".into(),"live".into()])).unwrap(),
        vec![Some(u64::MAX-2),None,None,Some(u64::MAX-2)]);
    assert!(omni_native_runtime::task::block_on(meta.mm_epochs(&vec!["live".into();257])).is_err());
    assert!(omni_native_runtime::task::block_on(meta.mm_epochs(&[])).is_err());
}
fn key(provider: &str, pool: &str, layout: &str) -> ReplicaKey {
    ReplicaKey { location: Location { endpoint: provider.into(), epoch: 1, pool: pool.into(),
        storage: StorageMedium::Host { numa: None, pinned: false } }, layout: layout.into() }
}
fn row(provider: &str, pool: &str, layout: &str) -> PublishedReplica {
    let key = key(provider, pool, layout);
    let transport = LocalTransport::for_endpoint(provider, 1).unwrap();
    transport.register_location(key.location.clone(), 1, 8).unwrap();
    let allocation = transport.allocate_replica(&key.location, 8).unwrap();
    PublishedReplica::from_allocation(&key, &allocation).unwrap()
}
fn configure(meta: &RedisMetadata, layouts: &[&str], groups: &[Vec<&str>]) {
    omni_native_runtime::task::block_on(meta.configure(&page(1), layouts.iter().map(|s| s.to_string()).collect(),
        groups.iter().map(|g| g.iter().map(|s| s.to_string()).collect()).collect())).unwrap();
}

#[test]
fn replica_wire_has_no_format_version_and_rejects_old_rows() {
    let server=Server::new();let meta=server.meta("unversioned-replica");
    configure(&meta,&["whole"],&[vec!["whole"]]);
    let identity=page(1);let descriptor=row("provider","host","whole");
    let wire=serde_json::to_value(&descriptor).unwrap();
    assert_eq!(wire.as_object().unwrap().len(),8);
    assert!(wire.get("version").is_none());
    publish(&meta,&identity,&descriptor);
    assert_eq!(omni_native_runtime::task::block_on(meta.query_ready_batch(&[identity.clone()])).unwrap(),vec![vec![descriptor.clone()]]);
    let mut old=wire.clone();old["version"]=serde_json::json!(1);
    assert!(serde_json::from_value::<PublishedReplica>(old.clone()).is_err());
    let keys=meta.page_keys(&identity).unwrap();
    redis::cmd("HSET").arg(&keys[2]).arg(&*descriptor.id).arg(old.to_string()).query::<()>(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.query_ready_batch(&[identity.clone()])).is_err(),"Lua must reject the old extra field too");
    redis::cmd("HSET").arg(&keys[2]).arg(&*descriptor.id).arg(descriptor.encode_stored().unwrap()).query::<()>(&mut server.raw()).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(meta.query_ready_batch(&[identity.clone()])).unwrap(),vec![vec![descriptor]]);
}

#[test]
fn strict_script_recovers_after_redis_script_flush() {
    let server = Server::new();
    let meta = RedisMetadata::new(&server.url, "script-flush", 1, Duration::from_millis(300)).unwrap();
    omni_native_runtime::task::block_on(meta.configure(&page(1), vec!["whole".into()], vec![vec!["whole".into()]])).unwrap();
    redis::cmd("SCRIPT").arg("FLUSH").query::<()>(&mut server.raw()).unwrap();
    omni_native_runtime::task::block_on(meta.configure(&page(2), vec!["whole".into()], vec![vec!["whole".into()]])).unwrap();
}
fn publish(meta: &RedisMetadata, page: &PageIdentity, row: &PublishedReplica) {
    omni_native_runtime::task::block_on(meta.heartbeat(page, &row.provider, 1, 60_000)).unwrap();
    omni_native_runtime::task::block_on(meta.publish_ready(page, row)).unwrap();
}

#[test]
fn query_ready_batch_preserves_multiple_resource_groups_and_order() {
    let server=Server::new();let meta=server.meta("query-resource-groups");
    let first=page(1);let mut second=page(2);second.parameter="other-kv".into();
    let row=row("provider","host","whole");
    for identity in [&first,&second] {
        omni_native_runtime::task::block_on(meta.configure(identity,vec!["whole".into()],vec![vec!["whole".into()]])).unwrap();
        publish(&meta,identity,&row);
    }
    let missing=page(3);
    let result=omni_native_runtime::task::block_on(meta.query_ready_batch(&[second.clone(),missing.clone(),first.clone()])).unwrap();
    assert_eq!(result.len(),3);
    assert_eq!(result[0],vec![row.clone()]);
    assert!(result[1].is_empty());
    assert_eq!(result[2],vec![row]);
    let repeated=omni_native_runtime::task::block_on(meta.query_ready_batch(&[first.clone(),second.clone(),first,missing,second])).unwrap();
    assert_eq!(repeated[0],repeated[2]);
    assert_eq!(repeated[1],repeated[4]);
    assert!(repeated[3].is_empty());
}
fn exists(server: &Server, meta: &RedisMetadata, page: &PageIdentity, row: &PublishedReplica) -> bool {
    redis::cmd("HEXISTS").arg(&meta.page_keys(page).unwrap()[2]).arg(&*row.id).query(&mut server.raw()).unwrap()
}

fn reader_count(server: &Server, meta: &RedisMetadata, page: &PageIdentity) -> usize {
    let count: usize = redis::cmd("HLEN").arg(&meta.page_keys(page).unwrap()[3]).query(&mut server.raw()).unwrap();
    count.saturating_sub(1) // persistent schema marker once materialized; 0 while lazy
}

#[test]
fn canonical_layout_digest_is_fenced_across_complete_group_extensions() {
    let server=Server::new();let meta=server.meta("canonical-extension");
    let digest="a".repeat(64);let conflict="b".repeat(64);
    omni_native_runtime::task::block_on(meta.extend_complete_layout_group_checked(&page(1),vec!["tp1".into()],&digest)).unwrap();
    omni_native_runtime::task::block_on(meta.extend_complete_layout_group_checked(&page(1),vec!["tp2-r0".into(),"tp2-r1".into()],&digest)).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.extend_complete_layout_group_checked(&page(1),vec!["foreign".into()],&conflict)).is_err());
    omni_native_runtime::task::block_on(meta.extend_complete_layout_group_checked(&page(1),vec!["tp1".into()],&digest)).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.extend_complete_layout_group(&page(1),vec!["untyped".into()])).is_err());
    let incompatible=row("foreign","host","foreign");
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1),"foreign",1,60_000)).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.publish_ready(&page(1),&incompatible)).is_err());
    let whole=row("whole","host","tp1");publish(&meta,&page(1),&whole);
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1),vec![whole])])).unwrap();
}

#[test]
fn pp_stages_extend_disjoint_canonical_components_but_reject_conflicting_layer() {
    let server=Server::new();let meta=server.meta("pp-components");
    let stage0=std::collections::BTreeMap::from([("layer-0".to_string(),"a".repeat(64))]);
    let stage1=std::collections::BTreeMap::from([("layer-1".to_string(),"b".repeat(64))]);
    omni_native_runtime::task::block_on(meta.extend_complete_model_group(&page(1),vec!["pp0".into()],&stage0)).unwrap();
    omni_native_runtime::task::block_on(meta.extend_complete_model_group(&page(1),vec!["pp1".into()],&stage1)).unwrap();
    let conflict=std::collections::BTreeMap::from([("layer-0".to_string(),"c".repeat(64))]);
    assert!(omni_native_runtime::task::block_on(meta.extend_complete_model_group(&page(1),vec!["bad".into()],&conflict)).is_err());
    omni_native_runtime::task::block_on(meta.extend_complete_model_group(&page(1),vec!["pp0".into()],&stage0)).unwrap();
}

#[test]
fn layout_extension_keeps_schema_policy_but_allows_last_copy_eviction() {
    let server=Server::new();let meta=server.meta("layout-extension");
    configure(&meta,&["tp1"],&[vec!["tp1"]]);
    let whole=row("whole","host","tp1");publish(&meta,&page(1),&whole);
    omni_native_runtime::task::block_on(meta.extend_complete_layout_group(&page(1),vec!["tp2-r0".into(),"tp2-r1".into()])).unwrap();
    omni_native_runtime::task::block_on(meta.extend_complete_layout_group(&page(1),vec!["tp2-r1".into(),"tp2-r0".into()])).unwrap();
    omni_native_runtime::task::block_on(meta.extend_complete_layout_group(&page(1),vec!["new".into()])).unwrap();
    let left=row("left","host","tp2-r0");let right=row("right","host","tp2-r1");
    publish(&meta,&page(1),&left);
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1),vec![whole.clone()])])).unwrap();
    publish(&meta,&page(1),&whole);
    publish(&meta,&page(1),&right);
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1),vec![whole])])).unwrap();
    let reader=omni_native_runtime::task::block_on(meta.acquire_batch(&[(page(1),left.clone())])).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1),vec![left.clone()])])).is_err());
    omni_native_runtime::task::block_on(meta.release(&reader)).unwrap();
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1),vec![left])])).unwrap();
}

#[test]
fn canonical_cpu_layout_preserves_full_coverage_after_tp_shards_retire() {
    let server=Server::new();let meta=server.meta("canonical-tp-merge");let identity=page(1);let digest="c".repeat(64);
    omni_native_runtime::task::block_on(meta.extend_complete_layout_group_checked(&identity,vec!["rank0".into(),"rank1".into()],&digest)).unwrap();
    omni_native_runtime::task::block_on(meta.extend_complete_layout_group_checked(&identity,vec!["canonical".into()],&digest)).unwrap();
    let left=row("gpu0","left","rank0");let right=row("gpu1","right","rank1");
    publish(&meta,&identity,&left);publish(&meta,&identity,&right);
    let reader=omni_native_runtime::task::block_on(meta.acquire_batch(&[(identity.clone(),left.clone())])).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&[(identity.clone(),vec![left.clone()])])).is_err());
    omni_native_runtime::task::block_on(meta.release(&reader)).unwrap();
    let merged=row("cpu","merged","canonical");publish(&meta,&identity,&merged);
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(identity.clone(),vec![left])])).unwrap();
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(identity.clone(),vec![right])])).unwrap();
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(identity.clone(),vec![merged])])).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.query_ready_batch(&[identity])).unwrap()[0].is_empty());
}

#[test]
fn release_reconciliation_handles_real_disconnect_before_and_after_redis_apply() {
    use redis_proxy::{Proxy, DropReply};
    use omni_flow_data_flow_v2::global_param::metadata::redis::ReleaseReconciliation;
    for fault in [DropReply::BeforeApply, DropReply::AfterApply, DropReply::DelayedApply] {
        let server = Server::new(); let proxy = Proxy::new(&server.url);
        let meta = RedisMetadata::new(&proxy.url, "release-ack", 1, Duration::from_millis(300)).unwrap();
        meta.enable_strict_for_testing();
        configure(&meta, &["a"], &[vec!["a"]]); let value = row("provider", "host", "a");
        for id in 1..=2 { publish(&meta, &page(id), &value); }
        let expected = [(page(1), value.clone()), (page(2), value.clone())];
        let own = omni_native_runtime::task::block_on(meta.acquire_batch(&expected)).unwrap();
        let other = omni_native_runtime::task::block_on(meta.acquire_batch(&expected)).unwrap();
        proxy.arm(fault);
        assert!(omni_native_runtime::task::block_on(meta.release(&own)).is_err());
        assert_eq!(proxy.dropped(), 1);
        let before = !matches!(fault, DropReply::AfterApply);
        for id in 1..=2 { assert_eq!(reader_count(&server, &meta, &page(id)), if before { 2 } else { 1 }); }
        assert_eq!(omni_native_runtime::task::block_on(meta.reconcile_release(&own)).unwrap(), if before {
            ReleaseReconciliation::ReleasedNow
        } else { ReleaseReconciliation::AlreadyReleased });
        assert_eq!(omni_native_runtime::task::block_on(meta.reconcile_release(&own)).unwrap(), ReleaseReconciliation::AlreadyReleased);
        if matches!(fault, DropReply::DelayedApply) {
            let newer = omni_native_runtime::task::block_on(meta.acquire_batch(&expected)).unwrap();
            assert_eq!(proxy.deliver_delayed(), vec![false], "late original release is rejected, not replayed as acquire");
            for id in 1..=2 { assert_eq!(reader_count(&server, &meta, &page(id)), 2); }
            omni_native_runtime::task::block_on(meta.release(&newer)).unwrap();
        }
        for id in 1..=2 { assert_eq!(reader_count(&server, &meta, &page(id)), 1); }
        omni_native_runtime::task::block_on(meta.release(&other)).unwrap();
    }
}

#[test]
fn release_reconciliation_cannot_remove_new_generation_or_another_authoritys_lease() {
    use omni_flow_data_flow_v2::global_param::metadata::redis::ReleaseReconciliation;
    let server = Server::new(); let meta = server.meta("release-generation");
    configure(&meta, &["a"], &[vec!["a"]]);
    let value = row("provider", "host", "a"); let alternate = row("alternate", "host", "a");
    publish(&meta, &page(1), &value); publish(&meta, &page(1), &alternate);
    let old = omni_native_runtime::task::block_on(meta.acquire(&page(1), &value)).unwrap(); omni_native_runtime::task::block_on(meta.release(&old)).unwrap();
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![value.clone()])])).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(meta.reconcile_release(&old)).unwrap(), ReleaseReconciliation::AlreadyReleased);
    let mut current = value.clone(); current.generation = "2".into();
    publish(&meta, &page(1), &current);
    let new = omni_native_runtime::task::block_on(meta.acquire(&page(1), &current)).unwrap();
    assert!(omni_native_runtime::task::block_on(server.meta("release-generation").reconcile_release(&old)).is_err());
    assert_eq!(omni_native_runtime::task::block_on(meta.reconcile_release(&old)).unwrap(), ReleaseReconciliation::AlreadyReleased);
    assert_eq!(reader_count(&server, &meta, &page(1)), 1);
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![current])])).is_err());
    omni_native_runtime::task::block_on(meta.release(&new)).unwrap();
}

#[test]
fn release_reconciliation_rejects_partial_corrupt_missing_and_expiring_ledgers() {
    let server = Server::new(); let meta = server.meta("release-corrupt");
    configure(&meta, &["a"], &[vec!["a"]]); let value = row("provider", "host", "a");
    for id in 1..=2 { publish(&meta, &page(id), &value); }
    let lease = omni_native_runtime::task::block_on(meta.acquire_batch(&[(page(1), value.clone()), (page(2), value)])).unwrap();
    let ledger = meta.page_keys(&page(2)).unwrap()[3].clone();
    let keys: Vec<String> = redis::cmd("HKEYS").arg(&ledger).query(&mut server.raw()).unwrap();
    let token = keys.into_iter().find(|key| key != "__schema").unwrap();
    let _: () = redis::cmd("HDEL").arg(&ledger).arg(&token).query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.reconcile_release(&lease)).is_err());
    assert_eq!(reader_count(&server, &meta, &page(1)), 1);
    let _: () = redis::cmd("HSET").arg(&ledger).arg(&token).arg("held").query(&mut server.raw()).unwrap();
    let _: () = redis::cmd("PEXPIRE").arg(&ledger).arg(60000).query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.reconcile_release(&lease)).is_err());
    let _: () = redis::cmd("PERSIST").arg(&ledger).query(&mut server.raw()).unwrap();
    let _: () = redis::cmd("HSET").arg(&ledger).arg("__schema").arg("bad").query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.reconcile_release(&lease)).is_err());
    let _: () = redis::cmd("DEL").arg(&ledger).query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.reconcile_release(&lease)).is_err());
    assert_eq!(reader_count(&server, &meta, &page(1)), 1);
}

#[test]
fn reader_batch_validates_exact_descriptors_before_any_lock() {
    let server = Server::new(); let meta = server.meta("reader-exact");
    configure(&meta, &["a"], &[vec!["a"]]);
    let value = row("provider", "host", "a");
    for id in 1..=2 { publish(&meta, &page(id), &value); }
    for field in ["generation", "slot", "bytes", "epoch", "layout", "provider", "state"] {
        let mut stale = serde_json::to_value(&value).unwrap();
        stale[field] = serde_json::json!("2");
        let stale: PublishedReplica = serde_json::from_value(stale).unwrap();
        assert!(omni_native_runtime::task::block_on(meta.acquire_batch(&[(page(1), value.clone()), (page(2), stale)])).is_err(), "{field}");
        assert_eq!(reader_count(&server, &meta, &page(1)), 0);
        assert_eq!(reader_count(&server, &meta, &page(2)), 0);
    }
    let lease = omni_native_runtime::task::block_on(meta.acquire_batch(&[(page(1), value.clone()), (page(2), value.clone())])).unwrap();
    assert_eq!(lease.descriptors().len(), 2);
    for id in 1..=2 { assert_eq!(reader_count(&server, &meta, &page(id)), 1); }
    omni_native_runtime::task::block_on(meta.release(&lease)).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.release(&lease)).is_err());
}

#[test]
fn reader_batch_groups_tp_descriptors_and_preflights_capacity() {
    let server = Server::new(); let meta = server.meta("reader-tp");
    configure(&meta, &["a", "b"], &[vec!["a", "b"]]);
    let a = row("provider", "a", "a"); let b = row("provider", "b", "b");
    publish(&meta, &page(1), &a); publish(&meta, &page(1), &b);
    let expected = [(page(1), a.clone()), (page(1), b.clone())];
    let lease = omni_native_runtime::task::block_on(meta.acquire_batch(&expected)).unwrap();
    assert_eq!(reader_count(&server, &meta, &page(1)), 2);
    omni_native_runtime::task::block_on(meta.release(&lease)).unwrap();
    let ledger = meta.page_keys(&page(1)).unwrap()[3].clone();
    let mut fill = redis::cmd("HSET"); fill.arg(&ledger);
    for index in 0..4094 { fill.arg(format!("{}@{index:032x}", a.id)).arg("held"); }
    let _: usize = fill.query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.acquire_batch(&expected)).is_err());
    assert_eq!(reader_count(&server, &meta, &page(1)), 4094);
    let last = omni_native_runtime::task::block_on(meta.acquire(&page(1), &b)).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.acquire(&page(1), &b)).is_err());
    omni_native_runtime::task::block_on(meta.release(&last)).unwrap();
}

#[test]
fn reader_release_preflights_all_ledgers_and_does_not_depend_on_provider_ttl() {
    let server = Server::new(); let meta = server.meta("reader-release");
    configure(&meta, &["a"], &[vec!["a"]]); let value = row("provider", "host", "a");
    for id in 1..=2 { publish(&meta, &page(id), &value); }
    let lease = omni_native_runtime::task::block_on(meta.acquire_batch(&[(page(1), value.clone()), (page(2), value.clone())])).unwrap();
    let keys = meta.page_keys(&page(2)).unwrap();
    let _: () = redis::cmd("HSET").arg(&keys[3]).arg("__schema").arg("bad").query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.release(&lease)).is_err());
    assert_eq!(reader_count(&server, &meta, &page(1)), 1);
    let _: () = redis::cmd("HSET").arg(&keys[3]).arg("__schema").arg("1").query(&mut server.raw()).unwrap();
    // Provider expiration must not silently unlock, but confirmed readers may release.
    let _: () = redis::cmd("HSET").arg(&keys[1]).arg("provider")
        .arg(r#"{"epoch":"1","expires":0}"#).query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.acquire(&page(1), &value)).is_err());
    for id in 1..=2 { assert_eq!(reader_count(&server, &meta, &page(id)), 1); }
    omni_native_runtime::task::block_on(meta.release(&lease)).unwrap();
    for id in 1..=2 { assert_eq!(reader_count(&server, &meta, &page(id)), 0); }
}

#[test]
fn reader_batch_rejects_duplicates_domains_and_wrong_authority() {
    let server = Server::new(); let meta = server.meta("reader-authority");
    configure(&meta, &["a"], &[vec!["a"]]); let value = row("provider", "host", "a");
    publish(&meta, &page(1), &value);
    assert!(omni_native_runtime::task::block_on(meta.acquire_batch(&[])).is_err());
    assert!(omni_native_runtime::task::block_on(meta.acquire_batch(&vec![(page(1), value.clone()); 257])).is_err());
    assert!(omni_native_runtime::task::block_on(meta.acquire_batch(&[(page(1), value.clone()), (page(1), value.clone())])).is_err());
    let mut other = page(2); other.schema = "other".into();
    assert!(omni_native_runtime::task::block_on(meta.acquire_batch(&[(page(1), value.clone()), (other, value.clone())])).is_err());
    assert_eq!(reader_count(&server, &meta, &page(1)), 0);
    let lease = omni_native_runtime::task::block_on(meta.acquire(&page(1), &value)).unwrap();
    // Same namespace/URL does not let a replacement instance release old capabilities.
    assert!(omni_native_runtime::task::block_on(server.meta("reader-authority").release(&lease)).is_err());
    assert_eq!(reader_count(&server, &meta, &page(1)), 1);
    drop(lease); // no destructor unlock; owner recovery still required
    assert_eq!(reader_count(&server, &meta, &page(1)), 1);
}

#[test]
fn concurrent_reader_and_withdrawal_cannot_both_win() {
    let server = Server::new(); let meta = server.meta("reader-race");
    configure(&meta, &["a"], &[vec!["a"]]);
    let a = row("old", "a", "a"); let b = row("new", "a", "a");
    for id in 0..16 {
        publish(&meta, &page(id), &a); publish(&meta, &page(id), &b);
        let barrier = Arc::new(Barrier::new(2));
        let reader = { let meta = meta.clone(); let a = a.clone(); let barrier = barrier.clone();
            thread::spawn(move || { barrier.wait(); omni_native_runtime::task::block_on(meta.acquire(&page(id), &a)) }) };
        barrier.wait();
        let removed = omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(id), vec![a.clone()])])).is_ok();
        let acquired = reader.join().unwrap();
        assert_ne!(removed, acquired.is_ok());
        if let Ok(lease) = acquired { omni_native_runtime::task::block_on(meta.release(&lease)).unwrap(); }
    }
}

#[test]
fn publication_batch_preflights_late_invalid_rows_and_ledgers_before_any_write() {
    let server = Server::new(); let meta = server.meta("batch-preflight");
    configure(&meta, &["a"], &[vec!["a"]]);
    let value = row("provider", "host", "a"); omni_native_runtime::task::block_on(meta.heartbeat(&page(1), "provider", 1, 60_000)).unwrap();
    let mut invalid = value.clone(); invalid.generation = "0".into();
    assert!(omni_native_runtime::task::block_on(meta.publish_ready_batch(&[(page(1), value.clone()), (page(2), invalid)])).is_err());
    assert!(!exists(&server, &meta, &page(1), &value));
    let ledger = meta.page_keys(&page(2)).unwrap()[3].clone();
    let _: () = redis::cmd("SET").arg(&ledger).arg("wrong-type").query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.publish_ready_batch(&[(page(1), value.clone()), (page(2), value.clone())])).is_err());
    assert!(!exists(&server, &meta, &page(1), &value));
    let _: () = redis::cmd("DEL").arg(&ledger).query(&mut server.raw()).unwrap();
    let batch = [(page(1), value.clone()), (page(2), value.clone())];
    omni_native_runtime::task::block_on(meta.publish_ready_batch(&batch)).unwrap();
    let lease = omni_native_runtime::task::block_on(meta.acquire(&page(1), &value)).unwrap();
    omni_native_runtime::task::block_on(meta.publish_ready_batch(&batch)).unwrap(); // idempotent, preserves reader ledger
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![value.clone()])])).is_err());
    omni_native_runtime::task::block_on(meta.release(&lease)).unwrap();
    assert!(exists(&server, &meta, &page(1), &value)); assert!(exists(&server, &meta, &page(2), &value));
}

#[test]
fn publication_batch_merges_provider_shards_and_preflights_the_whole_group() {
    let server=Server::new();let meta=server.meta("batch-provider-layouts");
    configure(&meta,&["left","right"],&[vec!["left","right"]]);
    let left=row("10.0.0.1:7000","host-left","left");
    let right=row("10.0.0.2:7000","host-right","right");
    omni_native_runtime::task::block_on(async {
        for value in [&left,&right] {meta.heartbeat(&page(1),&value.provider,1,60_000).await.unwrap();}
        let mut invalid=right.clone();invalid.generation="0".into();
        assert!(meta.publish_ready_batch(&[(page(1),left.clone()),(page(1),invalid)]).await.is_err());
        assert!(!exists(&server,&meta,&page(1),&left));
        assert!(!exists(&server,&meta,&page(1),&right));
        let rows=[(page(1),left.clone()),(page(1),right.clone())];
        meta.publish_ready_batch(&rows).await.unwrap();
        let lease=meta.acquire(&page(1),&left).await.unwrap();
        meta.publish_ready_batch(&rows).await.unwrap();
        assert!(exists(&server,&meta,&page(1),&left));
        assert!(exists(&server,&meta,&page(1),&right));
        assert!(meta.withdraw_batch(&[(page(1),vec![left.clone(),right.clone()])]).await.is_err());
        meta.release(&lease).await.unwrap();
    });
}

#[test]
fn publication_batch_rejects_duplicate_descriptors_and_cross_domain_before_submission() {
    let server = Server::new(); let meta = server.meta("batch-domain");
    configure(&meta, &["a"], &[vec!["a"]]);
    let value = row("provider", "host", "a"); omni_native_runtime::task::block_on(meta.heartbeat(&page(1), "provider", 1, 60_000)).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.publish_ready_batch(&[(page(1), value.clone()), (page(1), value.clone())])).is_err());
    let mut other = page(2); other.schema = "other".into();
    assert!(omni_native_runtime::task::block_on(meta.publish_ready_batch(&[(page(1), value.clone()), (other, value.clone())])).is_err());
    assert!(!exists(&server, &meta, &page(1), &value));
}

#[test]
fn independent_publication_pipeline_preserves_successes_around_a_bad_transaction() {
    use omni_flow_data_flow_v2::global_param::metadata::{Publication, ReplicaMetadata};
    let server = Server::new(); let meta = server.meta("independent-pipeline");
    configure(&meta, &["a"], &[vec!["a"]]); omni_native_runtime::task::block_on(meta.heartbeat(&page(1), "provider", 1, 60_000)).unwrap();
    let replica = key("provider", "host", "a");
    let transport = LocalTransport::for_endpoint("provider", 1).unwrap();
    transport.register_location(replica.location.clone(), 4, 8).unwrap();
    let allocations = transport.allocate_replicas(&replica.location, 8, 4).unwrap();
    let bad_replica = key("provider", "host", "unregistered");
    let requests: Vec<_> = (0..3).map(|i| Publication {
        pages: vec![(page(i as u64 + 1), if i == 1 { bad_replica.clone() } else { replica.clone() }, allocations[i].clone())]}).collect();
    let results = omni_native_runtime::task::block_on(meta.publish_requests(&requests)).unwrap();
    assert!(results[0].is_ok()); assert!(results[1].is_err()); assert!(results[2].is_ok());
    for (i, present) in [(0, true), (1, false), (2, true)] {
        let row = PublishedReplica::from_allocation(&replica, &allocations[i]).unwrap();
        assert_eq!(exists(&server, &meta, &page(i as u64 + 1), &row), present);
    }
    // All responses were drained; a subsequent command is not reading a stale reply.
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1), "provider", 1, 60_000)).unwrap();
    // Explicit multi-page request remains atomic, even inside the pipeline.
    let mut invalid = allocations[1].clone(); invalid.generation = 0;
    let requests = [Publication { pages: vec![(page(4), replica.clone(), allocations[3].clone()),
        (page(2), replica.clone(), invalid)] },
        Publication { pages: vec![(page(2), replica.clone(), allocations[1].clone())] }];
    let results = omni_native_runtime::task::block_on(meta.publish_requests(&requests)).unwrap(); assert!(results[0].is_err()); assert!(results[1].is_ok());
    assert!(!exists(&server, &meta, &page(4), &PublishedReplica::from_allocation(&replica, &allocations[3]).unwrap()));
}

#[test]
fn residency_wave_does_not_quarantine_other_requests_in_the_same_redis_domain() {
    use omni_flow_data_flow_v2::global_param::{replicas::ReplicaStore};
    let server = Server::new(); let meta = server.meta("residency-isolation");
    configure(&meta, &["a"], &[vec!["a"]]); omni_native_runtime::task::block_on(meta.heartbeat(&page(1), "provider", 1, 60_000)).unwrap();
    let source = key("provider", "source", "a"); let target = key("provider", "target", "a");
    let transport = Arc::new(LocalTransport::for_endpoint("provider", 1).unwrap());
    for key in [&source, &target] { transport.register_location(key.location.clone(), 3, 8).unwrap(); }
    let store = ReplicaStore::with_metadata(transport, Some(meta.clone()));
    for id in 1..=3 { drop(omni_native_runtime::task::block_on(store.initialize(&page(id), &source, &[id as u8; 8])).unwrap()); }
    let _: () = redis::cmd("HSET").arg(&meta.page_keys(&page(2)).unwrap()[3]).arg("__schema").arg("corrupt")
        .query(&mut server.raw()).unwrap();
    let requests: Vec<_> = (1..=3).map(|id| (page(id), source.clone(), target.clone())).collect();
    let results = omni_native_runtime::task::block_on(store.copy_batch(&requests)).unwrap();
    assert_eq!(results[0].as_ref().unwrap().read().unwrap(), vec![1; 8]);
    assert!(results[1].is_err());
    assert_eq!(results[2].as_ref().unwrap().read().unwrap(), vec![3; 8]);
    assert!(store.acquire(&page(2), &target).is_err());
    assert!(store.snapshot(&page(2)).unwrap().iter().any(|entry| entry.phase == ReplicaPhase::Quarantined));
}

#[test]
fn policy_candidate_schema_and_namespace_are_strict() {
    let server = Server::new(); let meta = server.meta("test");
    configure(&meta, &["a", "b"], &[vec!["a", "b"]]);
    omni_native_runtime::task::block_on(meta.configure(&page(1), vec!["a".into(), "b".into()], vec![vec!["a".into(), "b".into()]])).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.configure(&page(1), vec!["a".into()], vec![vec!["a".into()]])).is_err());
    let other = server.meta("other");
    assert!(omni_native_runtime::task::block_on(other.configure(&page(1), vec!["a".into()], vec![vec!["missing".into()]])).is_err());
    assert!(omni_native_runtime::task::block_on(other.configure(&page(1), vec!["a".into(), "b".into()], vec![vec!["a".into()]])).is_err());
    omni_native_runtime::task::block_on(other.configure(&page(1), vec!["a".into()], vec![vec!["a".into()]])).unwrap();
    assert_ne!(other.resource_keys(&page(1)).unwrap(), meta.resource_keys(&page(1)).unwrap());
}

#[test]
fn redis_must_not_silently_evict_authoritative_metadata() {
    let server = Server::new();
    let _: String = redis::cmd("CONFIG").arg("SET").arg("maxmemory-policy").arg("allkeys-lru")
        .query(&mut server.raw()).unwrap();
    let meta = server.meta("test");
    assert!(omni_native_runtime::task::block_on(meta.configure(&page(1), vec!["a".into()], vec![vec!["a".into()]])).is_err());
}

#[test]
fn withdrawal_does_not_require_an_alternate_tp_group() {
    let server = Server::new(); let meta = server.meta("test");
    configure(&meta, &["a", "b"], &[vec!["a", "b"]]);
    let a = row("old", "a", "a"); let b = row("old", "b", "b");
    let alt_a = row("new", "a", "a"); let alt_b = row("new", "b", "b");
    for r in [&a, &b, &alt_a] { publish(&meta, &page(1), r); }
    let removal = vec![(page(1), vec![a.clone(), b.clone()])];
    omni_native_runtime::task::block_on(meta.withdraw_batch(&removal)).unwrap();
    assert!(!exists(&server, &meta, &page(1), &a)); assert!(!exists(&server, &meta, &page(1), &b));
    publish(&meta, &page(1), &alt_b);
    assert!(!exists(&server, &meta, &page(1), &a));
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![alt_a, alt_b])])).unwrap();
}

#[test]
fn batch_rejection_is_atomic_and_u64_pages_do_not_alias() {
    let server = Server::new(); let meta = server.meta("test"); configure(&meta, &["a"], &[vec!["a"]]);
    let a = row("old", "a", "a"); let alt = row("new", "a", "a");
    let first = page(u64::MAX); let second = page(u64::MAX - 1);
    publish(&meta, &first, &a); publish(&meta, &first, &alt); publish(&meta, &second, &a);
    let reader=omni_native_runtime::task::block_on(meta.acquire(&second,&a)).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&[(first.clone(), vec![a.clone()]), (second.clone(), vec![a.clone()])])).is_err());
    omni_native_runtime::task::block_on(meta.release(&reader)).unwrap();
    assert!(exists(&server, &meta, &first, &a)); assert!(exists(&server, &meta, &second, &a));
    publish(&meta, &second, &alt);
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(first.clone(), vec![a.clone()]), (second.clone(), vec![a.clone()])])).unwrap();
    assert!(!exists(&server, &meta, &first, &a)); assert!(!exists(&server, &meta, &second, &a));
}

#[test]
fn owned_descriptor_leases_block_withdrawal_and_double_release() {
    let server = Server::new(); let meta = server.meta("test"); configure(&meta, &["a"], &[vec!["a"]]);
    let a = row("old", "a", "a"); let b = row("new", "a", "a");
    publish(&meta, &page(1), &a); publish(&meta, &page(1), &b);
    let first = omni_native_runtime::task::block_on(meta.acquire(&page(1), &a)).unwrap(); let second = omni_native_runtime::task::block_on(meta.acquire(&page(1), &a)).unwrap();
    let removal = vec![(page(1), vec![a.clone()])];
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&removal)).is_err());
    omni_native_runtime::task::block_on(meta.release(&first)).unwrap(); assert!(omni_native_runtime::task::block_on(meta.release(&first)).is_err());
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&removal)).is_err());
    omni_native_runtime::task::block_on(meta.release(&second)).unwrap(); omni_native_runtime::task::block_on(meta.withdraw_batch(&removal)).unwrap();
}

#[test]
fn eviction_does_not_depend_on_an_alternative_providers_heartbeat() {
    let server = Server::new(); let meta = server.meta("test"); configure(&meta, &["a"], &[vec!["a"]]);
    let a = row("old", "a", "a"); let b = row("new", "a", "a");
    publish(&meta, &page(1), &a); publish(&meta, &page(1), &b);
    let live = &meta.resource_keys(&page(1)).unwrap()[1];
    for value in [r#"{"epoch":"1","expires":0}"#, r#"{"epoch":"2","expires":9000000000000000}"#, "broken-json"] {
        let _: i64 = redis::cmd("HSET").arg(live).arg("new").arg(value).query(&mut server.raw()).unwrap();
        omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![a.clone()])])).unwrap();
        assert!(!exists(&server, &meta, &page(1), &a));
        publish(&meta,&page(1),&a);
    }
    let _: i64 = redis::cmd("HDEL").arg(live).arg("new").query(&mut server.raw()).unwrap();
    omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![a])])).unwrap();
}

#[test]
fn corrupt_config_descriptor_and_generation_fail_closed() {
    let server = Server::new(); let meta = server.meta("test"); configure(&meta, &["a"], &[vec!["a"]]);
    let a = row("old", "a", "a"); let b = row("new", "a", "a");
    publish(&meta, &page(1), &a); publish(&meta, &page(1), &b);
    let mut wrong = a.clone(); wrong.generation = "18446744073709551615".into();
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![wrong])])).is_err());
    let keys = meta.page_keys(&page(1)).unwrap();
    let _: i64 = redis::cmd("HSET").arg(&keys[2]).arg(&*b.id).arg("{}").query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![a.clone()])])).is_err());
    assert!(exists(&server, &meta, &page(1), &a));
    let _: i64 = redis::cmd("DEL").arg(&keys[0]).query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![a.clone()])])).is_err());
    assert!(exists(&server, &meta, &page(1), &a));
}

#[test]
fn concurrent_remote_evictions_can_remove_all_unleased_replicas() {
    let server = Server::new(); let meta = server.meta("test"); configure(&meta, &["a"], &[vec!["a"]]);
    let a = row("old", "a", "a"); let b = row("new", "a", "a");
    publish(&meta, &page(1), &a); publish(&meta, &page(1), &b);
    let barrier = Arc::new(Barrier::new(2));
    let joins: Vec<_> = [a.clone(), b.clone()].into_iter().map(|r| {
        let meta = meta.clone(); let barrier = barrier.clone();
        thread::spawn(move || { barrier.wait(); omni_native_runtime::task::block_on(meta.withdraw_batch(&[(page(1), vec![r])])).is_ok() })
    }).collect();
    assert_eq!(joins.into_iter().map(|j| usize::from(j.join().unwrap())).sum::<usize>(), 2);
    assert!(!exists(&server, &meta, &page(1), &a));
    assert!(!exists(&server, &meta, &page(1), &b));
}

#[test]
fn missing_malformed_or_expiring_reader_ledger_is_not_treated_as_unlocked() {
    let server = Server::new(); let meta = server.meta("test"); configure(&meta, &["a"], &[vec!["a"]]);
    let a = row("old", "a", "a"); let b = row("new", "a", "a");
    publish(&meta, &page(1), &a); publish(&meta, &page(1), &b);
    // Non-staged publish keeps the lease ledger lazy until first lease; materialize it before
    // exercising expiring/malformed/missing ledger checks.
    let seed = omni_native_runtime::task::block_on(meta.acquire(&page(1), &a)).unwrap();
    omni_native_runtime::task::block_on(meta.release(&seed)).unwrap();
    let keys = meta.page_keys(&page(1)).unwrap();
    let removal = vec![(page(1), vec![a.clone()])];
    let _: i64 = redis::cmd("PEXPIRE").arg(&keys[3]).arg(60000).query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&removal)).is_err());
    let _: i64 = redis::cmd("PERSIST").arg(&keys[3]).query(&mut server.raw()).unwrap();
    let _: i64 = redis::cmd("HSET").arg(&keys[3]).arg("bad-lock").arg(-1).query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&removal)).is_err());
    let _: i64 = redis::cmd("DEL").arg(&keys[3]).query(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.withdraw_batch(&removal)).is_err());
    assert!(omni_native_runtime::task::block_on(meta.acquire(&page(1), &a)).is_err());
    assert!(omni_native_runtime::task::block_on(meta.publish_ready(&page(1), &a)).is_err());
    assert!(exists(&server, &meta, &page(1), &a));
}

#[test]
fn physical_host_ssd_eviction_requires_redis_authorization() {
    let mut server = Server::new(); let meta = server.meta("test"); configure(&meta, &["a"], &[vec!["a"]]);
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1), "local", 1, 60_000)).unwrap();
    let host = key("local", "host", "a"); let mut disk = key("local", "disk", "a");
    disk.location.storage = StorageMedium::File { volume: "ssd".into() };
    let transport = Arc::new(LocalTransport::default()); let files = tempfile::tempdir().unwrap();
    transport.register_location(host.location.clone(), 4, 8).unwrap();
    transport.register_file_location(disk.location.clone(), &files.path().join("pool.bin"), 4, 8, FileDurability::SyncData).unwrap();
    let store = ReplicaStore::with_metadata(transport, Some(meta.clone()));
    let a = omni_native_runtime::task::block_on(store.initialize(&page(1), &host, &[9; 8])).unwrap();
    let published = PublishedReplica::from_allocation(&host, a.allocation()).unwrap(); drop(a);
    drop(omni_native_runtime::task::block_on(store.copy(&page(1), &host, &disk)).unwrap());
    let lease = omni_native_runtime::task::block_on(meta.acquire(&page(1), &published)).unwrap();
    assert!(omni_native_runtime::task::block_on(store.evict(&page(1), &host)).is_err());
    omni_native_runtime::task::block_on(meta.release(&lease)).unwrap(); omni_native_runtime::task::block_on(store.evict(&page(1), &host)).unwrap();
    assert_eq!(store.acquire(&page(1), &disk).unwrap().read().unwrap(), vec![9; 8]);
    drop(omni_native_runtime::task::block_on(store.copy(&page(1), &disk, &host)).unwrap());
    server.stop();
    assert!(omni_native_runtime::task::block_on(store.evict(&page(1), &host)).is_err());
    assert_eq!(store.acquire(&page(1), &host).unwrap().read().unwrap(), vec![9; 8]);
    assert!(omni_native_runtime::task::block_on(store.initialize(&page(2), &host, &[2; 8])).is_err());
    assert_eq!(store.snapshot(&page(2)).unwrap()[0].phase, ReplicaPhase::Quarantined);
}

#[test]
fn tp_replica_publication_group_preflights_all_rows_before_any_ready() {
    use omni_flow_data_flow_v2::global_param::metadata::{Publication,ReplicaMetadata};
    let server=Server::new();let meta=server.meta("tp-publication-group");
    configure(&meta,&["left","right"],&[vec!["left","right"]]);
    let transport=LocalTransport::for_endpoint("live",1).unwrap();let late_transport=LocalTransport::for_endpoint("late",1).unwrap();
    let left=key("live","a","left");let right=key("late","b","right");
    transport.register_location(left.location.clone(),1,8).unwrap();late_transport.register_location(right.location.clone(),1,8).unwrap();
    let a=transport.allocate_replica(&left.location,8).unwrap();let b=late_transport.allocate_replica(&right.location,8).unwrap();
    let rows=vec![(page(1),left.clone(),a.clone()),(page(1),right.clone(),b.clone())];
    let value_a=PublishedReplica::from_allocation(&left,&a).unwrap();let value_b=PublishedReplica::from_allocation(&right,&b).unwrap();
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1),"live",1,60000)).unwrap();
    let result=omni_native_runtime::task::block_on(meta.publish_requests(&[Publication {pages:rows.clone()}])).unwrap();
    assert!(result[0].is_err());assert!(!exists(&server,&meta,&page(1),&value_a));assert!(!exists(&server,&meta,&page(1),&value_b));
    omni_native_runtime::task::block_on(meta.heartbeat(&page(1),"late",1,60000)).unwrap();
    let result=omni_native_runtime::task::block_on(meta.publish_requests(&[Publication {pages:rows}])).unwrap();assert!(result[0].is_ok());
    assert_eq!(omni_native_runtime::task::block_on(meta.query_ready_batch(&[page(1)])).unwrap()[0].len(),2);
    let duplicate=(page(2),left,a.clone());let result=omni_native_runtime::task::block_on(meta.publish_requests(&[Publication {pages:vec![duplicate.clone(),duplicate]}])).unwrap();
    assert!(result[0].is_err());assert!(!exists(&server,&meta,&page(2),&value_a));
    transport.free_replica(&a).unwrap();late_transport.free_replica(&b).unwrap();
}

#[test]
fn transaction_configuration_cache_revalidates_changed_bytes_and_missing_keys() {
    let server=Server::new();
    let source=format!("{}\n{}",include_str!("../src/global_param/metadata/descriptor_codec.lua"),include_str!("../src/global_param/metadata/strict.lua"))
        .replace("local configuration_cache = nil","local configuration_cache = validated_configurations");
    let script=format!("local validated_configurations = {{}}\nlocal function strict(KEYS,ARGV)\n{source}\nend\n{}",r#"
        redis.call('SET',KEYS[1],ARGV[1])
        strict(KEYS,{'query','{}'})
        strict(KEYS,{'query','{}'})
        local count=0; for _ in pairs(validated_configurations) do count=count+1 end
        if count~=1 then error('identical bytes not reused') end
        redis.call('SET',KEYS[1],ARGV[2])
        strict(KEYS,{'query','{}'})
        count=0; for _ in pairs(validated_configurations) do count=count+1 end
        if count~=2 then error('changed bytes not revalidated') end
        redis.call('SET',KEYS[1],'{}')
        if pcall(strict,KEYS,{'query','{}'}) then error('corrupt configuration accepted') end
        redis.call('DEL',KEYS[1])
        if pcall(strict,KEYS,{'query','{}'}) then error('missing configuration accepted') end
        return count
    "#);
    let mut raw=server.raw();
    for _ in 0..2 {
        let count:i64=redis::cmd("EVAL").arg(&script).arg(4).arg(&["cfg","live","page","locks"])
            .arg(r#"{"layouts":["a"],"groups":[["a"]]}"#)
            .arg(r#"{"layouts":["b"],"groups":[["b"]]}"#)
            .query(&mut raw).unwrap();
        assert_eq!(count,2);
    }
}

#[test]
fn shared_ledger_validation_does_not_skip_token_or_descriptor_checks() {
    let server=Server::new();let meta=server.meta("preflight-ledger");
    configure(&meta,&["whole"],&[vec!["whole"]]);
    let replica=row("local","pool","whole");publish(&meta,&page(1),&replica);
    let source=format!("{}\n{}",include_str!("../src/global_param/metadata/descriptor_codec.lua"),include_str!("../src/global_param/metadata/strict.lua"))
        .replace("local reader_preflight_ledgers = nil","local reader_preflight_ledgers = read_only_ledgers");
    let script=format!("local function strict(KEYS,ARGV,read_only_ledgers)\n{source}\nend\n{}",r#"
        local checked={}
        strict(KEYS,{'acquire',ARGV[1]},checked)
        if pcall(strict,KEYS,{'release',ARGV[1]},checked) then error('unknown token accepted') end
        local changed=cjson.decode(ARGV[1]);changed.pages[1][1].row.generation='2'
        if pcall(strict,KEYS,{'acquire',cjson.encode(changed)},checked) then error('stale descriptor accepted') end
        strict(KEYS,{'acquire',ARGV[1]},checked)
        local count=0;for _ in pairs(checked) do count=count+1 end
        return count
    "#);
    let input=serde_json::json!({"pages":[[{"row":replica,"token":"0123456789abcdef0123456789abcdef"}]],"validate_only":true});
    let count:i64=redis::cmd("EVAL").arg(script).arg(4).arg(meta.page_keys(&page(1)).unwrap())
        .arg(input.to_string()).query(&mut server.raw()).unwrap();
    assert_eq!(count,1);
    assert_eq!(reader_count(&server,&meta,&page(1)),0,"preflight must not acquire a reader");
}

#[test]
fn reader_descriptor_equality_rejects_missing_extra_and_changed_fields_atomically() {
    let server = Server::new(); let meta = server.meta("descriptor-equality");
    configure(&meta, &["whole"], &[vec!["whole"]]);
    let value = row("provider", "host", "whole");
    for id in 1..=2 { publish(&meta, &page(id), &value); }
    let batch = [(page(1), value.clone()), (page(2), value.clone())];
    let valid:serde_json::Value = serde_json::from_str(&value.encode_stored().unwrap()).unwrap();
    let keys = meta.page_keys(&page(2)).unwrap();
    let mut corruptions = vec![serde_json::json!({}), serde_json::json!([]), serde_json::Value::Null];
    let valid_len = valid.as_array().unwrap().len();
    for field in 0..valid_len {
        let mut missing = valid.clone(); missing.as_array_mut().unwrap().remove(field);
        corruptions.push(missing);
        let mut changed = valid.clone(); changed[field] = serde_json::Value::Null;
        corruptions.push(changed);
    }
    let mut extra = valid.clone(); extra.as_array_mut().unwrap().push(serde_json::json!(true)); corruptions.push(extra);
    for corrupt in corruptions {
        let lease = omni_native_runtime::task::block_on(meta.acquire_batch(&batch)).unwrap();
        redis::cmd("HSET").arg(&keys[2]).arg(&*value.id).arg(corrupt.to_string())
            .query::<()>(&mut server.raw()).unwrap();
        assert!(omni_native_runtime::task::block_on(meta.acquire_batch(&batch)).is_err(), "accepted acquire: {corrupt}");
        assert!(omni_native_runtime::task::block_on(meta.release(&lease)).is_err(), "accepted release: {corrupt}");
        for id in 1..=2 { assert_eq!(reader_count(&server, &meta, &page(id)), 1); }
        redis::cmd("HSET").arg(&keys[2]).arg(&*value.id).arg(valid.to_string())
            .query::<()>(&mut server.raw()).unwrap();
        omni_native_runtime::task::block_on(meta.release(&lease)).unwrap();
        for id in 1..=2 { assert_eq!(reader_count(&server, &meta, &page(id)), 0); }
    }
    // A valid newer-generation replacement rejects acquire as stale, while
    // release may still retire the original reader's own token cleanly.
    let gen_idx = if valid_len == 7 { 3 } else { 0 };
    let mut stale = valid.clone(); stale[gen_idx] = serde_json::json!("2");
    let lease = omni_native_runtime::task::block_on(meta.acquire_batch(&batch)).unwrap();
    redis::cmd("HSET").arg(&keys[2]).arg(&*value.id).arg(stale.to_string())
        .query::<()>(&mut server.raw()).unwrap();
    assert!(omni_native_runtime::task::block_on(meta.acquire_batch(&batch)).is_err(), "accepted stale acquire: {stale}");
    omni_native_runtime::task::block_on(meta.release(&lease)).unwrap();
    for id in 1..=2 { assert_eq!(reader_count(&server, &meta, &page(id)), 0); }
}

#[test]
fn repeated_replica_id_does_not_cache_descriptor_state_or_accept_invalid_spelling() {
    let server=Server::new(); let meta=server.meta("replica-id-spelling");
    configure(&meta,&["whole"],&[vec!["whole"]]);
    let value=row("provider","host","whole");
    for id in 1..=2 { publish(&meta,&page(id),&value); }
    let mut bad_rows=Vec::new();
    for id in [String::new(), "A".repeat(512), "z".repeat(512), "a".repeat(8193)] {
        let mut bad=value.clone(); bad.id=id.into(); bad_rows.push(bad);
    }
    let mut bad=value.clone(); bad.generation="2".into(); bad_rows.push(bad);
    let mut bad=value.clone(); bad.slot="999".into(); bad_rows.push(bad);
    let mut bad=value.clone(); bad.epoch="2".into(); bad_rows.push(bad);
    let mut bad=value.clone(); bad.provider="absent".into(); bad_rows.push(bad);
    for bad in bad_rows {
        // Page one validates and warms the ID spelling cache. Page two must
        // still validate every field and fail before page one gains a reader.
        assert!(omni_native_runtime::task::block_on(meta.acquire_batch(
            &[(page(1),value.clone()),(page(2),bad)])).is_err());
        for id in 1..=2 { assert_eq!(reader_count(&server,&meta,&page(id)),0); }
    }
    let lease=omni_native_runtime::task::block_on(meta.acquire_batch(
        &[(page(1),value.clone()),(page(2),value)])).unwrap();
    for id in 1..=2 { assert_eq!(reader_count(&server,&meta,&page(id)),1); }
    omni_native_runtime::task::block_on(meta.release(&lease)).unwrap();
    for id in 1..=2 { assert_eq!(reader_count(&server,&meta,&page(id)),0); }
}


#[test]
fn management_barrier_preserves_mm_service_when_compute_peers_disappear() {
    use omni_flow_data_flow_v2::{lifecycle::ManagementMember,global_param::metadata::redis::ManagementPhase};
    use omni_native_runtime::task::block_on;
    let server=Server::new();let meta=server.meta("management-barrier");
    let members=vec![
        ManagementMember {endpoint:"a".into(),epoch:u64::MAX-2,master_endpoint:"a".into()},
        ManagementMember {endpoint:"b".into(),epoch:u64::MAX-1,master_endpoint:"b".into()},
    ];
    let id="a".repeat(64);let proof="b".repeat(64);
    let layout_id=format!("{id}:{}:dp0","b".repeat(64));
    let descriptor=serde_json::json!({"layout_id":layout_id,"epoch":u64::MAX,"machines":[{"endpoint":"a","rank":0}]});
    let layouts=std::collections::BTreeMap::from([(layout_id.clone(),descriptor.to_string())]);
    block_on(meta.heartbeat_mm("a",members[0].epoch,60000)).unwrap();
    let ready=|i:usize|Some((members[i].endpoint.as_str(),members[i].epoch,proof.as_str()));
    let status=block_on(meta.management_barrier(&id,&members,&layouts,ready(0))).unwrap();
    assert_eq!(status.phase,ManagementPhase::Collecting);
    assert_eq!(status.registered_members,1);
    assert!(block_on(meta.management_layout(&layout_id)).is_err());
    // An absent, never-registered machine blocks startup, but is not offline.
    assert_eq!(block_on(meta.management_barrier(&id,&members,&layouts,None)).unwrap().phase,ManagementPhase::Collecting);
    assert_eq!(block_on(meta.management_barrier(&id,&members,&layouts,ready(0))).unwrap().registered_members,1);
    assert!(block_on(meta.management_barrier(&id,&members,&layouts,ready(1))).is_err());
    block_on(meta.heartbeat_mm("b",members[1].epoch,60000)).unwrap();
    let status=block_on(meta.management_barrier(&id,&members,&layouts,ready(1))).unwrap();
    assert_eq!(status.phase,ManagementPhase::Active);assert_eq!(status.registered_members,2);
    assert_eq!(block_on(meta.management_layout(&layout_id)).unwrap(),descriptor);
    let changed_layouts=std::collections::BTreeMap::from([(layout_id.clone(),serde_json::json!({"layout_id":layout_id,"epoch":1}).to_string())]);
    assert!(block_on(meta.management_barrier(&id,&members,&changed_layouts,ready(0))).is_err());
    assert_eq!(block_on(meta.management_layout(&layout_id)).unwrap(),descriptor);
    // Invalid operations and malformed registration cannot turn a live group offline.
    assert!(block_on(meta.management_barrier(&id,&members,&layouts,Some(("a",members[0].epoch,&"c".repeat(64))))).is_err());
    let mut changed=members.clone();changed[1].master_endpoint="a".into();
    assert!(block_on(meta.management_barrier(&id,&changed,&layouts,None)).is_err());
    assert_eq!(block_on(meta.management_barrier(&id,&members,&layouts,None)).unwrap().phase,ManagementPhase::Active);
    // A peer MM lease expiry does not turn this startup record into a
    // compute-health authority or disable surviving MM preload resources.
    block_on(meta.heartbeat_mm("b",members[1].epoch,1)).unwrap();
    thread::sleep(Duration::from_millis(5));
    let status=block_on(meta.management_barrier(&id,&members,&layouts,None)).unwrap();
    assert_eq!(status.phase,ManagementPhase::Active);
    block_on(meta.heartbeat_mm("b",members[1].epoch,60000)).unwrap();
    assert_eq!(block_on(meta.management_barrier(&id,&members,&layouts,ready(1))).unwrap().phase,ManagementPhase::Active);
}

#[test]
fn management_single_registration_is_atomic_in_local_and_redis() {
    use omni_flow_data_flow_v2::{lifecycle::ManagementMember,global_param::metadata::redis::ManagementPhase};
    use omni_native_runtime::task::block_on;
    let server=Server::new();
    for local in [true,false] {
        let meta=if local {Arc::new(RedisMetadata::new_local("startup-local").unwrap())}
            else {server.meta("startup-redis")};
        let id="d".repeat(64);let proof="e".repeat(64);
        let layout_id=format!("{id}:{}:dp0","f".repeat(64));
        let descriptor=serde_json::json!({"layout_id":layout_id,"machines":[{"endpoint":"a"}]});
        let layouts=std::collections::BTreeMap::from([(layout_id.clone(),descriptor.to_string())]);
        let members=vec![ManagementMember {endpoint:"a".into(),epoch:u64::MAX,master_endpoint:"a".into()}];
        assert!(block_on(meta.management_barrier(&id,&members,&layouts,None)).is_err());
        assert!(block_on(meta.management_layout(&layout_id)).is_err());
        // Failed registration must not leave a discoverable catalog.
        assert!(block_on(meta.management_barrier(&id,&members,&layouts,Some(("a",u64::MAX,&proof)))).is_err());
        block_on(meta.heartbeat_mm("a",u64::MAX,60000)).unwrap();
        assert!(block_on(meta.management_barrier(&id,&members,&layouts,Some(("a",u64::MAX,"bad")))).is_err());
        assert!(block_on(meta.management_barrier(&id,&members,&layouts,None)).is_err());
        for _ in 0..2 {
            let status=block_on(meta.management_barrier(&id,&members,&layouts,Some(("a",u64::MAX,&proof)))).unwrap();
            assert_eq!(status.phase,ManagementPhase::Active);
            assert_eq!((status.expected_members,status.registered_members),(1,1));
        }
        assert!(block_on(meta.management_barrier(&id,&members,&layouts,Some(("a",u64::MAX,&"f".repeat(64))))).is_err());
        assert_eq!(block_on(meta.management_layout(&layout_id)).unwrap(),descriptor);
        assert_eq!(block_on(meta.management_barrier(&id,&members,&layouts,None)).unwrap().phase,ManagementPhase::Active);
    }
}

fn rank_publication_rows(count:usize,prefix:&str)->Vec<(PageIdentity,ReplicaKey,Allocation)> {
    let backend=LocalTransport::for_endpoint("rank-provider",1).unwrap();
    (0..count).map(|rank| {
        let key=key("rank-provider",&format!("{prefix}-{rank}"),&format!("rank{rank}"));
        backend.register_location(key.location.clone(),1,8).unwrap();
        let allocation=backend.allocate_replica(&key.location,8).unwrap();
        (page(1),key,allocation)
    }).collect()
}

#[test]
fn same_page_rank_staging_and_revocation_are_atomic_in_local_and_redis() {
    use omni_flow_data_flow_v2::global_param::metadata::{ReplicaMetadata,Publication,StageWithdrawal};
    omni_native_runtime::task::block_on(async {
        let server=Server::new();
        for local in [true,false] {
            let metadata=if local {RedisMetadata::new_local("rank-stage-local").unwrap()}
                else {RedisMetadata::new(&server.url,"rank-stage-redis",2,Duration::from_secs(2)).unwrap()};
            metadata.enable_strict_for_testing();
            metadata.configure(&page(1),vec!["rank0".into(),"rank1".into()],vec![vec!["rank0".into(),"rank1".into()]]).await.unwrap();
            metadata.heartbeat(&page(1),"rank-provider",1,60_000).await.unwrap();
            let rows=rank_publication_rows(2,"staged");
            let a="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";let b="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";let c="cccccccccccccccccccccccccccccccc";
            let request=|rows:Vec<_>|Publication {pages:rows};
            metadata.publish_staged_requests(&[request(vec![rows[1].clone()])],a).await.unwrap().remove(0).unwrap();
            assert!(metadata.publish_staged_requests(&[request(rows.clone())],b).await.unwrap().remove(0).is_err());
            // A late owner conflict must not leave the first row staged by b.
            metadata.publish_staged_requests(&[request(vec![rows[0].clone()])],c).await.unwrap().remove(0).unwrap();
            assert!(metadata.withdraw_staged_batch(&rows,c).await.is_err());
            // A late revoke conflict must not remove/revoke the first row.
            metadata.publish_staged_requests(&[request(vec![rows[0].clone()])],c).await.unwrap().remove(0).unwrap();
            metadata.withdraw_staged_batch(&rows[..1],c).await.unwrap();
            metadata.withdraw_staged_batch(&rows[1..],a).await.unwrap();
            let rows=rank_publication_rows(2,"cohort");
            for _ in 0..2 {metadata.publish_staged_requests(&[request(rows.clone())],a).await.unwrap().remove(0).unwrap();}
            assert!(metadata.withdraw_staged_batch(&[rows[0].clone(),rows[0].clone()],a).await.is_err());
            let flags=metadata.withdraw_staged_batch(&rows,a).await.unwrap();
            assert!(flags.iter().all(|flag|matches!(flag,StageWithdrawal::Withdrawn)));
            assert!(metadata.publish_staged_requests(&[request(rows)],a).await.unwrap().remove(0).is_err());
            let rows=rank_publication_rows(2,"committed");
            metadata.publish_requests(&[request(rows.clone())]).await.unwrap().remove(0).unwrap();
            let expected=rows.iter().map(|(page,key,allocation)|(page.clone(),PublishedReplica::from_allocation(key,allocation).unwrap())).collect::<Vec<_>>();
            let reader=metadata.acquire_batch(&expected[1..]).await.unwrap();
            assert!(metadata.discard_failed_publication(&rows).await.is_err());
            assert_eq!(metadata.query_ready_batch(&[page(1)]).await.unwrap()[0].len(),2);
            metadata.release(&reader).await.unwrap();
            metadata.discard_failed_publication(&rows).await.unwrap();
            assert!(metadata.query_ready_batch(&[page(1)]).await.unwrap()[0].is_empty());
            if !local {
                let lock=metadata.page_keys(&page(1)).unwrap()[3].clone();
                for field in [format!("{}@{}",expected[0].1.id,a),format!("staging:{}",expected[0].1.id)] {
                    let value=if field.starts_with("staging:") {a}else{"held"};
                    redis::cmd("HSET").arg(&lock).arg(&field).arg(value).query::<()>(&mut server.raw()).unwrap();
                    assert!(metadata.query_ready_batch(&[page(1)]).await.is_err(),"real orphan ownership remains invalid");
                    redis::cmd("HDEL").arg(&lock).arg(&field).query::<()>(&mut server.raw()).unwrap();
                }
                assert!(metadata.query_ready_batch(&[page(1)]).await.unwrap()[0].is_empty());
                let floor=format!("revoked:{}:{}",expected[0].1.id,expected[0].1.slot);
                redis::cmd("HSET").arg(&lock).arg(&floor).arg("0").query::<()>(&mut server.raw()).unwrap();
                assert!(metadata.query_ready_batch(&[page(1)]).await.is_err(),"revocation floors are still validated");
                redis::cmd("HSET").arg(&lock).arg(&floor).arg(&expected[0].1.generation).query::<()>(&mut server.raw()).unwrap();
                assert!(metadata.query_ready_batch(&[page(1)]).await.unwrap()[0].is_empty());
            }
        }
    });
}

#[test]
#[ignore="isolated real Redis rank publication ABBA; no concurrent model run"]
fn benchmark_rank_publication_transaction_batching() {
    use omni_flow_data_flow_v2::global_param::metadata::{ReplicaMetadata,Publication};
    omni_native_runtime::task::block_on(async {
        let server=Server::new();let metadata=server.meta("rank-batching-bench");
        let layouts=(0..64).map(|rank|format!("rank{rank}")).collect::<Vec<_>>();
        metadata.configure(&page(1),layouts.clone(),vec![layouts]).await.unwrap();
        metadata.heartbeat(&page(1),"rank-provider",1,60_000).await.unwrap();
        let rows=rank_publication_rows(64,"bench");let nonce="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let separate=rows.iter().map(|row|Publication {pages:vec![row.clone()]}).collect::<Vec<_>>();
        let together=vec![Publication {pages:rows}];
        for requests in [&separate,&together] {for result in metadata.publish_staged_requests(requests,nonce).await.unwrap() {result.unwrap();}}
        for grouped in [false,true,true,false,false,true,true,false] {
            let requests=if grouped {&together}else{&separate};let start=std::time::Instant::now();
            for _ in 0..30 {for result in metadata.publish_staged_requests(requests,nonce).await.unwrap() {result.unwrap();}}
            eprintln!("rank-publication grouped={grouped} transactions={} mean_ms={:.6}",requests.len(),start.elapsed().as_secs_f64()*1000.0/30.0);
        }
    });
}

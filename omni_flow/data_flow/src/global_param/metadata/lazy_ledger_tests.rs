use super::*;
use super::super::{leases::LeaseGroup,session_publication::SessionEffects};
async fn setup(namespace:&str)->(fixture::Server,RedisMetadata,RedisMetadata,Vec<(PageIdentity,PublishedReplica)>) {
    let server=fixture::Server::new();
    let writer=RedisMetadata::new(&server.url,namespace,2,Duration::from_secs(2)).unwrap();
    writer.set_matching(MatchingConfig::default()).unwrap();
    let reader=RedisMetadata::new(&server.url,namespace,2,Duration::from_secs(2)).unwrap();
    reader.enable_strict_for_testing();
    let header=Arc::new(NativeDescriptorHeader {id:"ab".repeat(16).into(),provider:"local".into(),epoch:1,layout:"full".into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false},pool_group:0});
    let native=(0..2).map(|slot|(PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:slot},
        DirectoryDescriptor::Native(NativeDescriptor {header:header.clone(),generation:1,slot,bytes:8}))).collect::<Vec<_>>();
    writer.configure(&native[0].0,vec!["full".into()],vec![vec!["full".into()]]).await.unwrap();
    writer.heartbeat(&native[0].0,"local",1,60000).await.unwrap();
    writer.queue_directory_owned(native.clone(),true).await.unwrap();while writer.sync_directory_updates().await.unwrap() {}
    (server,writer,reader,native.into_iter().map(|(p,r)|(p,r.materialize())).collect())
}
fn marker(server:&fixture::Server,meta:&RedisMetadata,page:&PageIdentity)->String {
    redis::cmd("HGET").arg(&meta.page_keys(page).unwrap()[2]).arg("__ledger").query(&mut server.raw()).unwrap()
}
fn ledger(server:&fixture::Server,meta:&RedisMetadata,page:&PageIdentity)->BTreeMap<String,String> {
    redis::cmd("HGETALL").arg(&meta.page_keys(page).unwrap()[3]).query(&mut server.raw()).unwrap()
}
#[test]
fn first_exact_reader_materializes_once_and_missing_ledger_never_becomes_empty() {omni_native_runtime::task::block_on(async {
    let (server,writer,reader,rows)=setup("first-real-lease").await;
    for (p,_) in &rows {assert_eq!(marker(&server,&writer,p),"0");assert!(ledger(&server,&writer,p).is_empty());}
    assert_eq!(reader.query_ready_batch(&rows.iter().map(|(p,_)|p.clone()).collect::<Vec<_>>()).await.unwrap(),rows.iter().map(|(_,r)|vec![r.clone()]).collect::<Vec<_>>());
    let mut invalid=rows.clone();invalid[1].1.generation="2".into();
    assert!(reader.acquire_batch(&invalid).await.is_err());
    for (p,_) in &rows {assert_eq!(marker(&server,&writer,p),"0");assert!(ledger(&server,&writer,p).is_empty(),"no first-page mutation before full-batch validation");}
    let lease=reader.acquire_batch(&rows).await.unwrap();
    for (p,_) in &rows {assert_eq!(marker(&server,&writer,p),"1");assert_eq!(ledger(&server,&writer,p).len(),2);}
    let keys=writer.page_keys(&rows[0].0).unwrap();
    let dump:Vec<u8>=redis::cmd("DUMP").arg(&keys[3]).query(&mut server.raw()).unwrap();
    redis::cmd("DEL").arg(&keys[3]).query::<()>(&mut server.raw()).unwrap();
    assert!(reader.acquire(&rows[0].0,&rows[0].1).await.is_err());
    assert!(reader.query_ready_batch(&[rows[0].0.clone()]).await.is_err());
    assert!(reader.withdraw_batch(&[(rows[0].0.clone(),vec![rows[0].1.clone()])]).await.is_err());
    assert_eq!(marker(&server,&writer,&rows[0].0),"1");
    redis::cmd("RESTORE").arg(&keys[3]).arg(0).arg(dump).query::<()>(&mut server.raw()).unwrap();
    reader.release(&lease).await.unwrap();
    assert_eq!(ledger(&server,&writer,&rows[0].0),BTreeMap::from([("__schema".into(),"1".into())]));
    reader.withdraw_batch(&[(rows[0].0.clone(),vec![rows[0].1.clone()])]).await.unwrap();
    assert_eq!(redis::cmd("EXISTS").arg(&keys[2]).query::<usize>(&mut server.raw()).unwrap(),0,"empty page must not retain a marker-only ghost");
    assert_eq!(redis::cmd("EXISTS").arg(&keys[3]).query::<usize>(&mut server.raw()).unwrap(),0,"empty withdrawn page must prune schema-only lock key");
    writer.queue_directory(&[rows[0].clone()],true).await.unwrap();while writer.sync_directory_updates().await.unwrap() {}
    assert_eq!(marker(&server,&writer,&rows[0].0),"0","republishing after full prune returns cleanly to lazy ledger");
    // When a revocation floor or content lease exists on the lock ledger, withdrawing
    // the last descriptor must retain the ledger and republishing must preserve __ledger=1.
    writer.discard_failed_directory(&[rows[1].clone()]).await.unwrap();
    assert_eq!(redis::cmd("EXISTS").arg(&writer.page_keys(&rows[1].0).unwrap()[3]).query::<usize>(&mut server.raw()).unwrap(),1);
    let mut newer_row=rows[1].clone();newer_row.1.generation="2".into();
    writer.queue_directory(&[newer_row],true).await.unwrap();while writer.sync_directory_updates().await.unwrap() {}
    assert_eq!(marker(&server,&writer,&rows[1].0),"1","republishing with an existing revocation floor must preserve materialized ledger proof");
});}
#[test]
fn joint_content_and_reader_groups_share_only_monotone_initialization_proof() {omni_native_runtime::task::block_on(async {
    let (server,writer,reader,rows)=setup("joint-real-lease").await;let (p,row)=&rows[0];
    let group=|token:&str|LeaseGroup {keys:reader.page_keys(p).unwrap(),pages:vec![vec![json!({"row":row,"token":token})]]};
    let a=group(&"b".repeat(32));let b=group(&"c".repeat(32));
    let retained=reader.content_groups(&[p.clone()],&"a".repeat(32)).unwrap();
    reader.session_command("joint-ledger","commit",None,Some("{}"),SessionEffects {acquire:&[a.clone(),b.clone()],retain:&retained,..Default::default()}).await.unwrap();
    let held=ledger(&server,&reader,p);assert_eq!(held.len(),4);assert_eq!(held["__schema"],"1");assert_eq!(marker(&server,&reader,p),"1");
    for token in ["b".repeat(32),"c".repeat(32)] {assert_eq!(held[&format!("{}@{token}",row.id)],"held");}
    assert_eq!(held[&format!("content:{}","a".repeat(32))],"held");
    reader.session_command("joint-ledger","close",Some("{}"),Some("{\"closed\":true}"),SessionEffects {release:&[a,b],release_content:&retained,..Default::default()}).await.unwrap();
    assert_eq!(ledger(&server,&reader,p),BTreeMap::from([("__schema".into(),"1".into())]));
    assert_eq!(marker(&server,&reader,&rows[1].0),"0","unrelated cold page stays unmaterialized");
    writer.discard_failed_directory(&[rows[0].clone()]).await.unwrap();
    writer.queue_directory(&[rows[0].clone()],true).await.unwrap();while writer.sync_directory_updates().await.unwrap() {}
    assert!(writer.query_directory_uncached(&[p.clone()]).await.unwrap()[0].is_empty(),"discard floor must reject the late publication");
});}
#[test]
fn cold_marker_rejects_injected_ledger_and_corrupt_or_missing_marker() {omni_native_runtime::task::block_on(async {
    let (server,writer,reader,rows)=setup("invalid-real-lease").await;let (p,row)=&rows[0];let keys=writer.page_keys(p).unwrap();
    redis::cmd("HSET").arg(&keys[3]).arg("__schema").arg("1").query::<()>(&mut server.raw()).unwrap();
    assert!(reader.acquire(p,row).await.is_err());assert!(reader.query_ready_batch(&[p.clone()]).await.is_err());
    redis::cmd("DEL").arg(&keys[3]).query::<()>(&mut server.raw()).unwrap();
    for value in ["2","","invalid"] {
        redis::cmd("HSET").arg(&keys[2]).arg("__ledger").arg(value).query::<()>(&mut server.raw()).unwrap();
        assert!(reader.acquire(p,row).await.is_err());assert!(writer.query_directory_uncached(&[p.clone()]).await.is_err());
    }
    redis::cmd("HDEL").arg(&keys[2]).arg("__ledger").query::<()>(&mut server.raw()).unwrap();
    assert!(reader.acquire(p,row).await.is_err());assert!(writer.query_directory_uncached(&[p.clone()]).await.is_err());
    assert!(ledger(&server,&reader,p).is_empty());
});}

#[test]
fn dead_cold_provider_cleanup_removes_rows_without_creating_empty_ledgers() {omni_native_runtime::task::block_on(async {
    let (server,writer,reader,rows)=setup("cold-provider-cleanup").await;
    redis::cmd("HSET").arg(&writer.resource_keys(&rows[0].0).unwrap()[1]).arg("local")
        .arg(json!({"epoch":"1","expires":0,"retired":true}).to_string()).query::<()>(&mut server.raw()).unwrap();
    let result=reader.cleanup_dead_batch(&rows.iter().map(|(p,_)|p.clone()).collect::<Vec<_>>(),1).await.unwrap();
    assert_eq!(result.removed,2);assert_eq!(result.readers,0);
    for (p,_) in &rows {
        assert_eq!(redis::cmd("EXISTS").arg(&writer.page_keys(p).unwrap()[2..]).query::<usize>(&mut server.raw()).unwrap(),0);
    }
});}

#[test]
fn reserved_marker_is_never_a_replica_in_reader_staging_or_revocation_fields() {omni_native_runtime::task::block_on(async {
    let (server,writer,reader,rows)=setup("reserved-ledger-identity").await;let (page,_)=&rows[0];
    let lease=reader.acquire_batch(&rows[..1]).await.unwrap();reader.release(&lease).await.unwrap();
    let keys=writer.page_keys(page).unwrap();
    for (field,value) in [("revoked:__ledger:0".to_string(),"1".to_string()),
        ("staging:__ledger".to_string(),"a".repeat(32)),(format!("__ledger@{}","b".repeat(32)),"held".to_string())] {
        redis::cmd("HSET").arg(&keys[3]).arg(&field).arg(value).query::<()>(&mut server.raw()).unwrap();
        assert!(reader.query_ready_batch(&[page.clone()]).await.is_err());
        assert!(reader.acquire_batch(&rows[..1]).await.is_err());
        redis::cmd("HDEL").arg(&keys[3]).arg(field).query::<()>(&mut server.raw()).unwrap();
        assert_eq!(reader.query_ready_batch(&[page.clone()]).await.unwrap()[0],vec![rows[0].1.clone()]);
    }
});}

#[test]
fn strict_publish_keeps_ledger_lazy_until_first_lease_or_staging() {omni_native_runtime::task::block_on(async {
    let server=fixture::Server::new();
    let strict=RedisMetadata::new(&server.url,"strict-lazy-publish",2,Duration::from_secs(2)).unwrap();
    strict.enable_strict_for_testing();
    let page=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"k".into(),page_id:42};
    let row=PublishedReplica {id:"ab".repeat(16).into(),provider:"local".into(),epoch:"1".into(),layout:"full".into(),generation:"1".into(),slot:"42".into(),bytes:"8".into(),state:"ready".into()};
    strict.configure(&page,vec!["full".into()],vec![vec!["full".into()]]).await.unwrap();
    strict.heartbeat(&page,"local",1,60000).await.unwrap();
    strict.publish_ready(&page,&row).await.unwrap();
    assert_eq!(marker(&server,&strict,&page),"0","strict non-staged publish must keep ledger lazy");
    assert!(ledger(&server,&strict,&page).is_empty(),"strict non-staged publish must not create empty :locks: hash");
    let lease=strict.acquire(&page,&row).await.unwrap();
    assert_eq!(marker(&server,&strict,&page),"1","first lease materializes ledger");
    assert_eq!(ledger(&server,&strict,&page).len(),2);
    strict.release(&lease).await.unwrap();
    strict.withdraw_batch(&[(page.clone(),vec![row.clone()])]).await.unwrap();
    let keys=strict.page_keys(&page).unwrap();
    assert_eq!(redis::cmd("EXISTS").arg(&keys[2]).query::<usize>(&mut server.raw()).unwrap(),0);
    assert_eq!(redis::cmd("EXISTS").arg(&keys[3]).query::<usize>(&mut server.raw()).unwrap(),0);
    // A racing acquire after full withdrawal and lock-key pruning must report
    // `required descriptor absent` cleanly (never `missing/corrupt descriptor
    // lease ledger`), and reconcile_release on an already-released withdrawn
    // page must recognize `already_released`.
    let acquire_err=match strict.acquire(&page,&row).await {
        Err(err)=>err.to_string(),
        Ok(_)=>panic!("expected acquire after full withdrawal and prune to fail")};
    assert!(acquire_err.contains("required descriptor absent"),"unexpected acquire error after prune: {acquire_err}");
    assert!(strict.reconcile_release(&lease).await.is_ok());
});}

#[test]
fn compact_header_protocol_validates_strictly_and_matches_legacy_semantics() {omni_native_runtime::task::block_on(async {
    use crate::transport::Transport;
    let server=fixture::Server::new();
    let strict=RedisMetadata::new(&server.url,"compact-strict-headers",2,Duration::from_secs(2)).unwrap();
    strict.enable_strict_for_testing();
    let page0=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"layer_0".into(),page_id:10};
    let page1=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"layer_1".into(),page_id:10};
    let key=ReplicaKey {
        location:crate::memory::Location {
            endpoint:"local".into(),
            epoch:1,
            pool:"gpu0".into(),
            storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}},
        layout:"full".into()};
    let transport=crate::global_param::local_transport::LocalTransport::default();
    transport.register_location(key.location.clone(),4,4096).unwrap();
    let allocs=transport.allocate_replicas(&key.location,4096,2).unwrap();
    strict.configure(&page0,vec!["full".into()],vec![vec!["full".into()]]).await.unwrap();
    strict.heartbeat(&page0,"local",1,60000).await.unwrap();

    // Exercise compact native publication, query, compact acquire/release, and compact native withdrawal.
    let batch=vec![
        (page0.clone(),key.clone(),allocs[0].clone()),
        (page1.clone(),key.clone(),allocs[1].clone()),
    ];
    let views=vec![crate::global_param::metadata::PublicationView {
        pages:vec![&batch[0],&batch[1]]}];
    let outcomes=crate::global_param::metadata::ReplicaMetadata::publish_views(&strict,&views).await.unwrap();
    assert_eq!(outcomes.len(),1);
    outcomes.into_iter().next().unwrap().unwrap();
    let queried=strict.query_ready_batch(&[page0.clone(),page1.clone()]).await.unwrap();
    assert_eq!(queried.len(),2);
    let row0=queried[0][0].clone();
    let row1=queried[1][0].clone();
    assert_eq!(row0,PublishedReplica::from_allocation(&key,&allocs[0]).unwrap());
    assert_eq!(row1,PublishedReplica::from_allocation(&key,&allocs[1]).unwrap());
    assert!(Arc::ptr_eq(&row0.id,&row1.id),"query decode cache shares identical replica IDs");

    let lease=strict.acquire_batch(&[(page0.clone(),row0.clone()),(page1.clone(),row1.clone())]).await.unwrap();
    strict.release(&lease).await.unwrap();

    // Reject malformed compact headers / row tuples atomically without mutation.
    let keys=strict.page_keys(&page0).unwrap();
    let valid_hdr=json!([row0.id.as_ref(),row0.provider,row0.epoch,row0.layout,row0.state]);
    let malformed_payloads=[
        // Out-of-bounds header index
        json!({"headers":[valid_hdr],"rows":[[2,"1","0","4096"]]}),
        // Wrong header tuple arity
        json!({"headers":[[row0.id.as_ref(),row0.provider,row0.epoch,row0.layout]],"rows":[[1,"1","0","4096"]]}),
        // Invalid state inside header
        json!({"headers":[[row0.id.as_ref(),row0.provider,row0.epoch,row0.layout,"writing"]],"rows":[[1,"1","0","4096"]]}),
        // Reserved __ledger id inside header
        json!({"headers":[["__ledger",row0.provider,row0.epoch,row0.layout,"ready"]],"rows":[[1,"1","0","4096"]]}),
        // Wrong row tuple arity (extra element)
        json!({"headers":[valid_hdr],"rows":[[1,"1","0","4096","extra"]]}),
        // Non-array headers object
        json!({"headers":{"bad":valid_hdr},"rows":[[1,"1","0","4096"]]}),
        // Zero generation
        json!({"headers":[valid_hdr],"rows":[[1,"0","0","4096"]]}),
    ];
    for payload in malformed_payloads {
        assert!(strict.run("publish",&keys,payload).await.is_err());
    }
    // Reject malformed batch-token acquire payloads cleanly.
    let bad_lease_payloads=[
        json!({"headers":[valid_hdr],"token":"not-hex32","pages":[[[1,"1","0","4096"]]]}),
        json!({"headers":[valid_hdr],"token":"a".repeat(32),"pages":[[[2,"1","0","4096"]]]}),
        json!({"headers":[valid_hdr],"token":"a".repeat(32),"pages":[[[1,"0","0","4096"]]]}),
    ];
    for payload in bad_lease_payloads {
        assert!(strict.run("acquire",&keys,payload).await.is_err());
    }

    // Compact native withdrawal clears both pages and prunes empty lock keys cleanly.
    crate::global_param::metadata::ReplicaMetadata::withdraw_batch(&strict,&batch).await.unwrap();
    let after=strict.query_ready_batch(&[page0.clone(),page1.clone()]).await.unwrap();
    assert!(after[0].is_empty() && after[1].is_empty());
    assert_eq!(redis::cmd("EXISTS").arg(&keys[2]).query::<usize>(&mut server.raw()).unwrap(),0);
    assert_eq!(redis::cmd("EXISTS").arg(&keys[3]).query::<usize>(&mut server.raw()).unwrap(),0);

    // 256-page single-EVAL query matches every published row and rejects >256 pages.
    let wide_pages:Vec<_>=(0..256u64).map(|i|PageIdentity {
        parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"layer_0".into(),page_id:5000+i}).collect();
    let wide_key=ReplicaKey {
        location:crate::memory::Location {endpoint:"local".into(),epoch:1,pool:"p0-wide".into(),storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}},
        layout:"full".into()};
    transport.register_location(wide_key.location.clone(),128,4096).unwrap();
    let wide_allocs=transport.allocate_replicas(&wide_key.location,4096,128).unwrap();
    let wide_batch:Vec<_>=wide_pages[..128].iter().zip(&wide_allocs).map(|(p,a)|(p.clone(),wide_key.clone(),a.clone())).collect();
    crate::global_param::metadata::ReplicaMetadata::publish_batch(&strict,&wide_batch).await.unwrap();
    let mut raw_conn=server.raw();
    redis::cmd("CONFIG").arg("RESETSTAT").query::<()>(&mut raw_conn).unwrap();
    let wide_queried=strict.query_ready_batch(&wide_pages).await.unwrap();
    let stats:String=redis::cmd("INFO").arg("commandstats").query(&mut raw_conn).unwrap();
    let eval_line=stats.lines().find(|l|l.starts_with("cmdstat_evalsha:")).unwrap_or("");
    assert!(eval_line.contains("calls=1,"),"256-page query must execute in 1 EVALSHA, got: {eval_line}");
    assert_eq!(wide_queried.len(),256);
    for (idx,rows) in wide_queried.iter().enumerate() {
        if idx<128 {assert_eq!(rows.len(),1);} else {assert!(rows.is_empty());}
    }
    let mut oversized_keys=strict.resource_keys(&wide_pages[0]).unwrap();
    for i in 0..257u64 {
        let p=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"layer_0".into(),page_id:6000+i};
        oversized_keys.extend_from_slice(&strict.page_keys(&p).unwrap()[2..]);
    }
    assert!(strict.run("query",&oversized_keys,json!({})).await.is_err());
    crate::global_param::metadata::ReplicaMetadata::withdraw_batch(&strict,&wide_batch).await.unwrap();

    // Special-character provider requiring JSON escaping must still round-trip byte-correctly.
    let special_provider="host-\"quoted\"\\path";
    strict.heartbeat(&page0,special_provider,1,60000).await.unwrap();
    let special_row=PublishedReplica {
        id:"sp123456".into(),
        provider:special_provider.into(),
        epoch:"1".into(),
        layout:"full".into(),
        generation:"1".into(),
        slot:"0".into(),
        bytes:"4096".into(),
        state:"ready".into()};
    strict.publish_ready(&page0,&special_row).await.unwrap();
    let special_queried=strict.query_ready_batch(&[page0.clone()]).await.unwrap();
    assert_eq!(special_queried[0],vec![special_row.clone()]);
    let special_lease=strict.acquire(&page0,&special_row).await.unwrap();
    strict.release(&special_lease).await.unwrap();
    strict.withdraw_batch(&[(page0.clone(),vec![special_row])]).await.unwrap();

    // Negative validation cases for the fast stored-row parser: malformed
    // stored rows with invalid JSON, zero gen/bytes, u32 overflow slot,
    // non-ready state, leading zeros, extra array elements, or unknown layout
    // must still be rejected on query and withdraw.
    let mut raw_conn=server.raw();
    let bad_page=PageIdentity {parameter:"p".into(),revision:"r".into(),schema:"s".into(),component:"layer_0".into(),page_id:9999};
    let bad_keys=strict.page_keys(&bad_page).unwrap();
    let bad_payloads=[
        "[\"host\"broken\",\"1\",\"full\",\"1\",\"4096\",\"ready\",\"0\"]",
        "[\"host\",\"1\",\"full\",\"0\",\"4096\",\"ready\",\"0\"]",
        "[\"host\",\"1\",\"full\",\"1\",\"0\",\"ready\",\"0\"]",
        "[\"host\",\"1\",\"full\",\"1\",\"4096\",\"ready\",\"4294967296\"]",
        "[\"host\",\"1\",\"full\",\"1\",\"4096\",\"staged\",\"0\"]",
        "[\"host\",\"01\",\"full\",\"1\",\"4096\",\"ready\",\"0\"]",
        "[\"host\",\"1\",\"full\",\"1\",\"4096\",\"ready\",\"0\",\"extra\"]",
        "[\"host\",\"1\",\"unknown_layout\",\"1\",\"4096\",\"ready\",\"0\"]",
        "[\"\",\"1\",\"full\",\"1\",\"4096\",\"ready\",\"0\"]",
        "[\"host\",\"18446744073709551616\",\"full\",\"1\",\"4096\",\"ready\",\"0\"]",
    ];
    for (idx, bad) in bad_payloads.iter().enumerate() {
        redis::cmd("DEL").arg(&bad_keys[2]).arg(&bad_keys[3]).query::<()>(&mut raw_conn).unwrap();
        redis::cmd("HSET").arg(&bad_keys[2]).arg("__ledger").arg("0").arg("rbad01").arg(*bad).query::<()>(&mut raw_conn).unwrap();
        assert!(strict.query_ready_batch(&[bad_page.clone()]).await.is_err(), "query must reject malformed stored payload #{idx}: {bad}");
        let dummy_row=PublishedReplica {
            id:"other01".into(),provider:"host".into(),epoch:"1".into(),layout:"full".into(),
            generation:"1".into(),slot:"0".into(),bytes:"4096".into(),state:"ready".into()};
        assert!(strict.withdraw_batch(&[(bad_page.clone(),vec![dummy_row])]).await.is_err(), "withdraw must reject malformed stored payload #{idx}: {bad}");
    }
    redis::cmd("DEL").arg(&bad_keys[2]).arg(&bad_keys[3]).query::<()>(&mut raw_conn).unwrap();
});}

#[test]
#[ignore = "isolated real Redis strict metadata compact vs legacy ABBA"]
fn benchmark_strict_metadata_compact_roundtrip_abba() {omni_native_runtime::task::block_on(async {
    use crate::transport::Transport;
    let server=fixture::Server::new();
    let strict=RedisMetadata::new(&server.url,"bench-strict-compact",2,Duration::from_secs(5)).unwrap();
    let layout="ml-0123456789abcdef01234567".to_string();
    let key1=ReplicaKey {
        location:crate::memory::Location {
            endpoint:"local".into(),epoch:1,pool:"m-9cf27cfa333ea541d8f61955".into(),
            storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}},
        layout:layout.clone()};
    let key2=ReplicaKey {
        location:crate::memory::Location {
            endpoint:"local".into(),epoch:1,pool:"mt-223bb3b1982b61bb308c987f".into(),
            storage:crate::memory::StorageMedium::Host {numa:None,pinned:false}},
        layout:layout.clone()};
    let transport=crate::global_param::local_transport::LocalTransport::default();
    transport.register_location(key1.location.clone(),128,4096).unwrap();
    transport.register_location(key2.location.clone(),128,4096).unwrap();
    let allocs1=transport.allocate_replicas(&key1.location,4096,108).unwrap();
    let allocs2=transport.allocate_replicas(&key2.location,4096,108).unwrap();
    let pages:Vec<PageIdentity>=(0..108).map(|i|PageIdentity {
        parameter:"kv_cache_deepseek_v2_lite_chat".into(),
        revision:"rev-1234567890abcdef".into(),
        schema:"schema-0123456789abcdef".into(),
        component:format!("layer_{}",i%27).into(),
        page_id:1000+(i as u64)}).collect();
    strict.configure(&pages[0],vec![layout.clone()],vec![vec![layout.clone()]]).await.unwrap();
    strict.heartbeat(&pages[0],"local",1,60000).await.unwrap();

    let batch1:Vec<_>=pages.iter().zip(&allocs1).map(|(p,a)|(p.clone(),key1.clone(),a.clone())).collect();
    let batch2:Vec<_>=pages.iter().zip(&allocs2).map(|(p,a)|(p.clone(),key2.clone(),a.clone())).collect();
    let pub_rows1=describe_batch(&batch1).unwrap();
    let pub_rows2=describe_batch(&batch2).unwrap();
    let wd_pages1:Vec<_>=pub_rows1.iter().map(|(p,r)|(p.clone(),vec![r.clone()])).collect();
    let wd_pages2:Vec<_>=pub_rows2.iter().map(|(p,r)|(p.clone(),vec![r.clone()])).collect();
    let q_pages=&pages[..64];
    let view1_refs:Vec<_>=batch1.iter().collect();
    let view2_refs:Vec<_>=batch2.iter().collect();

    for (arm, compact) in [("LEGACY", false), ("COMPACT", true), ("COMPACT", true), ("LEGACY", false)] {
        let mut conn=server.raw();
        redis::cmd("CONFIG").arg("RESETSTAT").query::<()>(&mut conn).unwrap();
        let iters=30usize;
        let started=Instant::now();
        for _ in 0..iters {
            if compact {
                let v1=[crate::global_param::metadata::PublicationView {pages:view1_refs.clone()}];
                let v2=[crate::global_param::metadata::PublicationView {pages:view2_refs.clone()}];
                crate::global_param::metadata::ReplicaMetadata::publish_views(&strict,&v1).await.unwrap().into_iter().for_each(|r|r.unwrap());
                crate::global_param::metadata::ReplicaMetadata::publish_views(&strict,&v2).await.unwrap().into_iter().for_each(|r|r.unwrap());
                let _=strict.query_ready_batch(q_pages).await.unwrap();
                let lease=strict.acquire_batch(&pub_rows1).await.unwrap();
                strict.release(&lease).await.unwrap();
                crate::global_param::metadata::ReplicaMetadata::withdraw_batch(&strict,&batch1).await.unwrap();
                crate::global_param::metadata::ReplicaMetadata::withdraw_batch(&strict,&batch2).await.unwrap();
            } else {
                strict.run_prepared("publish",strict.publication_command(&pub_rows1).unwrap()).await.unwrap();
                strict.run_prepared("publish",strict.publication_command(&pub_rows2).unwrap()).await.unwrap();
                let _=strict.query_ready_batch(q_pages).await.unwrap();
                // Legacy acquire/release payload without compact headers
                let mut keys=strict.resource_keys(&pub_rows1[0].0).unwrap();
                let mut acq_pages=Vec::with_capacity(pub_rows1.len());
                for (i,(p,r)) in pub_rows1.iter().enumerate() {
                    keys.extend_from_slice(&strict.page_keys(p).unwrap()[2..]);
                    acq_pages.push(vec![json!({"row":r,"token":format!("{i:032x}")})]);
                }
                strict.run("acquire",&keys,json!({"pages":&acq_pages})).await.unwrap();
                strict.run("release",&keys,json!({"pages":&acq_pages})).await.unwrap();
                strict.run_prepared("withdraw",strict.withdrawal_command(&wd_pages1).unwrap()).await.unwrap();
                strict.run_prepared("withdraw",strict.withdrawal_command(&wd_pages2).unwrap()).await.unwrap();
            }
        }
        let elapsed_ms=started.elapsed().as_secs_f64()*1000.0/iters as f64;
        let stats:String=redis::cmd("INFO").arg("commandstats").query(&mut conn).unwrap();
        let eval_line=stats.lines().find(|l|l.starts_with("cmdstat_evalsha:")).unwrap_or("");
        eprintln!("STRICT_RUST_ABBA arm={arm:7} cycle_ms={elapsed_ms:.3} {eval_line}");
    }
});}

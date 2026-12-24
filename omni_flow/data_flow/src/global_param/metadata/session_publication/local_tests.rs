use super::*;
use crate::service::remote::RemoteServer;
#[path="../../../../tests/support/redis.rs"]
mod redis_fixture;
fn peer(redis:&redis_fixture::Server,epoch:u64)->(Arc<RedisMetadata>,RemoteServer) {
    let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address=listener.local_addr().unwrap();
    let secret="DFV2_SESSION_IMAGE_TEST_SECRET";std::env::set_var(secret,"test-session-images-native-token-0000000000000");
    let config=RemoteConfig {preload_collection_timeout_ms:300_000,bind:address,namespace:"session-images".into(),token_env:secret.into(),allowed_peers:vec![address.ip()],
        max_connections:8,handshake_ms:2000,staging_pool:None,preload_max_metadata_bytes:0};
    let metadata=Arc::new(RedisMetadata::with_domain(&redis.url,"session-images","shared",4,Duration::from_secs(2)).unwrap());
    metadata.set_matching(MatchingConfig::default()).unwrap();
    metadata.configure_session_host(config.clone(),address.to_string(),epoch).unwrap();
    let copy=metadata.clone();
    let server=RemoteServer::start_with_session_listener(config,address.to_string(),epoch,
        Arc::new(|_,_|Box::pin(async {Err(DataFlowError::Invalid("metadata test does not export tensors".into()))})),None,None,
        Some(Arc::new(move|read|copy.session_document(read))),None,Some(listener)).unwrap();
    (metadata,server)
}
fn change(key:&str,old:Option<&str>,new:Option<&str>)->SessionChange {SessionChange::new(key,old,new)}
#[test]
fn peer_budget_accepts_real_wire_and_rejects_escape_and_deletion_overflow() {
    let empty=State {header:None,revision:0,objects:BTreeMap::new()};
    let mut image=State {header:Some("head".into()),revision:1,
        objects:BTreeMap::from([("large".into(),Arc::from("x".repeat(12*1024*1024)))])};
    assert!(image.bytes()*6>LIMIT);
    check_peer_document_budget(&image,&empty).unwrap();
    image.objects.insert("large".into(),Arc::from("\0".repeat(12*1024*1024)));
    assert!(matches!(check_peer_document_budget(&image,&empty),Err(DataFlowError::Capacity(_))));
    let prior=State {header:None,revision:1,objects:BTreeMap::from([("\0".repeat(10*1024*1024),Arc::from("x"))])};
    check_peer_document_budget(&prior,&empty).unwrap();
    let removed=State {header:Some("x".repeat(5*1024*1024)),revision:2,objects:BTreeMap::new()};
    check_peer_document_budget(&removed,&empty).unwrap();
    assert!(matches!(check_peer_document_budget(&removed,&prior),Err(DataFlowError::Capacity(_))),"deleted keys remain in the delta wire");
}
#[test]
fn large_valid_native_peer_document_roundtrips_and_replicates() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,sa)=peer(&redis,101);let (b,sb)=peer(&redis,102);
    let large="x".repeat(12*1024*1024);
    commit(&a,None,"head1",&[change("large",None,Some(&large))]).await;
    assert_eq!(b.read_session_state("document").await.unwrap().objects["large"].as_ref(),large);
    commit(&a,Some("head1"),"head2",&[change("tail",None,Some("new"))]).await;
    assert_eq!(b.read_session_state("document").await.unwrap().objects["tail"].as_ref(),"new");
    while a.sync_session_updates().await.unwrap() {}
    assert_eq!(b.read_session_state("document").await.unwrap().revision,2);
    sa.shutdown().await.unwrap();sb.shutdown().await.unwrap();
});}
async fn commit(meta:&RedisMetadata,old:Option<&str>,new:&str,changes:&[SessionChange]) {
    assert_eq!(meta.session_command("document","commit",old,Some(new),SessionEffects {changes,..Default::default()}).await.unwrap(),"ok");
}
#[test]
fn native_peer_reads_unreplicated_versions_and_reuses_unchanged_objects() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,sa)=peer(&redis,11);let (b,sb)=peer(&redis,12);
    let large="数据\"\n".repeat(100_000);
    commit(&a,None,"head1",&[change("large",None,Some(&large)),change("tail",None,Some("one"))]).await;
    let stored:u64=redis::cmd("HLEN").arg("state:document").query(&mut redis.raw()).unwrap();assert_eq!(stored,0,"head publication must not upload the object table");
    let first=b.read_session_state("document").await.unwrap();assert_eq!(first.objects["large"].as_ref(),large);assert_eq!(first.revision,1);
    commit(&a,Some("head1"),"head2",&[change("tail",Some("one"),Some("two"))]).await;
    let second=b.read_session_state("document").await.unwrap();assert_eq!(second.objects["tail"].as_ref(),"two");
    assert!(Arc::ptr_eq(&first.objects["large"],&second.objects["large"]),"remote delta must preserve immutable local objects");
    while a.sync_session_updates().await.unwrap() {}
    let stored=b.read_session_state("document").await.unwrap();assert_eq!(stored.revision,2);assert_eq!(stored.objects,second.objects);
    sa.shutdown().await.unwrap();sb.shutdown().await.unwrap();
});}
#[test]
fn owner_handoff_fences_late_replication_and_sync_close() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,sa)=peer(&redis,21);let (b,sb)=peer(&redis,22);
    commit(&a,None,"a1",&[change("x",None,Some("first"))]).await;
    commit(&b,Some("a1"),"b2",&[change("x",Some("first"),Some("second")),change("y",None,Some("retained"))]).await;
    while a.sync_session_updates().await.unwrap() {}
    assert_eq!(b.read_session_state("document").await.unwrap().objects["x"].as_ref(),"second");
    while b.sync_session_updates().await.unwrap() {}
    let replica=a.read_session_state("document").await.unwrap();assert_eq!(replica.revision,2);assert_eq!(replica.objects["y"].as_ref(),"retained");
    commit(&a,Some("b2"),"a3",&[change("x",Some("second"),None)]).await;
    a.session_command("document","close",Some("a3"),Some("closed"),SessionEffects::default()).await.unwrap();
    while a.sync_session_updates().await.unwrap() {}
    let closed=b.read_session_state("document").await.unwrap();assert_eq!(closed.header.as_deref(),Some("closed"));assert!(!closed.objects.contains_key("x"));
    sa.shutdown().await.unwrap();sb.shutdown().await.unwrap();
});}
#[test]
fn failed_sync_keeps_owned_metadata_and_unannounced_work_is_not_reaped() {omni_native_runtime::task::block_on(async {
    let mut redis=redis_fixture::Server::new();let (a,server)=peer(&redis,31);
    commit(&a,None,"head",&[change("x",None,Some("value"))]).await;
    let (nonce,pending)={let local=a.local_sessions.lock();let (n,p)=local.pending.iter().next().unwrap();(n.clone(),p.clone())};
    pending.announced.store(false,std::sync::atomic::Ordering::Release);
    assert!(!a.sync_session_updates().await.unwrap());assert_eq!(a.local_sessions.lock().pending.len(),1);
    pending.announced.store(true,std::sync::atomic::Ordering::Release);
    redis.stop();assert!(a.sync_session_updates().await.is_err());
    assert_eq!(pending.sync_active.load(std::sync::atomic::Ordering::Acquire),0,"failed IO releases the claim for a retry");
    let image=a.session_document(&SessionRead {key:"document".into(),nonce,revision:1,known_revision:None}).unwrap();
    assert_eq!(image.objects["x"].as_deref(),Some("value"));assert!(a.local_sessions.lock().bytes>0);
    server.shutdown().await.unwrap();
});}

#[test]
fn confirmed_cache_serves_current_version_when_source_peer_is_unavailable() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,sa)=peer(&redis,41);let (b,sb)=peer(&redis,42);
    commit(&a,None,"head1",&[change("x",None,Some("value"))]).await;
    let first=b.read_session_state("document").await.unwrap();
    sa.shutdown().await.unwrap();
    let cached=b.read_session_state("document").await.unwrap();
    assert!(Arc::ptr_eq(&first,&cached),"confirmed version should reuse the complete local image");
    // Advancing the authoritative version invalidates this permission. Never
    // return the old cache when the newer source image cannot be fetched.
    commit(&a,Some("head1"),"head2",&[change("x",Some("value"),Some("new"))]).await;
    assert!(b.read_session_state("document").await.is_err());
    while a.sync_session_updates().await.unwrap() {}
    assert_eq!(b.read_session_state("document").await.unwrap().objects["x"].as_ref(),"new");
    sb.shutdown().await.unwrap();
});}

#[test]
fn read_and_release_do_not_force_replication_but_snapshot_checks_current_head() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,server)=peer(&redis,51);
    commit(&a,None,"head",&[change("x",None,Some("value"))]).await;
    for op in ["snapshot","release"] {
        assert!(a.session_command("document",op,Some("head"),None,SessionEffects::default()).await.is_ok());
    }
    assert!(a.session_command("document","snapshot",Some("obsolete"),None,SessionEffects::default()).await.is_err());
    let stored:u64=redis::cmd("HLEN").arg("state:document").query(&mut redis.raw()).unwrap();
    assert_eq!(stored,0,"read and lease-only operations must not force object replication");
    assert_eq!(a.local_sessions.lock().pending.len(),1);
    while a.sync_session_updates().await.unwrap() {}
    server.shutdown().await.unwrap();
});}


#[test]
fn dead_owner_cleanup_does_not_require_its_unsynchronized_object_image() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,sa)=peer(&redis,61);let (b,sb)=peer(&redis,62);
    commit(&a,None,"head",&[change("x",None,Some("value"))]).await;
    sa.shutdown().await.unwrap();
    let live="test-mm-liveness";
    redis::cmd("HSET").arg(live).arg("dead-owner").arg(r#"{"epoch":"61","expires":0}"#).query::<()>(&mut redis.raw()).unwrap();
    assert_eq!(b.session_command("document","cleanup",Some("head"),None,SessionEffects {
        dead:Some(json!({"provider":"dead-owner","epoch":"61","live_keys":[live],"grace_ms":1})),..Default::default()
    }).await.unwrap(),"removed");
    while a.sync_session_updates().await.unwrap() {}
    let state=b.read_session_state("document").await.unwrap();assert!(state.header.is_none());assert!(state.objects.is_empty());
    assert!(a.local_sessions.lock().pending.is_empty(),"late replication cannot resurrect a cleaned session");
    sb.shutdown().await.unwrap();
});}

#[test]
fn absent_route_does_not_release_an_announcement_that_can_still_arrive() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,server)=peer(&redis,71);
    commit(&a,None,"head",&[change("x",None,Some("value"))]).await;
    let route:String=redis::cmd("GET").arg("route:document").query(&mut redis.raw()).unwrap();
    // Recreate the externally observable window before a delayed CAS applies.
    let _:usize=redis::cmd("DEL").arg(&["document","revision:document","route:document"]).query(&mut redis.raw()).unwrap();
    assert!(matches!(a.sync_session_updates().await,Err(DataFlowError::Busy(_))));
    assert_eq!(a.local_sessions.lock().pending.len(),1);
    let _:()=redis::cmd("MSET").arg("document").arg("head").arg("revision:document").arg(1).arg("route:document").arg(route).query(&mut redis.raw()).unwrap();
    assert!(!a.sync_session_updates().await.unwrap());
    assert!(a.local_sessions.lock().pending.is_empty());
    let objects:std::collections::BTreeMap<String,String>=redis::cmd("HGETALL").arg("state:document").query(&mut redis.raw()).unwrap();
    assert_eq!(objects["x"],"value");server.shutdown().await.unwrap();
});}

#[test]
fn metadata_budget_replicates_existing_images_before_admitting_another_commit() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,server)=peer(&redis,81);
    for index in 0..256 {
        let key=format!("budget-{index}");
        a.session_command(&key,"commit",None,Some("head"),SessionEffects {
            changes:&[change("x",None,Some("value"))],..Default::default()
        }).await.unwrap();
    }
    let oldest={let local=a.local_sessions.lock();assert_eq!(local.pending.len(),256);
        local.pending.values().next().unwrap().key.clone()};
    a.session_command("next","commit",None,Some("head"),SessionEffects {
        changes:&[change("x",None,Some("next-value"))],..Default::default()
    }).await.unwrap();
    assert!(a.local_sessions.lock().pending.len()<=256);
    let stored:Option<String>=redis::cmd("HGET").arg(format!("state:{oldest}")).arg("x").query(&mut redis.raw()).unwrap();
    assert_eq!(stored.as_deref(),Some("value"),"budget recovery requires a durable replica ACK");
    assert_eq!(a.read_session_state("next").await.unwrap().objects["x"].as_ref(),"next-value");
    while a.sync_session_updates().await.unwrap() {}
    assert_eq!(a.local_sessions.lock().bytes,0);
    server.shutdown().await.unwrap();
});}

#[test]
#[ignore="real Redis publication-budget measurement; run in isolation"]
fn publication_budget_shared_predecessor_benchmark() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (metadata,server)=peer(&redis,901);
    let payload="p".repeat(20*1024*1024);
    for key in ["one","two"] {
        metadata.session_command(key,"commit",None,Some("first"),SessionEffects {
            changes:&[change("payload",None,Some(&payload))],..Default::default()
        }).await.unwrap();
    }
    let before=metadata.session_metadata_publication_diagnostics();let started=std::time::Instant::now();
    for key in ["one","two"] {
        metadata.session_command(key,"commit",Some("first"),Some("second"),SessionEffects {
            changes:&[change("tail",None,Some("new"))],..Default::default()
        }).await.unwrap();
    }
    println!("publication_budget wall_ms={:.3} before={} after={}",started.elapsed().as_secs_f64()*1000.0,before,metadata.session_metadata_publication_diagnostics());
    for key in ["one","two"] {
        let image=metadata.read_session_state(key).await.unwrap();
        assert_eq!(image.objects["payload"].as_ref(),payload);assert_eq!(image.objects["tail"].as_ref(),"new");
    }
    while metadata.sync_session_updates().await.unwrap() {}
    for key in ["one","two"] {
        let stored:String=redis::cmd("HGET").arg(format!("state:{key}")).arg("payload").query(&mut redis.raw()).unwrap();
        assert_eq!(stored,payload);
    }
    assert_eq!(metadata.local_sessions.lock().bytes,0);server.shutdown().await.unwrap();
});}

#[test]
fn metadata_budget_waits_for_inflight_announcements_and_resumes() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,server)=peer(&redis,82);
    for index in 0..256 {
        a.session_command(&format!("waiting-{index}"),"commit",None,Some("head"),SessionEffects::default()).await.unwrap();
    }
    // Model the window in which the head CAS has not returned to its owner.
    {let local=a.local_sessions.lock();for pending in local.pending.values() {
        pending.announced.store(false,std::sync::atomic::Ordering::Release);
    }}
    let waiting=a.clone();
    omni_native_runtime::io::submit(async move {
    let a=waiting;
    let publication=a.publish_session_owned("waiting-next",None,"head",&[]);
    tokio::pin!(publication);
    assert!(omni_native_runtime::io::timeout(Duration::from_millis(50),publication.as_mut()).await.is_err(),
        "a full publication queue must wait rather than fail or discard unconfirmed images");
    assert_eq!(a.local_sessions.lock().pending.len(),256);
    {let local=a.local_sessions.lock();for pending in local.pending.values() {
        pending.announced.store(true,std::sync::atomic::Ordering::Release);
    }local.changed.notify_waiters();}
    assert_eq!(omni_native_runtime::io::timeout(Duration::from_secs(5),publication.as_mut()).await.unwrap().unwrap(),"ok");
    }).unwrap().await.unwrap();
    while a.sync_session_updates().await.unwrap() {}
    assert_eq!(a.local_sessions.lock().bytes,0);
    assert!(a.local_sessions.lock().pending.is_empty());
    server.shutdown().await.unwrap();
});}

#[test]
fn typed_local_update_keeps_shared_bytes_through_owned_io_and_replica() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (metadata,server)=peer(&redis,401);
    let bytes:Arc<str>=Arc::from("unicode\0数据\n".repeat(1000));
    let update=SessionChange {key:"payload".into(),old:None,new:Some(bytes.clone())};
    commit(&metadata,None,"one",&[update]).await;
    let first=metadata.read_session_state("document").await.unwrap();
    assert!(Arc::ptr_eq(&first.objects["payload"],&bytes),"local transfer must preserve the typed update's byte owner");
    let next:Arc<str>=Arc::from("changed");
    let update=SessionChange {key:"payload".into(),old:Some(bytes.clone()),new:Some(next.clone())};
    commit(&metadata,Some("one"),"two",&[update]).await;
    let second=metadata.read_session_state("document").await.unwrap();
    assert!(Arc::ptr_eq(&second.objects["payload"],&next));
    assert_eq!(Arc::strong_count(&first),1,"pending delta must not retain the complete predecessor image");
    assert!(Arc::ptr_eq(&first.objects["payload"],&bytes),"borrowed old snapshot must remain immutable");
    while metadata.sync_session_updates().await.unwrap() {}
    server.shutdown().await.unwrap();
});}

#[test]
fn owned_delta_covers_updates_deletes_noops_and_all_reader_revisions() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (metadata,server)=peer(&redis,501);
    commit(&metadata,None,"first",&[change("stable",None,Some("kept")),change("delete",None,Some("old")),change("update",None,Some("before"))]).await;
    while metadata.sync_session_updates().await.unwrap() {}
    let prior=metadata.read_session_state("document").await.unwrap();
    commit(&metadata,Some("first"),"second",&[change("stable",Some("kept"),Some("kept")),change("delete",Some("old"),None),change("update",Some("before"),Some("after")),change("added",None,Some("数据\0"))]).await;
    let (nonce,pending)={let local=metadata.local_sessions.lock();let (nonce,pending)=local.pending.iter().next().unwrap();(nonce.clone(),pending.clone())};
    assert_eq!(pending.changes.len(),3,"no-op changes need no replicated record");
    for revision in [None,Some(0),Some(1),Some(2),Some(99)] {
        let actual=metadata.session_document(&SessionRead {key:"document".into(),nonce:nonce.clone(),revision:2,known_revision:revision}).unwrap();
        let base=match revision {Some(1)=>Some(prior.as_ref()),Some(2)=>Some(pending.image.as_ref()),_=>None};
        let expected=document_from_state(&pending.image,base);
        assert_eq!(serde_json::to_value(&actual).unwrap(),serde_json::to_value(&expected).unwrap());
    }
    assert!(metadata.session_document(&SessionRead {key:"other".into(),nonce:nonce.clone(),revision:2,known_revision:Some(1)}).is_err());
    assert!(metadata.session_document(&SessionRead {key:"document".into(),nonce:nonce.clone(),revision:3,known_revision:Some(1)}).is_err());
    while metadata.sync_session_updates().await.unwrap() {}
    assert!(metadata.local_sessions.lock().pending.is_empty());
    assert!(metadata.session_document(&SessionRead {key:"document".into(),nonce,revision:2,known_revision:Some(1)}).is_err());
    let owned=pending.document(Some(1));
    assert_eq!(owned.objects["added"].as_deref(),Some("数据\0"),"previously retained publication survives registry removal");
    let rows:BTreeMap<String,String>=redis::cmd("HGETALL").arg("state:document").query(&mut redis.raw()).unwrap();
    assert_eq!(rows,BTreeMap::from([("stable".into(),"kept".into()),("update".into(),"after".into()),("added".into(),"数据\0".into())]));
    server.shutdown().await.unwrap();
});}

#[test]
#[ignore = "manual local CPU benchmark; not a performance gate"]
fn benchmark_owned_publication_delta() {
    for count in [256,4096,16384] {
        let objects=(0..count).map(|i|(format!("row-{i:08}"),Arc::<str>::from(format!("{i}:{}","x".repeat(256))))).collect::<BTreeMap<_,_>>();
        let base=Arc::new(State {header:Some("first".into()),revision:1,objects});
        let mut objects=base.objects.clone();
        let changes=(0..16).map(|i| {
            let key=format!("row-{:08}",i*count/16);let old=objects.get(&key).cloned();
            let new=if i%3==0 {None} else {Some(Arc::<str>::from(format!("changed-{i}")))};
            if let Some(new)=&new {objects.insert(key.clone(),new.clone());} else {objects.remove(&key);}
            SessionChange {key,old,new}
        }).collect::<Vec<_>>();
        let pending=Pending {announced:std::sync::atomic::AtomicBool::new(true),sync_active:Default::default(),key:"document".into(),route:String::new(),
            image:Arc::new(State {header:Some("second".into()),revision:2,objects}),base_revision:base.revision,changes:changes.into(),bytes:0};
        for round in 0..5 {
            let mut times=[0u128;2];
            for variant in if round%2==0 {[0,1]} else {[1,0]} {
                let start=std::time::Instant::now();
                for _ in 0..1000 {
                    let doc=if variant==0 {document_from_state(std::hint::black_box(&pending.image),Some(&base))}
                        else {pending.document(std::hint::black_box(Some(1)))};
                    assert_eq!(std::hint::black_box(doc).objects.len(),16);
                }
                times[variant]=start.elapsed().as_micros();
            }
            eprintln!("publication_delta rows={count} round={round} iterations=1000 scan_us={} delta_us={}",times[0],times[1]);
        }
    }
}

#[test]
fn local_owner_reuses_exact_image_and_retains_it_after_ack() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,server)=peer(&redis,111);
    commit(&a,None,"head1",&[change("x",None,Some("first"))]).await;
    let (nonce,pending)={let local=a.local_sessions.lock();let (n,p)=local.pending.iter().next().unwrap();(n.clone(),p.clone())};
    let image=a.fetch_session_document("document",&pending.route,None).await.unwrap();
    assert!(Arc::ptr_eq(&image,&pending.image),"same owner must share the typed image, not reconstruct its map");
    let confirmed=a.read_session_state("document").await.unwrap();
    assert!(Arc::ptr_eq(&image,&confirmed),"the Redis-confirmed view must retain the same owner");
    assert!(a.fetch_session_document("wrong-key",&pending.route,None).await.is_err());
    let mut route:Route=serde_json::from_str(&pending.route).unwrap();route.revision+=1;
    assert!(a.fetch_session_document("document",&serde_json::to_string(&route).unwrap(),None).await.is_err());
    route.revision-=1;route.nonce.push_str("-missing");
    assert!(a.fetch_session_document("document",&serde_json::to_string(&route).unwrap(),None).await.is_err());
    commit(&a,Some("head1"),"head2",&[change("x",Some("first"),Some("second"))]).await;
    let current=a.read_session_state("document").await.unwrap();
    assert!(!Arc::ptr_eq(&image,&current));assert_eq!(current.objects["x"].as_ref(),"second");
    assert!(!a.local_sessions.lock().pending.contains_key(&nonce));
    assert!(a.fetch_session_document("document",&pending.route,None).await.is_err());
    assert_eq!(image.objects["x"].as_ref(),"first","old reader survives supersession without observing new writes");
    while a.sync_session_updates().await.unwrap() {}
    assert!(a.local_sessions.lock().pending.is_empty());
    assert_eq!(current.objects["x"].as_ref(),"second");
    server.shutdown().await.unwrap();
});}

#[test]
#[ignore = "manual same-owner metadata CPU benchmark; not model acceptance"]
fn benchmark_owned_session_image() {omni_native_runtime::task::block_on(async {
    // Reproduce the parent's local branch including route decode, registry
    // lookup, exact identity validation, wire projection and map reconstruction.
    fn prior_local_fetch(meta:&RedisMetadata,key:&str,raw:&str,previous:Option<&Arc<State>>)->Result<Arc<State>> {
        let route:Route=serde_json::from_str(raw)?;
        let request=SessionRead {key:key.into(),nonce:route.nonce,revision:route.revision,known_revision:previous.map(|s|s.revision)};
        let host=meta.local_sessions.lock().host.clone().unwrap();
        assert!(route.provider==host.provider && route.epoch==host.epoch);
        let image=meta.session_document(&request)?;
        if image.revision!=route.revision {return Err(DataFlowError::Stale("session peer revision".into()));}
        let mut objects=match image.base {
            Some(revision)=>previous.filter(|s|s.revision==revision).ok_or_else(||DataFlowError::Stale("session delta base".into()))?.objects.clone(),
            None=>BTreeMap::new(),
        };
        for (key,value) in image.objects {if let Some(value)=value {objects.insert(key,value);} else {objects.remove(&key);}}
        Ok(Arc::new(State {header:image.header,revision:image.revision,objects}))
    }
    for count in [256,4096,16384] {
        let redis=redis_fixture::Server::new();let (a,server)=peer(&redis,121);
        let changes=(0..count).map(|i|SessionChange {key:format!("row-{i:08}"),old:None,new:Some(Arc::from(format!("{i}:{}","x".repeat(256))))}).collect::<Vec<_>>();
        commit(&a,None,"first",&changes).await;
        let base=a.read_session_state("document").await.unwrap();
        let key="row-00000000";
        commit(&a,Some("first"),"second",&[SessionChange {key:key.into(),old:base.objects.get(key).cloned(),new:Some(Arc::from("changed"))}]).await;
        let pending=a.local_sessions.lock().pending.values().next().unwrap().clone();
        for (mode,previous) in [("full",None),("delta",Some(&base)),("same",Some(&pending.image))] {
            let old=prior_local_fetch(&a,"document",&pending.route,previous).unwrap();
            let new=a.fetch_session_document("document",&pending.route,previous).await.unwrap();
            assert_eq!(old.header,new.header);assert_eq!(old.revision,new.revision);assert_eq!(old.objects,new.objects);
            assert!(Arc::ptr_eq(&new,&pending.image));
            for round in 0..5 {
                let mut times=[0u128;2];
                for variant in if round%2==0 {[0,1]} else {[1,0]} {
                    let start=std::time::Instant::now();
                    for _ in 0..200 {
                        let image=if variant==0 {prior_local_fetch(&a,"document",std::hint::black_box(&pending.route),previous).unwrap()}
                            else {a.fetch_session_document("document",std::hint::black_box(&pending.route),previous).await.unwrap()};
                        assert_eq!(std::hint::black_box(image).objects.len(),count);
                    }
                    times[variant]=start.elapsed().as_nanos();
                }
                eprintln!("owned_session_image objects={count} mode={mode} round={round} iterations=200 reconstruct_ns={} shared_ns={}",times[0],times[1]);
            }
        }
        while a.sync_session_updates().await.unwrap() {}
        server.shutdown().await.unwrap();
    }
});}

#[test]
fn writer_retirement_reuses_owned_publication_and_preserves_cas_and_objects() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (a,sa)=peer(&redis,701);let (b,sb)=peer(&redis,702);
    commit(&a,None,"writing",&[change("x",None,Some("immutable"))]).await;
    let before=a.read_session_state("document").await.unwrap();
    assert_eq!(a.session_command("document","retire",Some("writing"),Some("retired"),SessionEffects::default()).await.unwrap(),"ok");
    let after=a.read_session_state("document").await.unwrap();
    assert_eq!(after.revision,before.revision+1);
    assert!(Arc::ptr_eq(&before.objects["x"],&after.objects["x"]));
    let stored:u64=redis::cmd("HLEN").arg("state:document").query(&mut redis.raw()).unwrap();
    assert_eq!(stored,0,"header retirement must not synchronously replicate immutable objects");
    let remote=b.read_session_state("document").await.unwrap();assert_eq!(remote.header.as_deref(),Some("retired"));assert_eq!(remote.objects,after.objects);
    assert!(a.session_command("document","retire",Some("writing"),Some("stale"),SessionEffects::default()).await.is_err());
    assert!(a.session_command("document","retire",Some("retired"),None,SessionEffects::default()).await.is_err());
    assert_eq!(a.read_session_state("document").await.unwrap().revision,after.revision);
    commit(&b,Some("retired"),"next",&[change("x",Some("immutable"),Some("new"))]).await;
    while a.sync_session_updates().await.unwrap() {}
    while b.sync_session_updates().await.unwrap() {}
    let final_state=a.read_session_state("document").await.unwrap();assert_eq!(final_state.header.as_deref(),Some("next"));assert_eq!(final_state.objects["x"].as_ref(),"new");
    assert_eq!(before.objects["x"].as_ref(),"immutable");
    sa.shutdown().await.unwrap();sb.shutdown().await.unwrap();
});}

#[test]
fn pending_delta_retains_deleted_bytes_until_replica_ack() {omni_native_runtime::task::block_on(async {
    let redis=redis_fixture::Server::new();let (metadata,server)=peer(&redis,902);
    let payload:Arc<str>=Arc::from("old-value");let weak=Arc::downgrade(&payload);
    commit(&metadata,None,"first",&[SessionChange {key:"payload".into(),old:None,new:Some(payload.clone())}]).await;
    while metadata.sync_session_updates().await.unwrap() {}
    commit(&metadata,Some("first"),"second",&[SessionChange {key:"payload".into(),old:Some(payload.clone()),new:None}]).await;
    let current=metadata.read_session_state("document").await.unwrap();assert!(current.objects.is_empty());
    drop(payload);
    assert!(weak.upgrade().is_some(),"exact old-value CAS bytes must survive until ACK");
    while metadata.sync_session_updates().await.unwrap() {}
    assert!(weak.upgrade().is_none(),"acknowledged delta must release its old byte owner");
    assert_eq!(metadata.local_sessions.lock().bytes,0);server.shutdown().await.unwrap();
});}

#[test]
#[ignore = "isolated Redis duplicate-replication measurement"]
fn concurrent_session_replication_measurement() {
    omni_native_runtime::task::block_on(async {
        use std::{future::Future, task::Poll};
        fn counter(server: &redis_fixture::Server, name: &str) -> u64 {
            let info: String = redis::cmd("INFO").arg("stats").query(&mut server.raw()).unwrap();
            info.lines().find_map(|line| line.strip_prefix(&format!("{name}:")).map(|v| v.trim().parse().unwrap())).unwrap()
        }
        for round in 0..3 {
            for callers in [1, 16] {
                let redis = redis_fixture::Server::new();
                let (metadata, server) = peer(&redis, 990);
                let payload = "p".repeat(1024 * 1024);
                commit(&metadata, None, "first", &[change("payload", None, Some(&payload))]).await;
                let before_in = counter(&redis, "total_net_input_bytes");
                let before_out = counter(&redis, "total_net_output_bytes");
                let started = std::time::Instant::now();
                let mut futures: Vec<_> = (0..callers).map(|_| Some(Box::pin(metadata.sync_session_updates()))).collect();
                std::future::poll_fn(|cx| {
                    for item in &mut futures {
                        if let Some(future) = item.as_mut() {
                            if let Poll::Ready(value) = future.as_mut().poll(cx) {
                                value.unwrap();
                                *item = None;
                            }
                        }
                    }
                    if futures.iter().all(Option::is_none) { Poll::Ready(()) } else { Poll::Pending }
                }).await;
                let elapsed = started.elapsed().as_secs_f64() * 1000.;
                let input = counter(&redis, "total_net_input_bytes") - before_in;
                let output = counter(&redis, "total_net_output_bytes") - before_out;
                println!("replication round={round} callers={callers} wall_ms={elapsed:.3} redis_input={input} redis_output={output} diagnostics={}", metadata.session_metadata_publication_diagnostics());
                let stored: String = redis::cmd("HGET").arg("state:document").arg("payload").query(&mut redis.raw()).unwrap();
                assert_eq!(stored, payload);
                assert_eq!(metadata.local_sessions.lock().bytes, 0);
                server.shutdown().await.unwrap();
            }
        }
    });
}

#[test]
fn dropped_sync_observer_retains_claim_until_native_io_finishes() {
    omni_native_runtime::task::block_on(async {
        let redis = redis_fixture::Server::new();
        let (metadata, server) = peer(&redis, 991);
        commit(&metadata, None, "first", &[change("payload", None, Some("owned"))]).await;
        let _: String = redis::cmd("CLIENT").arg("PAUSE").arg(300).arg("ALL")
            .query(&mut redis.raw()).unwrap();
        let observer = metadata.clone();
        assert!(omni_native_runtime::io::submit(async move {
            omni_native_runtime::io::timeout(Duration::from_millis(30), observer.sync_session_updates()).await
        }).unwrap().await.unwrap().is_err());
        {
            let local = metadata.local_sessions.lock();
            assert_eq!(local.pending.len(), 1);
            assert_eq!(local.pending.values().next().unwrap().sync_active.load(std::sync::atomic::Ordering::Acquire), 1);
            assert!(local.bytes > 0);
        }
        // The observer was dropped, but this waiter must join the physical IO
        // rather than submit a second copy or report premature completion.
        let observer = metadata.clone();
        assert!(!omni_native_runtime::io::submit(async move {
            omni_native_runtime::io::timeout(Duration::from_secs(3), observer.sync_session_updates()).await
        }).unwrap().await.unwrap().unwrap().unwrap());
        assert_eq!(metadata.session_metadata_publication_diagnostics()["sync_attempts"], 1);
        assert_eq!(metadata.local_sessions.lock().bytes, 0);
        let value: String = redis::cmd("HGET").arg("state:document").arg("payload")
            .query(&mut redis.raw()).unwrap();
        assert_eq!(value, "owned");
        server.shutdown().await.unwrap();
    });
}

#[test]
fn syncing_one_revision_does_not_block_independent_pending_records() {
    omni_native_runtime::task::block_on(async {
        let redis = redis_fixture::Server::new();
        let (metadata, server) = peer(&redis, 992);
        for key in ["one", "two"] {
            metadata.publish_session_owned(key, None, "head", &[change("x", None, Some(key))]).await.unwrap();
        }
        let (claim, claimed_key, other_key) = {
            let local = metadata.local_sessions.lock();
            let pending = local.pending.values().next().unwrap().clone();
            pending.sync_active.store(1, std::sync::atomic::Ordering::Release);
            let key = pending.key.clone();
            let other = local.pending.values().find(|p| p.key != key).unwrap().key.clone();
            (SyncClaim { pending, changed: local.changed.clone() }, key, other)
        };
        assert!(metadata.sync_session_updates().await.unwrap());
        let value: String = redis::cmd("HGET").arg(format!("state:{other_key}")).arg("x")
            .query(&mut redis.raw()).unwrap();
        assert_eq!(value, other_key);
        assert_eq!(metadata.local_sessions.lock().pending.values().next().unwrap().key, claimed_key);
        drop(claim);
        assert!(!metadata.sync_session_updates().await.unwrap());
        assert_eq!(metadata.local_sessions.lock().bytes, 0);
        server.shutdown().await.unwrap();
    });
}

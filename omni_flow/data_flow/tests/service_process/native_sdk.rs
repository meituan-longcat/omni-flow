use omni_native_runtime::task::block_on;
use super::*;
use omni_flow_data_flow_v2::{sdk::{RpcClient,RpcLimits,NativePool},service::{registry::RegistrationLimits,protocol::PoolAttach}};
fn register_config(dir:&Path)->ServiceConfig {
    let mut c=config(dir,true);c.provider_ttl_ms=10000;
    c.registration=Some(RegistrationLimits {max_resources:4,max_pools:5,max_slots:256,max_device_bytes:0,max_file_bytes:512});c
}
fn dynamic(owner:impl serde::Serialize)->Value {
    json!({"method":"register","request":{"owner":owner,"request":1,
        "resources":[{"name":"history","parameter":"history","revision":"v2","schema":"h1","layout":"tp1","components":["ids"]}],
        "pools":[{"config":{"name":"tensor","slots":8,"page_bytes":32,"storage":{"medium":"host"}},"domain":"tmp"}]}})
}
#[test]
fn dynamic_registration_replay_domain_isolation_and_live_heartbeat() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=register_config(dir.path());
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let owner=client.owner().unwrap();
    client.call(dynamic(owner)).unwrap();client.call(dynamic(owner)).unwrap();
    let mut conflict=dynamic(owner);conflict["request"]["pools"][0]["config"]["page_bytes"]=json!(64);
    assert!(client.call(conflict).is_err());
    assert!(client.call(json!({"method":"initialize","resource":"history","component":"ids","page_id":1,"pool":"tensor","bytes":vec![0;32]})).is_err(),"Tmp cannot be allocated through Global");
    client.call(json!({"method":"tmp","request":{"operation":"submit_tensor","owner":owner,"request":2,"operation_id":1,"pool":"tensor",
        "names":["value"],"specs":[{"dtype":"u8","shape":[4]}],"bytes":[[1,2,3,4]]}})).unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {let value=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":2}})).unwrap();
        if value["operations"][0]["status"]["state"]=="tensor_ready" {break;}
        assert!(Instant::now()<deadline,"{value}");thread::sleep(Duration::from_millis(1));}
    client.call(json!({"method":"initialize","resource":"history","component":"ids","page_id":0,"pool":"host","bytes":vec![0;8]})).unwrap();
    let snapshot=client.call(json!({"method":"snapshot","resource":"history","component":"ids","page_id":0})).unwrap();
    assert!(snapshot.is_array());
    client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":2}})).unwrap();
    client.close();
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}
#[test]
fn sdk_pool_mapping_does_not_pin_capacity_and_closes_through_original_job() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let owner=client.owner().unwrap();
    client.call(json!({"method":"transfer","request":{"operation":"submit_pool_mappings","owner":owner,"request":1,"mappings":[{"operation":1,"pool":"host"}]}})).unwrap();
    let mut mapped=unsafe {NativePool::attach(&c.socket,&PoolAttach {owner,request:1,operation:1,pool:"host".into()},0,Duration::from_secs(2))}.unwrap();
    assert_eq!((mapped.bytes(),mapped.page_bytes(),mapped.device()),(512,8,None));
    for id in 0..64 {client.call(json!({"method":"initialize","resource":"cache","component":"kv","page_id":id,"pool":"host","bytes":vec![id as u8;8]})).unwrap();}
    assert!(client.call(json!({"method":"initialize","resource":"cache","component":"kv","page_id":65,"pool":"host","bytes":vec![65;8]})).is_err());
    unsafe {mapped.close()}.unwrap();drop(mapped);
    let deadline=Instant::now()+Duration::from_secs(3);
    loop {let state=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":1}})).unwrap();
        if state["operations"][0]["status"]["state"]=="pool_closed" {break;}
        assert!(Instant::now()<deadline,"{state}");thread::sleep(Duration::from_millis(1));}
    client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":1}})).unwrap();client.close();
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn sdk_resource_pool_owner_waits_actual_host_grant_then_original_mapping_receipt() {
    use std::sync::{Arc,atomic::{AtomicBool,Ordering}};
    use omni_flow_data_flow_v2::{sdk::{pool_owner::NativePoolRegistry,host},service::protocol::HostAttach,global_param::request_refs::RankComponent};
    use omni_native_runtime::{task::Task,promise::promise,io};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);c.io_timeout_ms=3000;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());let registry=NativePoolRegistry::new(client.clone());
    let other=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());assert!(registry.validate_client(&other).is_err());other.close();
    block_on(async {
        eprintln!("pool-owner-gate mapping.begin");let mapping=registry.mapping("host",None).await.unwrap();let repeated=registry.mapping("host",None).await.unwrap();assert!(Arc::ptr_eq(&mapping,&repeated));
        eprintln!("pool-owner-gate allocation.begin");let request_id=client.begin_named_request_async("mapped-producer",Some("mapped-session")).await.unwrap();let owner=client.owner().unwrap();
        client.call_async(json!({"method":"transfer","request":{"operation":"submit_allocation","owner":owner,"request":request_id,
            "items":[private_alloc::private(1,"host",vec![],1)]}})).await.unwrap();
        eprintln!("pool-owner-gate allocation.ready");omni_flow_data_flow_v2::sdk::wait_operation_async(&client,owner,request_id,1).await.unwrap();
        client.call_async(json!({"method":"transfer","request":{"operation":"submit_native_producer","owner":owner,"request":request_id,
            "producer_operation":2,"allocation_operation":1,"ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]}],"pages":[],"request_staging":true}})).await.unwrap();
        eprintln!("pool-owner-gate host.attach.begin");let mut grant=unsafe {host::attach_with_mapping_async(&c.socket,&HostAttach {host:true,owner,request:request_id,operation:2,participant:RankComponent {rank:0,component:0}},Duration::from_secs(3),Some(mapping.borrow_host().await.unwrap())).await.unwrap()};
        eprintln!("pool-owner-gate host.attach.ready");// A fork inherits neither this native client nor its live grant fence.
        // Poll once in the child: both close APIs must reject before any lock
        // or borrowed-user wait; no runtime or IO may be entered there.
        unsafe {
            let child=libc::fork();assert!(child>=0);
            if child==0 {
                use std::{future::Future,task::{Context,Poll,Waker}};
                let mut cx=Context::from_waker(Waker::noop());
                let mut owner_close=std::pin::pin!(mapping.close_and_join());
                let mut registry_close=std::pin::pin!(registry.close());
                let owner_ok=matches!(owner_close.as_mut().poll(&mut cx),Poll::Ready(Err(omni_flow_data_flow_v2::DataFlowError::Stale(_))));
                let registry_ok=matches!(registry_close.as_mut().poll(&mut cx),Poll::Ready(Err(omni_flow_data_flow_v2::DataFlowError::Stale(_))));
                libc::_exit(if owner_ok&&registry_ok {0}else{1});
            }
            let mut status=0;assert_eq!(libc::waitpid(child,&mut status,0),child);assert!(libc::WIFEXITED(status));assert_eq!(libc::WEXITSTATUS(status),0);
        }
        let view=unsafe {grant.views().unwrap()[0]};assert_eq!(view.bytes,8);unsafe {std::ptr::write_bytes(view.address as *mut u8,73,view.bytes);assert_eq!(std::slice::from_raw_parts(view.address as *const u8,view.bytes),&[73;8]);}
        eprintln!("pool-owner-gate close.spawn");let entered=Arc::new(AtomicBool::new(false));let done=Arc::new(AtomicBool::new(false));let (tx,pending)=promise();
        let closing=registry.clone();let started=entered.clone();let completed=done.clone();
        Task::spawn_background(async move {started.store(true,Ordering::Release);let result=closing.close().await;completed.store(true,Ordering::Release);tx.resolve(result);});
        eprintln!("pool-owner-gate close.waited");io::sleep(Duration::from_millis(10)).await.unwrap();assert!(entered.load(Ordering::Acquire));assert!(!done.load(Ordering::Acquire),"a live grant must prevent pool-unmap/D");
        eprintln!("pool-owner-gate borrow.rejected.begin");assert!(mapping.borrow_host().await.is_err(),"retiring owner rejects new borrowers");
        eprintln!("pool-owner-gate health.begin");let health=client.call_async(json!({"method":"health"})).await.unwrap();assert!(health["global_private_reserved_pages"].as_u64().unwrap()>0);
        eprintln!("pool-owner-gate host.close.done");unsafe {grant.close_async().await.unwrap();}
        client.call_async(json!({"method":"transfer","request":{"operation":"seal_native_producer","owner":owner,"request":request_id,"producer_operation":2,"pages":[],"indices":[]}})).await.unwrap();
        eprintln!("pool-owner-gate producer.wait.done");omni_flow_data_flow_v2::sdk::wait_operation_async(&client,owner,request_id,2).await.unwrap();eprintln!("pool-owner-gate registry.close.done");pending.await.unwrap().unwrap();
        assert!(done.load(Ordering::Acquire));assert!(registry.mapping("host",None).await.is_err());
        client.finish_named_request_generation_async("mapped-producer",Some("mapped-session"),request_id,true).await.unwrap();
        let health=client.call_async(json!({"method":"health"})).await.unwrap();assert_eq!(health["global_private_reserved_pages"],0);assert_eq!(health["global_held_references"],0);assert_eq!(health["tmp_used_bytes"],0);assert_eq!(health["allocation_scheduler"]["records"],0);
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn dropped_cold_pool_mapping_observer_keeps_original_setup_and_close() {
    use std::{sync::{Arc,atomic::{AtomicBool,Ordering}},future::Future,task::Poll,os::unix::net::UnixListener};
    use omni_flow_data_flow_v2::{sdk::pool_owner::NativePoolRegistry,service::protocol::producer_socket};
    use omni_native_runtime::{io,task::submit_owned};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);c.io_timeout_ms=3000;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());let registry=NativePoolRegistry::new(client.clone());
    let original=producer_socket(&c.socket);let parked=dir.path().join("original-producer.sock");fs::rename(&original,&parked).unwrap();
    let proxy=UnixListener::bind(&original).unwrap();let accepted=Arc::new(AtomicBool::new(false));let seen=accepted.clone();let (release,held)=std::sync::mpsc::channel();
    let relay=thread::spawn(move || {
        let (mut incoming,_)=proxy.accept().unwrap();let mut frame=Vec::new();BufReader::new(incoming.try_clone().unwrap()).read_until(b'\n',&mut frame).unwrap();
        seen.store(true,Ordering::Release);held.recv_timeout(Duration::from_secs(10)).unwrap();
        // No MM descriptor was forwarded and no pointer was exposed. Reject the
        // handshake after the observer disappears; owned setup must retire it.
        incoming.write_all(b"{invalid-reply}\n").unwrap();drop(incoming);drop(proxy);(parked,original)
    });
    block_on(async {
        let mut observer=Box::pin(registry.mapping("host",None));
        std::future::poll_fn(|cx| {assert!(observer.as_mut().poll(cx).is_pending());Poll::Ready(())}).await;
        let deadline=Instant::now()+Duration::from_secs(3);
        while !accepted.load(Ordering::Acquire) {assert!(Instant::now()<deadline);io::sleep(Duration::from_millis(1)).await.unwrap();}
        drop(observer);
        let health=client.call_async(json!({"method":"health"})).await.unwrap();assert_eq!(health["allocation_scheduler"]["records"],1);
        let closing=registry.clone();let closed=submit_owned(async move {closing.close().await}).unwrap();
        io::sleep(Duration::from_millis(10)).await.unwrap();assert!(!closed.is_ready(),"close must retain the original in-progress setup");
        release.send(()).unwrap();closed.await.unwrap().unwrap();
        let (parked,original)=relay.join().unwrap();fs::remove_file(&original).unwrap();fs::rename(parked,original).unwrap();
        let health=client.call_async(json!({"method":"health"})).await.unwrap();assert_eq!(health["allocation_scheduler"]["records"],0);assert_eq!(health["global_private_reserved_pages"],0);assert_eq!(health["global_private_quarantined_pages"],0);
        assert!(registry.mapping("host",None).await.is_err());
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn failed_pool_import_retains_original_pending_retirement_and_never_recreates_mapping() {
    use std::sync::Arc;
    use std::os::unix::net::UnixListener;
    use omni_flow_data_flow_v2::{sdk::pool_owner::NativePoolRegistry,service::protocol::{producer_socket,observation_socket}};
    use omni_native_runtime::{io,task::submit_owned};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);c.io_timeout_ms=3000;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits {data_connections:1,..RpcLimits::default()}).unwrap());let registry=NativePoolRegistry::new(client.clone());
    let original=producer_socket(&c.socket);let parked=dir.path().join("original-producer.sock");fs::rename(&original,&parked).unwrap();
    let proxy=UnixListener::bind(&original).unwrap();let (release,held)=std::sync::mpsc::channel();
    let relay=thread::spawn(move || {
        let (mut incoming,_)=proxy.accept().unwrap();let mut frame=Vec::new();BufReader::new(incoming.try_clone().unwrap()).read_until(b'\n',&mut frame).unwrap();
        let mut actual=UnixStream::connect(&parked).unwrap();actual.write_all(&frame).unwrap();
        let mut reply=Vec::new();BufReader::new(actual.try_clone().unwrap()).read_until(b'\n',&mut reply).unwrap();
        assert!(serde_json::from_slice::<Value>(&reply).unwrap()["status"]=="ok");
        // Ancillary FDs were discarded without exposing a pointer or issuing
        // IO. The actual export channel stays live until its true D below.
        incoming.write_all(b"{invalid-reply}\n").unwrap();drop(incoming);
        held.recv_timeout(Duration::from_secs(10)).unwrap();actual.write_all(b"D").unwrap();drop(actual);
        drop(proxy);(parked,original)
    });
    let observed=observation_socket(&c.socket);let original_observed=dir.path().join("original-observation.sock");fs::rename(&observed,&original_observed).unwrap();
    let observation_proxy=UnixListener::bind(&observed).unwrap();
    let observation=thread::spawn(move || {
        fn frame(stream:&mut UnixStream)->Vec<u8> {
            let mut header=[0u8;20];stream.read_exact(&mut header).unwrap();assert_eq!(&header[..4],b"OMUX");
            let bytes=u32::from_be_bytes(header[16..20].try_into().unwrap()) as usize;assert!(bytes<65536);
            let mut body=vec![0;bytes];stream.read_exact(&mut body).unwrap();[header.as_slice(),body.as_slice()].concat()
        }
        let (mut consumer,_)=observation_proxy.accept().unwrap();let mut actual=UnixStream::connect(&original_observed).unwrap();
        let first=frame(&mut consumer);let request:Value=serde_json::from_slice(&first[20..]).unwrap();assert_eq!(request["method"],"observe_request_release");
        // A real error response interrupts rollback observation while the
        // original export is physically pending. It claims no release/fence.
        let error=br#"{"status":"error","kind":"io","message":"injected rollback observation failure; physical export still pending"}"#;
        let mut header=first[..20].to_vec();header[16..20].copy_from_slice(&(error.len() as u32).to_be_bytes());consumer.write_all(&header).unwrap();consumer.write_all(error).unwrap();
        // Forward subsequent bounded observe_request_release polls until released=true.
        loop {
            let next=frame(&mut consumer);actual.write_all(&next).unwrap();
            let reply=frame(&mut actual);consumer.write_all(&reply).unwrap();
            let body:Value=serde_json::from_slice(&reply[20..]).unwrap();
            if body["data"]["released"]==true {break;}
        }
        drop(consumer);drop(actual);drop(observation_proxy);(original_observed,observed)
    });
    block_on(async {
        let error=registry.mapping("host",None).await.err().expect("injected import and rollback observation failure");
        assert!(error.to_string().contains("original pool mapping request"),"{error}");
        let before=client.call_async(json!({"method":"health"})).await.unwrap();assert!(before["allocation_scheduler"]["records"].as_u64().unwrap()>0);
        let began=Instant::now();let repeated=registry.mapping("host",None).await.err().expect("old unretired owner must reject reuse");
        assert!(began.elapsed()<Duration::from_secs(1));assert_eq!(repeated.to_string(),error.to_string());
        let after=client.call_async(json!({"method":"health"})).await.unwrap();assert_eq!(before["allocation_scheduler"]["records"],after["allocation_scheduler"]["records"],"no second mapping request may be admitted");
        let closing=registry.clone();let closed=submit_owned(async move {closing.close().await}).unwrap();
        io::sleep(Duration::from_millis(10)).await.unwrap();assert!(!closed.is_ready(),"failed mapping close still owes the true original D");
        release.send(()).unwrap();closed.await.unwrap().unwrap();
        let (parked,original)=relay.join().unwrap();fs::remove_file(&original).unwrap();fs::rename(parked,original).unwrap();
        let (parked,original)=observation.join().unwrap();fs::remove_file(&original).unwrap();fs::rename(parked,original).unwrap();
        let health=client.call_async(json!({"method":"health"})).await.unwrap();assert_eq!(health["allocation_scheduler"]["records"],0);assert_eq!(health["global_private_reserved_pages"],0);assert_eq!(health["global_private_quarantined_pages"],0);
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}
#[test]
fn capacity_quorum_removes_cancelled_votes_and_never_resizes_final_capacity() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let a=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let b=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();
    let vote=|client:&RpcClient,request:u64,member:&str,pages:usize|client.call(json!({"method":"negotiate_capacity","request":{"owner":client.owner().unwrap(),"request":request,
        "name":"kv","page_size":64,"proposed_page_count":pages,"expected_member_count":2,"member_id":member}}));
    assert_eq!(vote(&a,1,"a",8).unwrap()["finalized"],false);
    a.call(json!({"method":"transfer","request":{"operation":"cancel_request","owner":a.owner().unwrap(),"request":1}})).unwrap();
    assert_eq!(vote(&b,1,"b",16).unwrap()["finalized"],false,"cancelled low proposal cannot finalize surviving owner");
    assert!(vote(&a,1,"a",8).is_err());
    assert_eq!(vote(&a,2,"a",12).unwrap()["page_count"],12);
    assert_eq!(vote(&b,1,"b",16).unwrap()["page_count"],12);
    assert!(vote(&b,1,"b",10).is_err(),"finalized backing cannot shrink on later proposal");
    a.close();b.close();
    let c2=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();
    assert_eq!(vote(&c2,1,"replacement",14).unwrap()["page_count"],12,"reconnect must preserve final physical geometry");
    c2.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn kv_only_session_ownership_survives_cancel_and_releases_at_request_end() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();
    let id=client.begin_named_request("graph-call",Some("kv-only")).unwrap();
    client.hold_session(id,"kv-only","compute","/tmp/compute").unwrap();
    let metadata=RedisMetadata::new(&redis.url,"service-test",2,Duration::from_millis(300)).unwrap();
    assert_eq!(block_on(metadata.session_subscribers("kv-only")).unwrap().len(),1);
    let owner=client.owner().unwrap();
    client.call(json!({"method":"transfer","request":{"operation":"submit_pool_mappings","owner":owner,
        "request":id,"mappings":[{"operation":1,"pool":"host"}]}})).unwrap();
    let mut mapped=unsafe {NativePool::attach(&c.socket,&PoolAttach {owner,request:id,operation:1,pool:"host".into()},0,Duration::from_secs(2))}.unwrap();
    client.cancel_named_request("graph-call",Some("kv-only")).unwrap();
    thread::sleep(Duration::from_millis(100));
    assert_eq!(block_on(metadata.session_subscribers("kv-only")).unwrap().len(),1);
    assert_eq!(client.end_named_request("graph-call",Some("kv-only"),true).unwrap()["released"],false);
    assert_eq!(client.cleanup_named_request_id("graph-call",Some("kv-only")).unwrap(),Some(id));
    assert!(client.begin_named_request("graph-call",Some("kv-only")).is_err());
    assert_eq!(block_on(metadata.session_subscribers("kv-only")).unwrap().len(),1);
    unsafe {mapped.close()}.unwrap();drop(mapped);
    let deadline=Instant::now()+Duration::from_secs(3);
    while client.end_named_request("graph-call",Some("kv-only"),true).unwrap()["released"]!=true {
        assert!(Instant::now()<deadline,"request mapping did not drain");thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(client.cleanup_named_request_id("graph-call",Some("kv-only")).unwrap(),None);
    let deadline=Instant::now()+Duration::from_secs(3);
    while !block_on(metadata.session_subscribers("kv-only")).unwrap().is_empty() {
        assert!(Instant::now()<deadline,"session hold did not drain");thread::sleep(Duration::from_millis(10));
    }
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn two_daemon_service_members_join_replace_and_master_retire_through_sdk() {
    let redis=RedisServer::start();let dirs=[tempfile::tempdir().unwrap(),tempfile::tempdir().unwrap()];
    let mut configs=[config(dirs[0].path(),true),config(dirs[1].path(),true)];
    configs[0].endpoint="pp-a".into();configs[1].endpoint="pp-b".into();
    let mut daemons=Vec::new();let mut clients=Vec::new();let mut ids=Vec::new();
    for index in 0..2 {
        let mut daemon=spawn(&configs[index],dirs[index].path(),&redis);ready(&mut daemon,&configs[index].socket);daemons.push(daemon);
        let client=RpcClient::connect(&configs[index].socket,RpcLimits::default()).unwrap();
        let id=client.begin_named_request("graph-1",Some("pp-session")).unwrap();
        client.hold_session(id,"pp-session","model","/tmp/model").unwrap();
        client.activate_session_service(id,"pp-session","graph-1:model").unwrap();ids.push(id);clients.push(client);
    }
    let state=clients[1].session_service("pp-session").unwrap();
    assert_eq!(state["hosts"].as_array().unwrap().len(),2);
    assert_eq!(state["service"]["state"],"active");assert_eq!(state["service"]["master"]["endpoint"],"pp-a");
    // Cache retirement is local to the request and is not master retirement.
    // Both members keep the same routing identity and may continue normally.
    block_on(clients[1].release_session_cache_protection_async(ids[1],"pp-session")).unwrap();
    block_on(clients[1].release_session_cache_protection_async(ids[1],"pp-session")).unwrap();
    assert_eq!(clients[1].session_service("pp-session").unwrap(),state);
    assert!(block_on(clients[1].release_session_cache_protection_async(u64::MAX,"pp-session")).is_err());
    assert!(clients[1].retire_session_service(ids[1],"pp-session","graph-1:model").is_err());
    let next=clients[1].begin_named_request("graph-2",Some("pp-session")).unwrap();
    clients[1].hold_session(next,"pp-session","model","/tmp/model").unwrap();
    clients[1].activate_session_service(next,"pp-session","graph-2:model").unwrap();
    let state=clients[0].session_service("pp-session").unwrap();assert_eq!(state["hosts"].as_array().unwrap().len(),1);
    assert_eq!(state["service"]["master"]["endpoint"],"pp-b");
    assert!(clients[0].activate_session_service(ids[0],"pp-session","graph-1:model").is_err());
    clients[0].end_named_request("graph-1",Some("pp-session"),false).unwrap();
    assert_eq!(clients[1].session_service("pp-session").unwrap()["service"]["state"],"active","old master cleanup must not retire its replacement");
    clients[1].retire_session_service(next,"pp-session","graph-2:model").unwrap();
    let state=clients[0].session_service("pp-session").unwrap();assert_eq!(state["service"]["state"],"retired");assert!(state["hosts"].as_array().unwrap().is_empty());
    for client in clients {client.close();}
    for (config,daemon) in configs.iter().zip(&mut daemons) {
        assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(daemon).success());
    }
}

#[cfg(feature="native-transfer-tests")]
#[test]
fn native_preload_subscriber_abi_deduplicates_and_request_release_drains() {
    use std::sync::Arc;
    use omni_flow_data_flow_v2::{sdk::bridge::{self,ClientBridge,ClientCommand},service::{remote::RemoteConfig,config::TransportConfig},transfer_engine::Protocol};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    let listener=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let bind=listener.local_addr().unwrap();drop(listener);
    let target=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let address=target.local_addr().unwrap();
    std::env::set_var("PRELOAD_ABI_SECRET","0123456789abcdef0123456789abcdef");
    c.endpoint=bind.to_string();c.max_host_bytes=128<<20;
    c.transport=TransportConfig::Mooncake {library:std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native transfer library").into(),host:"127.0.0.1".into(),port:0,protocol:Protocol::Tcp,timeout_ms:1000};
    c.remote=Some(RemoteConfig {preload_collection_timeout_ms:300000,bind,namespace:c.namespace.clone(),token_env:"PRELOAD_ABI_SECRET".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],max_connections:8,handshake_ms:1000,staging_pool:Some("host".into()),preload_max_metadata_bytes:65536});
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let export=bridge::export(client.clone());
    let service=unsafe {omni_native_runtime::service_abi::NativeService::import(export.table(),Arc::new(()))}.unwrap();
    let bridge=ClientBridge::new(service);let id=block_on(bridge.begin("graph",Some("session"))).unwrap();
    let second_target=std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let second_address=second_target.local_addr().unwrap();
    let route=json!({"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":address.port()},"preload_placement":"below_l1"});
    let subscribers=json!({"cache":[route.clone(),route,
        {"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":second_address.port()},"preload_placement":"below_l1"}]});
    // A valid first destination must not be installed when any later route is
    // malformed. Exercise the production ABI and the actual MM operation ledger.
    for invalid in [json!({"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":0}}),
                    json!({"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":65536}}),
                    json!({"role":"consumer","memory_manager":{"ip":"invalid","port":1234}}),
                    json!({"role":"consumer","memory_manager":{"ip":"127.0.0.1","port":1234},"preload_placement":"invalid"})] {
        let malformed=json!({"cache":[subscribers["cache"][0].clone(),invalid]});
        assert!(block_on(bridge.call(ClientCommand::PreloadSubscribers {
            name:"graph".into(),session:"session".into(),model:"fixture".into(),revision:"v1".into(),
            local_endpoint:address.to_string(),subscribers:malformed,enable_preload:true})).is_err());
        let reports=client.call(json!({"method":"transfer","request":{"operation":"poll_request",
            "owner":client.owner().unwrap(),"request":id}})).unwrap();
        assert!(reports["operations"].as_array().unwrap().is_empty(),
            "invalid destination list must not admit a partial subscription");
    }
    let threads=(0..16).map(|_|{let bridge=bridge.clone();let subscribers=subscribers.clone();let local=address.to_string();
        thread::spawn(move ||block_on(bridge.call(ClientCommand::PreloadSubscribers {name:"graph".into(),session:"session".into(),model:"fixture".into(),revision:"v1".into(),local_endpoint:local,subscribers,enable_preload:true})).unwrap())}).collect::<Vec<_>>();
    for task in threads {task.join().unwrap();}
    let reports=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":client.owner().unwrap(),"request":id}})).unwrap();
    assert_eq!(reports["operations"].as_array().unwrap().len(),2,"all ABI callers join the same two original destination intents");
    block_on(client.finish_named_request_async("graph",Some("session"),false)).unwrap();
    assert_eq!(client.cleanup_named_request_id("graph",Some("session")).unwrap(),None);
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn retired_child_name_cannot_be_rebound_while_original_parent_is_alive() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        client.begin_named_request_async("parent",Some("family")).await.unwrap();
        let children=client.begin_named_children_async("parent",Some("family"),1).await.unwrap();
        let child=&children[0];let name=child["name"].as_str().unwrap();let session=child["session"].as_str().unwrap();
        let original=child["request"].as_u64().unwrap();
        assert_eq!(client.resolve_named_request(name,Some(session)).unwrap(),original);
        client.finish_named_request_async(name,Some(session),false).await.unwrap();
        assert!(client.begin_named_request_async(name,Some(session)).await.is_err(),
            "old family must not acquire a successor through the same child name");
        client.finish_named_request_async("parent",Some("family"),false).await.unwrap();
        // The alias is reusable after the entire original family has retired.
        let successor=client.begin_named_request_async(name,Some(session)).await.unwrap();
        assert_ne!(successor,original);
        assert!(!client.named_request_is_child(name,Some(session)).unwrap());
        client.finish_named_request_async(name,Some(session),false).await.unwrap();
    });
    client.close();
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn child_family_admission_preserves_an_existing_alias_owner() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        let parent=client.begin_named_request_async("parent",Some("family")).await.unwrap();
        let owner=client.owner().unwrap();
        // Reserve the next generated child's external alias using an ordinary
        // named request. Native IDs are monotonic and remain distinct.
        let next_child=parent+2;
        let name=format!("native-child:{}:{}",owner.id,next_child);
        let session=format!("native-child:{}:{}:{}",owner.epoch,owner.id,next_child);
        let existing=client.begin_named_request_async(&name,Some(&session)).await.unwrap();
        assert!(client.begin_named_children_async("parent",Some("family"),1).await.is_err(),
            "family admission must not overwrite a different admitted request");
        assert_eq!(client.resolve_named_request(&name,Some(&session)).unwrap(),existing);
        assert_eq!(client.resolve_named_request("parent",Some("family")).unwrap(),parent);
        assert_eq!(client.named_request_children("parent",Some("family")).unwrap(),json!([]));
        // Failed preparation must not strand the parent in pending admission.
        let children=client.begin_named_children_async("parent",Some("family"),1).await.unwrap();
        assert_eq!(children.as_array().unwrap().len(),1);
        client.finish_named_children_async("parent",Some("family"),false).await.unwrap();
        client.finish_named_request_async("parent",Some("family"),false).await.unwrap();
        assert_eq!(client.resolve_named_request(&name,Some(&session)).unwrap(),existing);
        client.finish_named_request_async(&name,Some(&session),false).await.unwrap();
    });
    client.close();
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn repeated_native_release_keeps_original_mapping_fence_and_owner_identity() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let owner=client.owner().unwrap();
    let other=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let other_owner=other.owner().unwrap();
    let begin=|owner|json!({"method":"transfer","request":{"operation":"begin_request","owner":owner,"request":1}});
    client.call(begin(owner)).unwrap();other.call(begin(other_owner)).unwrap();
    client.call(json!({"method":"transfer","request":{"operation":"submit_pool_mappings","owner":owner,"request":1,"mappings":[{"operation":1,"pool":"host"}]}})).unwrap();
    let mut mapping=unsafe {NativePool::attach(&c.socket,&PoolAttach {owner,request:1,operation:1,pool:"host".into()},0,Duration::from_secs(2))}.unwrap();
    let release=json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":1}});
    for _ in 0..3 {
        assert_eq!(client.call(release.clone()).unwrap()["released"],false,
            "repeat close cannot certify an attached physical mapping drained");
        assert_eq!(client.call(json!({"method":"observe_request_release","owner":owner,"request":1,"wait_ms":1})).unwrap()["released"],false);
        assert!(client.call(begin(owner)).is_err(),"releasing identity cannot be readmitted");
        other.call(begin(other_owner)).unwrap();
        assert_eq!((mapping.bytes(),mapping.page_bytes()),(512,8));
    }
    unsafe {mapping.close()}.unwrap();drop(mapping);
    assert_eq!(block_on(client.wait_request_release_async(owner,1)).unwrap()["released"],true);
    for _ in 0..3 {
        assert_eq!(block_on(client.release_request_and_wait_async(1)).unwrap()["released"],true);
        assert!(client.call(begin(owner)).is_err(),"retired identity cannot be recreated");
        other.call(begin(other_owner)).unwrap();
    }
    block_on(other.release_request_and_wait_async(1)).unwrap();
    client.close();other.close();
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn repeatable_child_batches_share_original_parent_physical_drain() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());let owner=client.owner().unwrap();
    client.call(json!({"method":"transfer","request":{"operation":"begin_request","owner":owner,"request":1,"session":"parent"}})).unwrap();
    let admit=|batch,children:Value|json!({"method":"transfer","request":{
        "operation":"begin_request_child_batch","owner":owner,"parent":1,"batch":batch,"children":children}});
    let first=admit(1,json!([[2,"source"]]));
    let prepared=omni_flow_data_flow_v2::sdk::NativeChildBatch::prepare(client.clone(),1,1,vec![(2,"source".into())]).unwrap();
    assert_eq!(prepared.children(),&[(2,"source".into())]);
    block_on(prepared.admit_async()).unwrap();
    client.call(json!({"method":"transfer","request":{"operation":"submit_pool_mappings","owner":owner,"request":2,"mappings":[{"operation":1,"pool":"host"}]}})).unwrap();
    let mut mapped=unsafe {NativePool::attach(&c.socket,&PoolAttach {owner,request:2,operation:1,pool:"host".into()},0,Duration::from_secs(2))}.unwrap();
    assert_eq!(client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":2}})).unwrap()["released"],false);
    // A lost admission ACK can be retried while that original child drains.
    block_on(prepared.admit_async()).unwrap();
    assert!(client.call(admit(1,json!([[3,"changed"]]))).is_err());
    let second=omni_flow_data_flow_v2::sdk::NativeChildBatch::prepare(client.clone(),1,2,vec![(3,"next".into())]).unwrap();
    block_on(second.admit_async()).unwrap();
    assert_eq!(client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":1}})).unwrap()["released"],false,"parent must retain mapped source from first batch");
    assert!(client.call(admit(3,json!([[4,"late"]]))).is_err());
    unsafe {mapped.close()}.unwrap();drop(mapped);
    block_on(client.wait_request_release_async(owner,1)).unwrap();
    assert!(client.call(first).is_err(),"retired parent cannot replay admissions");
    client.close();
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn named_child_batches_replay_retired_members_without_rebinding_names() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        client.begin_named_request_async("parent",Some("session")).await.unwrap();
        let first=client.begin_named_child_batch_async("parent",Some("session"),11,vec!["session".into();2]).await.unwrap();
        assert!(first.as_array().unwrap().iter().all(|child|child["session"]=="session"));
        assert!(client.begin_named_child_batch_async("parent",Some("session"),11,vec!["different".into();2]).await.is_err());
        let child=&first[0];let name=child["name"].as_str().unwrap();let session=child["session"].as_str();
        client.end_named_request_async(name,session,false).await.unwrap();
        assert!(client.resolve_named_request(name,session).is_err());
        assert_eq!(client.begin_named_child_batch_async("parent",Some("session"),11,vec!["session".into();2]).await.unwrap(),first);
        assert!(client.resolve_named_request(name,session).is_err(),"replay must not recreate an alias");
        assert!(client.begin_named_child_batch_async("parent",Some("session"),11,vec!["session".into();3]).await.is_err());
        assert!(client.begin_named_request_async(name,session).await.is_err(),"old alias remains fenced by parent");
        client.finish_named_child_batch_async("parent",Some("session"),11,true).await.unwrap();
        assert!(client.named_request_children("parent",Some("session")).unwrap().as_array().unwrap().is_empty());
        let second=client.begin_named_child_batch_async("parent",Some("session"),12,vec!["session".into();1]).await.unwrap();
        assert_ne!(second[0]["request"],first[0]["request"]);
        assert_eq!(client.named_request_children("parent",Some("session")).unwrap().as_array().unwrap().len(),1);
        client.finish_named_children_async("parent",Some("session"),true).await.unwrap();
        assert!(client.named_request_children("parent",Some("session")).unwrap().as_array().unwrap().is_empty());
        assert!(client.begin_named_child_batch_async("parent",Some("session"),13,vec!["session".into();1]).await.is_err());
        assert!(client.resolve_named_request("parent",Some("session")).is_ok());
        client.end_named_request_async("parent",Some("session"),true).await.unwrap();
    });
    client.close();
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn ephemeral_named_input_families_bound_history_after_real_physical_retirement() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=config(dir.path(),true);
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());let owner=client.owner().unwrap();
    client.begin_named_request("parent",Some("session")).unwrap();
    let first=block_on(client.begin_named_ephemeral_child_batch_async("parent",Some("session"),1,vec!["session".into()])).unwrap();
    let child=&first[0];let name=child["name"].as_str().unwrap();let session=child["session"].as_str();let id=child["request"].as_u64().unwrap();
    client.call(json!({"method":"transfer","request":{"operation":"submit_pool_mappings","owner":owner,"request":id,"mappings":[{"operation":1,"pool":"host"}]}})).unwrap();
    // Synchronous SCM helper is outside the native IO task; the retained grant
    // remains the actual physical fence throughout logical release.
    let mut mapped=unsafe {NativePool::attach(&c.socket,&PoolAttach {owner,request:id,operation:1,pool:"host".into()},0,Duration::from_secs(2))}.unwrap();
    assert_eq!(client.end_named_request(name,session,false).unwrap()["released"],false);
    assert!(client.named_request_is_child(name,session).unwrap());
    assert_eq!(block_on(client.begin_named_ephemeral_child_batch_async("parent",Some("session"),1,vec!["session".into()])).unwrap(),first);
    unsafe {mapped.close().unwrap();}
    block_on(client.finish_named_request_async(name,session,false)).unwrap();
    assert!(!client.named_request_is_child(name,session).unwrap());
    assert!(block_on(client.begin_named_ephemeral_child_batch_async("parent",Some("session"),1,vec!["session".into()])).is_err());
    block_on(async {
        // Exceed original max_records=32 repeatedly without retaining dead
        // child roster or batch digests in either original MM/SDK owner.
        for batch in 2..98 {
            let rows=client.begin_named_ephemeral_child_batch_async("parent",Some("session"),batch,vec!["session".into();2]).await.unwrap();
            assert_eq!(client.begin_named_ephemeral_child_batch_async("parent",Some("session"),batch,vec!["session".into();2]).await.unwrap(),rows);
            client.finish_named_child_batch_async("parent",Some("session"),batch,false).await.unwrap();
            assert!(client.named_request_children("parent",Some("session")).unwrap().as_array().unwrap().is_empty());
            assert!(client.begin_named_ephemeral_child_batch_async("parent",Some("session"),batch,vec!["session".into();2]).await.is_err());
        }
        assert!(client.begin_named_child_batch_async("parent",Some("session"),99,vec!["session".into()]).await.is_err());
        assert!(client.resolve_named_request("parent",Some("session")).is_ok());
        client.finish_named_request_async("parent",Some("session"),false).await.unwrap();
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn early_kv_prefetch_adopts_matched_prefix_discards_mismatch_and_drains_on_cancel() {
    use std::sync::Arc;
    use omni_flow_data_flow_v2::{
        global_param::sequence::{content::derive_page_ids, identity::IdentityRows},
        sdk::{
            bridge::{self, ClientBridge, ClientCommand},
            kv_sequence::KvPagePlan,
            resource_prepare::{self, PrepareRequest, ResourcePrefixPolicy, ResourcePrepareSource},
            sequence::{NativeKvComponent, NativeKvConfig},
        },
    };
    let redis = RedisServer::start();
    let dir = tempfile::tempdir().unwrap();
    let c = config(dir.path(), true);
    let mut daemon = spawn(&c, dir.path(), &redis);
    ready(&mut daemon, &c.socket);
    let client = Arc::new(RpcClient::connect(&c.socket, RpcLimits::default()).unwrap());
    let export = bridge::export(client.clone());
    let service = unsafe {
        omni_native_runtime::service_abi::NativeService::import(export.table(), Arc::new(()))
    }
    .unwrap();
    let bridge = ClientBridge::new(service);

    let page_size = 4usize;
    let hashes: Vec<i128> = (100..108).collect();
    let page_ids = derive_page_ids(&hashes, page_size, None).unwrap();
    assert_eq!(page_ids.len(), 2);
    client
        .call(json!({
            "method": "initialize",
            "resource": "cache",
            "component": "kv",
            "page_id": page_ids[0],
            "pool": "host",
            "bytes": vec![42u8; 8],
        }))
        .unwrap();

    let kv_config = NativeKvConfig {
        content_lookahead: 0,
        resource: "cache".into(),
        component: "kv".into(),
        pool: Some("host".into()),
        rank: Some(omni_flow_data_flow_v2::global_param::request_refs::RankComponent {
            rank: 0,
            component: 0,
        }),
        components: vec![NativeKvComponent {
            resource: Some("cache".into()),
            component: "kv".into(),
            pool: "host".into(),
            rank: omni_flow_data_flow_v2::global_param::request_refs::RankComponent {
                rank: 0,
                component: 0,
            },
            page_stripe: None,
        }],
        independent_groups: false,
        resource_groups: vec![],
    };
    client.register_early_kv_prefetch_bindings(
        [(0u32, (kv_config.clone(), page_size))].into_iter().collect(),
    );

    block_on(async {
        let req1 = bridge.begin("req-adopt", Some("sess-1")).await.unwrap();
        bridge
            .call(ClientCommand::EarlyKvPrefetch {
                name: "req-adopt".into(),
                session: "sess-1".into(),
                dp_rank: 0,
                page_size,
                total_tokens: hashes.len(),
                page_ids: page_ids.clone(),
            })
            .await
            .unwrap();
        let plan = KvPagePlan::from_hashes(&IdentityRows::from(hashes.clone()), page_size, 0, None)
            .unwrap();
        let adopted_op = client
            .adopt_or_discard_early_kv_prefetch_async(
                "req-adopt",
                "sess-1",
                req1,
                &kv_config,
                page_size,
                plan.computed_pages(),
                hashes.len(),
                plan.kv_end(),
            )
            .await
            .unwrap()
            .expect("exact matching early KV prefetch must be adopted");
        let prepared = resource_prepare::prepare_async(
            client.clone(),
            req1,
            PrepareRequest {
                kv_options: None,
                existing_allocations: vec![],
                publication_context: None,
                session: None,
                demand_policy: None,
                serving: None,
                source: ResourcePrepareSource::ExistingPrefix {
                    match_operation: adopted_op,
                    page_ids: plan.computed_pages().to_vec(),
                    total_len: hashes.len(),
                    kv_end: plan.kv_end(),
                },
                kv: Some(kv_config.clone()),
                allocate_kv: true,
                page_size,
                allocation_budget: 0,
                prefix: ResourcePrefixPolicy::MaxAvailable {
                    limit: None,
                    min_forward_rows: 1,
                },
                demands: vec![],
            },
        )
        .await
        .unwrap();
        assert_eq!(prepared.prefix_len, page_size);
        let _ = client
            .call_async(json!({
                "method": "transfer",
                "request": {
                    "operation": "retire_native_operations",
                    "owner": client.owner().unwrap(),
                    "request": req1,
                    "operations": [adopted_op],
                }
            }))
            .await;
        if let Some(lease) = prepared.kv {
            lease.close_async().await.unwrap();
        }
        client
            .finish_named_request_async("req-adopt", Some("sess-1"), false)
            .await
            .unwrap();

        let req2 = bridge.begin("req-mismatch", Some("sess-2")).await.unwrap();
        bridge
            .call(ClientCommand::EarlyKvPrefetch {
                name: "req-mismatch".into(),
                session: "sess-2".into(),
                dp_rank: 0,
                page_size,
                total_tokens: hashes.len(),
                page_ids: page_ids.clone(),
            })
            .await
            .unwrap();
        let other_hashes: Vec<i128> = (200..208).collect();
        let other_plan =
            KvPagePlan::from_hashes(&IdentityRows::from(other_hashes.clone()), page_size, 0, None)
                .unwrap();
        let adopted_mismatch = client
            .adopt_or_discard_early_kv_prefetch_async(
                "req-mismatch",
                "sess-2",
                req2,
                &kv_config,
                page_size,
                other_plan.computed_pages(),
                other_hashes.len(),
                other_plan.kv_end(),
            )
            .await
            .unwrap();
        assert!(adopted_mismatch.is_none());
        client
            .finish_named_request_async("req-mismatch", Some("sess-2"), false)
            .await
            .unwrap();

        let _req3 = bridge.begin("req-cancel", Some("sess-3")).await.unwrap();
        bridge
            .call(ClientCommand::EarlyKvPrefetch {
                name: "req-cancel".into(),
                session: "sess-3".into(),
                dp_rank: 0,
                page_size,
                total_tokens: hashes.len(),
                page_ids: page_ids.clone(),
            })
            .await
            .unwrap();
        client
            .cancel_named_request_async("req-cancel", Some("sess-3"))
            .await
            .unwrap();
        client
            .finish_named_request_async("req-cancel", Some("sess-3"), true)
            .await
            .unwrap();

        let health = client.call_async(json!({"method": "health"})).await.unwrap();
        assert_eq!(health["global_held_references"].as_u64().unwrap_or(0), 0);
    });
    client.close();
    assert_eq!(
        request(&c.socket, json!({"method": "shutdown"})).unwrap()["status"],
        "ok"
    );
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn early_kv_prefetch_session_hold_turn1_reuses_warm_l1_and_turn2_skips_when_resident() {
    use std::sync::Arc;
    use omni_flow_data_flow_v2::{
        global_param::sequence::{content::derive_page_ids, identity::IdentityRows},
        sdk::{
            bridge::{self, ClientBridge, ClientCommand},
            kv_sequence::KvPagePlan,
            resource_prepare::{self, PrepareRequest, ResourcePrefixPolicy},
            sequence::{NativeKvComponent, NativeKvConfig},
        },
    };
    let redis = RedisServer::start();
    let dir = tempfile::tempdir().unwrap();
    let c = config(dir.path(), true);
    let mut daemon = spawn(&c, dir.path(), &redis);
    ready(&mut daemon, &c.socket);
    let client = Arc::new(RpcClient::connect(&c.socket, RpcLimits::default()).unwrap());
    let export = bridge::export(client.clone());
    let service = unsafe {
        omni_native_runtime::service_abi::NativeService::import(export.table(), Arc::new(()))
    }
    .unwrap();
    let bridge = ClientBridge::new(service);

    let page_size = 4usize;
    let hashes: Vec<i128> = (300..312).collect();
    let page_ids = derive_page_ids(&hashes, page_size, None).unwrap();
    assert_eq!(page_ids.len(), 3);
    for &pid in &page_ids[..2] {
        client
            .call(json!({
                "method": "initialize",
                "resource": "cache",
                "component": "kv",
                "page_id": pid,
                "pool": "host",
                "bytes": vec![77u8; 8],
            }))
            .unwrap();
    }
    let kv_config = NativeKvConfig {
        content_lookahead: 0,
        resource: "cache".into(),
        component: "kv".into(),
        pool: Some("host".into()),
        rank: Some(omni_flow_data_flow_v2::global_param::request_refs::RankComponent {
            rank: 0,
            component: 0,
        }),
        components: vec![NativeKvComponent {
            resource: Some("cache".into()),
            component: "kv".into(),
            pool: "host".into(),
            rank: omni_flow_data_flow_v2::global_param::request_refs::RankComponent {
                rank: 0,
                component: 0,
            },
            page_stripe: None,
        }],
        independent_groups: false,
        resource_groups: vec![],
    };
    client.register_early_kv_prefetch_bindings(
        [(0u32, (kv_config.clone(), page_size))].into_iter().collect(),
    );

    block_on(async {
        // Turn 1 (`session_hold`): graph-call request (`gc-turn1`) submits
        // EarlyKvPrefetch while distinct residency request (`residency-1`)
        // runs `resource_prepare` against warm pinned L1 pages.
        let _gc1 = bridge.begin("gc-turn1", Some("sess-hold")).await.unwrap();
        let res1 = client
            .begin_named_request_async("compute-residency-1", Some("sess-hold"))
            .await
            .unwrap();
        bridge
            .call(ClientCommand::EarlyKvPrefetch {
                name: "gc-turn1".into(),
                session: "sess-hold".into(),
                dp_rank: 0,
                page_size,
                total_tokens: hashes.len(),
                page_ids: page_ids.clone(),
            })
            .await
            .unwrap();
        let plan = KvPagePlan::from_hashes(&IdentityRows::from(hashes.clone()), page_size, 0, None)
            .unwrap();
        let warm_guard = client
            .wait_or_discard_early_kv_prefetch_for_warm_l1_async(
                "gc-turn1",
                "sess-hold",
                &kv_config,
                page_size,
                plan.computed_pages(),
                hashes.len(),
                plan.kv_end(),
            )
            .await
            .unwrap()
            .expect("session_hold Turn 1 must preserve warm L1 guard across distinct residency request");

        let prepared = resource_prepare::prepare_async(
            client.clone(),
            res1,
            PrepareRequest {
                kv_options: None,
                existing_allocations: vec![],
                publication_context: None,
                session: None,
                serving: None,
                source: plan.resource_prepare_source(),
                kv: Some(kv_config.clone()),
                allocate_kv: true,
                page_size,
                allocation_budget: 0,
                prefix: ResourcePrefixPolicy::MaxAvailable {
                    limit: Some(hashes.len() - 1),
                    min_forward_rows: 1,
                },
                demands: vec![],
                demand_policy: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(prepared.raw["kv_hit_len"].as_u64(), Some((2 * page_size) as u64));
        client.release_early_kv_prefetch_warm_l1_async(warm_guard).await;
        if let Some(lease) = prepared.kv {
            lease.close_async().await.unwrap();
        }
        client
            .finish_named_request_async("gc-turn1", Some("sess-hold"), false)
            .await
            .unwrap();

        // Turn 2 (`session_hold` active resident): Inbound EarlyKvPrefetch MUST skip
        // completely without submitting any prefix match RPC.
        client.mark_resident_session_active("sess-hold");
        let _gc2 = bridge.begin("gc-turn2", Some("sess-hold")).await.unwrap();
        bridge
            .call(ClientCommand::EarlyKvPrefetch {
                name: "gc-turn2".into(),
                session: "sess-hold".into(),
                dp_rank: 0,
                page_size,
                total_tokens: hashes.len(),
                page_ids: page_ids.clone(),
            })
            .await
            .unwrap();
        let turn2_guard = client
            .wait_or_discard_early_kv_prefetch_for_warm_l1_async(
                "gc-turn2",
                "sess-hold",
                &kv_config,
                page_size,
                plan.computed_pages(),
                hashes.len(),
                plan.kv_end(),
            )
            .await
            .unwrap();
        assert!(
            turn2_guard.is_none(),
            "Turn 2 active resident session must skip EarlyKvPrefetch"
        );
        client
            .finish_named_request_async("gc-turn2", Some("sess-hold"), false)
            .await
            .unwrap();

        // After residency reset/release, a fresh turn re-enables EarlyKvPrefetch.
        client.mark_resident_session_inactive("sess-hold");
        client
            .finish_named_request_async("compute-residency-1", Some("sess-hold"), false)
            .await
            .unwrap();
        let _gc3 = bridge.begin("gc-turn3", Some("sess-hold")).await.unwrap();
        bridge
            .call(ClientCommand::EarlyKvPrefetch {
                name: "gc-turn3".into(),
                session: "sess-hold".into(),
                dp_rank: 0,
                page_size,
                total_tokens: hashes.len(),
                page_ids: page_ids.clone(),
            })
            .await
            .unwrap();
        let turn3_guard = client
            .wait_or_discard_early_kv_prefetch_for_warm_l1_async(
                "gc-turn3",
                "sess-hold",
                &kv_config,
                page_size,
                plan.computed_pages(),
                hashes.len(),
                plan.kv_end(),
            )
            .await
            .unwrap()
            .expect("session after residency release must re-enable EarlyKvPrefetch");
        client.release_early_kv_prefetch_warm_l1_async(turn3_guard).await;
        client
            .finish_named_request_async("gc-turn3", Some("sess-hold"), false)
            .await
            .unwrap();

        let health = client.call_async(json!({"method": "health"})).await.unwrap();
        assert_eq!(health["global_held_references"].as_u64().unwrap_or(0), 0);
    });
    client.close();
    assert_eq!(
        request(&c.socket, json!({"method": "shutdown"})).unwrap()["status"],
        "ok"
    );
    assert!(exit_status(&mut daemon).success());
}

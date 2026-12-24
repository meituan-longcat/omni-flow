//! Two overlapping requests in one producer process share the same GPU pool.
use super::*;
fn wait(socket:&Path,owner:&Value,request_id:u64,wanted:&str)->Value {
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let response=poll(socket,owner,request_id);let status=&response["data"]["operations"][1]["status"];
        if status["state"]==wanted {return status.clone();}
        assert!(Instant::now()<deadline,"expected {wanted}: {response}");thread::sleep(Duration::from_millis(1));
    }
}
fn run(mode:&str) {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    let ordinal=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").unwrap().parse().unwrap();
    config.max_host_bytes+=4*1024*1024;config.io_timeout_ms=3000;
    config.pools.push(PoolConfig {name:"gpu".into(),slots:2,page_bytes:8,storage:PoolStorage::device(ordinal,omni_flow_data_flow_v2::memory::DeviceKind::Cuda),reserved_prefix_slots:0});
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    let owner=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let token=owner.token();let owner_json=json!(token);
    for id in [1,2] {
        let alloc=private_alloc::submit(&config.socket,owner_json.clone(),id,vec![private_alloc::private(1,"gpu",vec![],1)]);
        assert_eq!(alloc["status"],"ok","{alloc}");wait_state(&config.socket,&owner_json,id,"prepared");
        let submitted=control(&config.socket,json!({"operation":"submit_native_producer","owner":token,"request":id,
            "producer_operation":2,"allocation_operation":1,
            "ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]}],
            "pages":[{"resource":"cache","component":"kv","page_id":20+id}]}));
        assert_eq!(submitted["status"],"ok","{submitted}");
    }
    // Concurrent first lookup/import, not merely sequential map reuse.
    let barrier=std::sync::Arc::new(std::sync::Barrier::new(2));
    let workers:Vec<_>=[1,2].into_iter().map(|request| {
        let socket=config.socket.clone();let barrier=barrier.clone();
        thread::spawn(move || {barrier.wait();unsafe {attach(&socket,&ProducerAttach {owner:token,request,operation:2,
            participant:RankComponent {rank:0,component:0}},ordinal,Duration::from_secs(3))}.unwrap()})
    }).collect();
    let mut grants=workers.into_iter().map(|w|w.join().unwrap());let mut a=grants.next().unwrap();let mut b=grants.next().unwrap();
    let mut first=cuda::Stream::new(ordinal);let second=cuda::Stream::new(ordinal);first.block();
    unsafe {
        for view in a.views().unwrap() {first.fill(view.address,61,view.bytes);}
        a.record_completion(first.stream).unwrap();
        for view in b.views().unwrap() {second.fill(view.address,62,view.bytes);}
        b.record_completion(second.stream).unwrap();
    }
    assert!(a.poll().is_pending());
    if mode=="cancel" {assert_eq!(end(&config.socket,&owner_json,1,"cancel_request")["status"],"ok");}
    if mode=="abandon" {drop(a);} else {
        // Healthy request completes without waiting for the other request's
        // event, and releasing its mapping reference must not unmap A's memory.
        cuda::ready(||b.poll()).unwrap();wait(&config.socket,&owner_json,2,"native_produced");
        assert!(a.poll().is_pending());first.open();cuda::ready(||a.poll()).unwrap();
        wait(&config.socket,&owner_json,1,if mode=="cancel" {"cancelled"} else {"native_produced"});
    }
    if mode=="abandon" {
        first.open();cuda::ready(||b.poll()).unwrap();wait(&config.socket,&owner_json,2,"native_produced");
        assert_eq!(wait(&config.socket,&owner_json,1,"failed")["quarantined"],true);
    }
    drop(first);drop(second);drop(b);
    for (id,value) in [(2,62),(1,61)] {
        if id==1 && mode!="success" {continue;}
        let read=request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":20+id,"pool":"gpu"})).unwrap();
        assert_eq!(read["data"]["bytes"],json!(vec![value;8]),"{read}");
        assert_eq!(end(&config.socket,&owner_json,id,"release_request")["status"],"ok");
        let evicted=request(&config.socket,json!({"method":"evict","resource":"cache","component":"kv","page_id":20+id,"pool":"gpu"})).unwrap();
        assert_eq!(evicted["status"],"ok","{evicted}");
    }
    if mode=="abandon" {
        assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["kind"],"busy");return;
    }
    if mode=="cancel" {assert_eq!(end(&config.socket,&owner_json,1,"release_request")["status"],"ok");}
    // Re-import after last close; slot reuse and repeated grants, same handle.
    for id in 3..6 {
        assert_eq!(private_alloc::submit(&config.socket,owner_json.clone(),id,vec![private_alloc::private(1,"gpu",vec![],1)])["status"],"ok");
        wait_state(&config.socket,&owner_json,id,"prepared");
        assert_eq!(control(&config.socket,json!({"operation":"submit_native_producer","owner":token,"request":id,
            "producer_operation":2,"allocation_operation":1,"ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]}],
            "pages":[{"resource":"cache","component":"kv","page_id":20+id}]}))["status"],"ok");
        let mut grant=unsafe {attach(&config.socket,&ProducerAttach {owner:token,request:id,operation:2,
            participant:RankComponent {rank:0,component:0}},ordinal,Duration::from_secs(3))}.unwrap();
        let stream=cuda::Stream::new(ordinal);
        unsafe {for view in grant.views().unwrap() {stream.fill(view.address,63,view.bytes);}grant.record_completion(stream.stream).unwrap();}
        cuda::ready(||grant.poll()).unwrap();wait(&config.socket,&owner_json,id,"native_produced");
        assert_eq!(end(&config.socket,&owner_json,id,"release_request")["status"],"ok");
        assert_eq!(request(&config.socket,json!({"method":"evict","resource":"cache","component":"kv","page_id":20+id,"pool":"gpu"})).unwrap()["status"],"ok");
    }
    drop(owner);assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}
#[test]
fn same_process_overlapping_grants_complete_and_reimport() {
    if cuda::isolated("native_producer::shared_mapping::same_process_overlapping_grants_complete_and_reimport") {run("success");}
}
#[test]
fn same_process_cancel_one_request_preserves_other_mapping() {
    if cuda::isolated("native_producer::shared_mapping::same_process_cancel_one_request_preserves_other_mapping") {run("cancel");}
}
#[test]
fn same_process_abandoned_grant_does_not_unmap_live_request() {
    if cuda::isolated("native_producer::shared_mapping::same_process_abandoned_grant_does_not_unmap_live_request") {run("abandon");}
}

//! Real Host producer grant and same-operation content sealing; no fake fence.
use super::*;
use super::private_alloc::{control,poll,wait_state,end};
use omni_flow_data_flow_v2::{service::protocol::HostAttach,global_param::request_refs::RankComponent};

#[test]
fn grouped_native_seal_resolves_all_components_before_any_seal_and_replays_legacy() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=config(dir.path(),true);
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    let handle=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner=handle.token();
    assert_eq!(control(&config.socket,json!({"operation":"submit_allocation","owner":owner,"request":1,
        "items":[private_alloc::private(1,"host",vec![],2)]}))["status"],"ok");
    wait_state(&config.socket,&json!(owner),1,"prepared");
    for (operation,index,value) in [(2,0,71),(3,1,93)] {
        assert_eq!(control(&config.socket,json!({"operation":"submit_native_producer","owner":owner,"request":1,
            "producer_operation":operation,"allocation_operation":1,"ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[index]}],"pages":[]}))["status"],"ok");
        let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&config.socket,&HostAttach {
            host:true,owner,request:1,operation,participant:RankComponent {rank:0,component:0}},Duration::from_secs(2))}.unwrap();
        unsafe {for view in grant.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,value,view.bytes);}grant.close().unwrap();}
    }
    let grouped=|component:&str|json!({"producer_operation":3,"page_groups":[{"resource":"cache","component":component,"page_ids":[u64::MAX]}],"indices":[0]});
    let first=json!({"producer_operation":2,"page_groups":[{"resource":"cache","component":"kv","page_ids":[0]}],"indices":[0]});
    let bad=control(&config.socket,json!({"operation":"seal_native_producer_batch","owner":owner,"request":1,"items":[first.clone(),grouped("missing-component")]}));
    assert_ne!(bad["status"],"ok","{bad}");
    let pending=poll(&config.socket,&json!(owner),1);
    assert!(pending["data"]["operations"].as_array().unwrap().iter().filter(|r|r["operation"]==2).all(|r|r["status"]["state"]!="native_produced"),"invalid tail must not seal the first producer");
    let reply=control(&config.socket,json!({"operation":"seal_native_producer_batch","owner":owner,"request":1,"items":[first,grouped("kv")]}));
    assert_eq!(reply["status"],"ok","{reply}");
    let deadline=Instant::now()+Duration::from_secs(4);
    loop {
        let response=poll(&config.socket,&json!(owner),1);
        let completed=response["data"]["operations"].as_array().unwrap().iter().filter(|r|r["status"]["state"]=="native_produced").count();
        if completed==2 {break;}
        assert!(Instant::now()<deadline,"{response}");thread::sleep(Duration::from_millis(1));
    }
    for (page,value) in [(0,71),(u64::MAX,93)] {
        assert_eq!(request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":page,"pool":"host"})).unwrap()["data"]["bytes"],json!(vec![value;8]));
    }
    let legacy=json!({"producer_operation":2,"pages":[{"resource":"cache","component":"kv","page_id":0}],"indices":[0]});
    assert_eq!(control(&config.socket,json!({"operation":"seal_native_producer_batch","owner":owner,"request":1,"items":[legacy,grouped("kv")]}))["status"],"ok");
    assert_eq!(end(&config.socket,&json!(owner),1,"release_request")["data"]["released"],true);drop(handle);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn completed_duplicate_host_producer_reuses_canonical_replica() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=config(dir.path(),true);
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    let handle=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner=handle.token();
    for request_id in 1..=2 {
        assert_eq!(control(&config.socket,json!({"operation":"submit_allocation","owner":owner,"request":request_id,
            "items":[private_alloc::private(1,"host",vec![],1)]}))["status"],"ok");
        wait_state(&config.socket,&json!(owner),request_id,"prepared");
        assert_eq!(control(&config.socket,json!({"operation":"submit_native_producer","owner":owner,"request":request_id,
            "producer_operation":2,"allocation_operation":1,"ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]}],"pages":[]}))["status"],"ok");
        let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&config.socket,&HostAttach {
            host:true,owner,request:request_id,operation:2,participant:RankComponent {rank:0,component:0}},Duration::from_secs(2))}.unwrap();
        unsafe {for view in grant.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,73,view.bytes);}grant.close().unwrap();}
        assert_eq!(control(&config.socket,json!({"operation":"seal_native_producer","owner":owner,"request":request_id,
            "producer_operation":2,"pages":[{"resource":"cache","component":"kv","page_id":91}]}))["status"],"ok");
        let deadline=Instant::now()+Duration::from_secs(4);
        loop {
            let response=poll(&config.socket,&json!(owner),request_id);
            if response["data"]["operations"][1]["status"]["state"]=="native_produced" {break;}
            assert!(Instant::now()<deadline,"{response}");thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":91,"pool":"host"})).unwrap()["data"]["bytes"],json!(vec![73;8]));
        assert_eq!(end(&config.socket,&json!(owner),request_id,"release_request")["data"]["released"],true);
    }
    drop(handle);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

fn run(cancel:bool,abandon:bool,staged:bool) {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=config(dir.path(),!staged);
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    let handle=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let token=handle.token();let owner=json!(token);
    assert_eq!(control(&config.socket,json!({"operation":"submit_allocation","owner":token,"request":1,
        "items":[private_alloc::private(1,"host",vec![],1)]}))["status"],"ok");
    let allocated=wait_state(&config.socket,&owner,1,"prepared");
    assert_eq!(allocated["data"]["operations"][0]["status"]["assignment"]["private_slots"].as_array().unwrap().len(),1);
    assert_eq!(control(&config.socket,json!({"operation":"submit_native_producer","owner":token,"request":1,
        "producer_operation":2,"allocation_operation":1,"ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]}],"pages":[],"request_staging":staged}))["status"],"ok");
    let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&config.socket,
        &HostAttach {host:true,owner:token,request:1,operation:2,participant:RankComponent {rank:0,component:0}},Duration::from_secs(2))}.unwrap();
    unsafe {let views=grant.views().unwrap();std::ptr::write_bytes(views[0].address as *mut u8,73,views[0].bytes);}
    if cancel {assert_eq!(end(&config.socket,&owner,1,"cancel_request")["status"],"ok");}
    if abandon {drop(grant);} else {unsafe {grant.close().unwrap();}}
    let seal=json!({"operation":"seal_native_producer","owner":token,"request":1,"producer_operation":2,
        "pages":[{"resource":"cache","component":"kv","page_id":91}]});
    if !cancel && !abandon {
        // CPU completion alone must not invent a content identity or publish.
        assert_ne!(poll(&config.socket,&owner,1)["data"]["operations"][1]["status"]["state"],"native_produced");
        assert_eq!(control(&config.socket,seal)["status"],"ok");
    }
    let deadline=Instant::now()+Duration::from_secs(4);
    loop {
        let response=poll(&config.socket,&owner,1);let state=&response["data"]["operations"][1]["status"];
        if state["state"]==if abandon {"failed"} else if cancel {"cancelled"} else {"native_produced"} {
            if abandon {assert_eq!(state["quarantined"],true);return;}
            break;
        }
        assert!(Instant::now()<deadline,"producer drain: {response}");thread::sleep(Duration::from_millis(1));
    }
    if !cancel {
        let read=request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":91,"pool":"host"})).unwrap();
        // With relaxed independent publication, completed immutable pages enter
        // cache ownership immediately upon producer seal.
        assert_eq!(read["data"]["bytes"],json!(vec![73;8]),"{read}");
    }
    assert_eq!(end(&config.socket,&owner,1,"release_request")["data"]["released"],true);
    drop(handle);
    if staged {
        let evict=request(&config.socket,json!({"method":"evict","resource":"cache","component":"kv","page_id":91,"pool":"host"})).unwrap();
        assert_eq!(evict["status"],"ok","released request must no longer pin page: {evict}");
        let deadline=Instant::now()+Duration::from_secs(4);
        loop {
            let write=request(&config.socket,json!({"method":"initialize","resource":"cache","component":"kv","page_id":91,"pool":"host","bytes":vec![9;8]})).unwrap();
            if write["status"]=="ok" {break;}
            assert!(Instant::now()<deadline,"re-initialize after eviction failed: {write}");thread::sleep(Duration::from_millis(10));
        }
    }
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}
#[test] fn host_write_completion_waits_for_same_operation_seal() {run(false,false,false);}
#[test] fn unsealed_host_write_cancel_drains_real_close() {run(true,false,false);}
#[test] fn unsealed_host_write_eof_is_not_completion() {run(false,true,false);}
#[test] fn unpublished_nonrecomputable_input_retires_after_request_release() {run(false,false,true);}

#[test]
fn subset_seal_preserves_unpublished_scratch_for_next_forward() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=config(dir.path(),true);
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    let handle=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner=handle.token();
    assert_eq!(control(&config.socket,json!({"operation":"submit_allocation","owner":owner,"request":1,
        "items":[private_alloc::private(1,"host",vec![],2)]}))["status"],"ok");
    wait_state(&config.socket,&json!(owner),1,"prepared");
    for (operation,selected,sealed,page,value) in [(2,vec![0,1],vec![0],81,7),(3,vec![1],vec![0],82,9)] {
        let reply=control(&config.socket,json!({"operation":"submit_native_producer","owner":owner,"request":1,
            "producer_operation":operation,"allocation_operation":1,"ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":selected}],"pages":[]}));
        assert_eq!(reply["status"],"ok","{reply}");
        let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&config.socket,
            &HostAttach {host:true,owner,request:1,operation,participant:RankComponent {rank:0,component:0}},Duration::from_secs(2))}.unwrap();
        unsafe {for view in grant.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,value,view.bytes);}grant.close().unwrap();}
        let reply=control(&config.socket,json!({"operation":"seal_native_producer","owner":owner,"request":1,"producer_operation":operation,
            "indices":sealed,"pages":[{"resource":"cache","component":"kv","page_id":page}]}));assert_eq!(reply["status"],"ok","{reply}");
        let deadline=Instant::now()+Duration::from_secs(4);
        loop {
            let reply=poll(&config.socket,&json!(owner),1);
            let status=&reply["data"]["operations"].as_array().unwrap().iter().find(|r|r["operation"]==operation).unwrap()["status"];
            if status["state"]=="native_produced" {assert_eq!(status["pages"].as_array().unwrap().len(),1);break;}
            assert_ne!(status["state"],"failed","{status}");assert!(Instant::now()<deadline,"{reply}");thread::sleep(Duration::from_millis(1));
        }
        let read=request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":page,"pool":"host"})).unwrap();
        assert_eq!(read["data"]["bytes"],json!(vec![value;8]));
    }
    assert_eq!(end(&config.socket,&json!(owner),1,"release_request")["data"]["released"],true);drop(handle);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn one_producer_supports_more_than_256_pages_across_bounded_rank_lanes() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.pools[0].slots=320;config.transfers.max_records=512;config.transfers.max_active_bytes=4096;config.max_host_bytes=32*1024*1024;config.max_frame_bytes=1024*1024;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    let handle=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner=handle.token();
    let branches=(0..2).map(|i|json!({"branch":i,"resource":"cache","component":"kv","source":"host","target":"host","read_page_ids":[],"cow_page_ids":[],"scratch_pages":150})).collect::<Vec<_>>();
    assert_eq!(control(&config.socket,json!({"operation":"submit_allocation_groups","owner":owner,"request":1,"items":[{"operation":1,"branches":branches}]}))["status"],"ok");
    wait_state(&config.socket,&json!(owner),1,"prepared_group");
    let ranks=(0..2).map(|i|json!({"participant":{"rank":i,"component":0},"branch":i,"indices":(0..150).collect::<Vec<_>>()})).collect::<Vec<_>>();
    let submitted=control(&config.socket,json!({"operation":"submit_native_producer","owner":owner,"request":1,"producer_operation":2,"allocation_operation":1,"ranks":ranks,"pages":[]}));assert_eq!(submitted["status"],"ok","{submitted}");
    for rank in 0..2 {
        let mut grant=unsafe {omni_flow_data_flow_v2::sdk::host::attach(&config.socket,&HostAttach {host:true,owner,request:1,operation:2,participant:RankComponent {rank,component:0}},Duration::from_secs(2))}.unwrap();
        unsafe {let views=grant.views().unwrap();assert_eq!(views.len(),150);for view in views {std::ptr::write_bytes(view.address as *mut u8,rank as u8+60,view.bytes);}grant.close().unwrap();}
    }
    let reply=control(&config.socket,json!({"operation":"seal_native_producer","owner":owner,"request":1,"producer_operation":2,"pages":(0..300).map(|i|json!({"resource":"cache","component":"kv","page_id":i})).collect::<Vec<_>>() }));assert_eq!(reply["status"],"ok","{reply}");
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let reply=poll(&config.socket,&json!(owner),1);let status=&reply["data"]["operations"][1]["status"];
        if status["state"]=="native_produced" {assert_eq!(status["pages"].as_array().unwrap().len(),300);break;}
        assert_ne!(status["state"],"failed","{status}");assert!(Instant::now()<deadline,"{reply}");thread::sleep(Duration::from_millis(1));
    }
    for (page,value) in [(0,60),(299,61)] {
        let read=request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":page,"pool":"host"})).unwrap();assert_eq!(read["data"]["bytes"],json!(vec![value;8]));
    }
    assert_eq!(end(&config.socket,&json!(owner),1,"release_request")["data"]["released"],true);drop(handle);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}


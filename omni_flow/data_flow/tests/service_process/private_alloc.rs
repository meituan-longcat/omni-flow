//! Full daemon submit -> capacity wait -> wake/poll -> request/owner cleanup.
use super::*;

pub(super) fn private(operation:u64,target:&str,cow:Vec<u64>,scratch:usize)->Value {
    json!({"operation":operation,"resource":"cache","component":"kv","source":"host",
        "target":target,"read_page_ids":[],"cow_page_ids":cow,"scratch_pages":scratch})
}
pub(super) fn control(socket:&Path,body:Value)->Value {request(socket,json!({"method":"transfer","request":body})).unwrap()}
pub(super) fn submit(socket:&Path,owner:Value,id:u64,items:Vec<Value>)->Value {
    control(socket,json!({"operation":"submit_allocation","owner":owner,"request":id,"items":items}))
}
pub(super) fn poll(socket:&Path,owner:&Value,id:u64)->Value {
    control(socket,json!({"operation":"poll_request","owner":owner,"request":id}))
}
pub(super) fn wait_state(socket:&Path,owner:&Value,id:u64,state:&str)->Value {
    let deadline=Instant::now()+Duration::from_secs(3);
    loop {
        let result=poll(socket,owner,id);assert_eq!(result["status"],"ok","{result}");
        let status=&result["data"]["operations"][0]["status"];
        if status["state"]==state {return result;}
        assert_ne!(status["state"],"failed","{result}");
        assert!(Instant::now()<deadline,"expected {state}: {result}");thread::sleep(Duration::from_millis(1));
    }
}
pub(super) fn end(socket:&Path,owner:&Value,id:u64,operation:&str)->Value {
    control(socket,json!({"operation":operation,"owner":owner,"request":id}))
}
pub(super) fn held(socket:&Path)->u64 {
    request(socket,json!({"method":"health"})).unwrap()["data"]["global_private_reserved_pages"].as_u64().unwrap()
}

#[test]
fn combined_allocation_installs_prefix_only_after_capacity_and_ends_as_one_request() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.pools[0].slots=4;config.workers=1;config.transfers.workers=1;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    let handle=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner=json!(handle.token());
    let prefix_read=|id| request(&config.socket,json!({"method":"global","request":{"operation":"read",
        "owner":owner,"request":id,"items":[{"resource":"cache","component":"kv","page_id":1,"pool":"host"}]}})).unwrap();
    let mut item=private(1,"host",vec![1],1);item["read_page_ids"]=json!([1,1]);
    assert_eq!(submit(&config.socket,owner.clone(),1,vec![item.clone()])["status"],"ok");
    let prepared=wait_state(&config.socket,&owner,1,"prepared");
    assert_eq!(prepared["data"]["operations"][0]["status"]["read_pages"],2);
    assert_eq!(prefix_read(1)["data"]["pages"],json!([vec![1,2,3,4,5,6,7,8]]));
    assert_eq!(submit(&config.socket,owner.clone(),2,vec![item])["status"],"ok");
    wait_state(&config.socket,&owner,2,"waiting_capacity");
    assert_eq!(prefix_read(2)["kind"],"not_found");assert_eq!(held(&config.socket),2);
    assert_eq!(end(&config.socket,&owner,1,"release_request")["data"]["released"],true);
    wait_state(&config.socket,&owner,2,"prepared");assert_eq!(prefix_read(2)["status"],"ok");
    assert_eq!(end(&config.socket,&owner,2,"cancel_request")["status"],"ok");
    assert_eq!(prefix_read(2)["kind"],"cancelled");
    let health=request(&config.socket,json!({"method":"health"})).unwrap();
    assert_eq!(health["data"]["global_held_references"],0);assert_eq!(held(&config.socket),0);
    // Pure read reuses the same operation route, has no alloc/copy requirement.
    let mut read_only=private(1,"host",vec![],0);read_only["read_page_ids"]=json!([1]);
    assert_eq!(submit(&config.socket,owner.clone(),3,vec![read_only])["status"],"ok");
    assert_eq!(wait_state(&config.socket,&owner,3,"prepared")["data"]["operations"][0]["status"]["pages"],0);
    assert_eq!(held(&config.socket),0);drop(handle);
    let deadline=Instant::now()+Duration::from_secs(3);
    while request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"]!=0 {
        assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(request(&config.socket,page_request("evict","host")).unwrap()["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn private_capacity_wait_wakes_after_release_and_does_not_occupy_rpc_or_other_pool() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.pools[0].slots=4;config.pools[1].slots=2;config.transfers.workers=1;config.workers=1;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    let handle=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner=json!(handle.token());
    let first=private(1,"ssd",vec![1],1);
    assert_eq!(submit(&config.socket,owner.clone(),1,vec![first.clone()])["status"],"ok");
    let prepared=wait_state(&config.socket,&owner,1,"prepared");
    assert_eq!(prepared["data"]["operations"][0]["status"]["pages"],2);
    assert!(prepared["data"]["operations"][0]["status"].get("allocation").is_none());assert_eq!(held(&config.socket),2);
    // COW is private, never a published target. Its immutable source can now be
    // evicted, and exact operation replay must not inspect/copy it again.
    assert_eq!(request(&config.socket,page_request("read","ssd")).unwrap()["kind"],"not_found");
    assert_eq!(request(&config.socket,page_request("evict","host")).unwrap()["status"],"ok");
    assert_eq!(submit(&config.socket,owner.clone(),1,vec![first])["data"]["operations"][0]["status"]["state"],"prepared");
    assert_eq!(submit(&config.socket,owner.clone(),2,vec![private(1,"ssd",vec![],2)])["status"],"ok");
    wait_state(&config.socket,&owner,2,"waiting_capacity");assert_eq!(held(&config.socket),2);
    // Single physical worker + single RPC worker: both remain available while
    // request 2 waits for capacity; neither a timeout nor repeated submit is used.
    initialize(&config.socket);
    assert_eq!(submit(&config.socket,owner.clone(),3,vec![private(1,"host",vec![],1)])["status"],"ok");
    wait_state(&config.socket,&owner,3,"prepared");assert_eq!(held(&config.socket),3);
    assert_eq!(end(&config.socket,&owner,3,"release_request")["data"]["released"],true);
    assert_eq!(poll(&config.socket,&owner,2)["data"]["operations"][0]["status"]["state"],"waiting_capacity");
    assert_eq!(end(&config.socket,&owner,1,"release_request")["data"]["released"],true);
    wait_state(&config.socket,&owner,2,"prepared");assert_eq!(held(&config.socket),2);
    assert_eq!(end(&config.socket,&owner,2,"cancel_request")["status"],"ok");assert_eq!(held(&config.socket),0);
    assert_eq!(end(&config.socket,&owner,2,"release_request")["data"]["released"],true);
    assert_eq!(submit(&config.socket,owner.clone(),2,vec![private(1,"ssd",vec![],2)])["kind"],"stale");
    // Owner loss cleans prepared reservations through the SAME aggregate guard.
    assert_eq!(submit(&config.socket,owner.clone(),4,vec![private(1,"ssd",vec![],2)])["status"],"ok");
    wait_state(&config.socket,&owner,4,"prepared");drop(handle);
    let deadline=Instant::now()+Duration::from_secs(3);
    while held(&config.socket)!=0 {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));}
    let mut init=page_request("initialize","ssd");init["page_id"]=json!(99);init["bytes"]=json!(vec![9;8]);
    assert_eq!(request(&config.socket,init).unwrap()["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn private_and_copy_share_operation_identity_and_waiting_owner_eof_releases_admission() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.pools[1].slots=1;config.transfers.workers=1;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    let handle=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner=json!(handle.token());
    let copy=json!({"operation":7,"transfer":{"resource":"cache","component":"kv","page_id":1,
        "source":"host","target":"ssd","kind":"demand","retire_source":false}});
    assert_eq!(control(&config.socket,json!({"operation":"submit_request","owner":owner,"request":1,"items":[copy]}))["status"],"ok");
    wait_state(&config.socket,&owner,1,"complete");
    // Copy/private do not have separate operation ID namespaces. One conflicting
    // member rejects the entire append, including the otherwise valid first item.
    assert_eq!(submit(&config.socket,owner.clone(),1,vec![private(8,"host",vec![],1),private(7,"host",vec![],1)])["kind"],"invalid");
    assert_eq!(poll(&config.socket,&owner,1)["data"]["operations"].as_array().unwrap().len(),1);assert_eq!(held(&config.socket),0);
    assert_eq!(submit(&config.socket,owner.clone(),1,vec![private(8,"host",vec![],1)])["status"],"ok");
    let deadline=Instant::now()+Duration::from_secs(3);
    while poll(&config.socket,&owner,1)["data"]["operations"][1]["status"]["state"]!="prepared" {
        assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(end(&config.socket,&owner,1,"release_request")["data"]["released"],true);assert_eq!(held(&config.socket),0);
    assert_eq!(request(&config.socket,page_request("read","ssd")).unwrap()["status"],"ok"); // cache survives release
    // Permanent oversize is rejected, never an endless capacity waiter.
    assert_eq!(submit(&config.socket,owner.clone(),2,vec![private(1,"ssd",vec![],65)])["kind"],"exhausted");
    // Capacity pressure can now reclaim an idle cached page. Hold a real
    // request reader to exercise the waiting-owner cleanup boundary instead.
    let mut read=private(1,"ssd",vec![],0);read["source"]=json!("ssd");read["read_page_ids"]=json!([1]);
    assert_eq!(submit(&config.socket,owner.clone(),3,vec![read])["status"],"ok");
    wait_state(&config.socket,&owner,3,"prepared");
    assert_eq!(submit(&config.socket,owner.clone(),2,vec![private(1,"ssd",vec![],1)])["status"],"ok");
    wait_state(&config.socket,&owner,2,"waiting_capacity");drop(handle);
    let deadline=Instant::now()+Duration::from_secs(3);
    while poll(&config.socket,&owner,2)["kind"]!="stale" {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));}
    assert_eq!(held(&config.socket),0);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn admission_pressure_tracks_live_waiters_without_releasing_held_slots() {
    use omni_flow_data_flow_v2::sdk::{RpcClient,RpcLimits};
    use std::sync::Arc;
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.pools[0].slots=2;config.pools[1].slots=2;config.transfers.workers=1;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    let holder=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner=json!(holder.token());
    let waiter=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let waiting=json!(waiter.token());
    let client=Arc::new(RpcClient::connect(&config.socket,RpcLimits::default()).unwrap());
    let exported=omni_flow_data_flow_v2::sdk::bridge::export(client.clone());
    let service=unsafe {omni_native_runtime::service_abi::NativeService::import(exported.table(),Arc::new(()))}.unwrap();
    let bridge=omni_flow_data_flow_v2::sdk::bridge::ClientBridge::new(service);
    let check=||omni_native_runtime::task::block_on(bridge.call(omni_flow_data_flow_v2::sdk::bridge::ClientCommand::CheckAdmission {check_history:true,check_kv:true,tmp_bytes:None,recovery_ns:60_000_000_000}));
    let probe=|pool| {
        let reply=request(&config.socket,json!({"method":"admission_pressure","recovery_ns":60_000_000_000u64,"pools":[pool]})).unwrap();
        assert_eq!(reply["status"],"ok","{reply}");
        reply["data"]["blocked"].as_array().unwrap().len()
    };
    assert_eq!(submit(&config.socket,owner.clone(),1,vec![private(1,"ssd",vec![],2)])["status"],"ok");
    wait_state(&config.socket,&owner,1,"prepared");
    assert_eq!(probe("ssd"),0,"full without a failed demand does not latch busy");
    initialize(&config.socket);
    assert_eq!(control(&config.socket,json!({"operation":"submit_request","owner":owner,"request":6,
        "items":[{"operation":1,"transfer":{"resource":"cache","component":"kv","page_id":1,
            "source":"host","target":"ssd","kind":"preload","retire_source":false}}]}))["status"],"ok");
    wait_state(&config.socket,&owner,6,"waiting_capacity");
    assert_eq!(probe("ssd"),0,"background preload must not close foreground admission");
    assert_eq!(end(&config.socket,&owner,6,"cancel_request")["status"],"ok");
    for id in [2,3] {assert_eq!(submit(&config.socket,waiting.clone(),id,vec![private(1,"ssd",vec![],1)])["status"],"ok");}
    wait_state(&config.socket,&waiting,2,"waiting_capacity");
    assert_eq!(probe("ssd"),1);assert_eq!(probe("host"),0);
    assert!(check().is_ok(),"unbound clients do not inherit other pools' pressure");
    let binding=client.bind_admission_pools([(false,"ssd".into())]);
    let second_binding=client.bind_admission_pools([(false,"ssd".into())]);
    assert!(matches!(check(),Err(omni_flow_data_flow_v2::DataFlowError::Busy(_))));
    drop(binding);
    assert!(check().is_err(),"one binding drop must not unbind another caller");
    assert_eq!(end(&config.socket,&waiting,2,"cancel_request")["status"],"ok");
    wait_state(&config.socket,&waiting,3,"waiting_capacity");
    assert_eq!(probe("ssd"),1,"cancel cannot clear another waiter");
    drop(waiter);
    let deadline=Instant::now()+Duration::from_secs(3);
    while probe("ssd")!=0 {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));}
    assert!(check().is_ok());assert_eq!(held(&config.socket),2,"pressure cleanup is not a physical release");
    // A new waiter recovers through the allocator's original free notification.
    assert_eq!(submit(&config.socket,owner.clone(),4,vec![private(1,"ssd",vec![],2)])["status"],"ok");
    wait_state(&config.socket,&owner,4,"waiting_capacity");assert_eq!(probe("ssd"),1);
    drop(second_binding);assert!(check().is_ok());
    let binding=client.bind_admission_pools([(false,"ssd".into())]);assert!(check().is_err());
    assert_eq!(end(&config.socket,&owner,1,"release_request")["data"]["released"],true);
    wait_state(&config.socket,&owner,4,"prepared");assert!(check().is_ok());
    assert_eq!(end(&config.socket,&owner,4,"release_request")["data"]["released"],true);
    assert_eq!(submit(&config.socket,owner.clone(),5,vec![private(1,"ssd",vec![],3)])["kind"],"exhausted");
    assert_eq!(probe("ssd"),0,"permanent oversize is not pressure");
    drop(binding);drop(bridge);drop(exported);drop(client);drop(holder);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

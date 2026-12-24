//! Same group protocol against the real Redis-backed daemon and native SDK.
use super::*;
use super::private_alloc::{private,control,submit,poll,wait_state,end,held};
use omni_flow_data_flow_v2::service::config::TransportConfig;

fn run_group(transport:TransportConfig) {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.transport=transport;config.pools[0].slots=4;config.pools[1].slots=2;
    config.workers=1;config.transfers.workers=1;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    let a=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner_a=json!(a.token());
    let b=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let owner_b=json!(b.token());
    let branches=json!([
        {"branch":11,"resource":"cache","component":"kv","source":"host","target":"host",
            "read_page_ids":[1,1],"cow_page_ids":[1],"scratch_pages":1},
        {"branch":22,"resource":"cache","component":"kv","source":"host","target":"ssd",
            "read_page_ids":[],"cow_page_ids":[1],"scratch_pages":1}
    ]);
    let grouped=|owner:&Value,id,branches:Value|control(&config.socket,json!({
        "operation":"submit_allocation_groups","owner":owner,"request":id,
        "items":[{"operation":1,"branches":branches}]}));
    assert_eq!(submit(&config.socket,owner_a.clone(),1,vec![private(1,"ssd",vec![],1)])["status"],"ok");
    wait_state(&config.socket,&owner_a,1,"prepared");
    assert_eq!(grouped(&owner_b,1,branches.clone())["status"],"ok");
    wait_state(&config.socket,&owner_b,1,"waiting_capacity");assert_eq!(held(&config.socket),1);
    let prefix_read=request(&config.socket,json!({"method":"global","request":{"operation":"read",
        "owner":owner_b,"request":1,"items":[{"resource":"cache","component":"kv","page_id":1,"pool":"host"}]}})).unwrap();
    assert_eq!(prefix_read["kind"],"not_found","no partial prefix installation while waiting");
    // Entire first pool is still available while the second pool is blocked.
    assert_eq!(submit(&config.socket,owner_a.clone(),2,vec![private(1,"host",vec![],3)])["status"],"ok");
    wait_state(&config.socket,&owner_a,2,"prepared");
    assert_eq!(end(&config.socket,&owner_a,2,"release_request")["status"],"ok");
    wait_state(&config.socket,&owner_b,1,"waiting_capacity");
    assert_eq!(end(&config.socket,&owner_a,1,"release_request")["status"],"ok");
    let ready=wait_state(&config.socket,&owner_b,1,"prepared_group");
    let report=&ready["data"]["operations"][0]["status"];
    let mut geometry=report["branches"].clone();
    for branch in geometry.as_array_mut().unwrap() {branch.as_object_mut().unwrap().remove("assignment");}
    assert_eq!(geometry,json!([
        {"branch":11,"read_pages":2,"pages":2,"page_bytes":8},
        {"branch":22,"read_pages":0,"pages":2,"page_bytes":8}]));
    for (index,reads) in [(0,2),(1,0)] {
        let assignment=&report["branches"][index]["assignment"];
        assert_eq!(assignment["read_slots"].as_array().unwrap().len(),reads);
        assert_eq!(assignment["private_slots"].as_array().unwrap().len(),1);
        assert_ne!(assignment["cow_slot"],assignment["private_slots"][0]);
    }
    assert_eq!(held(&config.socket),4);
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"],1);
    assert_eq!(grouped(&owner_b,1,branches.clone())["data"]["operations"][0]["status"]["state"],"prepared_group");
    let mut changed=branches.clone();changed[0]["branch"]=json!(22);
    assert_eq!(grouped(&owner_b,1,changed.clone())["kind"],"invalid");
    assert_eq!(grouped(&owner_b,99,changed)["kind"],"invalid");
    assert_eq!(poll(&config.socket,&owner_b,99)["kind"],"not_found");
    assert_eq!(end(&config.socket,&owner_b,1,"cancel_request")["status"],"ok");assert_eq!(held(&config.socket),0);
    assert_eq!(end(&config.socket,&owner_b,1,"release_request")["status"],"ok");
    assert_eq!(submit(&config.socket,owner_a.clone(),3,vec![private(1,"ssd",vec![],1)])["status"],"ok");
    wait_state(&config.socket,&owner_a,3,"prepared");
    assert_eq!(grouped(&owner_b,2,branches.clone())["status"],"ok");
    wait_state(&config.socket,&owner_b,2,"waiting_capacity");drop(b);
    let deadline=Instant::now()+Duration::from_secs(3);
    while poll(&config.socket,&owner_b,2)["kind"]!="stale" {assert!(Instant::now()<deadline);thread::yield_now();}
    assert_eq!(held(&config.socket),1,"EOF must not release another owner's reservation");
    assert_eq!(end(&config.socket,&owner_a,3,"release_request")["status"],"ok");
    assert_eq!(grouped(&owner_a,4,branches)["status"],"ok");wait_state(&config.socket,&owner_a,4,"prepared_group");drop(a);
    let deadline=Instant::now()+Duration::from_secs(3);
    while held(&config.socket)!=0 {assert!(Instant::now()<deadline);thread::yield_now();}
    // Check actual reuse, not just accounting; source cache still exists.
    for (pool,ids) in [("host",vec![2,3,4]),("ssd",vec![5,6])] {
        for id in ids {
            let mut init=page_request("initialize",pool);init["page_id"]=json!(id);init["bytes"]=json!(vec![9;8]);
            let result=request(&config.socket,init).unwrap();assert_eq!(result["status"],"ok","{result}");
        }
    }
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn grouped_daemon_admission_wait_cancel_and_owner_eof() { run_group(TransportConfig::Local); }

#[cfg(feature="native-transfer-tests")]
#[test]
fn native_grouped_daemon_admission_wait_cancel_and_owner_eof() {
    use omni_flow_data_flow_v2::transfer_engine::Protocol;
    let protocol=match std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").unwrap().as_str() {
        "tcp"=>Protocol::Tcp,"rdma"=>Protocol::Rdma,_=>panic!("explicit native protocol required"),
    };
    run_group(TransportConfig::Mooncake {library:std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap().into(),
        host:std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap(),port:0,protocol,timeout_ms:5000});
}

#[test]
fn request_slot_override_is_rejected_without_allocating_or_evicting() {
    for (field,value) in [("same_slots",json!(true)),("same_slot_groups",json!([[0,1]])),("publication_groups",json!([[0],[1]]))] {
        let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();
        let mut config=config(dir.path(),true);
        config.resources[0].components=vec!["a".into(),"b".into()];
        for (pool,name) in config.pools.iter_mut().zip(["a","b"]) {
            pool.name=name.into();pool.slots=4;pool.storage=PoolStorage::Host;
        }
        let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
        let page=|method:&str,pool:&str,id:u64| {
            let mut body=json!({"method":method,"resource":"cache","component":pool,"pool":pool,"page_id":id});
            if method=="initialize" {body["bytes"]=json!(vec![id as u8;8]);}
            let reply=request(&config.socket,body).unwrap();assert_eq!(reply["status"],"ok","{reply}");
        };
        for id in [1,2] {page("initialize","a",id);}
        for id in [1,2,3] {page("initialize","b",id);}
        for id in [1,2] {page("evict","b",id);}
        // Distinct free inventories cannot authorize a request to invent
        // either shared slot ownership or a partial publication partition.
        let owner_handle=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
        let owner=json!(owner_handle.token());
        let branches:Vec<_>=["a","b"].into_iter().enumerate().map(|(i,name)|json!({
            "branch":i,"resource":"cache","component":name,"source":name,"target":name,
            "read_page_ids":[],"cow_page_ids":[],"scratch_pages":2})).collect();
        let mut item=json!({"operation":1,"branches":branches,"aligned":true});item[field]=value;
        let reply=control(&config.socket,json!({"operation":"submit_allocation_groups","owner":owner,"request":1,
            "items":[item]}));
        assert_ne!(reply["status"],"ok","{reply}");
        assert_eq!(held(&config.socket),0);
        assert_eq!(end(&config.socket,&owner,1,"release_request")["status"],"ok");
    }
}

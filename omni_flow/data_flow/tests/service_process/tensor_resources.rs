use super::*;
use omni_flow_data_flow_v2::{sdk::{RpcClient,RpcLimits,host},service::{protocol::HostAttach,registry::PoolDomain},global_param::request_refs::RankComponent};
fn tensor_config(dir:&Path)->ServiceConfig {
    let mut c=config(dir,true);c.provider_ttl_ms=10000;c.tmp.max_cache_entries=4;
    for (name,domain) in [("tmp-tensors",PoolDomain::Tmp),("weight-tensors",PoolDomain::Weight)] {
        c.pools.push(PoolConfig {name:name.into(),slots:4,page_bytes:32,storage:PoolStorage::Host,reserved_prefix_slots:0});c.pool_domains.insert(name.into(),domain);
    }
    c
}
fn wait_operation(client:&RpcClient,request:u64,operation:u64)->Value {
    let owner=client.owner().unwrap();let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let value=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request}})).unwrap();
        let found=value["operations"].as_array().unwrap().iter().find(|v|v["operation"]==operation).unwrap();
        let state=found["status"]["state"].as_str().unwrap();
        if matches!(state,"tensor_ready"|"cancelled"|"failed") {return found["status"].clone();}
        assert!(Instant::now()<deadline,"{value}");thread::sleep(Duration::from_millis(1));
    }
}
fn attach(socket:&Path,client:&RpcClient,request:u64,operation:u64)->host::HostGrant {
    unsafe {host::attach(socket,&HostAttach {owner:client.owner().unwrap(),request,operation,participant:RankComponent {rank:0,component:0},host:true},Duration::from_secs(2))}.unwrap()
}
#[test]
fn daemon_typed_tmp_host_scm_batch_handoff_cache_and_reader_cancel_lifetime() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=tensor_config(dir.path());
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let producer=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let consumer=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();
    let owner=producer.owner().unwrap();let target=consumer.owner().unwrap();
    let submit=json!({"method":"tmp","request":{"operation":"submit_tensor","owner":owner,"request":1,"operation_id":1,"pool":"tmp-tensors",
        "names":["x","y"],"specs":[{"dtype":"u8","shape":[4]},{"dtype":"u8","shape":[4]}]}});
    producer.call(submit.clone()).unwrap();producer.call(submit).unwrap();
    let mut writer=attach(&c.socket,&producer,1,1);assert!(!writer.read_only());
    unsafe {let views=writer.views().unwrap();assert_eq!(views.len(),2);assert_ne!(views[0].address,views[1].address);
        std::ptr::copy_nonoverlapping([1u8,2,3,4].as_ptr(),views[0].address as *mut u8,4);
        std::ptr::copy_nonoverlapping([5u8,6,7,8].as_ptr(),views[1].address as *mut u8,4);}
    assert!(producer.call(json!({"method":"tmp","request":{"operation":"read_tensor","owner":owner,"request":1,"name":"x"}})).is_err());
    assert!(producer.call(json!({"method":"tmp","request":{"operation":"borrow_tensors","owner":owner,"request":1,"operation_id":9,"pool":"tmp-tensors","names":["x","y"],"return_layout":true}})).is_err());
    unsafe {writer.close()}.unwrap();drop(writer);assert_eq!(wait_operation(&producer,1,1)["state"],"tensor_ready");
    producer.call(json!({"method":"tmp","request":{"operation":"publish_tensor_cache","owner":owner,"request":1,"operation_id":2,"items":[{"name":"x","key":"k","aux":"metadata"}]}})).unwrap();
    assert_eq!(wait_operation(&producer,1,2)["state"],"tensor_ready");
    producer.call(json!({"method":"tmp","request":{"operation":"transfer_tensors","owner":owner,"request":1,"operation_id":3,"targets":[{"owner":target,"request":1,"names":[["x","input-x"],["y","input-y"]]}],"moving":true}})).unwrap();
    assert_eq!(wait_operation(&producer,1,3)["state"],"tensor_ready");producer.close();
    let borrowed=consumer.call(json!({"method":"tmp","request":{"operation":"borrow_tensors","owner":target,"request":1,"operation_id":1,"pool":"tmp-tensors","names":["input-x","input-y"],"return_layout":true}})).unwrap();
    let described=consumer.call(json!({"method":"tmp","request":{"operation":"read_tensors","owner":target,"request":1,"names":["input-x","input-y"]}})).unwrap();
    assert_eq!(borrowed["layouts"],described["layouts"]);
    let replay=consumer.call(json!({"method":"tmp","request":{"operation":"borrow_tensors","owner":target,"request":1,"operation_id":1,"pool":"tmp-tensors","names":["input-x","input-y"],"return_layout":true}})).unwrap();
    assert!(replay["layouts"].is_null());
    let legacy=consumer.call(json!({"method":"tmp","request":{"operation":"borrow_tensors","owner":target,"request":1,"operation_id":1,"pool":"tmp-tensors","names":["input-x","input-y"]}})).unwrap();
    assert!(legacy.get("layouts").is_none());
    let mut reader=attach(&c.socket,&consumer,1,1);assert!(reader.read_only());
    unsafe {let views=reader.views().unwrap();assert_eq!(std::slice::from_raw_parts(views[0].address as *const u8,4),[1,2,3,4]);assert_eq!(std::slice::from_raw_parts(views[1].address as *const u8,4),[5,6,7,8]);}
    consumer.call(json!({"method":"transfer","request":{"operation":"cancel_request","owner":target,"request":1}})).unwrap();
    assert!(consumer.call(json!({"method":"tmp","request":{"operation":"borrow_tensors","owner":target,"request":1,"operation_id":2,"pool":"tmp-tensors","names":["input-x"],"return_layout":true}})).is_err());
    assert_eq!(request(&c.socket,json!({"method":"health"})).unwrap()["data"]["tmp_used_bytes"],64);
    unsafe {reader.close()}.unwrap();drop(reader);assert_eq!(wait_operation(&consumer,1,1)["state"],"cancelled");
    consumer.call(json!({"method":"transfer","request":{"operation":"release_request","owner":target,"request":1}})).unwrap();
    consumer.call(json!({"method":"tmp","request":{"operation":"evict_cache","keys":["k"]}})).unwrap();
    consumer.close();wait_tmp_empty(&c.socket);assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}
#[test]
fn daemon_typed_weight_host_scm_ready_is_shared_after_loader_owner_exit() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=tensor_config(dir.path());
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let loader=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let owner=loader.owner().unwrap();
    let call=|body:Value|loader.call(json!({"method":"cpu_weight","request":body}));
    let token=call(json!({"operation":"acquire_tensor_load_lock","owner":owner,"pool":"weight-tensors"})).unwrap()["token"].clone();
    assert_eq!(token,call(json!({"operation":"acquire_tensor_load_lock","owner":owner,"pool":"weight-tensors"})).unwrap()["token"]);
    let key=json!({"model":"same-checkpoint","revision":"r","tensor":"shared-y"});let spec=json!({"dtype":"u8","shape":[4]});
    let ticket=call(json!({"operation":"begin_tensor","token":token,"key":key,"pool":"weight-tensors","spec":spec})).unwrap()["ticket"].clone();
    call(json!({"operation":"submit_tensor","owner":owner,"request":1,"operation_id":1,"key":key,"pool":"weight-tensors","ticket":ticket,"spec":spec})).unwrap();
    let mut writer=attach(&c.socket,&loader,1,1);unsafe {let view=writer.views().unwrap()[0];std::ptr::copy_nonoverlapping([9u8,8,7,6].as_ptr(),view.address as *mut u8,4);writer.close().unwrap();}drop(writer);
    assert_eq!(wait_operation(&loader,1,1)["state"],"tensor_ready");loader.close();
    let follower=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let owner=follower.owner().unwrap();
    follower.call(json!({"method":"cpu_weight","request":{"operation":"borrow_tensor","owner":owner,"request":1,"operation_id":1,"key":key,"pool":"weight-tensors","spec":spec}})).unwrap();
    let mut reader=attach(&c.socket,&follower,1,1);assert!(reader.read_only());unsafe {let view=reader.views().unwrap()[0];assert_eq!(std::slice::from_raw_parts(view.address as *const u8,4),[9,8,7,6]);reader.close().unwrap();}drop(reader);
    assert_eq!(wait_operation(&follower,1,1)["state"],"tensor_ready");assert_eq!(request(&c.socket,json!({"method":"health"})).unwrap()["data"]["weight_used_bytes"],32);
    follower.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_tmp_capacity_observation_releases_rpc_workers_and_resumes_original_job() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=tensor_config(dir.path());
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let owner=client.owner().unwrap();
    let submit=|request,bytes|client.call(json!({"method":"tmp","request":{"operation":"submit_tensor",
        "owner":owner,"request":request,"operation_id":1,"pool":"tmp-tensors","names":["x"],
        "specs":[{"dtype":"u8","shape":[bytes]}]}})).unwrap();
    assert_eq!(submit(1,128)["producer_pending"],false);
    let mut grant=attach(&c.socket,&client,1,1);
    unsafe {grant.views().unwrap();grant.close().unwrap();}drop(grant);
    assert_eq!(wait_operation(&client,1,1)["state"],"tensor_ready");
    assert_eq!(submit(2,32)["producer_pending"],true);
    let reply=client.call(json!({"method":"observe_tensor_producer","owner":owner,"request":2,"operation":1,"wait_ms":10})).unwrap();
    assert!(reply["views"].is_null());
    assert!(client.call(json!({"method":"observe_tensor_producer","owner":owner,"request":2,"operation":1,"wait_ms":1001})).is_err());
    let observer={let client=client.clone();thread::spawn(move ||omni_native_runtime::task::block_on(client.tensor_producer_layout_async(owner,2,1)))};
    // Releasing the holder uses the independent control/data lanes while the
    // observation remains pending, even when no physical slot is available.
    assert_eq!(request(&c.socket,json!({"method":"health"})).unwrap()["status"],"ok");
    client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":1}})).unwrap();
    assert_eq!(observer.join().unwrap().unwrap()["views"].as_array().unwrap().len(),1);
    let mut grant=attach(&c.socket,&client,2,1);
    unsafe {let view=grant.views().unwrap()[0];std::ptr::write_bytes(view.address as *mut u8,42,32);grant.close().unwrap();}drop(grant);
    assert_eq!(wait_operation(&client,2,1)["state"],"tensor_ready");
    client.close();wait_tmp_empty(&c.socket);
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_blob_capacity_wait_and_impossible_growth_preserve_business_quota() {
    use omni_flow_data_flow_v2::{sdk::blob::BlobStore,types::DataFlowError};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=tensor_config(dir.path());
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let first=client.begin_named_request("blob-holder",None).unwrap();let second=client.begin_named_request("blob-waiter",None).unwrap();
    let store=BlobStore::new(client.clone(),"tmp-tensors".into(),4096).unwrap();
    let holder=store.scope(first).unwrap();holder.put("video","video/mp4",&[7;128],"holder-video").unwrap();
    assert_eq!(store.used_bytes(),128);
    assert!(matches!(holder.put("audio","audio/wav",&[1],"overflow-audio"),Err(DataFlowError::Exhausted(_))));
    assert_eq!(store.used_bytes(),128,"pre-admission rejection must roll back the separate business quota");
    let waiter=store.scope(second).unwrap();let owner=client.owner().unwrap();
    let (done,result)=std::sync::mpsc::channel();
    let task={let waiter=waiter.clone();thread::spawn(move ||{done.send(waiter.put("audio","audio/wav",&[42;32],"waiter-audio")).unwrap();})};
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let reports=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":second}})).unwrap();
        if reports["operations"].as_array().unwrap().iter().any(|r|r["status"]["state"]=="waiting_capacity") {break;}
        assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(1));
    }
    assert!(matches!(result.try_recv(),Err(std::sync::mpsc::TryRecvError::Empty)));
    holder.release().unwrap();
    let reference=result.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();task.join().unwrap();
    assert_eq!(waiter.read(&reference).unwrap(),vec![42;32]);
    waiter.release().unwrap();assert_eq!(store.used_bytes(),0);store.close().unwrap();client.close();
    wait_tmp_empty(&c.socket);assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_multiplex_observation_does_not_hide_ready_receipt_behind_capacity_wait() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let c=tensor_config(dir.path());
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits {data_connections:1,..RpcLimits::default()}).unwrap());
    let owner=client.owner().unwrap();
    for (request_id,bytes) in [(1,128),(2,32)] {
        let reply=client.call(json!({"method":"tmp","request":{"operation":"submit_tensor",
            "owner":owner,"request":request_id,"operation_id":1,"pool":"tmp-tensors","names":["x"],
            "specs":[{"dtype":"u8","shape":[bytes]}]}})).unwrap();
        assert_eq!(reply["producer_pending"],request_id==2);
        if request_id==1 {
            let mut grant=attach(&c.socket,&client,1,1);
            unsafe {grant.views().unwrap();grant.close().unwrap();}drop(grant);
            assert_eq!(wait_operation(&client,1,1)["state"],"tensor_ready");
        }
    }
    // An indefinite subscription and an already-complete receipt share one
    // multiplex connection; readiness does not depend on a polling quantum.
    let pending=client.clone();let (started,seen)=std::sync::mpsc::channel();
    let waiter=thread::spawn(move || {
        started.send(()).unwrap();
        omni_native_runtime::task::block_on(pending.observe_operations_async(owner,2,&[1])).unwrap()
    });
    seen.recv_timeout(Duration::from_secs(2)).unwrap();
    thread::sleep(Duration::from_millis(50));
    let begin=Instant::now();
    let ready=omni_native_runtime::task::block_on(client.observe_operations_async(owner,1,&[1])).unwrap();
    assert_eq!(ready["operations"][0]["status"]["state"],"tensor_ready");
    assert!(begin.elapsed()<Duration::from_millis(500),"ready receipt hidden behind unrelated allocation");
    assert!(!waiter.is_finished(),"blocked allocation must remain pending without snapshot polling");
    // Releasing physical capacity resumes the same authoritative operation.
    client.call(json!({"method":"transfer","request":{"operation":"release_request","owner":owner,"request":1}})).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(client.tensor_producer_layout_async(owner,2,1)).unwrap()["views"].as_array().unwrap().len(),1);
    let mut grant=attach(&c.socket,&client,2,1);
    unsafe {grant.views().unwrap();grant.close().unwrap();}drop(grant);
    assert_eq!(wait_operation(&client,2,1)["state"],"tensor_ready");
    let pending=waiter.join().unwrap();
    assert_eq!(pending["operations"][0]["operation"],1);
    assert_eq!(pending["operations"][0]["status"]["state"],"tensor_ready");
    client.close();wait_tmp_empty(&c.socket);
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_tmp_background_demotion_survives_hot_eviction_and_promotes_from_ssd() {
    let redis = RedisServer::start();
    let dir = tempfile::tempdir().unwrap();
    let ssd_dir = dir.path().join("tmp-ssd");
    std::fs::create_dir_all(&ssd_dir).unwrap();
    let mut c = config(dir.path(), true);
    c.provider_ttl_ms = 10000;
    c.tmp.capacity_bytes = 2 * 32 + 8 * 32;
    c.tmp.max_output_bytes = 2 * 32;
    c.tmp.max_cache_entries = 16;
    c.pools.push(PoolConfig {
        name: "tmp-hot".into(),
        slots: 2,
        page_bytes: 32,
        storage: PoolStorage::Host,
        reserved_prefix_slots: 0,
    });
    c.pools.push(PoolConfig {
        name: "tmp-ssd".into(),
        slots: 8,
        page_bytes: 32,
        storage: PoolStorage::File {
            directory: ssd_dir,
            volume: "tmp-ssd-vol".into(),
            durability: omni_flow_data_flow_v2::memory::FileDurability::Buffered,
        },
        reserved_prefix_slots: 0,
    });
    c.pool_domains.insert("tmp-hot".into(), PoolDomain::Tmp);
    c.pool_domains.insert("tmp-ssd".into(), PoolDomain::Tmp);
    c.tmp_cache_tiers = vec!["tmp-ssd".into()];

    let mut daemon = spawn(&c, dir.path(), &redis);
    ready(&mut daemon, &c.socket);
    let producer = RpcClient::connect(&c.socket, RpcLimits::default()).unwrap();
    let consumer = RpcClient::connect(&c.socket, RpcLimits::default()).unwrap();
    let p_owner = producer.owner().unwrap();
    let c_owner = consumer.owner().unwrap();

    // 1. Producer writes and publishes `img:k1` into small 2-slot hot pool.
    producer.call(json!({"method":"tmp","request":{
        "operation":"submit_tensor","owner":p_owner,"request":1,"operation_id":1,
        "pool":"tmp-hot","names":["emb"],"specs":[{"dtype":"u8","shape":[4]}],
        "bytes":[[11,22,33,44]]
    }})).unwrap();
    assert_eq!(wait_operation(&producer, 1, 1)["state"], "tensor_ready");
    producer.call(json!({"method":"tmp","request":{
        "operation":"publish_tensor_cache","owner":p_owner,"request":1,"operation_id":2,
        "items":[{"name":"emb","key":"img:k1","aux":{"tokens":4}}]
    }})).unwrap();
    assert_eq!(wait_operation(&producer, 1, 2)["state"], "tensor_ready");
    producer.call(json!({"method":"transfer","request":{
        "operation":"release_request","owner":p_owner,"request":1
    }})).unwrap();

    // 2. Wait for background demotion worker to replicate `img:k1` onto `tmp-ssd`.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let health = request(&c.socket, json!({"method":"health"})).unwrap()["data"].clone();
        if health["tmp_cached_entries"].as_u64() == Some(2) {
            break;
        }
        assert!(Instant::now() < deadline, "background demotion did not replicate to tmp-ssd: {health}");
        thread::sleep(Duration::from_millis(10));
    }

    // 3. Fill both slots of `tmp-hot` so `img:k1` is evicted from `tmp-hot`.
    producer.call(json!({"method":"tmp","request":{
        "operation":"submit_tensor","owner":p_owner,"request":2,"operation_id":1,
        "pool":"tmp-hot","names":["fill0","fill1"],
        "specs":[{"dtype":"u8","shape":[4]},{"dtype":"u8","shape":[4]}],
        "bytes":[[1,2,3,4],[5,6,7,8]]
    }})).unwrap();
    assert_eq!(wait_operation(&producer, 2, 1)["state"], "tensor_ready");
    producer.call(json!({"method":"transfer","request":{
        "operation":"release_request","owner":p_owner,"request":2
    }})).unwrap();

    // 4. Consumer queries `img:k1` preferring `tmp-hot`: hot was evicted, so it hits `tmp-ssd`!
    consumer.call(json!({"method":"tmp","request":{
        "operation":"query_tensor_cache","owner":c_owner,"request":10,"operation_id":1,
        "items":[[{"name":"cold_hit","key":"img:k1","preferred_pools":["tmp-hot"]},{"dtype":"u8","shape":[4]}]]
    }})).unwrap();
    let hit_status = wait_operation(&consumer, 10, 1);
    assert_eq!(hit_status["state"], "tensor_ready");
    let hit = &hit_status["receipt"]["cache_hits"][0];
    assert_eq!(hit["hit"], true);
    assert_eq!(hit["pool"], "tmp-ssd");
    assert_eq!(hit["aux"], json!({"tokens": 4}));

    // 5. Promote locally from `tmp-ssd` back into `tmp-hot` via `copy_tensors` and verify exact bytes!
    let layout = consumer.call(json!({"method":"tmp","request":{
        "operation":"read_tensor","owner":c_owner,"request":10,"name":"cold_hit"
    }})).unwrap();
    consumer.call(json!({"method":"tmp","request":{
        "operation":"copy_tensors","owner":c_owner,"request":10,"operation_id":2,
        "source":c_owner,"source_request":10,"names":[["cold_hit","promoted"]],
        "expected":[layout["binding"]],"pool":"tmp-hot"
    }})).unwrap();
    assert_eq!(wait_operation(&consumer, 10, 2)["state"], "tensor_ready");
    consumer.call(json!({"method":"tmp","request":{
        "operation":"release_names","owner":c_owner,"request":10,"names":["cold_hit"]
    }})).unwrap();
    consumer.call(json!({"method":"tmp","request":{
        "operation":"borrow_tensors","owner":c_owner,"request":10,"operation_id":3,
        "pool":"tmp-hot","names":["promoted"]
    }})).unwrap();
    let mut grant = attach(&c.socket, &consumer, 10, 3);
    let views = unsafe { grant.views().unwrap() };
    let bytes = unsafe { std::slice::from_raw_parts(views[0].address as *const u8, 4) }.to_vec();
    unsafe { grant.close().unwrap(); }
    drop(grant);
    assert_eq!(bytes, vec![11, 22, 33, 44]);
    consumer.call(json!({"method":"transfer","request":{
        "operation":"release_request","owner":c_owner,"request":10
    }})).unwrap();
    producer.close();
    consumer.close();
    assert_eq!(request(&c.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

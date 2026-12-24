//! Real canonical grants with the Compute exact-block writer, not a mock copy.
use super::*;
use omni_flow_data_flow_v2::{sdk::{RpcClient,RpcLimits,grant::{attach_backend_async,Backend}},
    service::{protocol::ProducerAttach,registry::PoolDomain},global_param::request_refs::RankComponent,core::layout::DType};
use omni_flow_llm_engine::slot::{SlotWorker,SlotSource,Plan};
use std::sync::Arc;
use super::private_alloc::{control,submit,private,wait_state,end};
#[cfg(feature="native-device-tests")]
#[path="../support/cuda_producer.rs"] mod cuda;
fn producer(socket:&Path,owner:omni_flow_data_flow_v2::lifecycle::OwnerToken,id:u64,pool:&str,page:u64)->ProducerAttach {
    assert_eq!(submit(socket,json!(owner),id,vec![private(1,pool,vec![],1)])["status"],"ok");
    wait_state(socket,&json!(owner),id,"prepared");
    assert_eq!(control(socket,json!({"operation":"submit_native_producer","owner":owner,"request":id,
        "producer_operation":2,"allocation_operation":1,"ranks":[{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]}],
        "pages":[{"resource":"cache","component":"kv","page_id":page}]}))["status"],"ok");
    ProducerAttach {owner,request:id,operation:2,participant:RankComponent {rank:0,component:0}}
}
fn target(cap:&ProducerAttach,field:&str,device:&str)->Value {json!({"capability":cap,"field":field,"dtype":"u8","post_shape":[1],
    "page_size":8,"first_page":0,"pages":1,"logical_pages":[0],"start":0,"end":8,"device":device})}
fn setup(dir:&Path,gpu:Option<u32>)->ServiceConfig {
    let mut c=config(dir,true);c.io_timeout_ms=3000;c.max_host_bytes+=8*1024*1024;
    c.pools.push(PoolConfig {name:"outputs".into(),slots:4,page_bytes:8,storage:gpu.map_or(PoolStorage::Host,|ordinal|PoolStorage::device(ordinal,omni_flow_data_flow_v2::memory::DeviceKind::Cuda)),reserved_prefix_slots:0});
    c.pool_domains.insert("outputs".into(),PoolDomain::Tmp);
    if let Some(ordinal)=gpu {c.pools.push(PoolConfig {name:"gpu".into(),slots:4,page_bytes:8,storage:PoolStorage::device(ordinal,omni_flow_data_flow_v2::memory::DeviceKind::Cuda),reserved_prefix_slots:0});}
    c
}
async fn admit(config:&ServiceConfig,client:&RpcClient,gpu:Option<u32>)->omni_flow_llm_engine::slot::SlotRequest {
    admit_shape(config,client,gpu,false).await
}
async fn admit_shape(config:&ServiceConfig,client:&RpcClient,gpu:Option<u32>,scalar:bool)->omni_flow_llm_engine::slot::SlotRequest {
    let owner=client.owner().unwrap();let history=producer(&config.socket,owner,1,"host",91);
    client.call_async(json!({"method":"tmp","request":{"operation":"submit_tensor","owner":owner,"request":2,"operation_id":1,
        "pool":"outputs","names":["out"],"specs":[{"dtype":"u8","shape":if scalar {vec![8]} else {vec![8,1]}}]}})).await.unwrap();
    let temporary=ProducerAttach {owner,request:2,operation:1,participant:RankComponent {rank:0,component:0}};
    let mut value=json!({"version":1,"outputs":[{"output_name":"hidden",
        "history":[target(&history,"history","cpu")],"temporary":[target(&temporary,"out",&gpu.map_or("cpu".into(),|d|format!("cuda:{d}")))]}]});
    if scalar {
        value["outputs"][0]["history"][0]["post_shape"]=json!([]);
        value["outputs"][0]["temporary"][0]["post_shape"]=json!([]);
    }
    let plan:Plan=serde_json::from_value(value).unwrap();
    SlotWorker::new(config.socket.clone(),gpu,8).unwrap().admit(plan).await.unwrap()
}
fn read_history(config:&ServiceConfig)->Vec<u8> {
    let deadline=Instant::now()+Duration::from_secs(3);
    loop {
        let response=request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":91,"pool":"host"})).unwrap();
        if response["status"]=="ok" {return serde_json::from_value(response["data"]["bytes"].clone()).unwrap();}
        assert!(Instant::now()<deadline,"{response}");thread::sleep(Duration::from_millis(1));
    }
}
async fn read_tmp(config:&ServiceConfig,client:&RpcClient,gpu:Option<u32>)->Vec<u8> {
    let owner=client.owner().unwrap();
    client.call_async(json!({"method":"tmp","request":{"operation":"borrow_tensors","owner":owner,"request":2,
        "operation_id":2,"pool":"outputs","names":["out"]}})).await.unwrap();
    let cap=ProducerAttach {owner,request:2,operation:2,participant:RankComponent {rank:0,component:0}};
    let mut read=unsafe {attach_backend_async(&config.socket,&cap,gpu.unwrap_or(0),gpu.is_none(),true).await}.unwrap();
    match &mut read {
        Backend::Host(grant)=>{
            let data=unsafe {std::slice::from_raw_parts(grant.views().unwrap()[0].address as *const u8,8)}.to_vec();
            unsafe {grant.close_async().await}.unwrap();data
        },
        Backend::DeviceRead(grant)=>{
            let mut lane=omni_flow_data_flow_v2::memory::ComputeCopyLane::new(gpu.unwrap(),8).unwrap();
            let address=unsafe {grant.views().unwrap()[0].address};
            unsafe {lane.enqueue(0,&[omni_flow_data_flow_v2::memory::ComputeCopy::Download {source:address,offset:0,bytes:8}])}.unwrap();
            let (proof,result)=lane.drain().await.unwrap();result.unwrap();
            unsafe {grant.record_completion(proof.stream() as usize as *mut std::ffi::c_void)}.unwrap();
            loop {match grant.poll() {std::task::Poll::Ready(r)=>{r.unwrap();break},std::task::Poll::Pending=>omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap()}}
            lane.staging().unwrap().to_vec()
        },_=>panic!("readonly grant expected"),
    }
}
#[test]
fn exact_slot_worker_cpu_dual_write_and_layout_rejection() {
    omni_native_runtime::task::block_on(async {
        let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=setup(dir.path(),None);
        let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
        let client=RpcClient::connect(&config.socket,RpcLimits::default()).unwrap();let writer=omni_flow_llm_engine::slot_owner::SlotOwner::new(admit(&config,&client,None).await);
        let bytes=Arc::new(vec![7u8;8]);
        let make=|start| (start,SlotSource {address:bytes.as_ptr() as u64,bytes:8,dtype:DType::U8,shape:vec![8,1],ordinal:None,stream:None,backing:bytes.clone()});
        let (start,source)=make(1);assert!(writer.with_submission(|request| unsafe {request.submit("hidden",start,source)}).is_err());
        let prefix=SlotSource {address:bytes.as_ptr() as u64,bytes:3,dtype:DType::U8,
            shape:vec![3,1],ordinal:None,stream:None,backing:bytes.clone()};
        writer.with_submission(|request| unsafe {request.submit("hidden",0,prefix)}).unwrap();
        let ready=writer.checkpoint().unwrap().observe(true).await.unwrap().unwrap().unwrap();
        assert_eq!((ready[0].start,ready[0].end),(0,3));
        assert_eq!(writer.checkpoint().unwrap().observe(true).await.unwrap().unwrap().unwrap(),ready,"observation replays cumulative prefix");
        // Copy readiness must not close the producer or publish a partial page.
        assert_eq!(request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":91,"pool":"host"})).unwrap()["status"],"error");
        let suffix=SlotSource {address:unsafe {bytes.as_ptr().add(3)} as u64,bytes:5,dtype:DType::U8,
            shape:vec![5,1],ordinal:None,stream:None,backing:bytes.clone()};
        writer.with_submission(|request| unsafe {request.submit("hidden",3,suffix)}).unwrap();
        let checkpoint=writer.checkpoint().unwrap();
        let terminal=writer.drain().unwrap();
        assert_eq!(checkpoint.observe(true).await.unwrap().unwrap().unwrap()[0].end,8,
            "drain may not overtake an accepted checkpoint");
        assert!(writer.with_submission(|_| Ok(())).is_err(),"drain closes compute admission immediately");
        let receipt=terminal.observe(true).await.unwrap().unwrap().unwrap();
        assert_eq!(writer.drain().unwrap().observe(true).await.unwrap().unwrap().unwrap(),receipt,
            "repeated drain observes the original terminal");assert_eq!(receipt["terminal"],false);assert_eq!(receipt["writes"].as_array().unwrap().len(),2);
        assert!(receipt["writes"].as_array().unwrap().iter().all(|item|item["state"]=="complete"));
        assert_eq!(read_history(&config),vec![7;8]);assert_eq!(read_tmp(&config,&client,None).await,vec![7;8]);
        for id in [1,2] {assert_eq!(end(&config.socket,&json!(client.owner().unwrap()),id,"release_request")["status"],"ok");}
        client.close();
        let deadline=Instant::now()+Duration::from_secs(3);
        loop {
            let shutdown=request(&config.socket,json!({"method":"shutdown"})).unwrap();
            if shutdown["status"]=="ok" {break;}
            assert!(Instant::now()<deadline,"{shutdown}");
            omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
        }
        assert!(exit_status(&mut daemon).success());
    });
}
#[cfg(feature="native-device-tests")]
#[test]
fn exact_slot_worker_cuda_reusable_source_copies_before_same_stream_overwrite() {
    if !cuda::isolated("slot_worker::exact_slot_worker_cuda_reusable_source_copies_before_same_stream_overwrite") {return;}
    run_gpu(false,false,false,false);
}
#[cfg(feature="native-device-tests")]
#[test]
fn exact_slot_worker_cancel_waits_for_reusable_source_copy_fence() {
    if cuda::isolated("slot_worker::exact_slot_worker_cancel_waits_for_reusable_source_copy_fence") {run_gpu(true,false,false,false);}
}
#[cfg(feature="native-device-tests")]
fn run_gpu(cancel:bool,drop_observer:bool,reject_shape:bool,streaming:bool) {
    omni_native_runtime::task::block_on(async {
        let ordinal=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").unwrap().parse().unwrap();
        let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=setup(dir.path(),Some(ordinal));
        let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
        let client=RpcClient::connect(&config.socket,RpcLimits::default()).unwrap();let mut writer=admit(&config,&client,Some(ordinal)).await;
        let cap=producer(&config.socket,client.owner().unwrap(),3,"gpu",92);
        let Backend::DeviceWrite(mut source)=unsafe {attach_backend_async(&config.socket,&cap,ordinal,false,false).await}.unwrap() else {panic!("GPU writer")};
        let address=unsafe {source.views().unwrap()[0].address};
        let backing=Arc::new(std::sync::Mutex::new(source));
        let mut stream=cuda::Stream::new(ordinal);stream.block();
        unsafe {stream.fill(address,41,8);}
        let rows=if streaming {4} else {8};
        let submitted=unsafe {writer.submit("hidden",0,SlotSource {address,bytes:rows,dtype:DType::U8,
            shape:if reject_shape {vec![8,2]} else {vec![rows,1]},ordinal:Some(ordinal),
            stream:Some(stream.stream as u64),backing:backing.clone()})};
        if reject_shape {assert!(submitted.is_err());} else {submitted.unwrap();}
        // This models a CUDA-graph-owned reusable output: no clone, wait or new
        // source allocation lies between submit and the next producer write.
        unsafe {stream.fill(address,99,8);}
        if streaming {
            // Cancelling only the observation must retain the captured CUDA
            // callback inside the lane, so the same prefix can be joined again.
            tokio::select! {
                result=writer.checkpoint()=>panic!("blocked source completed: {result:?}"),
                _=omni_native_runtime::io::sleep(Duration::from_millis(10))=>{},
            }
            stream.open();
            let ready=writer.checkpoint().await.unwrap();
            assert_eq!(ready[0].end,4);
            assert_eq!(writer.checkpoint().await.unwrap(),ready);
            unsafe {
                stream.fill(address,53,8);
                writer.submit("hidden",4,SlotSource {address,bytes:4,dtype:DType::U8,
                    shape:vec![4,1],ordinal:Some(ordinal),stream:Some(stream.stream as u64),
                    backing:backing.clone()}).unwrap();
                stream.fill(address,99,8);
            }
            assert_eq!(writer.checkpoint().await.unwrap()[0].end,8);
        }
        let mut writer=Some(writer);
        if cancel {
            if drop_observer {drop(writer.take());}
            else {writer.as_ref().unwrap().cancellation().submit().unwrap();}
            let deadline=Instant::now()+Duration::from_secs(3);
            loop {
                let state=super::private_alloc::poll(&config.socket,&json!(client.owner().unwrap()),1);
                if state["data"]["operations"].as_array().unwrap().iter().any(|op|op["status"]["state"]=="cancel_requested") {break;}
                assert!(Instant::now()<deadline,"cancel not accepted while source blocked: {state}");
                omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
            }
        }
        if !streaming {stream.open();}
        if let Some(writer)=writer {
            let receipt=writer.drain(false).await.unwrap();assert_eq!(receipt["terminal"],false);
            assert!(receipt["writes"].as_array().unwrap().iter().all(|item|item["state"]==if cancel {"failed"}else{"complete"}));
        } else {
            let deadline=Instant::now()+Duration::from_secs(3);
            while Arc::strong_count(&backing)>1 {
                assert!(Instant::now()<deadline,"dropped observer did not physically drain");
                omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
            }
        }
        if !cancel {
            let expected=if streaming {vec![41,41,41,41,53,53,53,53]} else {vec![41;8]};
            assert_eq!(read_history(&config),expected);assert_eq!(read_tmp(&config,&client,Some(ordinal)).await,expected);
        } else {
            assert_eq!(request(&config.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":91,"pool":"host"})).unwrap()["status"],"error");
        }
        assert_eq!(Arc::strong_count(&backing),1,"source owner retained past completed drain");
        let mut source=backing.lock().unwrap();unsafe {source.record_completion(stream.stream)}.unwrap();cuda::ready(||source.poll()).unwrap();drop(source);drop(backing);
        for id in [1,2,3] {let response=end(&config.socket,&json!(client.owner().unwrap()),id,"release_request");assert_eq!(response["status"],"ok","release {id}: {response}");}
        client.close();
        let deadline=Instant::now()+Duration::from_secs(3);
        loop {
            let shutdown=request(&config.socket,json!({"method":"shutdown"})).unwrap();
            if shutdown["status"]=="ok" {break;}
            assert!(Instant::now()<deadline,"{shutdown}");
            omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
        }
        assert!(exit_status(&mut daemon).success());
    });
}

#[test]
fn exact_slot_worker_scalar_rows() {
    omni_native_runtime::task::block_on(async {
        let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=setup(dir.path(),None);
        let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
        let client=RpcClient::connect(&config.socket,RpcLimits::default()).unwrap();
        let mut writer=admit_shape(&config,&client,None,true).await;
        let bytes=Arc::new(vec![13u8;8]);
        unsafe {writer.submit("hidden",0,SlotSource {address:bytes.as_ptr() as u64,bytes:8,dtype:DType::U8,
            shape:vec![8],ordinal:None,stream:None,backing:bytes.clone()})}.unwrap();
        let receipt=writer.drain(false).await.unwrap();
        assert_eq!(receipt["terminal"],false);
        assert_eq!(read_history(&config),*bytes);
        assert_eq!(read_tmp(&config,&client,None).await,*bytes);
        for id in [1,2] {assert_eq!(end(&config.socket,&json!(client.owner().unwrap()),id,"release_request")["status"],"ok");}
        client.close();
        let deadline=Instant::now()+Duration::from_secs(3);
        loop {
            let shutdown=request(&config.socket,json!({"method":"shutdown"})).unwrap();
            if shutdown["status"]=="ok" {break;}
            assert!(Instant::now()<deadline,"{shutdown}");
            omni_native_runtime::io::sleep(Duration::from_millis(1)).await.unwrap();
        }
        assert!(exit_status(&mut daemon).success());
    });
}

#[cfg(feature="native-device-tests")]
#[test]
fn exact_slot_worker_drop_cancels_before_blocked_source_completes() {
    if cuda::isolated("slot_worker::exact_slot_worker_drop_cancels_before_blocked_source_completes") {
        run_gpu(true,true,false,false);
    }
}

#[cfg(feature="native-device-tests")]
#[test]
fn exact_slot_worker_rejected_cuda_shape_joins_source_without_writing() {
    if cuda::isolated("slot_worker::exact_slot_worker_rejected_cuda_shape_joins_source_without_writing") {
        run_gpu(true,true,true,false);
    }
}

#[cfg(feature="native-device-tests")]
#[test]
fn exact_slot_worker_streaming_checkpoint_preserves_fences_and_allows_append() {
    if cuda::isolated("slot_worker::exact_slot_worker_streaming_checkpoint_preserves_fences_and_allows_append") {
        run_gpu(false,false,false,true);
    }
}

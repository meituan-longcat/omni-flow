//! Real daemon admission microbenchmark. Both arms retain and join original
//! Host producer fences; this does not measure history manifest commit or GPU IO.
use super::*;
use omni_flow_data_flow_v2::{sdk::{RpcClient,RpcLimits},service::protocol::HostAttach,
    global_param::{request_refs::RankComponent,transfers::ServingDeclaration}};
use omni_native_runtime::task::block_on;
use std::sync::{Arc,Barrier};

fn call(client:&RpcClient,body:Value)->Value {block_on(client.call_async(json!({"method":"transfer","request":body}))).unwrap()}
fn wait(client:&RpcClient,request:u64,operation:u64) {
    block_on(omni_flow_data_flow_v2::sdk::wait_operation_async(client,client.owner().unwrap(),request,operation)).unwrap();
}
fn seal(client:&RpcClient,request:u64,operation:u64) {
    call(client,json!({"operation":"seal_native_producer","owner":client.owner().unwrap(),"request":request,
        "producer_operation":operation,"pages":[],"indices":[]}));wait(client,request,operation);
}
fn lane(client:&Arc<RpcClient>,socket:&Path,serving:u64,name:&str,staging:bool,combined:bool,start:&Barrier)->u128 {
    let owner=client.owner().unwrap();
    let request=block_on(client.begin_named_request_async(name,Some(name))).unwrap();
    call(client,json!({"operation":"submit_allocation","owner":owner,"request":request,
        "items":[private_alloc::private(1,"host",vec![],1)]}));wait(client,request,1);
    let ranks=json!([{"participant":{"rank":0,"component":0},"branch":0,"indices":[0]}]);
    call(client,json!({"operation":"submit_native_producer","owner":owner,"request":request,
        "producer_operation":2,"allocation_operation":1,"ranks":ranks,"pages":[]}));
    let attach=|operation|unsafe {omni_flow_data_flow_v2::sdk::host::attach(socket,&HostAttach {
        host:true,owner,request,operation,participant:RankComponent {rank:0,component:0}},Duration::from_secs(30))}.unwrap();
    let mut initialized=attach(2);
    unsafe {
        assert_eq!(initialized.views().unwrap().iter().map(|v|v.bytes).sum::<usize>(),8);
        for view in initialized.views().unwrap() {std::ptr::write_bytes(view.address as *mut u8,73,view.bytes);}
        initialized.close().unwrap();
    }
    seal(client,request,2);
    call(client,json!({"operation":"submit_request_writer_v2","owner":owner,"request":request,
        "producer_operation":3,"allocation_operation":1,"ranks":ranks,"request_staging":staging}));
    let mut parent=attach(3);assert!(unsafe {parent.views().unwrap()}.is_empty());
    let binding=json!({"serving_owner":owner,"serving_request":serving,"epoch":1});
    let mut submission=json!({"operation":"submit_publication_fence_v1","owner":owner,"request":request,
        "producer_operation":4,"allocation_operation":1,"parent_operation":3,"ranks":ranks,"request_staging":staging});
    if combined {submission["serving"]=binding.clone();}
    start.wait();let begin=Instant::now();let mut measured_rpcs=0;
    if !combined {
        call(client,json!({"operation":"admit_serving_operation","owner":owner,"request":request,"operation_id":4,"binding":binding}));measured_rpcs+=1;
    }
    call(client,submission);measured_rpcs+=1;
    let elapsed=begin.elapsed().as_nanos();assert_eq!(measured_rpcs,if combined {1}else{2});
    start.wait(); // No lane starts cleanup RPCs while another is timed.
    // Completion is deliberately outside admission timing, but mandatory in
    // both arms. Neither a submission ACK nor socket drop replaces this fence.
    let mut child=attach(4);assert!(unsafe {child.views().unwrap()}.is_empty());
    unsafe {child.close().unwrap();}seal(client,request,4);
    unsafe {parent.close().unwrap();}seal(client,request,3);
    let retired=block_on(client.finish_named_request_async(name,Some(name),true)).unwrap();
    assert!(retired["released"]==true || retired["already_closed"]==true,"{retired}");
    elapsed
}
#[test]
#[ignore="real daemon C18 two RPC vs one RPC; explicit serial performance window"]
fn serving_publication_admission_rpc_cost() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.max_connections=256;c.max_control_connections=128;c.workers=8;c.control_workers=4;
    c.max_frame_bytes=1<<20;c.io_timeout_ms=30000;c.pools[0].slots=256;c.max_host_bytes=1<<24;
    c.transfers.capacity=1024;c.transfers.reserved_demand=16;c.transfers.max_records=4096;c.transfers.max_active_bytes=1<<20;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let serving=block_on(client.begin_named_request_async("c18-serving",Some("c18-serving"))).unwrap();
    block_on(client.register_serving_async(serving,ServingDeclaration {revision:"v1".into(),participants:vec![0],bundle:vec!["engine".into()]})).unwrap();
    for concurrency in [1,64] {for staging in [false,true] {
        for round in 0..7 {for combined in if round%2==0 {[false,true]}else{[true,false]} {
            let barrier=Arc::new(Barrier::new(concurrency));
            let mut samples=thread::scope(|scope| {
                let handles=(0..concurrency).map(|index| {
                    let client=client.clone();let barrier=barrier.clone();let socket=&c.socket;
                    let name=format!("c18-{concurrency}-{staging}-{round}-{combined}-{index}");
                    scope.spawn(move ||lane(&client,socket,serving,&name,staging,combined,&barrier))
                }).collect::<Vec<_>>();
                handles.into_iter().map(|handle|handle.join().unwrap()).collect::<Vec<_>>()
            });
            let health=client.call(json!({"method":"health"})).unwrap();
            for key in ["global_held_references","global_private_reserved_pages","global_private_quarantined_pages","transfer_quarantined_bytes"] {
                assert_eq!(health[key].as_u64(),Some(0),"{key}: {health}");
            }
            assert_eq!(block_on(client.serving_status_async(serving)).unwrap()["active_activations"],0);
            if round>0 {
                println!("c18_samples c={concurrency} staging={staging} round={round} combined={combined} admission_rpcs={} wall_ns={samples:?}",concurrency*if combined {1}else{2});
                samples.sort_unstable();let n=samples.len();
                println!("c18_summary c={concurrency} staging={staging} round={round} combined={combined} avg_ns={} p50_ns={} p95_ns={} max_ns={}",
                    samples.iter().sum::<u128>()/n as u128,samples[(n-1)/2],samples[(n*95).div_ceil(100)-1],samples[n-1]);
            }
        }}
    }}
    let released=block_on(client.finish_named_request_async("c18-serving",Some("c18-serving"),true)).unwrap();
    assert!(released["released"]==true || released["already_closed"]==true);
    client.close();
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

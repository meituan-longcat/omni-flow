//! Mutation-bearing preparation shares the correlated observation transport;
//! losing this socket never substitutes for the original request's IO fence.
use super::*;
use omni_flow_data_flow_v2::sdk::{RpcClient,RpcLimits};
use omni_native_runtime::{io::{self,multiplex},task::block_on};
use std::{sync::Arc,future::Future,pin::Pin,task::{Context,Poll,Waker}};

fn declaration(ids:Vec<u64>,pool:&str)->Value {
    let rows=ids.len()*4;
    json!({"source_operation":1,"allocation_operation":2,"receipt_operation":3,
        "source":{"kind":"new_input","page_ids":ids,"total_len":rows,"kv_end":rows},
        "kv":{"resource":"cache","component":"kv","pool":pool,"rank":{"rank":0,"component":0}},
        "page_size":4,"allocation_budget":0,"prefix":{"kind":"max_available"}})
}
fn prepare_frame(owner:omni_flow_data_flow_v2::lifecycle::OwnerToken,request:u64,prepare:Value)->Vec<u8> {
    serde_json::to_vec(&json!({"method":"transfer","request":{"operation":"prepare_resources","owner":owner,"request":request,"prepare":prepare}})).unwrap()
}
async fn connect_mux(c:&ServiceConfig)->Arc<multiplex::Client> {
    multiplex::Client::connect(omni_flow_data_flow_v2::service::protocol::observation_socket(&c.socket),multiplex::Limits {
        max_in_flight:c.max_observations,max_frame_bytes:c.max_frame_bytes,framing_timeout:Duration::from_millis(c.io_timeout_ms),
    }).await.unwrap()
}
async fn exchange(mux:&Arc<multiplex::Client>,frame:Vec<u8>)->Value {
    let bytes=io::observe(mux.exchange(frame).unwrap(),Some(Duration::from_secs(5))).await.unwrap()
        .expect("multiplex response deadline").expect("multiplex resolver retained").expect("valid exchange");
    serde_json::from_slice(&bytes).unwrap()
}
async fn prepare(client:&RpcClient,request:u64,prepare:Value)->Value {
    client.call_async(json!({"method":"transfer","request":{"operation":"prepare_resources",
        "owner":client.owner().unwrap(),"request":request,"prepare":prepare}})).await.unwrap()
}
async fn retire(client:&RpcClient,name:&str,cancel:bool) {
    let receipt=client.finish_named_request_async(name,Some(name),cancel).await.unwrap();
    assert!(receipt["released"]==true || receipt["already_closed"]==true,"{receipt}");
}
async fn wait_capacity(client:&RpcClient,request:u64)->Value {
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let poll=match client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
            "owner":client.owner().unwrap(),"request":request}})).await {
            Ok(poll)=>poll,
            Err(omni_flow_data_flow_v2::DataFlowError::NotFound(_))=>{
                assert!(Instant::now()<deadline,"prepare was never admitted");thread::sleep(Duration::from_millis(1));continue;
            },
            Err(error)=>panic!("cannot observe original request: {error}"),
        };
        if poll["operations"].as_array().is_some_and(|rows|rows.iter().any(|row|row["operation"]==2 && row["status"]["state"]=="waiting_capacity")) {return poll;}
        assert!(Instant::now()<deadline,"prepare did not reach original capacity wait: {poll}");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn prepare_multiplex_disconnect_preserves_ledger_and_long_wait_does_not_block_fast_calls() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.workers=1;c.transfers.workers=1;c.pools[0].slots=1;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        let owner=client.owner().unwrap();let holding=client.begin_named_request_async("hold",Some("hold")).await.unwrap();
        prepare(&client,holding,declaration(vec![801],"host")).await;
        let blocked=client.begin_named_request_async("disconnect",Some("disconnect")).await.unwrap();
        let mux=connect_mux(&c).await;let mut waiting=mux.exchange(prepare_frame(owner,blocked,declaration(vec![802],"host"))).unwrap();
        wait_capacity(&client,blocked).await;
        let fast=client.begin_named_request_async("fast",Some("fast")).await.unwrap();
        let response=exchange(&mux,prepare_frame(owner,fast,declaration(vec![803],"ssd"))).await;
        assert_eq!(response["status"],"ok","a pending prepare cannot serialize later correlations: {response}");
        retire(&client,"fast",false).await;
        thread::sleep(Duration::from_millis(c.io_timeout_ms+50));
        assert!(matches!(Pin::new(&mut waiting).poll(&mut Context::from_waker(Waker::noop())),Poll::Pending),
            "waiting for the first reply byte is not a framing timeout");
        mux.close();
        let disconnected=io::observe(waiting,Some(Duration::from_secs(2))).await.unwrap().expect("disconnect notification");
        assert!(disconnected.is_none() || disconnected.is_some_and(|result|result.is_err()));
        let original=wait_capacity(&client,blocked).await;
        assert_eq!(original["operations"].as_array().unwrap().len(),3,"disconnect must not remove or replay accepted jobs");
        // The owner handle and control socket remain alive. Cancellation must
        // reach this same request even after its preparation socket vanished.
        client.cancel_named_request_generation_async("disconnect",Some("disconnect"),blocked).await.unwrap();
        retire(&client,"disconnect",true).await;
        assert_eq!(client.call_async(json!({"method":"health"})).await.unwrap()["global_private_reserved_pages"],1);

        let long=client.begin_named_request_async("long",Some("long")).await.unwrap();let mux=connect_mux(&c).await;
        let waiting=mux.exchange(prepare_frame(owner,long,declaration(vec![804],"host"))).unwrap();
        wait_capacity(&client,long).await;thread::sleep(Duration::from_millis(c.io_timeout_ms+50));
        retire(&client,"hold",false).await;
        let bytes=io::observe(waiting,Some(Duration::from_secs(5))).await.unwrap().expect("late preparation response").unwrap().unwrap();
        let response:Value=serde_json::from_slice(&bytes).unwrap();assert_eq!(response["status"],"ok","{response}");
        retire(&client,"long",false).await;mux.close();
        let health=client.call_async(json!({"method":"health"})).await.unwrap();
        for key in ["global_private_reserved_pages","global_held_references","global_private_quarantined_pages","transfer_quarantined_bytes"] {assert_eq!(health[key],0,"{key}: {health}");}
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn prepare_multiplex_accepts_large_declarations_and_bounds_ordinary_observations() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.workers=1;c.transfers.workers=1;c.max_frame_bytes=128*1024;c.max_host_bytes=256*1024;
    c.pools[0].slots=4096;c.transfers.max_active_bytes=64*1024;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits {max_frame_bytes:c.max_frame_bytes,..Default::default()}).unwrap());
    block_on(async {
        let owner=client.owner().unwrap();let id=client.begin_named_request_async("large",Some("large")).await.unwrap();
        let ids=(0..4096).map(|index|1_000_000_000_000_000_000+index).collect();let frame=prepare_frame(owner,id,declaration(ids,"host"));
        assert!(frame.len()>65536 && frame.len()<c.max_frame_bytes);
        let mux=connect_mux(&c).await;let response=exchange(&mux,frame).await;assert_eq!(response["status"],"ok","{response}");
        let mut observe=serde_json::to_vec(&json!({"method":"observe_operations","owner":owner,"request":id,"operations":[2],"wait_ms":0})).unwrap();
        observe.resize(65537,b' ');let rejected=exchange(&mux,observe).await;assert_eq!(rejected["status"],"error","{rejected}");
        let accepted=exchange(&mux,serde_json::to_vec(&json!({"method":"observe_operations","owner":owner,"request":id,"operations":[2],"wait_ms":0})).unwrap()).await;
        assert_eq!(accepted["status"],"ok","oversize rejection must leave the channel usable: {accepted}");
        assert_eq!(accepted["data"]["operations"][0]["operation"],2);
        retire(&client,"large",false).await;mux.close();
        assert_eq!(client.call_async(json!({"method":"health"})).await.unwrap()["global_private_reserved_pages"],0);
    });
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

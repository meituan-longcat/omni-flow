//! Real daemon/Redis activation in the original preparation DAG.
use super::*;
use std::sync::Arc;
use omni_flow_data_flow_v2::sdk::{RpcClient,RpcLimits};
use omni_native_runtime::task::block_on;

fn declaration(session:&str,service:&str,allocation:bool)->Value {
    let mut value=json!({"source_operation":1,"receipt_operation":3,
        "source":{"kind":"new_input","page_ids":[],"total_len":0,"kv_end":0},
        "page_size":4,"allocation_budget":4,"prefix":{"kind":"max_available"},
        "session_activation":{"operation":4,"session":session,"service_id":service}});
    if allocation {
        value["allocation_operation"]=json!(2);
        value["kv"]=json!({"resource":"cache","component":"kv","pool":"host","rank":{"rank":0,"component":0}});
    }
    value
}
async fn prepare(client:&RpcClient,request:u64,value:Value)->omni_flow_data_flow_v2::Result<Value> {
    client.call_async(json!({"method":"transfer","request":{"operation":"prepare_resources",
        "owner":client.owner()?,"request":request,"prepare":value}})).await
}
#[test]
fn preparation_activation_single_worker_replay_failure_cancel_and_read_only() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.workers=1;c.transfers.workers=1;c.pools[0].slots=8;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    block_on(async {
        for (name,allocation) in [("activation-allocation",true),("activation-read-only",false)] {
            let request=client.begin_named_request_async(name,Some(name)).await.unwrap();
            let value=declaration(name,"service-a",allocation);
            let first=prepare(&client,request,value.clone()).await.unwrap();
            assert_eq!(first["operations"][0]["status"]["state"],"native_operation","{first}");
            let replay=prepare(&client,request,value).await.unwrap();assert_eq!(first["operations"][0]["status"]["receipt"],replay["operations"][0]["status"]["receipt"]);
            let poll=client.call_async(json!({"method":"transfer","request":{"operation":"poll_request",
                "owner":client.owner().unwrap(),"request":request}})).await.unwrap();
            assert!(poll["operations"].as_array().unwrap().iter().any(|row|
                row["operation"]==4 && row["status"]["state"]=="native_operation"),"{poll}");
            let done=client.finish_named_request_async(name,Some(name),true).await.unwrap();
            assert!(done["released"]==true || done["already_closed"]==true,"{done}");
        }
        let name="activation-conflict";let request=client.begin_named_request_async(name,Some(name)).await.unwrap();
        client.ensure_session_service_async(request,name,"original-service").await.unwrap();
        let failed=prepare(&client,request,declaration(name,"different-service",true)).await.unwrap();
        assert_ne!(failed["operations"][0]["status"]["state"],"native_operation","{failed}");
        // Allocation overlaps with activation in the preparation DAG; cancel the
        // failed preparation batch to drain any sibling allocation before checking.
        client.call_async(json!({"method":"transfer","request":{"operation":"cancel_resource_preparation",
            "owner":client.owner().unwrap(),"request":request,"receipt_operation":3}})).await.unwrap();
        let health=client.call_async(json!({"method":"health"})).await.unwrap();
        assert_eq!(health["global_private_reserved_pages"],0,"{health}");
        client.finish_named_request_async(name,Some(name),true).await.unwrap();
        let name="activation-cancelled";let request=client.begin_named_request_async(name,Some(name)).await.unwrap();
        client.call_async(json!({"method":"transfer","request":{"operation":"cancel_request",
            "owner":client.owner().unwrap(),"request":request}})).await.unwrap();
        let result=prepare(&client,request,declaration(name,"service",true)).await;
        if let Ok(reply)=result {assert_ne!(reply["operations"][0]["status"]["state"],"native_operation","{reply}");}
        let health=client.call_async(json!({"method":"health"})).await.unwrap();
        assert_eq!(health["global_private_reserved_pages"],0,"{health}");
        client.finish_named_request_async(name,Some(name),true).await.unwrap();
    });
}

#[test]
fn preparation_activation_lost_reply_replays_original_dag_without_second_allocation() {
    use std::{io::Write,os::unix::net::UnixStream};
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.workers=1;c.transfers.workers=1;c.pools[0].slots=8;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=std::sync::Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let owner=client.owner().unwrap();let name="activation-lost-reply";
    let request=block_on(client.begin_named_request_async(name,Some(name))).unwrap();
    let value=declaration(name,"service-a",true);
    let wire=json!({"method":"transfer","request":{"operation":"prepare_resources","owner":owner,"request":request,"prepare":value}});
    // Inject reply loss only after the original request has really committed.
    // This raw socket is outside the native IO task and is never a second owner.
    let mut lost=UnixStream::connect(&c.socket).unwrap();lost.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
    writeln!(lost,"{wire}").unwrap();lost.flush().unwrap();
    let deadline=Instant::now()+Duration::from_secs(10);
    loop {
        let poll=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request}})).unwrap();
        if poll["operations"].as_array().unwrap().iter().any(|row|row["operation"]==3 && row["status"]["state"]=="native_operation") {break;}
        assert!(Instant::now()<deadline,"activation did not reach original receipt: {poll}");thread::sleep(Duration::from_millis(2));
    }
    drop(lost); // Deliberately never consume the prepare response.
    let before=client.call(json!({"method":"health"})).unwrap();
    let replay=block_on(prepare(&client,request,value.clone())).unwrap();
    assert_eq!(replay["operations"][0]["status"]["state"],"native_operation");
    let after=client.call(json!({"method":"health"})).unwrap();
    assert_eq!(before["global_private_reserved_pages"],after["global_private_reserved_pages"]);
    let poll=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request}})).unwrap();
    assert_eq!(poll["operations"].as_array().unwrap().len(),4,"exact replay must reuse source, activation, allocation and receipt");
    let mut changed=value;changed["session_activation"]["service_id"]=json!("changed-service");
    assert!(block_on(prepare(&client,request,changed)).is_err(),"replay cannot reinterpret original activation");
    block_on(client.finish_named_request_async(name,Some(name),true)).unwrap();
}

#[test]
fn preparation_activation_disconnect_and_cancel_wait_for_inflight_metadata() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.workers=1;c.transfers.workers=1;c.redis_timeout_ms=5_000;c.io_timeout_ms=30_000;c.provider_ttl_ms=60_000;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());let owner=client.owner().unwrap();
    let name="activation-inflight-disconnect";
    let request_id=block_on(client.begin_named_request_async(name,Some(name))).unwrap();
    // Pause actual metadata writes (including activation's Lua claim). Redis
    // PAUSE ALL also queues UNPAUSE until expiry; WRITE keeps this control
    // command usable while the original metadata IO remains physically pending.
    let mut redis_control=redis.raw();
    redis::cmd("CLIENT").arg("PAUSE").arg(30_000).arg("WRITE").query::<()>(&mut redis_control).unwrap();
    let mut lost=UnixStream::connect(&c.socket).unwrap();
    let value=declaration(name,"service-a",true);
    writeln!(lost,"{}",json!({"method":"transfer","request":{"operation":"prepare_resources",
        "owner":owner,"request":request_id,"prepare":value}})).unwrap();lost.flush().unwrap();
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let poll=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request_id}})).unwrap();
        let rows=poll["operations"].as_array().unwrap();
        if rows.iter().any(|row|row["operation"]==4 && row["status"]["state"]=="running") {
            assert!(!rows.iter().any(|row|row["operation"]==3 && row["status"]["state"]=="native_operation"),"R must not have completed before fault injection: {poll}");
            break;
        }
        assert!(Instant::now()<deadline,"activation did not enter real metadata IO: {poll}");thread::sleep(Duration::from_millis(2));
    }
    drop(lost); // Unlike reply-loss coverage, activation is still physically running.
    let cancel_client=client.clone();let (sent,received)=std::sync::mpsc::channel();
    let cancelling=thread::spawn(move || {
        // The generic raw test socket times out after three seconds, shorter
        // than this deliberately blocked metadata IO's five-second deadline.
        // Use the original native client and its normal physical drain wait.
        let response=block_on(cancel_client.call_async(json!({"method":"transfer","request":{
            "operation":"cancel_resource_preparation","owner":owner,"request":request_id,"receipt_operation":3}})));
        sent.send(response).unwrap();
    });
    let deadline=Instant::now()+Duration::from_secs(5);
    loop {
        let poll=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request_id}})).unwrap();
        if poll["operations"].as_array().unwrap().iter().any(|row|row["operation"]==4 && row["status"]["state"]=="cancel_requested") {break;}
        assert!(Instant::now()<deadline,"cancel did not reach original running activation: {poll}");thread::sleep(Duration::from_millis(2));
    }
    assert!(matches!(received.recv_timeout(Duration::from_millis(50)),Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
        "cancel must not ACK a still-running activation IO");
    redis::cmd("CLIENT").arg("UNPAUSE").query::<()>(&mut redis_control).unwrap();
    received.recv_timeout(Duration::from_secs(10)).unwrap().unwrap();
    cancelling.join().unwrap();
    let poll=client.call(json!({"method":"transfer","request":{"operation":"poll_request","owner":owner,"request":request_id}})).unwrap();
    assert!(poll["operations"].as_array().unwrap().is_empty(),"original batch must drain and retire: {poll}");
    let health=client.call(json!({"method":"health"})).unwrap();
    assert_eq!(health["global_private_reserved_pages"],0,"allocation after activation must never run: {health}");
    block_on(client.finish_named_request_async(name,Some(name),true)).unwrap();
}

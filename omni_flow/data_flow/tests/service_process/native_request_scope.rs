//! Exact native service scope uses the original MM generation and physical release.
use super::*;
use omni_native_runtime::task::block_on;
use omni_flow_data_flow_v2::sdk::{RpcClient,RpcLimits};

#[test]
fn native_request_scope_late_interrupt_preserves_same_name_successor_and_actual_mm_drain() {
    use std::sync::Arc;
    use omni_flow_data_flow_v2::sdk::bridge::{export,ClientBridge};
    use omni_native_runtime::service_abi::NativeService;
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);c.io_timeout_ms=3000;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=Arc::new(RpcClient::connect(&c.socket,RpcLimits::default()).unwrap());
    let exported=export(client.clone());
    let imported=unsafe {NativeService::import(exported.table(),Arc::new(()))}.unwrap();
    let bridge=ClientBridge::new(imported);
    block_on(async {
        let binding=bridge.request_binding().await.unwrap();
        let old=binding.begin("reused",Some("session")).await.unwrap();let old_id=old.generation().unwrap();
        assert_eq!(binding.begin("reused",Some("session")).await.unwrap().generation(),Some(old_id));
        client.finish_named_request_generation_async("reused",Some("session"),old_id,false).await.unwrap();
        let current=binding.begin("reused",Some("session")).await.unwrap();let current_id=current.generation().unwrap();
        assert_ne!(old_id,current_id);assert!(!old.same_owner(&current));
        for _ in 0..3 {assert_eq!(old.interrupt_capacity_waits().await.unwrap()["already_closed"],true);}
        assert_eq!(client.resolve_named_request("reused",Some("session")).unwrap(),current_id);
        let owner=client.owner().unwrap();
        client.call_async(json!({"method":"transfer","request":{"operation":"submit_allocation","owner":owner,"request":current_id,
            "items":[private_alloc::private(1,"host",vec![],1)]}})).await.unwrap();
        omni_flow_data_flow_v2::sdk::wait_operation_async(&client,owner,current_id,1).await.unwrap();
        assert!(client.call_async(json!({"method":"health"})).await.unwrap()["global_private_reserved_pages"].as_u64().unwrap()>0);
        current.interrupt_capacity_waits().await.unwrap();
        assert!(binding.begin("reused",Some("session")).await.is_err(),"same-generation interrupt must seal admission");
        let drained=client.finish_named_request_generation_async("reused",Some("session"),current_id,true).await.unwrap();
        assert_eq!(drained["released"],true,"signal receipt cannot replace original physical release");
        let health=client.call_async(json!({"method":"health"})).await.unwrap();
        for key in ["global_private_reserved_pages","global_held_references","tmp_used_bytes"] {assert_eq!(health[key],0,"{key}: {health}");}
        assert_eq!(health["allocation_scheduler"]["records"],0);
    });
    drop(bridge);drop(exported);client.close();
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

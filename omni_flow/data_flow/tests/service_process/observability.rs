use super::*;
use omni_flow_data_flow_v2::{sdk::{RpcClient,RpcLimits,NativePool},service::protocol::PoolAttach};

#[test]
fn unknown_exposed_mapping_never_reports_capture_drained() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.max_frame_bytes=128*1024;c.io_timeout_ms=2000;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let owner=client.owner().unwrap();
    let capture=|action:&str|client.call(json!({"method":"observe","query":{"action":action,"session":"unknown"}})).unwrap();
    capture("start");let id=client.begin_named_request("gc",Some("unknown-request")).unwrap();
    client.call(json!({"method":"transfer","request":{"operation":"submit_pool_mappings","owner":owner,"request":id,"mappings":[{"operation":1,"pool":"host"}]}})).unwrap();
    let mut mapped=unsafe {NativePool::attach(&c.socket,&PoolAttach {owner,request:id,operation:1,pool:"host".into()},0,Duration::from_secs(2))}.unwrap();
    assert_ne!(unsafe {mapped.address()}.unwrap(),0);drop(mapped);
    let deadline=Instant::now()+Duration::from_secs(3);
    while capture("status")["diagnostics"]["quarantined_operations"]!=1 {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(2));}
    assert_eq!(capture("status")["diagnostics"]["active_internal_operations"],1);
    let stopped=capture("stop");assert_eq!(stopped["diagnostics"]["last_profile_incomplete_spans"],1);
    assert!(client.call(json!({"method":"observe","query":{"action":"start","session":"next"}})).is_err());
    // Fixture Drop kills only this owned daemon: exposed EOF cannot be drained
    // without a real native completion proof.
    client.close();
}

#[test]
fn native_capture_identity_request_isolation_real_fence_drain_and_stopped_late_work() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.max_frame_bytes=128*1024;c.io_timeout_ms=2000;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let client=RpcClient::connect(&c.socket,RpcLimits::default()).unwrap();let owner=client.owner().unwrap();
    let capture=|action:&str|client.call(json!({"method":"observe","query":{"action":action,"session":"capture"}})).unwrap();
    let start=capture("start");assert_eq!(start["process"]["pid"],daemon.0.id());
    assert_eq!(start["role"],"memory_manager");
    let request_id=client.begin_named_request("gc",Some("request-session")).unwrap();
    client.call(json!({"method":"transfer","request":{"operation":"submit_pool_mappings","owner":owner,"request":request_id,"mappings":[{"operation":1,"pool":"host"}]}})).unwrap();
    let mut mapped=unsafe {NativePool::attach(&c.socket,&PoolAttach {owner,request:request_id,operation:1,pool:"host".into()},0,Duration::from_secs(2))}.unwrap();
    let status=capture("status");
    assert_eq!(status["diagnostics"]["inflight_rpcs"],0);
    assert_eq!(status["diagnostics"]["active_internal_operations"],1,"submit RPC return must not mean IO drained");
    client.cancel_named_request("gc",Some("request-session")).unwrap();
    assert_eq!(capture("status")["diagnostics"]["active_internal_operations"],1,"cancel intent must not manufacture a fence");
    // This assertion intentionally samples an unfinished physical fence. The
    // default SDK subscription waits for completion; use an explicit snapshot.
    let pending=client.call(json!({"method":"observe_operations","owner":owner,
        "request":request_id,"operations":[1],"wait_ms":1})).unwrap();
    assert!(pending["operations"][0]["status"]["state"].as_str().is_some());
    unsafe {mapped.close()}.unwrap();drop(mapped);
    let terminal=omni_native_runtime::task::block_on(client.observe_operations_async(owner,request_id,&[1])).unwrap();
    assert_ne!(terminal["operations"][0]["status"]["state"],"cancel_requested");
    let deadline=Instant::now()+Duration::from_secs(3);
    while capture("status")["diagnostics"]["active_internal_operations"]!=0 {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(2));}
    client.end_named_request("gc",Some("request-session"),false).unwrap();
    let other=client.begin_named_request("gc",Some("other-session")).unwrap();assert_ne!(other,request_id);
    client.end_named_request("gc",Some("other-session"),false).unwrap();
    let trace=client.call(json!({"method":"observe","query":{"action":"traces","trace_id":"request-session:gc"}})).unwrap();
    let spans=trace["trace"]["spans"].as_array().unwrap();assert!(spans.len()>=4);
    let observed=spans.iter().filter(|span|span["span_key"]["node"]=="native_operation.receipt_observation")
        .map(|span|&span["events"][1]["attrs"]).collect::<Vec<_>>();
    assert_eq!(observed.len(),2);
    assert_eq!(observed[0]["outcome"],"observation_pending");
    assert!(matches!(observed[1]["outcome"].as_str(),Some("completed"|"cancelled_confirmed")));
    for attrs in observed {
        assert_eq!(attrs["identity"]["owner"]["epoch"],owner.epoch);
        assert_eq!(attrs["identity"]["request"],request_id);
        assert_eq!(attrs["identity"]["operation"],1);
        assert_eq!(attrs["is_completion_proof"],false);
    }
    println!("NATIVE_OBSERVATION_TRACE={trace}");
    for span in spans {assert_eq!(span["span_key"]["session_id"],"request-session");assert_eq!(span["closed"],true);
        assert!(span["events"][1]["ts"].as_f64().unwrap()>=span["events"][0]["ts"].as_f64().unwrap());}
    let stop=capture("stop");assert_eq!(stop["process"]["process_id"],start["process"]["process_id"]);
    assert_eq!(stop["diagnostics"]["enabled"],false);assert_eq!(stop["diagnostics"]["last_profile_incomplete_spans"],0);
    assert!(client.call(json!({"method":"observe","query":{"action":"start","session":"capture"}})).is_err());
    client.begin_named_request("late",Some("late-session")).unwrap();client.end_named_request("late",Some("late-session"),false).unwrap();
    let traces=client.call(json!({"method":"observe","query":{"action":"traces"}})).unwrap();
    assert_eq!(traces["traces"].as_array().unwrap().len(),2,"late work must not re-enable a stopped capture");
    assert_eq!(capture("status")["diagnostics"]["enabled"],false);
    client.close();assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

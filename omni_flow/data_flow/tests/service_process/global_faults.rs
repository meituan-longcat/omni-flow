use super::*;

#[test]
fn lost_global_replies_and_rpc_timeouts_do_not_leak_or_cancel_live_owner() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.io_timeout_ms=2000;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    assert_eq!(request(&config.socket,json!({"method":"copy","resource":"cache","component":"kv","page_id":1,
        "source":"host","target":"ssd"})).unwrap()["status"],"ok");
    let owner=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let items=json!([{"resource":"cache","component":"kv","page_id":1,"pool":"host"},
        {"resource":"cache","component":"kv","page_id":1,"pool":"ssd"}]);
    let acquire=|id|json!({"method":"global","request":{"operation":"acquire","owner":owner.token(),"request":id,"items":items}});
    let end=|op,id|request(&config.socket,json!({"method":"transfer","request":{"operation":op,"owner":owner.token(),"request":id}})).unwrap();
    let held=||request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"].as_u64().unwrap();
    // Much more than max_records: leaked empty requests, pins or charges must
    // fail this loop. Drop every acquire reply; replay with the same identity.
    for id in 1..=96 {
        let mut connection=ClientConnection::connect(&config.socket).unwrap();
        let mut frame=serde_json::to_vec(&acquire(id)).unwrap();frame.push(b'\n');connection.write_all(&frame).unwrap();drop(connection);
        assert_eq!(request(&config.socket,acquire(id)).unwrap()["status"],"ok");assert_eq!(held(),2);
        if id%2==0 {assert_eq!(end("cancel_request",id)["status"],"ok");assert_eq!(held(),0);}
        assert_eq!(end("release_request",id)["data"]["released"],true);assert_eq!(held(),0);
        // Wait for any already-dispatched replay to finish and then assert the
        // physical counters, not only the inventory accounting.
        let deadline=Instant::now()+Duration::from_secs(3);
        loop {
            let snapshot=request(&config.socket,json!({"method":"snapshot","resource":"cache","component":"kv","page_id":1})).unwrap();
            assert_eq!(snapshot["status"],"ok");
            if snapshot["data"].as_array().unwrap().iter().all(|r|r["readers"]==0) {break;}
            assert!(Instant::now()<deadline,"late acquire retained readers: {snapshot}");thread::yield_now();
        }
    }
    assert_eq!(request(&config.socket,acquire(97)).unwrap()["status"],"ok");
    // A timed-out ordinary RPC frame never reaches admission. Existing held
    // pages belong to the owner, not to that short-lived RPC connection.
    let mut incomplete=ClientConnection::connect(&config.socket).unwrap();
    incomplete.set_read_timeout(Some(Duration::from_millis(20))).unwrap();
    incomplete.write_all(&serde_json::to_vec(&acquire(98)).unwrap()).unwrap();
    let error=incomplete.read(&mut [0;1]).unwrap_err();
    assert!(matches!(error.kind(),std::io::ErrorKind::WouldBlock|std::io::ErrorKind::TimedOut));
    incomplete.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    assert_eq!(incomplete.read(&mut [0;1]).unwrap(),0); // server framing deadline
    assert_eq!(held(),2);
    assert_eq!(end("poll_request",98)["kind"],"not_found");
    assert_eq!(end("cancel_request",97)["status"],"ok");assert_eq!(held(),0);
    assert_eq!(end("release_request",97)["data"]["released"],true);
    assert_eq!(request(&config.socket,acquire(98)).unwrap()["status"],"ok");
    drop(owner);let deadline=Instant::now()+Duration::from_secs(3);
    while held()!=0 {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(2));}
    for pool in ["host","ssd"] {assert_eq!(request(&config.socket,page_request("evict",pool)).unwrap()["status"],"ok");}
    initialize(&config.socket); // physical slots remain usable after faults
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

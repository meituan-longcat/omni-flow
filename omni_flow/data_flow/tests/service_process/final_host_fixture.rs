//! Launch the native worker test against the same real daemon as service tests.
use super::*;
#[test]
#[ignore="requires OMNI_FLOW_NATIVE_TEST_BIN; real cross-component Host lifecycle"]
fn worker_final_host_lifecycle() {
    let native=std::env::var("OMNI_FLOW_NATIVE_TEST_BIN").expect("native test binary required");
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut c=config(dir.path(),true);
    c.max_frame_bytes=1<<20;c.io_timeout_ms=30000;c.pools[0].slots=32;
    let mut daemon=spawn(&c,dir.path(),&redis);ready(&mut daemon,&c.socket);
    let status=std::process::Command::new(native)
        .args(["final_publication_tests::","--ignored","--nocapture","--test-threads=1"])
        .env("OMNI_FLOW_FINAL_FENCE_SOCKET",&c.socket).status().unwrap();
    assert!(status.success(),"native worker lifecycle test failed: {status}");
    assert_eq!(request(&c.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

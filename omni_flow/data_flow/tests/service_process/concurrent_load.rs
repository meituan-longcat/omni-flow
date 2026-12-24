use super::*;
use std::sync::{Arc, Barrier};

#[test]
fn sustained_parallel_requests_reclaim_tmp_global_and_tier_capacity() {
    // Preserve the original budget and also force admission pressure without
    // reducing request concurrency or weakening reclamation assertions.
    for capacity in [16, 4] {
        parallel_requests_reclaim_capacity(capacity);
    }
}

fn parallel_requests_reclaim_capacity(capacity: usize) {
    const CLIENTS: usize = 16;
    let rounds = std::env::var("OMNI_FLOW_V2_STRESS_ROUNDS")
        .ok().map(|value| value.parse::<usize>().expect("positive stress rounds"))
        .unwrap_or(256);
    assert!(rounds > 0);
    let redis = RedisServer::start();
    let dir = tempfile::tempdir().unwrap();
    let mut service = config(dir.path(), true);
    service.workers = 8;
    service.max_connections = 32;
    service.control_workers = 4;
    service.max_control_connections = 32;
    service.max_owner_connections = 16;
    service.transfers.workers = 4;
    service.transfers.capacity = capacity;
    let mut daemon = spawn(&service, dir.path(), &redis);
    ready(&mut daemon, &service.socket);
    for client in 0..CLIENTS {
        let response = request(&service.socket, json!({
            "method":"initialize", "resource":"cache", "component":"kv",
            "page_id":client + 1, "pool":"host", "bytes":vec![client as u8; 8]
        })).unwrap();
        assert_eq!(response["status"], "ok", "{response}");
    }
    let loader = OwnerHandle::connect(&service.socket, Duration::from_secs(3)).unwrap();
    let weight_key = json!({"model":"load-test","revision":"r1","tensor":"shared"});
    let weight_spec = json!({"dtype":"u8","shape":[8]});
    let lock = request(&service.socket, json!({"method":"cpu_weight","request":{
        "operation":"acquire_cpu_load_lock","owner":loader.token()
    }})).unwrap()["data"]["token"].clone();
    let ticket = request(&service.socket, json!({"method":"cpu_weight","request":{
        "operation":"begin","token":lock,"key":weight_key,"spec":weight_spec
    }})).unwrap()["data"]["ticket"].clone();
    assert_eq!(request(&service.socket, json!({"method":"cpu_weight","request":{
        "operation":"commit","key":weight_key,"ticket":ticket,"bytes":vec![7;8]
    }})).unwrap()["status"], "ok");
    assert_eq!(request(&service.socket, json!({"method":"cpu_weight","request":{
        "operation":"release_load_lock","token":lock
    }})).unwrap()["status"], "ok");
    drop(loader);
    let resident_weight_bytes = request(&service.socket, json!({"method":"health"}))
        .unwrap()["data"]["weight_used_bytes"].clone();

    let barrier = Arc::new(Barrier::new(CLIENTS));
    let started = Instant::now();
    let handles: Vec<_> = (0..CLIENTS).map(|client| {
        let socket = service.socket.clone();
        let barrier = barrier.clone();
        thread::spawn(move || {
            let owner = OwnerHandle::connect(&socket, Duration::from_secs(3)).unwrap();
            barrier.wait();
            let mut latencies = Vec::with_capacity(rounds);
            let mut admission_retries = 0usize;
            for round in 0..rounds {
                let begin = Instant::now();
                let id = round + 1;
                let page = client + 1;
                let global = request(&socket, json!({"method":"global","request":{
                    "operation":"acquire", "owner":owner.token(), "request":id,
                    "items":[{"resource":"cache","component":"kv","page_id":page,"pool":"host"}]
                }})).unwrap();
                assert_eq!(global["status"], "ok", "{global}");
                let tmp = request(&socket, json!({"method":"tmp","request":{
                    "operation":"publish", "owner":owner.token(), "request":id,
                    "outputs":[{"name":"scratch","bytes":vec![client as u8, round as u8]}]
                }})).unwrap();
                assert_eq!(tmp["status"], "ok", "{tmp}");
                let read = request(&socket, json!({"method":"tmp","request":{
                    "operation":"read","owner":owner.token(),"name":"scratch"
                }})).unwrap();
                assert_eq!(read["data"]["bytes"], json!([client as u8, round as u8]));
                let weight = request(&socket, json!({"method":"cpu_weight","request":{
                    "operation":"read","key":{"model":"load-test","revision":"r1","tensor":"shared"},
                    "spec":{"dtype":"u8","shape":[8]}
                }})).unwrap();
                assert_eq!(weight["data"]["bytes"], json!(vec![7;8]));
                let released = request(&socket, json!({"method":"transfer","request":{
                    "operation":"release_request","owner":owner.token(),"request":id
                }})).unwrap();
                assert_eq!(released["data"]["released"], true, "{released}");
                for (source, target) in [("host", "ssd"), ("ssd", "host")] {
                    // Background tiering shares the fixed admission budget with
                    // these CLIENTS demand copies. Retry only an explicit rejection
                    // before admission; transport errors or failed IO remain fatal.
                    // A leaked admission slot still fails this bounded wait.
                    let deadline = Instant::now() + Duration::from_secs(5);
                    loop {
                        let copied = request(&socket, json!({"method":"copy", "resource":"cache",
                            "component":"kv", "page_id":page, "source":source,"target":target})).unwrap();
                        let backpressure = copied["kind"] == "exhausted"
                            && copied["message"].as_str().is_some_and(|message|
                                message.starts_with("resource exhausted: transfer admission capacity:"));
                        if !backpressure {
                            assert_eq!(copied["status"], "ok", "{copied}");
                            break;
                        }
                        assert!(Instant::now() < deadline, "copy admission did not recover: {copied}");
                        admission_retries += 1;
                        thread::sleep(Duration::from_millis(1));
                    }
                    let evicted = request(&socket, json!({"method":"evict", "resource":"cache",
                        "component":"kv", "page_id":page, "pool":source})).unwrap();
                    assert_eq!(evicted["status"], "ok", "{evicted}");
                }
                latencies.push(begin.elapsed());
            }
            (latencies, admission_retries)
        })
    }).collect();
    let mut failed = false;
    let mut latencies = Vec::new();
    let mut admission_retries = 0usize;
    for handle in handles {
        match handle.join() {
            Ok((samples, retries)) => {latencies.extend(samples); admission_retries += retries;},
            Err(_) => failed = true,
        }
    }
    if failed {
        let status = daemon.0.try_wait().unwrap();
        if status.is_none() { let _ = daemon.0.kill(); let _ = daemon.0.wait(); }
        let mut stderr = String::new();
        daemon.0.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
        panic!("load worker failed; daemon status={status:?}; stderr={stderr}");
    }
    eprintln!("transfer capacity={capacity} explicit pre-admission backpressure retries={admission_retries}");
    let elapsed = started.elapsed();
    latencies.sort_unstable();
    let percentile = |numerator: usize| latencies[(latencies.len() * numerator / 100).min(latencies.len()-1)];
    eprintln!("native daemon C{CLIENTS} requests={} throughput={:.1}/s p50={:?} p95={:?} p99={:?} max={:?}",
        latencies.len(), latencies.len() as f64 / elapsed.as_secs_f64(),
        percentile(50), percentile(95), percentile(99), latencies.last().unwrap());
    let health = request(&service.socket, json!({"method":"health"})).unwrap();
    assert_eq!(health["data"]["tmp_used_bytes"], 0, "{health}");
    assert_eq!(health["data"]["global_held_references"], 0, "{health}");
    assert_eq!(health["data"]["global_private_reserved_pages"], 0, "{health}");
    assert_eq!(health["data"]["weight_used_bytes"], resident_weight_bytes, "{health}");
    for client in 0..CLIENTS {
        let read = request(&service.socket, json!({"method":"read", "resource":"cache",
            "component":"kv", "page_id":client+1, "pool":"host"})).unwrap();
        assert_eq!(read["data"]["bytes"], json!(vec![client as u8; 8]));
    }
    assert_eq!(request(&service.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

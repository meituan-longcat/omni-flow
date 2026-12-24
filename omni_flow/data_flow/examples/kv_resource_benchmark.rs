//! Pure Rust management microbenchmark. CPU 32-byte KV pages deliberately do
//! not model GPU bandwidth or model forward latency. No Python process is used.
use omni_flow_data_flow_v2::{
    global_param::sequence::identity::IdentityRows,
    sdk::{
        kv_sequence::KvPagePlan,
        resource_prepare::{prepare_async,PrepareRequest,ResourcePrepareSource,ResourcePrefixPolicy},
        sequence::NativeKvConfig,
        RpcClient, RpcLimits},
    service::config::ServiceConfig};
use omni_native_runtime::{
    promise::promise,
    task::{block_on, Task}};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Arc,
    time::{Duration, Instant}};
struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn option(name: &str, default: &str) -> String {
    let args = std::env::args().collect::<Vec<_>>();
    args.windows(2)
        .find(|v| v[0] == name)
        .map(|v| v[1].clone())
        .unwrap_or_else(|| default.into())
}
fn count(name: &str, default: usize) -> usize {
    option(name, &default.to_string()).parse().unwrap()
}
fn rpc(socket: &Path, value: Value) -> std::io::Result<Value> {
    use std::os::unix::net::UnixStream;
    let control = omni_flow_data_flow_v2::service::protocol::control_socket(socket);
    let mut stream = UnixStream::connect(
        if value["method"] == "health" || value["method"] == "shutdown" {
            &control
        } else {
            socket
        },
    )?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut bytes = serde_json::to_vec(&value)?;
    bytes.push(b'\n');
    stream.write_all(&bytes)?;
    let mut line = String::new();
    BufReader::new(stream).read_line(&mut line)?;
    Ok(serde_json::from_str(&line)?)
}
fn main() {
    let concurrency = count("--concurrency", 64);
    let pages = count("--pages", 1024);
    let hit = count("--hit-pages", 0);
    let page_size = count("--page-size", 64);
    let budget = count("--budget", 256);
    let rounds = count("--rounds", 3);
    let warmup = count("--warmup", 1);
    let workers = count("--workers", 4);
    let transfer_workers = count("--transfer-workers", workers);
    let connections = count("--connections", 16);
    let timeout_seconds = count("--timeout-seconds", 300);
    // Optional process-independent clock anchors for separating CPU samples
    // of preparation from cleanup. Disabled in normal latency comparisons.
    let phase_timestamps: bool = option("--phase-timestamps", "false").parse().unwrap();
    let output = PathBuf::from(option("--output", "kv-resource-benchmark.json"));
    assert!(concurrency > 0 && pages > 0 && hit <= pages && page_size > 0 && rounds > 0);
    let dir = tempfile::tempdir().unwrap();
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let redis_socket = dir.path().join("redis.sock");
    let redis_bin = option(
        "--redis",
        "/opt/omni-flow/cu129-sglang0522/bin/redis-server",
    );
    let mut redis = Process(
        Command::new(redis_bin)
            .args([
                "--port",
                "0",
                "--save",
                "",
                "--appendonly",
                "no",
                "--unixsocket",
            ])
            .arg(&redis_socket)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let redis_url = format!("redis+unix://{}", redis_socket.display());
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        assert!(redis.0.try_wait().unwrap().is_none(), "redis exited");
        if redis::Client::open(redis_url.as_str())
            .unwrap()
            .get_connection()
            .is_ok()
        {
            break;
        }
        assert!(Instant::now() < deadline, "redis startup timeout");
        std::thread::sleep(Duration::from_millis(10));
    }
    let slots = concurrency * (pages + budget.div_ceil(page_size)) + pages + 32;
    let config:ServiceConfig=serde_json::from_value(json!({
        "transport":{"kind":"local"},"socket":dir.path().join("service.sock"),"endpoint":"resource-benchmark","namespace":"resource-benchmark",
        "metadata_domain":"resource-benchmark","metadata_mode":"redis","redis_url_env":"OMNI_BENCH_PRIVATE_REDIS","redis_timeout_ms":5000,
        "matching":{},"heartbeat_ms":100,"provider_ttl_ms":300000,"workers":workers,"max_connections":512,
        "control_workers":8,"max_control_connections":128,"max_owner_connections":128,"max_frame_bytes":16777216,"io_timeout_ms":60000,
        "max_host_bytes":1073741824,"global_reference_limit":1048576,
        "sessions":{"max_sessions":1024,"max_streams":64,"max_pages_per_session":262144,"max_retained_pages":1048576,"max_publication_pages":262144,"max_retained_bytes":268435456},
        "tmp":{"capacity_bytes":4096,"max_owners":1024,"max_outputs_per_owner":16,"max_output_bytes":512,"max_cache_entries":0},
        "weights":{"capacity_bytes":4096,"max_weights":16,"max_weight_bytes":512},
        "transfers":{"workers":transfer_workers,"capacity":4096,"reserved_demand":2,"max_records":65536,"max_active_bytes":134217728,"aging_ms":100},
        "registration":{"max_resources":32,"max_pools":32,"max_slots":4194304,"max_device_bytes":0,"max_file_bytes":0},
        "resources":[{"name":"cache","parameter":"kv","revision":"v1","schema":"s1","layout":"cpu32","components":["kv"]}],
        "pools":[{"name":"kv","slots":slots,"page_bytes":32,"storage":{"medium":"host"}}]
    })).unwrap();
    config.validate().unwrap();
    let config_path = dir.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    let daemon_bin = option(
        "--daemon",
        std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("omni-data-flow-v2")
            .to_str()
            .unwrap(),
    );
    let log_path = output.with_extension("daemon.log");
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut daemon = Process(
        Command::new(&daemon_bin)
            .arg(config_path)
            .env(&config.redis_url_env, &redis_url)
            .stdout(Stdio::null())
            .stderr(fs::File::create(&log_path).unwrap())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        assert!(
            daemon.0.try_wait().unwrap().is_none(),
            "daemon exited; inspect {}",
            log_path.display()
        );
        if rpc(&config.socket, json!({"method":"health"})).is_ok_and(|v| v["data"]["ready"] == true)
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "daemon startup timeout; inspect {}",
            log_path.display()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let limits = RpcLimits {
        data_connections: connections,
        control_connections: 8,
        max_frame_bytes: 16777216,
        ..Default::default()
    };
    let client = Arc::new(RpcClient::connect(&config.socket, limits).unwrap());
    let kv: NativeKvConfig = serde_json::from_value(
        json!({"resource":"cache","component":"kv","pool":"kv","rank":{"rank":0,"component":0}}),
    )
    .unwrap();
    let hashes: IdentityRows = (0..pages * page_size)
        .map(|v| v as i128 + 1000)
        .collect::<Vec<_>>()
        .into();
    let seed_plan = KvPagePlan::from_hashes(&hashes, page_size, 0, None).unwrap();
    let mut rows = Vec::new();
    let mut cohorts = Vec::new();
    // Native continuation workers are not a Tokio executor. A process watchdog
    // bounds benchmark failures, including a worker panic before a cohort gate.
    // It tears down this private fixture; it never claims resource retirement.
    let (watchdog_done, watchdog_rx) = std::sync::mpsc::channel::<()>();
    let failure_output = output.clone();
    let daemon_pid = daemon.0.id();
    let redis_pid = redis.0.id();
    std::thread::spawn(move || {
        if matches!(
            watchdog_rx.recv_timeout(Duration::from_secs(timeout_seconds as u64)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ) {
            let _=fs::write(failure_output, json!({"entry":"pure-rust","failed":true,"reason":"benchmark watchdog timeout; possible failed cohort task","physically_retired":false,"timeout_seconds":timeout_seconds}).to_string());
            unsafe {
                libc::kill(daemon_pid as i32, libc::SIGKILL);
                libc::kill(redis_pid as i32, libc::SIGKILL);
                libc::waitpid(daemon_pid as i32, std::ptr::null_mut(), 0);
                libc::waitpid(redis_pid as i32, std::ptr::null_mut(), 0);
            }
            std::process::exit(2);
        }
    });
    block_on(async {
        for &id in &seed_plan.computed_pages()[..hit] {
            client.call_async(json!({"method":"initialize","resource":"cache","component":"kv","page_id":id,"pool":"kv","bytes":vec![37u8;32]})).await.unwrap();
        }
        for round in 0..warmup + rounds {
            let is_warmup = round < warmup;
            let gate = Arc::new(tokio::sync::Barrier::new(concurrency));
            let allocated_gate = Arc::new(tokio::sync::Barrier::new(concurrency));
            let mut jobs = Vec::new();
            let cohort = Instant::now();
            for index in 0..concurrency {
                let client = client.clone();
                let kv = kv.clone();
                let hashes = hashes.clone();
                let gate = gate.clone();
                let allocated_gate = allocated_gate.clone();
                let (sender, pending) = promise();
                jobs.push(pending);
                Task::spawn_background(async move {
                    let name = format!("round-{round}-request-{index}");
                    let request = client
                        .begin_named_request_async(&name, Some(&name))
                        .await
                        .unwrap();
                    gate.wait().await;
                    let prepare_begin_ns=phase_timestamps.then(omni_flow_data_flow_v2::service::observability::monotonic_ns);
                    let began = Instant::now();
                    let plan = KvPagePlan::from_hashes(&hashes, page_size, 0, None).unwrap();
                    let hashed = Instant::now();
                    let mut resources=prepare_async(client.clone(),request,PrepareRequest {kv_options:None,existing_allocations:vec![],publication_context:None,session:None,demand_policy:None,serving:None,
                        source:ResourcePrepareSource::NewInput {page_ids:plan.computed_pages().to_vec(),total_len:pages*page_size,kv_end:pages*page_size},
                        kv:Some(kv),allocate_kv:true,page_size,allocation_budget:budget,
                        prefix:ResourcePrefixPolicy::MaxAvailable {limit:None,min_forward_rows:0},demands:vec![]}).await.unwrap();
                    let hit_tokens = resources.prefix_len;
                    assert_eq!(hit_tokens, hit * page_size);
                    let lease=resources.kv.take().expect("unified preparation must allocate KV");
                    let allocated = Instant::now();
                    let assignment = lease.allocation_assignment().unwrap();
                    assert_eq!(assignment.read_slots.len(), hit);
                    assert_eq!(
                        assignment.private_slots.len(),
                        pages + budget.div_ceil(page_size) - hit
                    );
                    let prepared = Instant::now();
                    let prepare_end_ns=phase_timestamps.then(omni_flow_data_flow_v2::service::observability::monotonic_ns);
                    allocated_gate.wait().await;
                    let closing = Instant::now();
                    let cleanup_begin_ns=phase_timestamps.then(omni_flow_data_flow_v2::service::observability::monotonic_ns);
                    lease.close_async().await.unwrap();
                    let lease_closed = Instant::now();
                    drop(resources);
                    drop(lease);
                    let receipt = client
                        .finish_named_request_async(&name, Some(&name), false)
                        .await
                        .unwrap();
                    let retired = Instant::now();
                    let cleanup_end_ns=phase_timestamps.then(omni_flow_data_flow_v2::service::observability::monotonic_ns);
                    assert!(
                        receipt["released"] == true || receipt["already_closed"] == true,
                        "unconfirmed retirement: {receipt}"
                    );
                    assert_eq!(
                        client.cleanup_named_request_id(&name, Some(&name)).unwrap(),
                        None
                    );
                    let ms = |d: Duration| d.as_secs_f64() * 1000.;
                    sender.resolve(json!({"round":round,"warmup":is_warmup,"index":index,"request":request,"hash_ms":ms(hashed-began),"match_ms":null,
                        "phase_clock":if phase_timestamps {Some("CLOCK_MONOTONIC")} else {None},
                        "prepare_begin_ns":prepare_begin_ns,"prepare_end_ns":prepare_end_ns,"cleanup_begin_ns":cleanup_begin_ns,"cleanup_end_ns":cleanup_end_ns,
                        "allocate_ms":null,"kv_prepare_ms":Some(ms(allocated-began)),"resource_prepare_ms":ms(allocated-hashed),"total_prepare_ms":ms(prepared-began),
                        "close_ms":ms(lease_closed-closing),"request_retire_ms":ms(retired-lease_closed),"read_pages":assignment.read_slots.len(),
                        "private_pages":assignment.private_slots.len(),"hit_tokens":hit_tokens,"retirement_receipt":receipt,"physically_retired":true}));
                });
            }
            for job in jobs {
                rows.push(job.await.unwrap());
            }
            let health = client.call_async(json!({"method":"health"})).await.unwrap();
            for key in [
                "global_private_reserved_pages",
                "global_held_references",
                "global_private_quarantined_pages",
                "transfer_quarantined_bytes",
            ] {
                assert_eq!(health[key].as_u64(), Some(0), "remaining {key}: {health}");
            }
            cohorts.push(json!({"round":round,"warmup":is_warmup,"wall_ms":cohort.elapsed().as_secs_f64()*1000.,"health":health}));
            eprintln!("round {round} completed: C{concurrency}, pages={pages}, hits={hit}");
        }
    });
    let mut stats = serde_json::Map::new();
    for key in [
        "hash_ms",
        "match_ms",
        "allocate_ms",
        "resource_prepare_ms",
        "kv_prepare_ms",
        "total_prepare_ms",
        "close_ms",
        "request_retire_ms",
    ] {
        let mut values = rows
            .iter()
            .filter(|r| r["warmup"] == false)
            .filter_map(|r| r[key].as_f64())
            .collect::<Vec<_>>();
        if values.is_empty() {continue;}
        values.sort_by(f64::total_cmp);
        stats.insert(key.into(),json!({"mean":values.iter().sum::<f64>()/values.len() as f64,"p50":values[values.len()/2],"p95":values[((values.len() as f64*0.95).ceil() as usize-1).min(values.len()-1)],"max":values.last()}));
    }
    // Report-only projection after every timed cohort and physical retirement.
    // The shared sink remains default-off and has no lifecycle authority.
    let sdk_stage_diagnostics = omni_flow_data_flow_v2::sdk::history_diagnostics::snapshot();
    let daemon_diagnostics = if omni_flow_data_flow_v2::sdk::history_diagnostics::enabled() {
        match block_on(client.call_async(json!({"method":"observe","query":{"action":"dump"}}))) {
            Ok(value) => value,
            Err(error) => json!({"error":error.to_string()})}
    } else {
        Value::Null
    };
    let report = json!({"entry":"pure-rust","scope":"CPU32B KV resource management; excludes model/GPU/transport tensor capture", "concurrency":concurrency,"pages":pages,"hit_pages":hit,"page_size":page_size,"budget_tokens":budget,"rounds":rounds,"warmup":warmup,"workers":workers,"transfer_workers":transfer_workers,"connections":connections,"daemon":daemon_bin,"configuration":config,"stats_ms":stats,"cohorts":cohorts,"rows":rows,"sdk_stage_diagnostics":sdk_stage_diagnostics,"daemon_diagnostics":daemon_diagnostics});
    fs::write(&output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("{}", report["stats_ms"]);
    client.close();
    assert_eq!(
        rpc(&config.socket, json!({"method":"shutdown"})).unwrap()["status"],
        "ok"
    );
    let _ = watchdog_done.send(());
}

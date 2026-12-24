#[path = "service_process/c18_serving_publication_bench.rs"] mod c18_serving_publication_bench;
// End-to-end native daemon tests with private Redis processes and sockets.
#[cfg(feature="native-transfer-tests")]
#[path = "service_process/preload_batch.rs"] mod preload_batch;
#[path = "service_process/global_faults.rs"] mod global_faults;
#[path = "service_process/private_alloc.rs"] mod private_alloc;
#[path = "service_process/group_alloc.rs"] mod group_alloc;
#[path = "service_process/resource_prepare.rs"] mod resource_prepare;
#[path = "service_process/resource_prepare_activation.rs"] mod resource_prepare_activation;
#[path = "service_process/resource_prepare_transport.rs"] mod resource_prepare_transport;
#[path = "service_process/native_sdk.rs"] mod native_sdk;
#[path = "service_process/native_request_scope.rs"] mod native_request_scope;
#[path = "service_process/slot_worker.rs"] mod slot_worker;
#[path = "service_process/observability.rs"] mod observability;
#[path = "service_process/registration_retirement.rs"] mod registration_retirement;
#[path = "service_process/global_host_producer.rs"] mod global_host_producer;
#[path = "service_process/tensor_resources.rs"] mod tensor_resources;
#[path = "service_process/concurrent_load.rs"] mod concurrent_load;
#[cfg(feature="native-device-tests")]
#[path = "service_process/native_producer.rs"] mod native_producer;
#[path = "support/disposable_child.rs"] mod disposable_child;
use omni_flow_data_flow_v2::service::config::{ServiceConfig, ResourceConfig, PoolConfig, PoolStorage};
use omni_flow_data_flow_v2::service::owner::OwnerHandle;
use omni_flow_data_flow_v2::service::client::ClientConnection;
use omni_flow_data_flow_v2::global_param::{FileDurability, metadata::redis::RedisMetadata, replicas::PageIdentity};
use serde_json::{json, Value};
use std::{fs, io::{BufRead, BufReader, Read, Write}, os::unix::{net::UnixStream, fs::PermissionsExt},
    path::Path, process::{Child, Command, Stdio}, thread, time::{Duration, Instant}};

struct Process(Child);
impl Drop for Process { fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); } }
struct RedisServer { process: Process, url: String, _dir: tempfile::TempDir }
impl RedisServer {
    fn start() -> Self {
        let dir = tempfile::tempdir().unwrap(); let socket = dir.path().join("redis.sock");
        let binary = std::env::var("REDIS_SERVER_BIN").unwrap_or_else(|_| {
            if Path::new("/opt/omni-flow/redis/usr/bin/redis-server").exists() {
                "/opt/omni-flow/redis/usr/bin/redis-server".into()
            } else { "redis-server".into() }
        });
        let child = Command::new(binary).args(["--port", "0", "--save", "", "--appendonly", "no", "--unixsocket"])
            .arg(&socket).current_dir(dir.path()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let mut server = Self { process: Process(child), url: format!("redis+unix://{}", socket.display()), _dir: dir };
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            assert!(server.process.0.try_wait().unwrap().is_none(), "Redis startup failed");
            if redis::Client::open(server.url.as_str()).unwrap().get_connection().is_ok() { return server; }
            assert!(Instant::now() < deadline, "Redis startup timeout"); thread::sleep(Duration::from_millis(10));
        }
    }
    fn raw(&self) -> redis::Connection { redis::Client::open(self.url.as_str()).unwrap().get_connection().unwrap() }
    fn stop(&mut self) { self.process.0.kill().unwrap(); self.process.0.wait().unwrap(); }
}
fn config(dir: &Path, recomputable: bool) -> ServiceConfig {
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).unwrap();
    // Use the same deserialization defaults as daemon startup for optional fields.
    serde_json::from_value(json!({
        "transport": omni_flow_data_flow_v2::service::config::TransportConfig::Local,
        "socket": dir.join("service.sock"), "endpoint": "test-provider", "namespace": "service-test",
        "sessions": omni_flow_data_flow_v2::global_param::sessions::SessionLimits {max_sessions:16,max_streams:64,
            max_pages_per_session:1024,max_retained_pages:4096,max_publication_pages:1024,max_retained_bytes:32768},
        "redis_url_env": "DATA_FLOW_V2_TEST_REDIS_URL", "redis_timeout_ms": 100, "matching":crate_matching_config(),
        "heartbeat_ms": 50, "provider_ttl_ms": 2000, "workers": 4, "max_connections": 8,
        "control_workers": 1, "max_control_connections": 4, "max_owner_connections": 4,
        "max_frame_bytes": 4096, "io_timeout_ms": 200, "max_host_bytes": 65536, "global_reference_limit":65536,
        "tmp": omni_flow_data_flow_v2::tmp_param::TmpLimits { capacity_bytes: 4096, max_owners: 64, max_outputs_per_owner: 16, max_output_bytes: 512, max_cache_entries: 0 },
        "weights": omni_flow_data_flow_v2::weight_share::WeightLimits { capacity_bytes: 4096, max_weights: 16, max_weight_bytes: 512 },
        "transfers": omni_flow_data_flow_v2::global_param::transfers::TransferLimits {workers:2,capacity:16,reserved_demand:2,max_records:32,max_active_bytes:512,aging_ms:100},
        "resources": vec![ResourceConfig { name: "cache".into(), parameter: "kv".into(), revision: "v1".into(),
            schema: "s1".into(), layout: "tp1".into(), components: vec!["kv".into()], component_layouts:Default::default(),layout_coverage:None }],
        "pools": vec![PoolConfig { name: "host".into(), slots: 64, page_bytes: 8, storage: PoolStorage::Host,reserved_prefix_slots:0 },
            PoolConfig { name: "ssd".into(), slots: 64, page_bytes: 8,reserved_prefix_slots:0,
                storage: PoolStorage::File { directory: dir.to_path_buf(), volume: "test".into(), durability: FileDurability::SyncData } }]})).expect("valid fixed-budget service fixture")
}
#[test]
fn preload_metadata_versions_and_ingress_frames_share_the_host_budget() {
    use omni_flow_data_flow_v2::{service::{config::TransportConfig,remote::RemoteConfig},transfer_engine::Protocol};
    let dir=tempfile::tempdir().unwrap();let mut value=config(dir.path(),true);
    value.endpoint="127.0.0.1:12345".into();
    value.transport=TransportConfig::Mooncake {library:std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
        host:"127.0.0.1".into(),port:0,protocol:Protocol::Tcp,timeout_ms:1000};
    value.remote=Some(RemoteConfig {bind:value.endpoint.parse().unwrap(),namespace:value.namespace.clone(),
        token_env:"UNUSED_CONFIG_TEST_TOKEN".into(),allowed_peers:vec!["127.0.0.1".parse().unwrap()],
        max_connections:2,handshake_ms:1000,staging_pool:Some("host".into()),preload_collection_timeout_ms:300_000,preload_max_metadata_bytes:1024});
    let physical=64*8+value.tmp.capacity_bytes+value.weights.capacity_bytes+value.sessions.max_retained_bytes;
    let preload=2*(5*1024+2*1024*1024);
    assert_eq!(value.remote.as_ref().unwrap().preload_metadata_budget().unwrap(),preload);
    value.max_host_bytes=physical+preload-1;assert!(value.validate().is_err());
    value.max_host_bytes+=1;value.validate().unwrap();
    value.remote.as_mut().unwrap().preload_max_metadata_bytes=0;
    value.max_host_bytes=physical;value.validate().unwrap();
    value.remote.as_mut().unwrap().preload_max_metadata_bytes=usize::MAX;
    assert!(value.remote.as_ref().unwrap().preload_metadata_budget().is_err());
    assert!(value.validate().is_err());
}

#[test]
fn device_config_accounts_pinned_staging_and_does_not_apply_json_tensor_size_limit() {
    let dir=tempfile::tempdir().unwrap();let mut value=config(dir.path(),true);
    value.transfers.max_active_bytes=2*1024*1024;
    value.pools.push(PoolConfig {name:"gpu".into(),slots:2,page_bytes:1024*1024,storage:PoolStorage::device(0,omni_flow_data_flow_v2::memory::DeviceKind::Cuda),reserved_prefix_slots:0});
    let error=value.validate().unwrap_err().to_string();
    assert!(error.contains("host memory budget exceeded") && error.contains("pools and pinned staging="),"{error}");
    value.max_host_bytes+=4*1024*1024;value.validate().unwrap();
    let encoded=serde_json::to_vec(&value).unwrap();
    serde_json::from_slice::<ServiceConfig>(&encoded).unwrap().validate().unwrap();
    value.pools.last_mut().unwrap().storage=PoolStorage::device(u32::MAX,omni_flow_data_flow_v2::memory::DeviceKind::Cuda);
    assert!(value.validate().is_err());
}

#[cfg(feature="native-device-tests")]
#[test]
fn daemon_device_pool_uses_real_cuda_and_existing_transfer_rpc() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut value=config(dir.path(),true);
    let ordinal=std::env::var("OMNI_FLOW_V2_CUDA_DEVICE").expect("explicit CUDA ordinal").parse().unwrap();
    value.max_host_bytes+=4*1024*1024;
    value.pools.push(PoolConfig {name:"gpu".into(),slots:4,page_bytes:8,storage:PoolStorage::device(ordinal,omni_flow_data_flow_v2::memory::DeviceKind::Cuda),reserved_prefix_slots:0});
    let mut daemon=spawn(&value,dir.path(),&redis);ready(&mut daemon,&value.socket);initialize(&value.socket);
    for (source,target) in [("host","gpu"),("gpu","ssd")] {
        let response=request(&value.socket,json!({"method":"copy","resource":"cache","component":"kv","page_id":1,"source":source,"target":target})).unwrap();
        assert_eq!(response["status"],"ok","{response}");
        let read=request(&value.socket,json!({"method":"read","resource":"cache","component":"kv","page_id":1,"pool":target})).unwrap();
        assert_eq!(read["data"]["bytes"],json!([1,2,3,4,5,6,7,8]),"{read}");
    }
    assert_eq!(request(&value.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}
fn spawn(config: &ServiceConfig, dir: &Path, redis: &RedisServer) -> Process {
    let path = dir.join("config.json"); fs::write(&path, serde_json::to_vec(config).unwrap()).unwrap();
    // An explicit frozen daemon permits identical-driver control/candidate tests.
    let binary=std::env::var_os("OMNI_FLOW_V2_TEST_DAEMON")
        .unwrap_or_else(||env!("CARGO_BIN_EXE_omni-data-flow-v2").into());
    Process(Command::new(binary).arg(path)
        .env(&config.redis_url_env, &redis.url).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap())
}
fn request(socket: &Path, request: Value) -> std::io::Result<Value> {
    let target = if serde_json::from_value::<omni_flow_data_flow_v2::service::protocol::ServiceRequest>(request.clone())
        .is_ok_and(|r| r.is_control()) {
        omni_flow_data_flow_v2::service::protocol::control_socket(socket)
    } else { socket.to_path_buf() };
    raw_request(&target, request)
}
fn raw_request(socket: &Path, request: Value) -> std::io::Result<Value> {
    let mut stream = ClientConnection::connect(socket)?;
    stream.set_read_timeout(Some(Duration::from_secs(3)))?; stream.set_write_timeout(Some(Duration::from_secs(3)))?;
    let mut bytes = serde_json::to_vec(&request)?; bytes.push(b'\n'); stream.write_all(&bytes)?;
    let mut line = String::new(); BufReader::new(stream).read_line(&mut line)?;
    Ok(serde_json::from_str(&line)?)
}
fn ready(process: &mut Process, socket: &Path) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = process.0.try_wait().unwrap() {
            let mut stderr = String::new(); process.0.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
            panic!("daemon exited {status}: {stderr}");
        }
        if request(socket, json!({"method":"health"})).is_ok_and(|r| r["data"]["ready"] == true) { return; }
        assert!(Instant::now() < deadline, "service readiness timeout"); thread::sleep(Duration::from_millis(10));
    }
}
fn exit_status(process: &mut Process) -> std::process::ExitStatus {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = process.0.try_wait().unwrap() { return status; }
        assert!(Instant::now() < deadline, "service exit timeout"); thread::sleep(Duration::from_millis(10));
    }
}
fn page_request(method: &str, pool: &str) -> Value {
    json!({"method":method,"resource":"cache","component":"kv","page_id":1,"pool":pool})
}
fn initialize(socket: &Path) {
    let mut input = page_request("initialize", "host"); input["bytes"] = json!([1,2,3,4,5,6,7,8]);
    assert_eq!(request(socket, input).unwrap()["status"], "ok");
}

#[test]
fn owner_connections_have_separate_capacity_and_no_idle_deadline() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(), true);
    config.max_owner_connections = 1;
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket); initialize(&config.socket);
    let owner = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    assert!(OwnerHandle::connect(&config.socket,Duration::from_secs(2)).is_err());
    let call = |r| request(&config.socket,json!({"method":"transfer","request":r})).unwrap();
    assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish","request":1,"owner":owner.token(),
        "outputs":[{"name":"owned","bytes":[1,2,3]}]}})).unwrap()["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["status"],"ok");
    // The single-shot route is removed: no unattached owner can be leaked by
    // losing an open_owner RPC response.
    assert_eq!(call(json!({"operation":"open_owner"}))["status"],"error");
    thread::sleep(Duration::from_millis(config.io_timeout_ms+50));
    assert_eq!(call(json!({"operation":"cancel_request","owner":owner.token(),"request":1}))["status"],"ok");
    let token = owner.token(); drop(owner);
    let deadline = Instant::now()+Duration::from_secs(3);
    loop {
        let reply = call(json!({"operation":"poll_request","owner":token,"request":1}));
        if reply["kind"] == "stale" { break; }
        assert!(Instant::now()<deadline); thread::sleep(Duration::from_millis(2));
    }
    wait_tmp_empty(&config.socket);
    let next = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap(); assert_ne!(next.token(),token);
    assert_eq!(request(&config.socket,page_request("read","host")).unwrap()["status"],"ok");
    // Idle owner connections do not prevent graceful shutdown.
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
    assert!(!omni_flow_data_flow_v2::service::protocol::owner_socket(&config.socket).exists());
}

#[test]
fn killed_client_closes_its_owner_and_releases_capacity_wait() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(), true);
    config.pools[1].slots = 1;
    config.tmp.capacity_bytes = 3; config.tmp.max_output_bytes = 3;
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket); initialize(&config.socket);
    let mut fill = page_request("initialize","ssd"); fill["page_id"] = json!(99); fill["bytes"] = json!(vec![9;8]);
    assert_eq!(request(&config.socket,fill).unwrap()["status"],"ok");
    let mut client = disposable_child::spawn(Command::new(std::env::current_exe().unwrap())
        .args(["--exact","fixture_owner_client","--nocapture"])
        .env("OMNI_DFV2_OWNER_CLIENT_SOCKET",&config.socket).stdin(Stdio::piped()).stdout(Stdio::piped())).unwrap();
    let mut output = BufReader::new(client.0.stdout.take().unwrap());
    let owner: omni_flow_data_flow_v2::global_param::transfers::OwnerToken = loop {
        let mut line = String::new(); assert!(output.read_line(&mut line).unwrap()>0);
        if let Some(value) = line.trim().strip_prefix("owner_client=") { break serde_json::from_str(value).unwrap(); }
    };
    let weights = |r| request(&config.socket,json!({"method":"cpu_weight","request":r})).unwrap();
    let load = weights(json!({"operation":"acquire_cpu_load_lock","owner":owner}))["data"]["token"].clone();
    let key = json!({"model":"test","revision":"v1","tensor":"orphan"});
    let spec = json!({"dtype":"u8","shape":[4]});
    let ticket = weights(json!({"operation":"begin","token":load,"key":key,"spec":spec}))["data"]["ticket"].clone();
    assert!(!ticket.is_null());
    assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish","request":1,"owner":owner,
        "outputs":[{"name":"owned","bytes":[1,2,3]}]}})).unwrap()["status"],"ok");
    let call = |r| request(&config.socket,json!({"method":"transfer","request":r})).unwrap();
    assert_eq!(request(&config.socket,json!({"method":"global","request":{"operation":"acquire","owner":owner,"request":1,
        "items":[{"resource":"cache","component":"kv","page_id":1,"pool":"host"},
                 {"resource":"cache","component":"kv","page_id":99,"pool":"ssd"}]}})).unwrap()["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"],2);
    assert_eq!(call(json!({"operation":"submit_request","owner":owner,"request":1,"items":[{"operation":1,
        "transfer":{"resource":"cache","component":"kv","page_id":1,"source":"host","target":"ssd",
        "kind":"demand","retire_source":false}}]}))["status"],"ok");
    let deadline = Instant::now()+Duration::from_secs(3);
    while call(json!({"operation":"poll_request","owner":owner,"request":1}))["data"]["operations"][0]["status"]["state"] != "waiting_capacity" {
        assert!(Instant::now()<deadline); thread::sleep(Duration::from_millis(2));
    }
    client.0.kill().unwrap(); assert!(!client.0.wait().unwrap().success());
    while call(json!({"operation":"poll_request","owner":owner,"request":1}))["kind"] != "stale" {
        assert!(Instant::now()<deadline); thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(call(json!({"operation":"cancel_request","owner":owner,"request":2}))["kind"],"stale");
    wait_tmp_empty(&config.socket);
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["weight_used_bytes"],0);
    let deadline=Instant::now()+Duration::from_secs(3);
    while request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"]!=0 {
        assert!(Instant::now()<deadline,"killed owner's Global refs did not drain");thread::yield_now();
    }
    assert_eq!(weights(json!({"operation":"commit","key":key,"ticket":ticket,"bytes":[1,2,3,4]}))["kind"],"stale");
    let survivor = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let next = wait_weight_loader(&config.socket,survivor.token());
    assert_eq!(weights(json!({"operation":"release_load_lock","token":next}))["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish","request":1,"owner":owner,
        "outputs":[{"name":"late","bytes":[4]}]}})).unwrap()["kind"],"stale");
    // Refill the entire Tmp budget after SIGKILL, not just its accounting counters.
    assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish","request":1,"owner":survivor.token(),
        "outputs":[{"name":"reused","bytes":[4,5,6]}]}})).unwrap()["status"],"ok");
    assert_eq!(call(json!({"operation":"release_request","owner":survivor.token(),"request":1}))["data"]["released"],true);
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["tmp_used_bytes"],0);
    let mut read = page_request("read","ssd"); read["page_id"] = json!(99);
    assert_eq!(request(&config.socket,read).unwrap()["data"]["bytes"],json!(vec![9;8]));
    // The dead owner's SSD pin and waiting transfer must both be gone: the only
    // slot can be evicted and reused by a different owner's demand request.
    let mut evict = page_request("evict","ssd"); evict["page_id"] = json!(99);
    assert_eq!(request(&config.socket,evict).unwrap()["status"],"ok");
    assert_eq!(call(json!({"operation":"submit_request","owner":survivor.token(),"request":2,"items":[{"operation":1,
        "transfer":{"resource":"cache","component":"kv","page_id":1,"source":"host","target":"ssd",
        "kind":"demand","retire_source":false}}]}))["status"],"ok");
    let deadline = Instant::now()+Duration::from_secs(3);
    loop {
        let status=call(json!({"operation":"poll_request","owner":survivor.token(),"request":2}));
        if status["data"]["operations"][0]["status"]["state"]=="complete" {break;}
        assert!(Instant::now()<deadline,"capacity was not reusable after SIGKILL: {status}");
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(call(json!({"operation":"release_request","owner":survivor.token(),"request":2}))["data"]["released"],true);
    assert_eq!(request(&config.socket,page_request("read","ssd")).unwrap()["data"]["bytes"],json!([1,2,3,4,5,6,7,8]));
    assert_eq!(request(&config.socket,page_request("evict","host")).unwrap()["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn fixture_owner_client() {
    let Some(socket) = std::env::var_os("OMNI_DFV2_OWNER_CLIENT_SOCKET") else { return; };
    let owner = OwnerHandle::connect(Path::new(&socket),Duration::from_secs(3)).unwrap();
    println!("owner_client={}",serde_json::to_string(&owner.token()).unwrap()); std::io::stdout().flush().unwrap();
    let mut byte = [0;1]; let _ = std::io::stdin().read(&mut byte);
    drop(owner);
}

#[test]
fn daemon_request_replay_survives_rpc_disconnect_and_release_fences_old_ids() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), true);
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket); initialize(&config.socket);
    let call = |r| request(&config.socket, json!({"method":"transfer","request":r})).unwrap();
    let owner_handle = OwnerHandle::connect(&config.socket, Duration::from_secs(3)).unwrap();
    let owner = owner_handle.token();
    let submit = |sequence| json!({"operation":"submit_request","owner":owner,"request":sequence,
        "items":[{"operation":1,"transfer":{"resource":"cache","component":"kv","page_id":1,
            "source":"host","target":"ssd","kind":"demand","retire_source":false}}]});
    // The request has a stable identity before a response is received. Dropping
    // this ordinary RPC connection must neither cancel nor re-execute its IO.
    let mut stream = UnixStream::connect(&config.socket).unwrap();
    let mut bytes = serde_json::to_vec(&json!({"method":"transfer","request":submit(1)})).unwrap(); bytes.push(b'\n');
    stream.write_all(&bytes).unwrap(); drop(stream);
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let status = call(json!({"operation":"poll_request","owner":owner,"request":1}));
        if status["data"]["operations"][0]["status"]["state"] == "complete" { break; }
        assert!(Instant::now() < deadline, "{status}"); thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(request(&config.socket, page_request("evict", "host")).unwrap()["status"], "ok");
    assert_eq!(call(submit(1))["data"]["operations"][0]["status"]["state"], "complete");
    assert_eq!(call(json!({"operation":"release_request","owner":owner,"request":1}))["data"]["released"], true);
    assert_eq!(call(submit(1))["kind"], "stale");
    assert_eq!(request(&config.socket, page_request("read", "ssd")).unwrap()["data"]["bytes"], json!([1,2,3,4,5,6,7,8]));
    call(json!({"operation":"cancel_request","owner":owner,"request":2}));
    assert_ne!(call(submit(2))["status"], "ok");
    assert_eq!(call(json!({"operation":"close_owner","owner":owner}))["status"], "ok");
    assert_eq!(call(json!({"operation":"close_owner","owner":owner}))["status"], "ok");
    assert_eq!(call(submit(3))["kind"], "stale");
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_releases_capacity_wait_without_an_extra_ack_or_business_timeout() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(), true);
    config.pools[1].slots = 1;
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket); initialize(&config.socket);
    let mut fill = page_request("initialize", "ssd"); fill["page_id"] = json!(99); fill["bytes"] = json!(vec![9;8]);
    assert_eq!(request(&config.socket, fill).unwrap()["status"], "ok");
    let call = |r| request(&config.socket, json!({"method":"transfer","request":r})).unwrap();
    let owner_handle = OwnerHandle::connect(&config.socket, Duration::from_secs(3)).unwrap();
    let owner = owner_handle.token();
    let submit = json!({"operation":"submit_request","owner":owner,"request":1,
        "items":[{"operation":1,"transfer":{"resource":"cache","component":"kv","page_id":1,
            "source":"host","target":"ssd","kind":"demand","retire_source":false}}]});
    assert_eq!(call(submit.clone())["status"], "ok");
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let status = call(json!({"operation":"poll_request","owner":owner,"request":1}));
        if status["data"]["operations"][0]["status"]["state"] == "waiting_capacity" { break; }
        assert!(Instant::now() < deadline, "{status}"); thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(call(json!({"operation":"release_request","owner":owner,"request":1}))["data"]["released"], true);
    assert_eq!(call(submit)["kind"], "stale");
    assert_eq!(request(&config.socket, page_request("evict", "host")).unwrap()["status"], "ok");
    assert_eq!(call(json!({"operation":"close_owner","owner":owner}))["status"], "ok");
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_tmp_batch_handoff_cancel_and_shutdown_contract() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), true);
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    let call = |r| request(&config.socket, json!({"method":"tmp", "request":r})).unwrap();
    assert_eq!(call(json!({"operation":"open"}))["status"], "error");
    let a_handle = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap(); let a = a_handle.token();
    let b_handle = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap(); let b = b_handle.token();
    assert_eq!(call(json!({"operation":"publish","request":1, "owner":a, "outputs":[{"name":"x","bytes":[1,2]}]}))["status"], "ok");
    assert_eq!(call(json!({"operation":"handoff","target_request":1, "source":a,"target":b,"names":["x","missing"]}))["status"], "error");
    assert_eq!(call(json!({"operation":"handoff","target_request":1, "source":a,"target":b,"names":["x"]}))["status"], "ok");
    assert_eq!(call(json!({"operation":"read", "owner":b,"name":"x"}))["data"]["bytes"], json!([1,2]));
    assert_eq!(call(json!({"operation":"close", "owner":a}))["status"], "error");
    assert_eq!(request(&config.socket,json!({"method":"transfer","request":{"operation":"close_owner","owner":a}})).unwrap()["status"],"ok");
    assert_eq!(call(json!({"operation":"publish","request":1, "owner":a, "outputs":[{"name":"late","bytes":[3]}]}))["status"], "error");
    assert_eq!(call(json!({"operation":"read", "owner":b,"name":"x"}))["data"]["bytes"], json!([1,2]));
    drop(a_handle); drop(b_handle); wait_tmp_empty(&config.socket);
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

fn wait_tmp_empty(socket: &Path) {
    let deadline = Instant::now()+Duration::from_secs(3);
    loop {
        let health = request(socket,json!({"method":"health"})).unwrap();
        if health["data"]["tmp_used_bytes"] == 0 && health["data"]["tmp_active_owners"] == 0 { return; }
        assert!(Instant::now()<deadline,"temporary scopes did not drain: {health}");
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn failed_tmp_scope_binding_does_not_leak_a_transfer_owner_or_close_another_scope() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(), true);
    config.tmp.max_owners = 1;
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    let first = OwnerHandle::connect(&config.socket, Duration::from_secs(2)).unwrap();
    assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish","request":1,"owner":first.token(),
        "outputs":[{"name":"keep","bytes":[7]}]}})).unwrap()["status"],"ok");
    // More failed bindings than the scheduler's owner record limit. Each
    // failure must roll back its own scope while leaving the first intact.
    for _ in 0..40 { assert!(OwnerHandle::connect(&config.socket, Duration::from_secs(2)).is_err()); }
    assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"read","owner":first.token(),
        "name":"keep"}})).unwrap()["data"]["bytes"],json!([7]));
    let old = first.token(); drop(first); wait_tmp_empty(&config.socket);
    let next = OwnerHandle::connect(&config.socket, Duration::from_secs(2)).unwrap();
    assert!(next.token().id > old.id + 40);
    assert_eq!(request(&config.socket,json!({"method":"transfer","request":{"operation":"cancel_request",
        "owner":next.token(),"request":1}})).unwrap()["status"],"ok");
    drop(next); wait_tmp_empty(&config.socket);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_request_cancel_releases_tmp_and_queued_global_work_not_other_requests_or_consumers() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.tmp.max_cache_entries=2;config.pools[1].slots=1;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    let mut fill=page_request("initialize","ssd");fill["page_id"]=json!(99);fill["bytes"]=json!(vec![9;8]);
    assert_eq!(request(&config.socket,fill).unwrap()["status"],"ok");
    let owner=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let consumer=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let a=owner.token();let b=consumer.token();
    let tmp=|r|request(&config.socket,json!({"method":"tmp","request":r})).unwrap();
    let control=|r|request(&config.socket,json!({"method":"transfer","request":r})).unwrap();
    assert_eq!(request(&config.socket,json!({"method":"global","request":{"operation":"acquire","owner":a,"request":1,
        "items":[{"resource":"cache","component":"kv","page_id":1,"pool":"host"}]}})).unwrap()["data"]["bytes"],json!([8]));
    assert_eq!(tmp(json!({"operation":"publish","owner":a,"outputs":[{"name":"x","bytes":[1]}]}))["kind"],"protocol");
    for (id,name,bytes) in [(1,"x",vec![1,2]),(2,"y",vec![3])] {
        assert_eq!(tmp(json!({"operation":"publish","owner":a,"request":id,"outputs":[{"name":name,"bytes":bytes}]}))["status"],"ok");
    }
    assert_eq!(tmp(json!({"operation":"publish_cache","owner":a,"items":[{"name":"x","key":"k"}]}))["status"],"ok");
    assert_eq!(tmp(json!({"operation":"share","source":a,"targets":[{"owner":b,"request":7,"names":["x"]}]}))["status"],"ok");
    assert_eq!(control(json!({"operation":"submit_request","owner":a,"request":1,"items":[{"operation":1,
        "transfer":{"resource":"cache","component":"kv","page_id":1,"source":"host","target":"ssd","kind":"demand","retire_source":false}}]}))["status"],"ok");
    let deadline=Instant::now()+Duration::from_secs(3);
    loop {
        let status=control(json!({"operation":"poll_request","owner":a,"request":1}));
        if status["data"]["operations"][0]["status"]["state"]=="waiting_capacity" {break;}
        assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(control(json!({"operation":"cancel_request","owner":a,"request":1}))["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"],0);
    assert_eq!(control(json!({"operation":"poll_request","owner":a,"request":1}))["data"]["operations"][0]["status"]["state"],"cancelled");
    assert_eq!(tmp(json!({"operation":"read","owner":a,"name":"x"}))["kind"],"not_found");
    assert_eq!(tmp(json!({"operation":"read","owner":a,"name":"y"}))["data"]["bytes"],json!([3]));
    assert_eq!(tmp(json!({"operation":"read","owner":b,"name":"x"}))["data"]["bytes"],json!([1,2]));
    assert_eq!(tmp(json!({"operation":"query_cache","owner":b,"request":7,"items":[{"name":"cached","key":"k"}]}))["data"]["outputs"][0]["hit"],true);
    assert_eq!(tmp(json!({"operation":"publish","owner":a,"request":1,"outputs":[{"name":"late","bytes":[4]}]}))["kind"],"cancelled");
    for _ in 0..2 { assert_eq!(control(json!({"operation":"release_request","owner":a,"request":1}))["data"]["released"],true); }
    assert_eq!(tmp(json!({"operation":"publish","owner":a,"request":1,"outputs":[{"name":"late","bytes":[4]}]}))["kind"],"stale");
    assert_eq!(tmp(json!({"operation":"publish","owner":a,"request":3,"outputs":[{"name":"x","bytes":[5]}]}))["status"],"ok");
    assert_eq!(control(json!({"operation":"release_request","owner":a,"request":1}))["data"]["released"],true);
    assert_eq!(tmp(json!({"operation":"read","owner":a,"name":"x"}))["data"]["bytes"],json!([5]));
    assert_eq!(control(json!({"operation":"release_request","owner":b,"request":7}))["data"]["released"],true);
    assert_eq!(tmp(json!({"operation":"read","owner":b,"name":"x"}))["kind"],"not_found");
    assert_eq!(tmp(json!({"operation":"clear_cache"}))["data"]["evicted"],1);
    for id in [2,3] { assert_eq!(control(json!({"operation":"release_request","owner":a,"request":id}))["data"]["released"],true); }
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["tmp_used_bytes"],0);
    assert_eq!(request(&config.socket,page_request("read","host")).unwrap()["data"]["bytes"],json!([1,2,3,4,5,6,7,8]));
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_global_request_refs_protect_host_ssd_until_release() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=config(dir.path(),false);
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    assert_eq!(request(&config.socket,json!({"method":"copy","resource":"cache","component":"kv","page_id":1,
        "source":"host","target":"ssd"})).unwrap()["status"],"ok");
    let a=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let b=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let item=|pool|json!({"resource":"cache","component":"kv","page_id":1,"pool":pool});
    let call=|op,owner,id,items|request(&config.socket,json!({"method":"global","request":{"operation":op,"owner":owner,"request":id,"items":items}})).unwrap();
    let end=|op,owner,id|request(&config.socket,json!({"method":"transfer","request":{"operation":op,"owner":owner,"request":id}})).unwrap();
    let held=||request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"].as_u64().unwrap();
    assert_eq!(call("acquire",a.token(),1,vec![item("host"),item("ssd")])["data"]["bytes"],json!([8,8]));
    assert_eq!(call("acquire",a.token(),1,vec![item("ssd"),item("host")])["status"],"ok");assert_eq!(held(),2);
    assert_eq!(call("acquire",b.token(),1,vec![item("ssd")])["status"],"ok");
    assert_eq!(call("acquire",a.token(),2,vec![item("host")])["status"],"ok");assert_eq!(held(),4);
    assert_eq!(call("read",a.token(),1,vec![item("ssd"),item("host")])["data"]["pages"],json!([[1,2,3,4,5,6,7,8],[1,2,3,4,5,6,7,8]]));
    for pool in ["host","ssd"] {assert_eq!(request(&config.socket,page_request("evict",pool)).unwrap()["kind"],"busy");}
    assert_eq!(end("cancel_request",a.token(),1)["status"],"ok");assert_eq!(held(),2);
    assert_eq!(call("acquire",a.token(),1,vec![item("host")])["kind"],"cancelled");
    assert_eq!(call("read",a.token(),1,vec![item("ssd")])["kind"],"cancelled");
    assert_eq!(end("release_request",a.token(),2)["data"]["released"],true);assert_eq!(held(),1);
    assert_eq!(request(&config.socket,page_request("evict","host")).unwrap()["status"],"ok");
    assert_eq!(call("read",b.token(),1,vec![item("ssd")])["data"]["pages"],json!([[1,2,3,4,5,6,7,8]]));
    for _ in 0..2 {assert_eq!(end("release_request",a.token(),1)["data"]["released"],true);}
    assert_eq!(call("acquire",a.token(),1,vec![item("ssd")])["kind"],"stale");
    drop(b);let deadline=Instant::now()+Duration::from_secs(3);
    while held()!=0 {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(2));}
    assert_eq!(request(&config.socket,page_request("evict","ssd")).unwrap()["status"],"ok");
    assert_eq!(request(&config.socket,page_request("read","ssd")).unwrap()["status"],"error");
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_global_refs_reject_partial_acquisition_and_oversized_read_without_releasing_holds() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.pools[0].page_bytes=512;
    config.max_host_bytes+=config.sessions.max_retained_bytes;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    for id in [1,2] {
        let mut init=page_request("initialize","host");init["page_id"]=json!(id);init["bytes"]=json!(vec![255;512]);
        assert_eq!(request(&config.socket,init).unwrap()["status"],"ok");
    }
    let a=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let call=|op,ids:Vec<u64>| {
        let items=ids.into_iter().map(|id|json!({"resource":"cache","component":"kv","page_id":id,"pool":"host"})).collect::<Vec<_>>();
        request(&config.socket,json!({"method":"global","request":{"operation":op,"owner":a.token(),"request":1,"items":items}})).unwrap()
    };
    assert_eq!(call("acquire",vec![1,99])["kind"],"not_found");
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"],0);
    assert_eq!(call("acquire",vec![1,1])["kind"],"invalid");
    assert_eq!(call("acquire",vec![1,2])["data"]["bytes"],json!([512,512]));
    assert_eq!(call("read",vec![1,2])["kind"],"invalid");
    assert_eq!(call("read",vec![2])["data"]["pages"],json!([vec![255;512]]));
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"],2);
    // Idle ready-page holds, like other cache residency, are not a shutdown veto.
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_request_cancel_precedes_tmp_admission_and_cannot_be_reopened_by_query_or_handoff() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.tmp.max_cache_entries=1;let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    let a=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();let b=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let tmp=|r|request(&config.socket,json!({"method":"tmp","request":r})).unwrap();
    assert_eq!(request(&config.socket,json!({"method":"transfer","request":{"operation":"cancel_request","owner":b.token(),"request":1}})).unwrap()["status"],"ok");
    assert_eq!(tmp(json!({"operation":"publish","owner":a.token(),"request":1,"outputs":[{"name":"x","bytes":[1]}]}))["status"],"ok");
    assert_eq!(tmp(json!({"operation":"publish_cache","owner":a.token(),"items":[{"name":"x","key":"k"}]}))["status"],"ok");
    assert_eq!(tmp(json!({"operation":"query_cache","owner":b.token(),"request":1,"items":[{"name":"x","key":"k"}]}))["kind"],"cancelled");
    assert_eq!(tmp(json!({"operation":"handoff","source":a.token(),"target":b.token(),"target_request":1,"names":["x"]}))["kind"],"cancelled");
    assert_eq!(tmp(json!({"operation":"read","owner":a.token(),"name":"x"}))["data"]["bytes"],json!([1]));
    assert_eq!(tmp(json!({"operation":"handoff","source":a.token(),"target":b.token(),"target_request":2,"names":["x"]}))["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"transfer","request":{"operation":"release_request","owner":a.token(),"request":1}})).unwrap()["data"]["released"],true);
    assert_eq!(tmp(json!({"operation":"read","owner":b.token(),"name":"x"}))["data"]["bytes"],json!([1]));
    drop(b);drop(a);
    let deadline=Instant::now()+Duration::from_secs(3);
    loop {
        let health=request(&config.socket,json!({"method":"health"})).unwrap();
        if health["data"]["tmp_active_owners"]==0 {break;}
        assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(tmp(json!({"operation":"clear_cache"}))["data"]["evicted"],1);
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["tmp_used_bytes"],0);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_tmp_binding_release_retries_cannot_remove_reused_names() {
    let redis=RedisServer::start(); let dir=tempfile::tempdir().unwrap(); let mut config=config(dir.path(),true);
    config.tmp.max_cache_entries=2;
    let mut daemon=spawn(&config,dir.path(),&redis); ready(&mut daemon,&config.socket);
    let owner=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap(); let id=owner.token();
    let call=|r|request(&config.socket,json!({"method":"tmp","request":r})).unwrap();
    let put=|bytes|call(json!({"operation":"publish","request":1,"owner":id,"outputs":[{"name":"x","bytes":bytes}]}))["data"]["bindings"][0].clone();
    let old=put(vec![1,2]); assert_eq!(old["owner"],json!(id)); assert_eq!(old["name"],"x");
    assert!(old["generation"].as_u64().unwrap()>0);
    // No name-only compatibility fallback: unsafe releases must fail parsing.
    assert_eq!(call(json!({"operation":"release","owner":id,"names":["x"]}))["kind"],"protocol");
    let release=json!({"operation":"release","owner":id,"bindings":[old]});
    assert_eq!(call(release.clone())["data"],json!({"released":1,"removed":[true]}));
    assert_eq!(call(release.clone())["data"],json!({"released":0,"removed":[false]}));
    let new=put(vec![3,4]); assert_ne!(new,old);
    assert_eq!(call(release.clone())["data"]["released"],0);
    let read=call(json!({"operation":"read","owner":id,"name":"x"}))["data"].clone();
    assert_eq!(read,json!({"bytes":[3,4],"binding":new}));
    assert_eq!(call(json!({"operation":"publish_cache","owner":id,"items":[{"name":"x","key":"k"}]}))["status"],"ok");
    assert_eq!(call(json!({"operation":"release","owner":id,"bindings":[new]}))["data"]["released"],1);
    let hit=call(json!({"operation":"query_cache","request":1,"owner":id,"items":[{"name":"x","key":"k"}]}))["data"]["outputs"][0].clone();
    assert_eq!(hit["hit"],true); assert_ne!(hit["binding"],new);
    assert_eq!(call(json!({"operation":"release","owner":id,"bindings":[new]}))["data"]["removed"],json!([false]));
    assert_eq!(call(json!({"operation":"read","owner":id,"name":"x"}))["data"]["bytes"],json!([3,4]));
    assert_eq!(call(json!({"operation":"release","owner":id,"bindings":[hit["binding"]]}))["data"]["released"],1);
    assert_eq!(call(json!({"operation":"clear_cache"}))["data"]["evicted"],1);
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["tmp_used_bytes"],0);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_tmp_fanout_cache_pressure_and_owner_eof_share_one_byte_budget() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),true);
    config.tmp.capacity_bytes=8;config.tmp.max_output_bytes=8;config.tmp.max_cache_entries=2;
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    let a=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let b=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let c=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let call=|r|request(&config.socket,json!({"method":"tmp","request":r})).unwrap();
    let health=||request(&config.socket,json!({"method":"health"})).unwrap()["data"].clone();
    assert_eq!(call(json!({"operation":"publish","request":1,"owner":a.token(),"outputs":[{"name":"x","bytes":[1,2,3,4]},{"name":"y","bytes":[5,6,7,8]}]}))["data"]["published"],2);
    assert_eq!(call(json!({"operation":"query_cache","request":1,"owner":b.token(),"items":[{"name":"miss","key":"k1"}]}))["data"]["outputs"][0]["hit"],false);
    assert_eq!(call(json!({"operation":"publish_cache","owner":a.token(),"items":[{"name":"x","key":"k1","aux":1},{"name":"y","key":"k2","aux":2}]}))["data"]["cached"],2);
    let shared=call(json!({"operation":"share","source":a.token(),"targets":[{"owner":b.token(),"request":1,"names":["x","y"]},{"owner":c.token(),"request":1,"names":["x"]}]}))["data"].clone();
    assert_eq!(shared["shared"],3);
    let bindings=vec![shared["bindings"][0].clone(),shared["bindings"][1].clone()];
    assert_eq!(health()["tmp_used_bytes"],8);
    assert_eq!(call(json!({"operation":"clear_cache"}))["data"]["evicted"],0);
    let source=a.token();drop(a);
    let deadline=Instant::now()+Duration::from_secs(3);
    while health()["tmp_active_owners"]!=2 {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(2));}
    assert_eq!(call(json!({"operation":"release","owner":source,"bindings":bindings}))["kind"],"stale");
    assert_eq!(call(json!({"operation":"read","owner":b.token(),"name":"x"}))["data"]["bytes"],json!([1,2,3,4]));
    let mut invalid=bindings[1].clone();invalid["generation"]=json!(0);
    assert_eq!(call(json!({"operation":"release","owner":b.token(),"bindings":[bindings[0],invalid]}))["status"],"error");
    assert_eq!(call(json!({"operation":"release","owner":b.token(),"bindings":bindings}))["data"]["released"],2);
    assert_eq!(call(json!({"operation":"publish","request":1,"owner":b.token(),"outputs":[{"name":"new","bytes":[9,9,9,9]}]}))["status"],"ok");
    // k1 is protected by c; pressure may reclaim only idle k2. Global's
    // independently initialized physical page is unaffected by Tmp eviction.
    assert_eq!(health()["tmp_cached_entries"],1);assert_eq!(health()["tmp_used_bytes"],8);
    let queried=call(json!({"operation":"query_cache","request":1,"owner":b.token(),"items":[{"name":"cached","key":"k1"},{"name":"gone","key":"k2"}]}))["data"]["outputs"].clone();
    assert_eq!(queried,json!([{"name":"cached","hit":true,"bytes":4,"aux":1,"binding":queried[0]["binding"]},
        {"name":"gone","hit":false,"bytes":null,"aux":null,"binding":null}]));
    assert_eq!(queried[0]["binding"]["owner"],json!(b.token()));
    assert_eq!(call(json!({"operation":"evict_cache","keys":["k1","k2"]}))["data"]["evicted"],json!([false,false]));
    assert_eq!(request(&config.socket,page_request("read","host")).unwrap()["data"]["bytes"],json!([1,2,3,4,5,6,7,8]));
    drop(b);drop(c);
    while health()["tmp_active_owners"]!=0 {assert!(Instant::now()<deadline);thread::sleep(Duration::from_millis(2));}
    assert_eq!(health()["tmp_used_bytes"],4);assert_eq!(call(json!({"operation":"clear_cache"}))["data"]["evicted"],1);
    assert_eq!(health()["tmp_used_bytes"],0);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_cpu_weight_loading_publication_and_retirement() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(),true);
    let mut daemon = spawn(&config,dir.path(),&redis); ready(&mut daemon,&config.socket);
    let owner = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let call = |r| request(&config.socket,json!({"method":"cpu_weight","request":r})).unwrap();
    let key = json!({"model":"test","revision":"v1","tensor":"x"});
    let spec = json!({"dtype":"u8","shape":[4]});
    assert_eq!(call(json!({"operation":"acquire_cpu_load_lock"}))["status"],"error");
    let token = call(json!({"operation":"acquire_cpu_load_lock","owner":owner.token()}))["data"]["token"].clone();
    assert!(!token.is_null());
    assert_eq!(call(json!({"operation":"acquire_cpu_load_lock","owner":owner.token()}))["data"]["token"],token);
    let follower = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    assert_eq!(call(json!({"operation":"acquire_cpu_load_lock","owner":follower.token()}))["kind"],"busy");
    let ticket = call(json!({"operation":"begin","token":token,"key":key,"spec":spec}))["data"]["ticket"].clone();
    assert!(!ticket.is_null());
    assert_eq!(call(json!({"operation":"status","key":key,"spec":spec}))["data"]["state"],"loading");
    assert_eq!(call(json!({"operation":"read","key":key,"spec":spec}))["kind"],"busy");
    assert_eq!(call(json!({"operation":"commit","key":key,"ticket":ticket,"bytes":[1,2]}))["status"],"error");
    assert_eq!(call(json!({"operation":"commit","key":key,"ticket":ticket,"bytes":[1,2,3,4]}))["data"]["state"],"ready");
    assert_eq!(call(json!({"operation":"read","key":key,"spec":spec}))["data"]["bytes"],json!([1,2,3,4]));
    assert_eq!(call(json!({"operation":"release_load_lock","token":token}))["status"],"ok");
    let next = call(json!({"operation":"acquire_cpu_load_lock","owner":owner.token()}))["data"]["token"].clone();
    assert_eq!(call(json!({"operation":"release_load_lock","token":token}))["status"],"error");
    assert_eq!(call(json!({"operation":"retire_revision","token":next,"model":"test","revision":"v1"}))["data"]["retired"],1);
    assert_eq!(call(json!({"operation":"read","key":key,"spec":spec}))["status"],"error");
    assert_eq!(call(json!({"operation":"release_load_lock","token":next}))["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["weight_used_bytes"],0);
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

fn wait_weight_loader(socket: &Path, owner: omni_flow_data_flow_v2::lifecycle::OwnerToken) -> Value {
    let deadline = Instant::now()+Duration::from_secs(3);
    loop {
        let reply = request(socket,json!({"method":"cpu_weight","request":{"operation":"acquire_cpu_load_lock","owner":owner}})).unwrap();
        if reply["status"] == "ok" {
            assert!(!reply["data"]["token"].is_null()); return reply["data"]["token"].clone();
        }
        assert_eq!(reply["kind"],"busy","{reply}");
        assert!(Instant::now()<deadline,"weight loader cleanup timeout: {reply}");
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn daemon_owner_close_revokes_pending_weights_but_preserves_mm_resident_weights() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(),true);
    config.weights.capacity_bytes = 8192;
    let mut daemon = spawn(&config,dir.path(),&redis); ready(&mut daemon,&config.socket);
    let first = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let follower = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let call = |r| request(&config.socket,json!({"method":"cpu_weight","request":r})).unwrap();
    let key = |name| json!({"model":"test","revision":"v1","tensor":name});
    let spec = json!({"dtype":"u8","shape":[4]});
    let load = wait_weight_loader(&config.socket,first.token());
    let ready = call(json!({"operation":"begin","token":load,"key":key("ready"),"spec":spec}))["data"]["ticket"].clone();
    assert_eq!(call(json!({"operation":"commit","key":key("ready"),"ticket":ready,"bytes":[1,2,3,4]}))["status"],"ok");
    let old = call(json!({"operation":"begin","token":load,"key":key("pending"),"spec":spec}))["data"]["ticket"].clone();
    assert!(!old.is_null());
    // A follower's close must not revoke the active loader's domain.
    assert_eq!(request(&config.socket,json!({"method":"transfer","request":{"operation":"close_owner","owner":follower.token()}})).unwrap()["status"],"ok");
    drop(follower);
    assert_eq!(call(json!({"operation":"acquire_cpu_load_lock","owner":first.token()}))["data"]["token"],load);
    let next = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    assert_eq!(call(json!({"operation":"acquire_cpu_load_lock","owner":next.token()}))["kind"],"busy");
    // Explicit common close works while the first owner socket is still open.
    assert_eq!(request(&config.socket,json!({"method":"transfer","request":{"operation":"close_owner","owner":first.token()}})).unwrap()["status"],"ok");
    let current = wait_weight_loader(&config.socket,next.token()); assert_ne!(current,load);
    assert_eq!(call(json!({"operation":"acquire_cpu_load_lock","owner":first.token()}))["kind"],"stale");
    assert_eq!(call(json!({"operation":"status","key":key("pending"),"spec":spec}))["kind"],"not_found");
    assert_eq!(call(json!({"operation":"read","key":key("ready"),"spec":spec}))["data"]["bytes"],json!([1,2,3,4]));
    let ticket = call(json!({"operation":"begin","token":current,"key":key("pending"),"spec":spec}))["data"]["ticket"].clone();
    assert!(!ticket.is_null()); assert_ne!(ticket,old);
    for operation in ["abort","commit"] {
        let mut op = json!({"operation":operation,"key":key("pending"),"ticket":old});
        if operation == "commit" { op["bytes"] = json!([9,9,9,9]); }
        assert_eq!(call(op)["kind"],"stale");
    }
    assert_eq!(call(json!({"operation":"release_load_lock","token":load}))["kind"],"stale");
    drop(first);
    // EOF, not only explicit close, abandons unfinished loads. A different
    // live owner can take over; completed data remains available to all roles.
    drop(next);
    let last = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    let current = wait_weight_loader(&config.socket,last.token());
    assert_eq!(call(json!({"operation":"status","key":key("pending"),"spec":spec}))["kind"],"not_found");
    assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["weight_used_bytes"],4096);
    assert_eq!(call(json!({"operation":"read","key":key("ready"),"spec":spec}))["data"]["bytes"],json!([1,2,3,4]));
    assert_eq!(call(json!({"operation":"release_load_lock","token":current}))["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn daemon_async_offload_and_demand_upload_use_real_ssd_and_strict_metadata() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=config(dir.path(),false);
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    let call=|r|request(&config.socket,json!({"method":"transfer","request":r})).unwrap();
    let transfer=|source:&str,target:&str,kind:&str,retire:bool| {
        let reply=call(json!({"operation":"submit","resource":"cache","component":"kv","page_id":1,
            "source":source,"target":target,"kind":kind,"retire_source":retire,"queue_timeout_ms":1000}));
        assert_eq!(reply["status"],"ok");let token=reply["data"]["token"].clone();
        let until=Instant::now()+Duration::from_secs(3);
        loop {let status=call(json!({"operation":"status","token":token}));
            if status["data"]["state"]=="complete" {
                assert_eq!(status["data"]["source_retired"],retire);
                assert_eq!(call(json!({"operation":"forget","token":token}))["status"],"ok");break;
            }
            assert!(matches!(status["data"]["state"].as_str(),Some("queued"|"running")),"{status}");
            assert!(Instant::now()<until);thread::sleep(Duration::from_millis(2));
        }
    };
    transfer("host","ssd","offload",true);
    assert_eq!(request(&config.socket,page_request("read","host")).unwrap()["status"],"error");
    assert_eq!(request(&config.socket,page_request("read","ssd")).unwrap()["data"]["bytes"],json!([1,2,3,4,5,6,7,8]));
    assert!(!dir.path().join("pages.bin").exists());
    transfer("ssd","host","demand",false);
    assert_eq!(request(&config.socket,page_request("read","host")).unwrap()["data"]["bytes"],json!([1,2,3,4,5,6,7,8]));
    assert_eq!(request(&config.socket,page_request("evict","ssd")).unwrap()["status"],"ok");
    assert_eq!(request(&config.socket,page_request("evict","host")).unwrap()["status"],"ok");
    assert_eq!(request(&config.socket,page_request("read","host")).unwrap()["status"],"error");
}

#[test]
fn daemon_transfer_batches_poll_without_operation_deadlines() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=config(dir.path(),true);
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);
    for id in 1..=3 {
        let mut input=page_request("initialize","host");input["page_id"]=json!(id);input["bytes"]=json!(vec![id;8]);
        assert_eq!(request(&config.socket,input).unwrap()["status"],"ok");
    }
    let call=|r|request(&config.socket,json!({"method":"transfer","request":r})).unwrap();
    let item=|id|json!({"resource":"cache","component":"kv","page_id":id,"source":"host","target":"ssd","kind":"offload","retire_source":false});
    let invalid=call(json!({"operation":"submit_batch","items":[item(1),item(999)]}));
    assert_eq!(invalid["status"],"error");
    let mut read=page_request("read","ssd");assert_eq!(request(&config.socket,read.clone()).unwrap()["status"],"error");
    let result=call(json!({"operation":"submit_batch","items":[item(1),item(2),item(3)]}));
    assert_eq!(result["status"],"ok");let tokens=result["data"]["tokens"].clone();
    let until=Instant::now()+Duration::from_secs(3);
    loop {
        let result=call(json!({"operation":"status_batch","tokens":tokens}));
        assert_eq!(result["status"],"ok");let statuses=result["data"]["statuses"].as_array().unwrap();
        if statuses.iter().all(|v|v["state"]=="complete") {break;}
        assert!(statuses.iter().all(|v|matches!(v["state"].as_str(),Some("queued"|"running"|"complete"))));
        assert!(Instant::now()<until);thread::sleep(Duration::from_millis(2));
    }
    for id in 1..=3 {read["page_id"]=json!(id);assert_eq!(request(&config.socket,read.clone()).unwrap()["data"]["bytes"],json!(vec![id;8]));}
    let cancelled=call(json!({"operation":"cancel_batch","tokens":tokens}));assert_eq!(cancelled["status"],"ok");
    assert!(cancelled["data"]["statuses"].as_array().unwrap().iter().all(|v|v["state"]=="complete"));
    assert_eq!(call(json!({"operation":"forget_batch","tokens":tokens}))["status"], "ok");
    assert_eq!(call(json!({"operation":"status_batch","tokens":tokens}))["status"], "error");
}

#[test]
fn daemon_capacity_wait_wakes_on_real_pool_free_and_remains_cancellable() {
    for (source, target) in [("host", "ssd"), ("ssd", "host")] {
        let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap();
        let mut config = config(dir.path(), true);
        config.pools.iter_mut().find(|pool| pool.name == target).unwrap().slots = 1;
        let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
        for (id, pool) in [(1, source), (2, source), (99, target)] {
            let mut input = page_request("initialize", pool); input["page_id"] = json!(id); input["bytes"] = json!(vec![id;8]);
            assert_eq!(request(&config.socket, input).unwrap()["status"], "ok");
        }
        let call = |r| request(&config.socket, json!({"method":"transfer","request":r})).unwrap();
        let item = |id| json!({"resource":"cache","component":"kv","page_id":id,
            "source":source,"target":target,"kind":"demand","retire_source":false});
        let response = call(json!({"operation":"submit_batch","items":[item(1),item(2)]}));
        assert_eq!(response["status"], "ok"); let tokens = response["data"]["tokens"].clone();
        let wait = |states: [&str;2]| {
            let until = Instant::now() + Duration::from_secs(3);
            loop {
                let response = call(json!({"operation":"status_batch","tokens":tokens}));
                let statuses = response["data"]["statuses"].as_array().unwrap();
                if statuses.iter().zip(states).all(|(status, state)| status["state"] == state) { break; }
                assert!(Instant::now() < until, "{response}"); thread::sleep(Duration::from_millis(2));
            }
        };
        wait(["waiting_capacity", "waiting_capacity"]);
        // Each poll uses a new socket; disconnect and the framing deadline must
        // not terminate the business operation. This is not owner-close proof.
        thread::sleep(Duration::from_millis(250));
        wait(["waiting_capacity", "waiting_capacity"]);
        assert_eq!(call(json!({"operation":"forget","token":tokens[0]}))["kind"], "busy");
        assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["kind"], "busy");
        assert_eq!(call(json!({"operation":"cancel","token":tokens[1]}))["status"], "ok");
        let mut blocker = page_request("evict", target); blocker["page_id"] = json!(99);
        assert_eq!(request(&config.socket, blocker).unwrap()["status"], "ok");
        wait(["complete", "cancelled"]);
        assert_eq!(request(&config.socket, page_request("read", target)).unwrap()["data"]["bytes"], json!(vec![1;8]));
        assert_eq!(call(json!({"operation":"forget_batch","tokens":tokens}))["status"], "ok");
        assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
        assert!(exit_status(&mut daemon).success());
    }
}

#[test]
fn daemon_required_pages_can_be_evicted_and_missing_reads_fail() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), false);
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    initialize(&config.socket);
    assert_eq!(request(&config.socket, page_request("evict", "host")).unwrap()["status"], "ok");
    assert_eq!(request(&config.socket, page_request("read", "host")).unwrap()["status"], "error");
    initialize(&config.socket);
    let copied = request(&config.socket, json!({"method":"copy","resource":"cache","component":"kv","page_id":1,
        "source":"host","target":"ssd"})).unwrap();
    assert_eq!(copied["status"], "ok");
    assert!(!dir.path().join("pages.bin").exists());
    assert_eq!(request(&config.socket, page_request("evict", "host")).unwrap()["status"], "ok");
    assert_eq!(request(&config.socket, page_request("read", "ssd")).unwrap()["data"]["bytes"], json!([1,2,3,4,5,6,7,8]));
    assert_eq!(request(&config.socket, page_request("evict", "ssd")).unwrap()["status"], "ok");
    assert_eq!(request(&config.socket, page_request("read", "ssd")).unwrap()["status"], "error");
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn shutdown_accepts_idle_tmp_weights_and_loader_without_retirement() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let config=config(dir.path(),false);
    let mut daemon=spawn(&config,dir.path(),&redis);ready(&mut daemon,&config.socket);initialize(&config.socket);
    let tmp=OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
    assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish","request":1,"owner":tmp.token(),
        "outputs":[{"name":"x","bytes":[1]}]}})).unwrap()["status"],"ok");
    let call=|r|request(&config.socket,json!({"method":"cpu_weight","request":r})).unwrap();
    let token=call(json!({"operation":"acquire_cpu_load_lock","owner":tmp.token()}))["data"]["token"].clone();
    let key=json!({"model":"test","revision":"v1","tensor":"x"});
    let ticket=call(json!({"operation":"begin","token":token,"key":key,"spec":{"dtype":"u8","shape":[1]}}))["data"]["ticket"].clone();
    assert_eq!(call(json!({"operation":"commit","key":key,"ticket":ticket,"bytes":[1]}))["status"],"ok");
    assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn same_paths_restart_empty_after_crash_and_clean_shutdown_without_recovery() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(), false);
    config.tmp.max_cache_entries = 2;
    let metadata = RedisMetadata::new(&redis.url, &config.namespace, 1, Duration::from_millis(100)).unwrap();
    let identity = PageIdentity { parameter: "kv".into(), revision: "v1".into(), schema: "s1".into(), component: "kv".into(), page_id: 1 };
    let heartbeat_key = metadata.resource_keys(&identity).unwrap()[1].clone();
    let heartbeat = || {
        let raw: String = redis::cmd("HGET").arg(&heartbeat_key).arg(&config.endpoint).query(&mut redis.raw()).unwrap();
        serde_json::from_str::<Value>(&raw).unwrap()
    };
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    for crash in [true, false] {
        let old_owner = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
        assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish","request":1,
            "owner":old_owner.token(),"outputs":[{"name":"cached","bytes":[3]}]}})).unwrap()["status"],"ok");
        assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish_cache",
            "owner":old_owner.token(),"items":[{"name":"cached","key":"old"}]}})).unwrap()["status"],"ok");
        let weight = json!({"model":"test","revision":"v1","tensor":"resident"});
        let spec = json!({"dtype":"u8","shape":[4]});
        let old_load = wait_weight_loader(&config.socket,old_owner.token());
        let ticket = request(&config.socket,json!({"method":"cpu_weight","request":{"operation":"begin",
            "token":old_load,"key":weight,"spec":spec}})).unwrap()["data"]["ticket"].clone();
        assert_eq!(request(&config.socket,json!({"method":"cpu_weight","request":{"operation":"commit",
            "key":weight,"ticket":ticket,"bytes":[1,2,3,4]}})).unwrap()["status"],"ok");
        initialize(&config.socket);
        assert_eq!(request(&config.socket, json!({"method":"copy","resource":"cache","component":"kv","page_id":1,
            "source":"host","target":"ssd"})).unwrap()["status"], "ok");
        let old_epoch = heartbeat()["epoch"].clone();
        assert_eq!(request(&config.socket,json!({"method":"global","request":{"operation":"acquire",
            "owner":old_owner.token(),"request":1,"items":[{"resource":"cache","component":"kv","page_id":1,"pool":"host"},
                {"resource":"cache","component":"kv","page_id":1,"pool":"ssd"}]}})).unwrap()["data"]["bytes"],json!([8,8]));
        // A contender must not unlink any live endpoint or replace its provider.
        let mut contender = spawn(&config, dir.path(), &redis);
        assert!(!exit_status(&mut contender).success());
        assert_eq!(heartbeat()["epoch"], old_epoch);
        assert_eq!(request(&config.socket, page_request("read", "ssd")).unwrap()["data"]["bytes"], json!([1,2,3,4,5,6,7,8]));
        if crash {
            daemon.0.kill().unwrap(); daemon.0.wait().unwrap();
            assert!(config.socket.exists());
            assert!(omni_flow_data_flow_v2::service::protocol::control_socket(&config.socket).exists());
            assert!(omni_flow_data_flow_v2::service::protocol::owner_socket(&config.socket).exists());
        } else {
            assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
            assert!(exit_status(&mut daemon).success()); assert!(!config.socket.exists());
            assert!(!omni_flow_data_flow_v2::service::protocol::owner_socket(&config.socket).exists());
        }
        assert_eq!(fs::metadata(dir.path().join("service.sock.lock")).unwrap().len(), 0);
        assert!(!dir.path().join("pages.bin").exists());
        // Local socket ownership does not bypass the distributed provider lease.
        let expires = heartbeat()["expires"].as_u64().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let (secs, micros): (u64, u64) = redis::cmd("TIME").query(&mut redis.raw()).unwrap();
            if secs * 1000 + micros / 1000 > expires { break; }
            assert!(Instant::now() < deadline); thread::sleep(Duration::from_millis(20));
        }
        daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
        assert_ne!(heartbeat()["epoch"], old_epoch);
        assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["global_held_references"],0);
        assert_eq!(request(&config.socket,json!({"method":"global","request":{"operation":"acquire",
            "owner":old_owner.token(),"request":1,"items":[{"resource":"cache","component":"kv","page_id":1,"pool":"host"}]}})).unwrap()["kind"],"stale");
        assert_eq!(request(&config.socket,json!({"method":"transfer","request":{"operation":"cancel_request",
            "owner":old_owner.token(),"request":1}})).unwrap()["kind"],"stale");
        let fresh = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap();
        assert_ne!(fresh.token().epoch,old_owner.token().epoch);
        assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"query_cache","request":1,
            "owner":fresh.token(),"items":[{"name":"old","key":"old"}]}})).unwrap()["data"]["outputs"][0]["hit"],false);
        assert_eq!(request(&config.socket,json!({"method":"health"})).unwrap()["data"]["tmp_cached_entries"],0);
        assert_eq!(request(&config.socket,json!({"method":"cpu_weight","request":{"operation":"acquire_cpu_load_lock",
            "owner":old_owner.token()}})).unwrap()["kind"],"stale");
        assert_eq!(request(&config.socket,json!({"method":"cpu_weight","request":{"operation":"read",
            "key":weight,"spec":spec}})).unwrap()["kind"],"not_found");
        let fresh_load = wait_weight_loader(&config.socket,fresh.token());
        assert_eq!(request(&config.socket,json!({"method":"cpu_weight","request":{"operation":"release_load_lock",
            "token":old_load}})).unwrap()["kind"],"stale");
        assert_eq!(request(&config.socket,json!({"method":"cpu_weight","request":{"operation":"commit",
            "key":weight,"ticket":ticket,"bytes":[9,9,9,9]}})).unwrap()["kind"],"stale");
        assert_eq!(request(&config.socket,json!({"method":"cpu_weight","request":{"operation":"release_load_lock",
            "token":fresh_load}})).unwrap()["status"],"ok");
        assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish","request":1,"owner":old_owner.token(),
            "outputs":[{"name":"stale","bytes":[0]}]}})).unwrap()["kind"],"stale");
        assert_eq!(request(&config.socket,json!({"method":"tmp","request":{"operation":"publish","request":1,"owner":fresh.token(),
            "outputs":[{"name":"fresh","bytes":[1]}]}})).unwrap()["status"],"ok");
        drop(old_owner); // old fd EOF cannot close the newly issued identity
        assert_eq!(request(&config.socket,json!({"method":"transfer","request":{"operation":"cancel_request",
            "owner":fresh.token(),"request":1}})).unwrap()["status"],"ok");
        for pool in ["host", "ssd"] {
            assert_eq!(request(&config.socket, page_request("read", pool)).unwrap()["status"], "error");
        }
    }
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn newly_started_mm_cleans_a_crashed_model_it_has_never_configured() {
    let redis = RedisServer::start(); let old_dir = tempfile::tempdir().unwrap(); let live_dir = tempfile::tempdir().unwrap();
    let mut old = config(old_dir.path(), false); old.endpoint = "same-ip:departed".into();
    old.resources[0].parameter = "departed-model-only".into();
    let mut live = config(live_dir.path(), false); live.endpoint = "same-ip:survivor".into();
    live.resources[0].parameter = "unrelated-live-model".into();
    let mut departed = spawn(&old, old_dir.path(), &redis); ready(&mut departed, &old.socket); initialize(&old.socket);
    let metadata = RedisMetadata::new(&redis.url, &old.namespace, 1, Duration::from_millis(300)).unwrap();
    let page = PageIdentity { parameter: old.resources[0].parameter.clone().into(), revision: "v1".into(),
        schema: "s1".into(), component: "kv".into(), page_id: 1 };
    let key = metadata.page_keys(&page).unwrap()[2].clone();
    let count = || {
        let mut rows: std::collections::BTreeMap<String, String> = redis::cmd("HGETALL")
            .arg(&key).query(&mut redis.raw()).unwrap();
        if !rows.is_empty() {
            assert!(matches!(rows.remove("__ledger").as_deref(), Some("0" | "1")));
            assert!(!rows.is_empty(), "last descriptor must remove the page hash");
        }
        rows.len()
    };
    let wait_count = |expected: usize| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while count() != expected {
            assert!(Instant::now() < deadline, "async directory sync did not reach count={expected}, got={}", count());
            thread::sleep(Duration::from_millis(10));
        }
    };
    wait_count(1);
    departed.0.kill().unwrap(); departed.0.wait().unwrap();
    // Discovery starts after the peer died, with no cached list or shared model.
    let mut survivor = spawn(&live, live_dir.path(), &redis); ready(&mut survivor, &live.socket); initialize(&live.socket);
    let deadline = Instant::now() + Duration::from_secs(10);
    let health = loop {
        assert!(Instant::now() < deadline, "unconfigured resource was never cleaned");
        let health = request(&live.socket, json!({"method":"health"})).unwrap();
        assert_eq!(health["data"]["ready"], true);
        if count() == 0 && health["data"]["cleanup_removed"].as_u64().unwrap() >= 1 { break health; }
        thread::sleep(Duration::from_millis(50));
    };
    assert!(health["data"]["cleanup_removed"].as_u64().unwrap() >= 1);
    assert!(health["data"]["cleanup_scanned_pages"].as_u64().unwrap() >= 1);
    assert!(health["data"]["cleanup_scan_cycles"].as_u64().unwrap() >= 1);
    assert_eq!(health["data"]["cleanup_failures"], 0);
    assert_eq!(request(&live.socket, page_request("read", "host")).unwrap()["data"]["bytes"], json!([1,2,3,4,5,6,7,8]));
    assert_eq!(request(&live.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut survivor).success());
}

#[test]
fn surviving_mm_cleans_crashed_peer_and_accepts_fresh_incarnation_without_recovery() {
    let redis=RedisServer::start();let old_dir=tempfile::tempdir().unwrap();let live_dir=tempfile::tempdir().unwrap();
    let mut old=config(old_dir.path(),false);old.endpoint="same-host:old".into();
    let mut live=config(live_dir.path(),false);live.endpoint="same-host:live".into();
    let mut dead=spawn(&old,old_dir.path(),&redis);ready(&mut dead,&old.socket);initialize(&old.socket);
    let mut survivor=spawn(&live,live_dir.path(),&redis);ready(&mut survivor,&live.socket);initialize(&live.socket);
    let meta=RedisMetadata::new(&redis.url,&live.namespace,1,Duration::from_millis(300)).unwrap();
    let page=PageIdentity {parameter:"kv".into(),revision:"v1".into(),schema:"s1".into(),component:"kv".into(),page_id:1};
    let key=meta.page_keys(&page).unwrap()[2].clone();
    let count = || {
        let mut rows: std::collections::BTreeMap<String, String> = redis::cmd("HGETALL")
            .arg(&key).query(&mut redis.raw()).unwrap();
        if !rows.is_empty() {
            assert!(matches!(rows.remove("__ledger").as_deref(), Some("0" | "1")));
            assert!(!rows.is_empty(), "last descriptor must remove the page hash");
        }
        rows.len()
    };
    let wait_count = |expected: usize| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while count() != expected {
            assert!(Instant::now() < deadline, "async directory sync did not reach count={expected}, got={}", count());
            thread::sleep(Duration::from_millis(10));
        }
    };
    wait_count(2);
    dead.0.kill().unwrap();dead.0.wait().unwrap();
    let deadline=Instant::now()+Duration::from_secs(10);
    while count()!=1 {
        assert!(Instant::now()<deadline,"survivor did not clean the dead MM");
        assert_eq!(request(&live.socket,json!({"method":"health"})).unwrap()["data"]["ready"],true);
        thread::sleep(Duration::from_millis(50));
    }
    let mut rows:std::collections::BTreeMap<String,String>=redis::cmd("HGETALL").arg(&key).query(&mut redis.raw()).unwrap();
    assert_eq!(rows.remove("__ledger").unwrap(),"0");assert_eq!(rows.len(),1);
    let queried = omni_native_runtime::task::block_on(meta.query_ready_batch(&[page.clone()])).unwrap();
    assert_eq!(queried.len(), 1);
    assert_eq!(queried[0].len(), 1);
    assert_eq!(queried[0][0].provider, live.endpoint);
    assert_eq!(request(&live.socket,page_request("read","host")).unwrap()["data"]["bytes"],json!([1,2,3,4,5,6,7,8]));
    let new_dir=tempfile::tempdir().unwrap();let mut new=config(new_dir.path(),false);new.endpoint=old.endpoint;
    let mut fresh=spawn(&new,new_dir.path(),&redis);ready(&mut fresh,&new.socket);
    assert_eq!(request(&new.socket,page_request("read","host")).unwrap()["status"],"error","old state is not recovered");
    initialize(&new.socket);wait_count(2);
    for (process,config) in [(&mut fresh,&new),(&mut survivor,&live)] {
        assert_eq!(request(&config.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
        assert!(exit_status(process).success());
    }
}

#[test]
fn heartbeat_renews_and_redis_loss_blocks_mutation_but_preserves_reads() {
    let mut redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), false);
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket); initialize(&config.socket);
    let metadata = RedisMetadata::new(&redis.url, &config.namespace, 1, Duration::from_millis(100)).unwrap();
    let identity = PageIdentity { parameter: "kv".into(), revision: "v1".into(), schema: "s1".into(), component: "kv".into(), page_id: 0 };
    let live_key = metadata.resource_keys(&identity).unwrap()[1].clone();
    let expires = || {
        let raw: String = redis::cmd("HGET").arg(&live_key).arg(&config.endpoint).query(&mut redis.raw()).unwrap();
        serde_json::from_str::<Value>(&raw).unwrap()["expires"].as_u64().unwrap()
    };
    let first = expires(); let deadline = Instant::now() + Duration::from_secs(3);
    while expires() <= first + 150 { assert!(Instant::now() < deadline); thread::sleep(Duration::from_millis(20)); }
    redis.stop();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let health = request(&config.socket, json!({"method":"health"})).unwrap();
        if health["data"]["ready"] == false { assert!(health["data"]["heartbeat_failures"].as_u64().unwrap() > 0); assert!(health["data"]["last_heartbeat_failure"].as_str().is_some()); break; }
        assert!(Instant::now() < deadline); thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(request(&config.socket, page_request("evict", "host")).unwrap()["kind"], "metadata");
    assert_eq!(request(&config.socket, page_request("read", "host")).unwrap()["data"]["bytes"], json!([1,2,3,4,5,6,7,8]));
}

#[test]
fn malformed_oversized_and_policy_override_requests_are_rejected() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), true);
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    let mut invalid = page_request("initialize", "host"); invalid["bytes"] = json!(vec![1; 8]); invalid["recomputable"] = json!(true);
    assert_eq!(request(&config.socket, invalid).unwrap()["kind"], "protocol");
    assert_eq!(request(&config.socket, json!({"method":"publish","ready":true})).unwrap()["kind"], "protocol");
    let mut stream = UnixStream::connect(&config.socket).unwrap(); stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    stream.write_all(&vec![b'x'; config.max_frame_bytes + 1]).unwrap();
    let mut line = String::new(); BufReader::new(stream).read_line(&mut line).unwrap();
    assert_eq!(serde_json::from_str::<Value>(&line).unwrap()["kind"], "invalid");
    initialize(&config.socket);
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success()); assert!(!config.socket.exists());
}

#[test]
fn occupied_socket_path_is_rejected_and_existing_cache_directory_files_are_untouched() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), false);
    fs::write(&config.socket, b"user-owned-file").unwrap();
    let mut daemon = spawn(&config, dir.path(), &redis);
    assert!(!exit_status(&mut daemon).success()); assert_eq!(fs::read(&config.socket).unwrap(), b"user-owned-file");
    assert!(!dir.path().join("pages.bin").exists());
    let other = tempfile::tempdir().unwrap(); let other_config = self::config(other.path(), false);
    fs::write(other.path().join("pages.bin"), b"existing-data").unwrap();
    let mut daemon = spawn(&other_config, other.path(), &redis);
    ready(&mut daemon, &other_config.socket);
    initialize(&other_config.socket);
    assert_eq!(fs::read(other.path().join("pages.bin")).unwrap(), b"existing-data");
    assert_eq!(request(&other_config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn unavailable_redis_fails_startup_and_removes_only_new_socket() {
    let mut redis = RedisServer::start(); redis.stop();
    let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), false);
    let mut daemon = spawn(&config, dir.path(), &redis);
    assert!(!exit_status(&mut daemon).success()); assert!(!config.socket.exists());
    assert!(!dir.path().join("pages.bin").exists());
}

#[test]
fn a_second_process_cannot_replace_a_live_provider_epoch() {
    let redis = RedisServer::start(); let first = tempfile::tempdir().unwrap(); let first_config = config(first.path(), false);
    let mut daemon = spawn(&first_config, first.path(), &redis); ready(&mut daemon, &first_config.socket);
    let second = tempfile::tempdir().unwrap(); let second_config = config(second.path(), false);
    let mut contender = spawn(&second_config, second.path(), &redis);
    assert!(!exit_status(&mut contender).success()); assert!(!second_config.socket.exists());
    assert!(!second.path().join("pages.bin").exists());
    assert_eq!(request(&first_config.socket, json!({"method":"health"})).unwrap()["data"]["ready"], true);
    request(&first_config.socket, json!({"method":"shutdown"})).unwrap(); assert!(exit_status(&mut daemon).success());
}

#[test]
fn renewal_budget_counts_redis_waves_and_dynamic_resources() {
    let dir=tempfile::tempdir().unwrap();let mut config=config(dir.path(),false);
    config.registration=Some(omni_flow_data_flow_v2::service::registry::RegistrationLimits {
        max_resources:64,max_pools:4096,max_slots:16_777_216,max_device_bytes:0,max_file_bytes:0});
    config.provider_ttl_ms=2*(config.heartbeat_ms+8*config.redis_timeout_ms);
    config.validate().unwrap();
    config.provider_ttl_ms-=1;assert!(config.validate().is_err());
    config.metadata_domain=Some("batch-domain".into());
    config.provider_ttl_ms=2*(config.heartbeat_ms+4*config.redis_timeout_ms);
    config.validate().unwrap();
    config.provider_ttl_ms-=1;assert!(config.validate().is_err());
}

#[test]
fn invalid_limits_and_conflicting_policies_fail_preflight() {
    let example_dir = tempfile::tempdir().unwrap();
    let mut example: ServiceConfig = serde_json::from_str(include_str!("../config/service.example.json")).unwrap();
    example.socket = example_dir.path().join("service.sock");
    for pool in &mut example.pools {
        if let PoolStorage::File { directory, .. } = &mut pool.storage { *directory = example_dir.path().to_path_buf(); }
    }
    example.validate().unwrap();
    let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(), false);
    config.max_connections = 0; assert!(config.validate().is_err()); config.max_connections = 8;
    config.control_workers = 0; assert!(config.validate().is_err()); config.control_workers = 1;
    config.max_control_connections = 0; assert!(config.validate().is_err()); config.max_control_connections = 4;
    config.max_owner_connections = 0; assert!(config.validate().is_err());
    config.max_owner_connections = config.transfers.max_records+1; assert!(config.validate().is_err()); config.max_owner_connections = 4;
    config.provider_ttl_ms = 20; assert!(config.validate().is_err()); config.provider_ttl_ms = 2000;
    let other = config.resources[0].clone();
    config.resources.push(other); assert!(config.validate().is_err());
}

#[cfg(feature = "native-transfer-tests")]
#[test]
fn daemon_mooncake_transport_commits_through_strict_redis() {
    use omni_flow_data_flow_v2::{service::config::TransportConfig, transfer_engine::Protocol};
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(), false);
    config.transport = TransportConfig::Mooncake {
        library: std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").expect("native SDK required").into(),
        host: std::env::var("OMNI_FLOW_V2_TRANSFER_HOST").unwrap_or_else(|_| "127.0.0.1".into()), port: 0,
        protocol: if std::env::var("OMNI_FLOW_V2_TRANSFER_PROTOCOL").as_deref() == Ok("rdma") { Protocol::Rdma } else { Protocol::Tcp }, timeout_ms: 1000};
    config.pools.push(PoolConfig { name: "other".into(), slots: 4, page_bytes: 8, storage: PoolStorage::Host,reserved_prefix_slots:0 });
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    assert_eq!(request(&config.socket, json!({"method":"health"})).unwrap()["data"]["transport"], "mooncake");
    initialize(&config.socket);
    let owner = OwnerHandle::connect(&config.socket,Duration::from_secs(2)).unwrap(); let token = owner.token();
    let call = |r| request(&config.socket,json!({"method":"transfer","request":r})).unwrap();
    for (index,target) in ["other", "ssd"].into_iter().enumerate() {
        assert_eq!(call(json!({"operation":"submit_request","owner":token,"request":index+1,"items":[{"operation":1,
            "transfer":{"resource":"cache","component":"kv","page_id":1,"source":"host","target":target,
            "kind":"demand","retire_source":false}}]}))["status"],"ok");
        let deadline = Instant::now()+Duration::from_secs(3);
        loop {
            let reply = call(json!({"operation":"poll_request","owner":token,"request":index+1}));
            if reply["data"]["operations"][0]["status"]["state"] == "complete" { break; }
            assert!(Instant::now()<deadline,"{reply}"); thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(request(&config.socket, page_request("read", target)).unwrap()["data"]["bytes"], json!([1,2,3,4,5,6,7,8]));
    }
    drop(owner);
    let deadline = Instant::now()+Duration::from_secs(3);
    while call(json!({"operation":"poll_request","owner":token,"request":1}))["kind"] != "stale" {
        assert!(Instant::now()<deadline); thread::sleep(Duration::from_millis(2));
    }
    for pool in ["host", "other"] { assert_eq!(request(&config.socket, page_request("evict", pool)).unwrap()["status"], "ok"); }
    assert_eq!(request(&config.socket, page_request("evict", "ssd")).unwrap()["status"], "ok");
    assert_eq!(request(&config.socket, page_request("read", "ssd")).unwrap()["status"], "error");
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn concurrent_socket_clients_copy_and_reclaim_independent_pages() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), true);
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    let workers: Vec<_> = (0..4).map(|worker| {
        let socket = config.socket.clone();
        thread::spawn(move || {
            for n in 0..10 {
                let page_id = worker * 10 + n; let bytes = vec![worker + 1; 8];
                let mut input = page_request("initialize", "host"); input["page_id"] = json!(page_id); input["bytes"] = json!(bytes);
                assert_eq!(request(&socket, input).unwrap()["status"], "ok");
                assert_eq!(request(&socket, json!({"method":"copy","resource":"cache","component":"kv",
                    "page_id":page_id,"source":"host","target":"ssd"})).unwrap()["status"], "ok");
                let mut read = page_request("read", "ssd"); read["page_id"] = json!(page_id);
                assert_eq!(request(&socket, read).unwrap()["data"]["bytes"], json!(bytes));
                for pool in ["host", "ssd"] {
                    let mut evict = page_request("evict", pool); evict["page_id"] = json!(page_id);
                    assert_eq!(request(&socket, evict).unwrap()["status"], "ok");
                }
            }
        })
    }).collect();
    for worker in workers { worker.join().unwrap(); }
    request(&config.socket, json!({"method":"shutdown"})).unwrap(); assert!(exit_status(&mut daemon).success());
}

#[test]
fn idle_persistent_connections_do_not_own_business_workers_or_control_capacity() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(), true);
    config.workers = 1; config.max_connections = 3; config.io_timeout_ms = 3000;
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    // Complete one request on each connection so acceptance is known without
    // sleeps. Keep all sockets open, filling the data connection budget.
    let mut idle = Vec::new();
    for _ in 0..config.max_connections {
        let mut stream = UnixStream::connect(&config.socket).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        stream.write_all(b"{\"method\":\"health\"}\n").unwrap();
        let mut reader = BufReader::new(stream); let mut line = String::new();
        reader.read_line(&mut line).unwrap(); assert_eq!(serde_json::from_str::<Value>(&line).unwrap()["status"], "ok");
        idle.push(reader);
    }
    assert_eq!(request(&config.socket, json!({"method":"health"})).unwrap()["data"]["ready"], true);
    let stale = json!({"epoch":0,"id":1});
    assert_eq!(request(&config.socket, json!({"method":"transfer","request":{"operation":"cancel","token":stale}})).unwrap()["kind"], "stale");
    let control = omni_flow_data_flow_v2::service::protocol::control_socket(&config.socket);
    let mut input = page_request("initialize", "host"); input["bytes"] = json!([1,2,3,4,5,6,7,8]);
    assert_eq!(raw_request(&control, input).unwrap()["kind"], "invalid");
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
    assert!(!config.socket.exists()); assert!(!control.exists());
}

#[test]
fn pipelined_requests_are_ordered_and_eof_never_executes_an_incomplete_frame() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), true);
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    let mut stream = UnixStream::connect(&config.socket).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut input = page_request("initialize", "host"); input["bytes"] = json!([1,2,3,4,5,6,7,8]);
    let mut frames = serde_json::to_vec(&input).unwrap(); frames.push(b'\n');
    frames.extend(serde_json::to_vec(&page_request("read", "host")).unwrap()); frames.push(b'\n');
    // A valid JSON value without its newline is not an executable frame.
    frames.extend(serde_json::to_vec(&page_request("evict", "host")).unwrap());
    stream.write_all(&frames).unwrap(); stream.shutdown(std::net::Shutdown::Write).unwrap();
    let mut reader = BufReader::new(stream);
    let mut replies = Vec::new();
    for _ in 0..3 {
        let mut line = String::new(); assert!(reader.read_line(&mut line).unwrap() > 0);
        replies.push(serde_json::from_str::<Value>(&line).unwrap());
    }
    assert_eq!(replies[0]["status"], "ok");
    assert_eq!(replies[1]["data"]["bytes"], json!([1,2,3,4,5,6,7,8]));
    assert_eq!(replies[2]["kind"], "invalid");
    assert_eq!(request(&config.socket, page_request("read", "host")).unwrap()["status"], "ok");
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

#[test]
fn occupied_auxiliary_sockets_prevent_startup_without_replacing_user_files() {
    for auxiliary in ["control","owner","producer","observe"] {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let config = config(dir.path(), true);
    let control = match auxiliary {
        "owner"=>omni_flow_data_flow_v2::service::protocol::owner_socket(&config.socket),
        "producer"=>omni_flow_data_flow_v2::service::protocol::producer_socket(&config.socket),
        "observe"=>omni_flow_data_flow_v2::service::protocol::observation_socket(&config.socket),
        _=>omni_flow_data_flow_v2::service::protocol::control_socket(&config.socket)};
    fs::write(&control, b"owned by user").unwrap();
    let mut daemon = spawn(&config, dir.path(), &redis);
    assert!(!exit_status(&mut daemon).success());
    assert_eq!(fs::read(&control).unwrap(), b"owned by user");
    assert!(!config.socket.exists()); assert!(!dir.path().join("pages.bin").exists());
    }
}

#[test]
fn rust_client_routes_control_without_using_a_data_connection() {
    let redis = RedisServer::start(); let dir = tempfile::tempdir().unwrap(); let mut config = config(dir.path(), true);
    config.workers = 1; config.max_connections = 1; config.io_timeout_ms = 3000;
    let mut daemon = spawn(&config, dir.path(), &redis); ready(&mut daemon, &config.socket);
    let mut occupied = UnixStream::connect(&config.socket).unwrap();
    occupied.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    occupied.write_all(b"{\"method\":\"health\"}\n").unwrap();
    let mut occupied = BufReader::new(occupied); let mut line = String::new();
    occupied.read_line(&mut line).unwrap(); assert_eq!(serde_json::from_str::<Value>(&line).unwrap()["status"], "ok");
    let output = Command::new(env!("CARGO_BIN_EXE_omni-data-flow-v2-client"))
        .arg(&config.socket).arg(r#"{"method":"health"}"#).output().unwrap();
    assert!(output.status.success());
    assert_eq!(serde_json::from_slice::<Value>(&output.stdout).unwrap()["data"]["ready"], true);
    assert_eq!(request(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    assert!(exit_status(&mut daemon).success());
}

fn crate_matching_config()->omni_flow_data_flow_v2::global_param::metadata::redis::MatchingConfig {omni_flow_data_flow_v2::global_param::metadata::redis::MatchingConfig::default()}

#[test]
fn pool_load_reports_independent_physical_pools_and_rejects_unknown_pool() {
    let redis = RedisServer::start();
    let dir = tempfile::tempdir().unwrap();
    let cfg = config(dir.path(), true);
    let mut daemon = spawn(&cfg, dir.path(), &redis);
    ready(&mut daemon, &cfg.socket);
    let load = || request(&cfg.socket,json!({"method":"pool_load","pools":["host","ssd","host"]})).unwrap();
    let before = load();
    assert_eq!(before["status"],"ok","{before}");
    assert_eq!(before["data"]["pools"].as_object().unwrap().len(),2);
    assert_eq!(before["data"]["pools"]["host"]["load"]["capacity"],64);
    assert_eq!(before["data"]["pools"]["host"]["load"]["available"],64);
    assert_eq!(before["data"]["model_pools"],json!([]));
    let absent=request(&cfg.socket,json!({"method":"pool_load","pools":["host"],"models":[["unregistered","v1"]],"devices":[0]})).unwrap();
    assert_eq!(absent["status"],"ok");
    assert_eq!(absent["data"]["model_pools"],json!([]));
    assert_eq!(absent["data"]["pools"].as_object().unwrap().len(),1);
    for models in [json!([["","v1"]]),json!([["kv",""]]),json!(vec![("kv","v1");65])] {
        assert_ne!(request(&cfg.socket,json!({"method":"pool_load","pools":[],"models":models})).unwrap()["status"],"ok");
    }
    initialize(&cfg.socket);
    let after = load();
    assert_eq!(after["data"]["pools"]["host"]["load"]["available"],63);
    assert_eq!(after["data"]["pools"]["ssd"]["load"]["available"],64);
    assert_eq!(after["data"]["pools"]["host"]["location"]["endpoint"],"test-provider");
    assert_eq!(after["data"]["pools"]["host"]["load"]["smoothed_load_pct"],100.0/64.0);
    let invalid=request(&cfg.socket,json!({"method":"pool_load","pools":["missing"]})).unwrap();
    assert_ne!(invalid["status"],"ok","{invalid}");
    let client=omni_flow_data_flow_v2::sdk::RpcClient::connect(&cfg.socket,Default::default()).unwrap();
    let snapshot=omni_native_runtime::task::block_on(client.pool_load(&["host".into(),"ssd".into()])).unwrap();
    assert_eq!(snapshot.pools["host"].load.available,63);
    assert_eq!(snapshot.pools["ssd"].load.remaining_pct,100.0);
    let client=std::sync::Arc::new(client);
    let binding=client.bind_admission_pools([(false,"host".into()),(true,"host".into()),(true,"ssd".into())]);
    let report=omni_native_runtime::task::block_on(client.admission_load()).unwrap();
    assert_eq!(report["pools"].as_object().unwrap().len(),2);
    assert_eq!(report["pools"]["host"]["kinds"],json!(["history","kv"]));
    assert_eq!(report["pools"]["host"]["load"]["available"],63);
    drop(binding);
    assert_eq!(omni_native_runtime::task::block_on(client.admission_load()).unwrap(),json!({"pools":{}}));
    client.configure_load_models(vec![("unregistered".into(),"v1".into())],Some(vec![0])).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(client.admission_load()).unwrap(),json!({"pools":{}}));
    client.close();
    assert_eq!(request(&cfg.socket,json!({"method":"shutdown"})).unwrap()["status"],"ok");
    assert!(exit_status(&mut daemon).success());
}

#[path="service_process/final_host_fixture.rs"]
mod final_host_fixture;

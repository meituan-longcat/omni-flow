//! 60-layer multi-component KV resource & cross-node PD stress benchmark.
//! Exercises:
//!   - Single-node 60-layer aligned pool prepare / publish / close / retire
//!   - Cross-node PD (Prefill MM + Decode MM over Mooncake RDMA/TCP + shared Redis):
//!     Prefill prepares + writes + publishes 60-layer KV pages, Decode matches & fetches
//!     remotely over RDMA/TCP, validates full hit tokens, closes & retires.
use omni_flow_data_flow_v2::{
    global_param::sequence::identity::IdentityRows,
    global_param::request_refs::RankComponent,
    sdk::{
        kv_sequence::{ForwardPurpose, KvPagePlan},
        resource_prepare::{prepare_async, PrepareRequest, ResourcePrefixPolicy, ResourcePrepareSource},
        sequence::{NativeKvComponent, NativeKvConfig},
        RpcClient, RpcLimits},
    service::{
        config::ServiceConfig,
        protocol::HostAttach}};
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
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut bytes = serde_json::to_vec(&value)?;
    bytes.push(b'\n');
    stream.write_all(&bytes)?;
    let mut line = String::new();
    BufReader::new(stream).read_line(&mut line)?;
    Ok(serde_json::from_str(&line)?)
}

fn wait_health(socket: &Path, timeout_secs: u64) {
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    loop {
        if rpc(socket, json!({"method":"health"})).is_ok_and(|v| v["data"]["ready"] == true) {
            break;
        }
        assert!(Instant::now() < deadline, "daemon health timeout at {}", socket.display());
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn build_kv_config(layers: usize) -> NativeKvConfig {
    let components = (0..layers)
        .map(|i| NativeKvComponent {
            component: format!("layer_{i}"),
            pool: format!("kv_l{i}"),
            rank: RankComponent { rank: 0, component: i as u32 },
            resource: None,
            page_stripe: None})
        .collect();
    NativeKvConfig {
        content_lookahead: 0,
        resource: "cache".into(),
        component: "layer_0".into(),
        pool: Some("kv_l0".into()),
        rank: Some(RankComponent { rank: 0, component: 0 }),
        components,
        independent_groups: false,
        resource_groups: vec![]}
}

fn register_60layer_pools(client: &Arc<RpcClient>, layers: usize, slots: usize, page_bytes: usize) {
    use omni_flow_data_flow_v2::{
        core::layout::{Codec, DType, LayoutSpec, TensorSchema},
        service::models::{layout_id, ModelCoverage, ModelDeclaration}};
    let owner = client.owner().unwrap();
    let req = client.begin_named_request("register-layers", Some("register-layers")).unwrap();
    let mut pools = Vec::with_capacity(layers);
    let mut pool_names = Vec::with_capacity(layers);
    let mut components = Vec::with_capacity(layers);
    let mut component_layouts = std::collections::BTreeMap::new();
    let spec = LayoutSpec {
        version: 2,
        sub_axes: vec![vec!["kv".into()]],
        slice_axes: vec![],
        tensor: TensorSchema {
            page_size: page_bytes as u64,
            mid_shape: vec![],
            post_shape: vec![1],
            dtype: DType::U8,
            dummy_prefix_rows: 0,
            sliding_window: None},
        codec: Codec::L1Block {}};
    for i in 0..layers {
        let name = format!("kv_l{i}");
        let comp = format!("layer_{i}");
        pools.push(json!({
            "config": {"name": name, "slots": slots, "page_bytes": page_bytes, "storage": {"medium": "host"}},
            "domain": "global",
            "aligned_group": "kv_aligned_group"
        }));
        pool_names.push(name);
        components.push(comp.clone());
        component_layouts.insert(comp, spec.clone());
    }
    let family = format!("kv_l{layers}_b{page_bytes}");
    let lid = layout_id(&family, &component_layouts).unwrap();
    let decl = ModelDeclaration {
        rank: 0,
        tp_size: 1,
        parameter: "kv".into(),
        revision: "v1".into(),
        schema: "s1".into(),
        family,
        layout: lid.clone(),
        component_layouts: component_layouts.clone(),
        canonical_component_layouts: component_layouts.clone()};
    let resource = json!({
        "name": "cache",
        "parameter": "kv",
        "revision": "v1",
        "schema": "s1",
        "layout": lid,
        "components": components,
        "component_layouts": component_layouts,
        "layout_coverage": ModelCoverage { declarations: vec![decl] }});
    client.call(json!({
        "method": "register",
        "request": {
            "owner": owner,
            "request": req,
            "resources": [resource],
            "pools": pools}
    })).unwrap();
    client.call(json!({
        "method": "register_aligned_group",
        "request": {
            "owner": owner,
            "request": req,
            "name": "kv_aligned_group",
            "pools": pool_names}
    })).unwrap();
}

async fn publish_pages_fast(
    client: &Arc<RpcClient>,
    socket: &Path,
    kv: &NativeKvConfig,
    page_ids: &[u64],
    page_size: usize,
    layers: usize,
    write_payload: bool,
) -> (f64, f64, f64) {
    let name = format!("pub-{}", page_ids.first().copied().unwrap_or(0));
    let request = client.begin_named_request_async(&name, Some(&name)).await.unwrap();
    let t0 = Instant::now();
    let mut resources = prepare_async(
        client.clone(),
        request,
        PrepareRequest {
            kv_options: None,
            existing_allocations: vec![],
            publication_context: None,
            session: None,
            demand_policy: None,
            serving: None,
            source: ResourcePrepareSource::NewInput {
                page_ids: page_ids.to_vec(),
                total_len: page_ids.len() * page_size,
                kv_end: page_ids.len() * page_size},
            kv: Some(kv.clone()),
            allocate_kv: true,
            page_size,
            allocation_budget: 0,
            prefix: ResourcePrefixPolicy::MaxAvailable { limit: None, min_forward_rows: 0 },
            demands: vec![]},
    )
    .await
    .unwrap();
    let prep_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let lease = resources.kv.take().unwrap();
    let assignment = lease.allocation_assignment().unwrap();
    let private_slots = assignment.private_slots.clone();
    let t_pub = Instant::now();
    if !private_slots.is_empty() {
        let pub_page_ids = &page_ids[assignment.read_slots.len()..];
        let owner = client.owner().unwrap();
        // Publish in chunks of 128 pages to respect producer slot_limit (256)
        let mut pub_handles = Vec::new();
        for (slot_chunk, id_chunk) in private_slots.chunks(128).zip(pub_page_ids.chunks(128)) {
            let producer = lease
                .begin_forward_for_pools_async(slot_chunk.to_vec(), &[], ForwardPurpose::Bounded)
                .await
                .unwrap();
            let op = producer.operation;
            let mut grants = Vec::with_capacity(layers);
            for comp in 0..layers {
                let grant = unsafe {
                    omni_flow_data_flow_v2::sdk::host::attach_async(
                        socket,
                        &HostAttach {
                            host: true,
                            owner,
                            request,
                            operation: op,
                            participant: RankComponent { rank: 0, component: comp as u32 }},
                        Duration::from_secs(30),
                    )
                    .await
                    .unwrap()
                };
                if write_payload {
                    unsafe {
                        for view in grant.views().unwrap() {
                            std::ptr::write_bytes(view.address as *mut u8, (comp % 251) as u8, view.bytes);
                        }
                    }
                }
                grants.push(grant);
            }
            for mut grant in grants {
                unsafe { grant.close_async().await.unwrap(); }
            }
            let pub_receipt = lease
                .publish_complete_async(vec![producer], slot_chunk.to_vec(), id_chunk.to_vec())
                .await
                .unwrap();
            pub_handles.push((pub_receipt, (id_chunk.len() * layers) as u64));
        }
        for (receipt, cnt) in pub_handles {
            let _ = receipt.observe_batch(&lease, true, cnt).await.unwrap();
        }
    }
    let pub_ms = t_pub.elapsed().as_secs_f64() * 1000.0;
    let t_close = Instant::now();
    lease.close_async().await.unwrap();
    drop(resources);
    drop(lease);
    let _ = client.finish_named_request_async(&name, Some(&name), false).await.unwrap();
    let close_ms = t_close.elapsed().as_secs_f64() * 1000.0;
    (prep_ms, pub_ms, close_ms)
}

fn calc_stats(rows: &[Value], keys: &[&str]) -> serde_json::Map<String, Value> {
    let mut stats = serde_json::Map::new();
    for key in keys {
        let mut values = rows
            .iter()
            .filter(|r| r["warmup"] == false)
            .filter_map(|r| r[*key].as_f64())
            .collect::<Vec<_>>();
        if values.is_empty() {
            continue;
        }
        values.sort_by(f64::total_cmp);
        let n = values.len();
        stats.insert(
            (*key).into(),
            json!({
                "count": n,
                "mean": values.iter().sum::<f64>() / n as f64,
                "p50": values[n / 2],
                "p95": values[((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1)],
                "max": values[n - 1]}),
        );
    }
    stats
}

fn main() {
    let mode = option("--mode", "local");
    let layers = count("--layers", 60);
    let concurrency = count("--concurrency", 64);
    let pages = count("--pages", 1024);
    let hit = count("--hit-pages", 960);
    let page_size = count("--page-size", 64);
    let page_bytes = count("--page-bytes", 1024);
    let budget = count("--budget", 256);
    let rounds = count("--rounds", 3);
    let warmup = count("--warmup", 1);
    let workers = count("--workers", 4);
    let transfer_workers = count("--transfer-workers", workers);
    let connections = count("--connections", 16);
    let publish_in_loop: bool = option("--publish", "false").parse().unwrap();
    let unique_per_req: bool = option("--unique-per-req", "false").parse().unwrap();
    let output = PathBuf::from(option("--output", "/tmp/kv-pd-stress.json"));

    if mode == "connect" {
        // Connect to an already running daemon socket (used for cross-node PD worker)
        let socket = PathBuf::from(option("--socket", ""));
        let role = option("--role", "decode"); // "prefill" or "decode" or "register"
        let slots = count("--slots", 65536);
        let base_id = count("--base-id", 1000) as u64;
        wait_health(&socket, 60);
        let limits = RpcLimits {
            data_connections: connections,
            control_connections: 8,
            max_frame_bytes: 33554432,
            ..Default::default()
        };
        let client = Arc::new(RpcClient::connect(&socket, limits).unwrap());
        let kv = build_kv_config(layers);
        if role == "register" {
            register_60layer_pools(&client, layers, slots, page_bytes);
            println!("{{\"registered\":true,\"layers\":{layers},\"slots\":{slots},\"page_bytes\":{page_bytes}}}");
            client.close();
            return;
        }
        if role == "prefill" {
            // Seed & publish `concurrency` distinct or shared prompts of `pages` pages
            let t_all = Instant::now();
            let mut rows = Vec::new();
            block_on(async {
                let prompts = if unique_per_req { concurrency } else { 1 };
                let gate = Arc::new(tokio::sync::Barrier::new(prompts));
                let mut jobs = Vec::new();
                for p_idx in 0..prompts {
                    let client = client.clone();
                    let socket = socket.clone();
                    let kv = kv.clone();
                    let gate = gate.clone();
                    let (sender, pending) = promise();
                    jobs.push(pending);
                    Task::spawn_background(async move {
                        let page_ids: Vec<u64> = (0..pages)
                            .map(|k| base_id + (p_idx as u64) * 1_000_000 + k as u64 + 1)
                            .collect();
                        gate.wait().await;
                        let (prep_ms, pub_ms, close_ms) = publish_pages_fast(
                            &client, &socket, &kv, &page_ids, page_size, layers, true,
                        ).await;
                        sender.resolve(json!({
                            "prompt": p_idx,
                            "warmup": false,
                            "prepare_ms": prep_ms,
                            "publish_ms": pub_ms,
                            "close_ms": close_ms,
                            "total_ms": prep_ms + pub_ms + close_ms}));
                    });
                }
                for job in jobs {
                    rows.push(job.await.unwrap());
                }
            });
            let stats = calc_stats(&rows, &["prepare_ms", "publish_ms", "close_ms", "total_ms"]);
            let report = json!({
                "role": "prefill",
                "layers": layers,
                "pages": pages,
                "page_bytes": page_bytes,
                "concurrency": if unique_per_req { concurrency } else { 1 },
                "wall_ms": t_all.elapsed().as_secs_f64() * 1000.0,
                "stats_ms": stats,
                "rows": rows});
            fs::write(&output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
            println!("{}", report["stats_ms"]);
            client.close();
            return;
        }
        // role == "decode": concurrent prepare (remote RDMA fetch on cold decode or local hit on warm)
        let mut rows = Vec::new();
        let mut cohorts = Vec::new();
        block_on(async {
            for round in 0..warmup + rounds {
                let is_warmup = round < warmup;
                let gate = Arc::new(tokio::sync::Barrier::new(concurrency));
                let allocated_gate = Arc::new(tokio::sync::Barrier::new(concurrency));
                let mut jobs = Vec::new();
                let cohort = Instant::now();
                for index in 0..concurrency {
                    let client = client.clone();
                    let kv = kv.clone();
                    let gate = gate.clone();
                    let allocated_gate = allocated_gate.clone();
                    let (sender, pending) = promise();
                    jobs.push(pending);
                    Task::spawn_background(async move {
                        let prompt_idx = if unique_per_req { index } else { 0 };
                        let req_base = base_id + (prompt_idx as u64) * 1_000_000;
                        let page_ids: Vec<u64> = (0..pages)
                            .map(|k| {
                                if k < hit {
                                    req_base + k as u64 + 1
                                } else {
                                    900_000_000 + (round as u64) * 10_000_000 + (index as u64) * 100_000 + k as u64
                                }
                            })
                            .collect();
                        let name = format!("decode-r{round}-i{index}");
                        let request = client.begin_named_request_async(&name, Some(&name)).await.unwrap();
                        gate.wait().await;
                        let began = Instant::now();
                        let mut resources = prepare_async(
                            client.clone(),
                            request,
                            PrepareRequest {
                                kv_options: None,
                                existing_allocations: vec![],
                                publication_context: None,
                                session: None,
                                demand_policy: None,
                                serving: None,
                                source: ResourcePrepareSource::NewInput {
                                    page_ids,
                                    total_len: pages * page_size,
                                    kv_end: pages * page_size},
                                kv: Some(kv),
                                allocate_kv: true,
                                page_size,
                                allocation_budget: budget,
                                prefix: ResourcePrefixPolicy::MaxAvailable { limit: None, min_forward_rows: 0 },
                                demands: vec![]},
                        )
                        .await
                        .unwrap();
                        let hit_tokens = resources.prefix_len;
                        assert_eq!(hit_tokens, hit * page_size, "expected full remote hit ({} tokens), got {}", hit * page_size, hit_tokens);
                        let lease = resources.kv.take().unwrap();
                        let allocated = Instant::now();
                        let assignment = lease.allocation_assignment().unwrap();
                        let prepared = Instant::now();
                        allocated_gate.wait().await;
                        let closing = Instant::now();
                        lease.close_async().await.unwrap();
                        let lease_closed = Instant::now();
                        drop(resources);
                        drop(lease);
                        let receipt = client.finish_named_request_async(&name, Some(&name), false).await.unwrap();
                        let retired = Instant::now();
                        assert!(receipt["released"] == true || receipt["already_closed"] == true);
                        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
                        sender.resolve(json!({
                            "round": round,
                            "warmup": is_warmup,
                            "index": index,
                            "resource_prepare_ms": ms(allocated - began),
                            "total_prepare_ms": ms(prepared - began),
                            "close_ms": ms(lease_closed - closing),
                            "request_retire_ms": ms(retired - lease_closed),
                            "hit_tokens": hit_tokens,
                            "read_pages": assignment.read_slots.len(),
                            "private_pages": assignment.private_slots.len()}));
                    });
                }
                for job in jobs {
                    rows.push(job.await.unwrap());
                }
                let health = client.call_async(json!({"method":"health"})).await.unwrap();
                cohorts.push(json!({"round": round, "warmup": is_warmup, "wall_ms": cohort.elapsed().as_secs_f64() * 1000.0, "health": health}));
                eprintln!("decode round {round} completed: C{concurrency}, layers={layers}, pages={pages}, hit={hit}, wall_ms={:.2}", cohort.elapsed().as_secs_f64() * 1000.0);
            }
        });
        let stats = calc_stats(&rows, &["resource_prepare_ms", "total_prepare_ms", "close_ms", "request_retire_ms"]);
        let sdk_diag = omni_flow_data_flow_v2::sdk::history_diagnostics::snapshot();
        let daemon_diag = if omni_flow_data_flow_v2::sdk::history_diagnostics::enabled() {
            match block_on(client.call_async(json!({"method":"observe","query":{"action":"dump"}}))) {
                Ok(v) => v,
                Err(e) => json!({"error": e.to_string()})}
        } else {
            Value::Null
        };
        let report = json!({
            "role": "decode",
            "layers": layers,
            "concurrency": concurrency,
            "pages": pages,
            "hit_pages": hit,
            "page_bytes": page_bytes,
            "stats_ms": stats,
            "cohorts": cohorts,
            "rows": rows,
            "sdk_stage_diagnostics": sdk_diag,
            "daemon_diagnostics": daemon_diag});
        fs::write(&output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        println!("{}", report["stats_ms"]);
        client.close();
        return;
    }

    // Default local 60-layer benchmark (launches private Redis + daemon)
    let dir = tempfile::tempdir().unwrap();
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let redis_socket = dir.path().join("redis.sock");
    let redis_bin = option(
        "--redis",
        "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/omni-flow3/.venvs/omni-flow-py312-cu129/_redis/usr/bin/redis-server",
    );
    let mut redis = Process(
        Command::new(redis_bin)
            .args(["--port", "0", "--save", "", "--appendonly", "no", "--unixsocket"])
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
        if redis::Client::open(redis_url.as_str()).unwrap().get_connection().is_ok() {
            break;
        }
        assert!(Instant::now() < deadline, "redis timeout");
        std::thread::sleep(Duration::from_millis(10));
    }
    let slots = concurrency * (pages + budget.div_ceil(page_size) - hit) + hit + 256;
    let total_host_bytes = (slots * page_bytes * layers).saturating_mul(2).max(1073741824);
    let max_slots_limit = (slots * layers + 4096).min(16_777_216);
    assert!(slots * layers <= 16_777_216, "slots*layers={} exceeds 16M limit", slots * layers);
    let config: ServiceConfig = serde_json::from_value(json!({
        "transport":{"kind":"local"},
        "socket":dir.path().join("service.sock"),
        "endpoint":"kv-60l-benchmark",
        "namespace":"kv-60l-benchmark",
        "metadata_domain":"kv-60l-benchmark",
        "metadata_mode":"redis",
        "redis_url_env":"OMNI_BENCH_PRIVATE_REDIS",
        "redis_timeout_ms":5000,
        "matching":{"max_cached_pages":262144,"max_pending_announcements":524288},
        "heartbeat_ms":100,
        "provider_ttl_ms":300000,
        "workers":workers,
        "max_connections":512,
        "control_workers":8,
        "max_control_connections":128,
        "max_owner_connections":128,
        "max_frame_bytes":33554432,
        "io_timeout_ms":60000,
        "max_host_bytes":total_host_bytes,
        "global_reference_limit":1048576,
        "sessions":{"max_sessions":1024,"max_streams":256,"max_pages_per_session":262144,"max_retained_pages":1048576,"max_publication_pages":262144,"max_retained_bytes":268435456},
        "tmp":{"capacity_bytes":4096,"max_owners":1024,"max_outputs_per_owner":16,"max_output_bytes":512,"max_cache_entries":0},
        "weights":{"capacity_bytes":4096,"max_weights":16,"max_weight_bytes":512},
        "transfers":{"workers":transfer_workers,"capacity":4096,"reserved_demand":2,"max_records":65536,"max_active_bytes":268435456,"aging_ms":100},
        "registration":{"max_resources":32,"max_pools":layers+16,"max_slots":max_slots_limit,"max_device_bytes":0,"max_file_bytes":0},
        "resources":[],
        "pools":[]
    }))
    .unwrap();
    config.validate().unwrap();
    let config_path = dir.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    let daemon_bin = option(
        "--daemon",
        std::env::current_exe().unwrap().parent().unwrap().parent().unwrap().join("omni-data-flow-v2").to_str().unwrap(),
    );
    let log_path = output.with_extension("daemon.log");
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let daemon = Process(
        Command::new(&daemon_bin)
            .arg(config_path)
            .env(&config.redis_url_env, &redis_url)
            .stdout(Stdio::null())
            .stderr(fs::File::create(&log_path).unwrap())
            .spawn()
            .unwrap(),
    );
    wait_health(&config.socket, 30);
    let limits = RpcLimits {
        data_connections: connections,
        control_connections: 8,
        max_frame_bytes: 33554432,
        ..Default::default()
    };
    let client = Arc::new(RpcClient::connect(&config.socket, limits).unwrap());
    register_60layer_pools(&client, layers, slots, page_bytes);
    let kv = build_kv_config(layers);
    let hashes: IdentityRows = (0..pages * page_size).map(|v| v as i128 + 1000).collect::<Vec<_>>().into();
    let seed_plan = KvPagePlan::from_hashes(&hashes, page_size, 0, None).unwrap();
    let mut rows = Vec::new();
    let mut cohorts = Vec::new();
    block_on(async {
        if hit > 0 {
            let t_seed = Instant::now();
            let (p_ms, pub_ms, c_ms) = publish_pages_fast(
                &client,
                &config.socket,
                &kv,
                &seed_plan.computed_pages()[..hit],
                page_size,
                layers,
                false,
            )
            .await;
            eprintln!("seeded {hit} pages x {layers} layers in {:.2}ms (prep={p_ms:.2}, pub={pub_ms:.2}, close={c_ms:.2})", t_seed.elapsed().as_secs_f64() * 1000.0);
        }
        for round in 0..warmup + rounds {
            let is_warmup = round < warmup;
            let gate = Arc::new(tokio::sync::Barrier::new(concurrency));
            let allocated_gate = Arc::new(tokio::sync::Barrier::new(concurrency));
            let mut jobs = Vec::new();
            let cohort = Instant::now();
            for index in 0..concurrency {
                let client = client.clone();
                let socket = config.socket.clone();
                let kv = kv.clone();
                let hashes = hashes.clone();
                let gate = gate.clone();
                let allocated_gate = allocated_gate.clone();
                let (sender, pending) = promise();
                jobs.push(pending);
                Task::spawn_background(async move {
                    let name = format!("round-{round}-request-{index}");
                    let request = client.begin_named_request_async(&name, Some(&name)).await.unwrap();
                    gate.wait().await;
                    let began = Instant::now();
                    let plan = KvPagePlan::from_hashes(&hashes, page_size, 0, None).unwrap();
                    let hashed = Instant::now();
                    let mut resources = prepare_async(
                        client.clone(),
                        request,
                        PrepareRequest {
                            kv_options: None,
                            existing_allocations: vec![],
                            publication_context: None,
                            session: None,
                            demand_policy: None,
                            serving: None,
                            source: ResourcePrepareSource::NewInput {
                                page_ids: plan.computed_pages().to_vec(),
                                total_len: pages * page_size,
                                kv_end: pages * page_size},
                            kv: Some(kv),
                            allocate_kv: true,
                            page_size,
                            allocation_budget: budget,
                            prefix: ResourcePrefixPolicy::MaxAvailable { limit: None, min_forward_rows: 0 },
                            demands: vec![]},
                    )
                    .await
                    .unwrap();
                    let hit_tokens = resources.prefix_len;
                    assert_eq!(hit_tokens, hit * page_size);
                    let lease = resources.kv.take().expect("unified preparation must allocate KV");
                    let allocated = Instant::now();
                    let assignment = lease.allocation_assignment().unwrap();
                    assert_eq!(assignment.read_slots.len(), hit);
                    assert_eq!(assignment.private_slots.len(), pages + budget.div_ceil(page_size) - hit);
                    let mut publish_ms = None;
                    if publish_in_loop && !assignment.private_slots.is_empty() {
                        let t_pub = Instant::now();
                        let pub_count = assignment.private_slots.len().min(64);
                        let pub_slots = assignment.private_slots[..pub_count].to_vec();
                        let pub_ids: Vec<u64> = (0..pub_count)
                            .map(|k| 500_000_000 + (round as u64) * 10_000_000 + (index as u64) * 100_000 + k as u64)
                            .collect();
                        let owner = client.owner().unwrap();
                        let producer = lease.begin_forward_for_pools_async(pub_slots.clone(), &[], ForwardPurpose::Bounded).await.unwrap();
                        let op = producer.operation;
                        let mut grants = Vec::with_capacity(layers);
                        for comp in 0..layers {
                            let g = unsafe {
                                omni_flow_data_flow_v2::sdk::host::attach_async(
                                    &socket,
                                    &HostAttach { host: true, owner, request, operation: op, participant: RankComponent { rank: 0, component: comp as u32 } },
                                    Duration::from_secs(30),
                                ).await.unwrap()
                            };
                            grants.push(g);
                        }
                        for mut g in grants { unsafe { g.close_async().await.unwrap(); } }
                        let pub_receipt = lease.publish_complete_async(vec![producer], pub_slots, pub_ids).await.unwrap();
                        let _ = pub_receipt.observe_batch(&lease, true, (pub_count * layers) as u64).await.unwrap();
                        publish_ms = Some(t_pub.elapsed().as_secs_f64() * 1000.0);
                    }
                    let prepared = Instant::now();
                    allocated_gate.wait().await;
                    let closing = Instant::now();
                    lease.close_async().await.unwrap();
                    let lease_closed = Instant::now();
                    drop(resources);
                    drop(lease);
                    let receipt = client.finish_named_request_async(&name, Some(&name), false).await.unwrap();
                    let retired = Instant::now();
                    assert!(receipt["released"] == true || receipt["already_closed"] == true);
                    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
                    sender.resolve(json!({
                        "round": round,
                        "warmup": is_warmup,
                        "index": index,
                        "hash_ms": ms(hashed - began),
                        "resource_prepare_ms": ms(allocated - hashed),
                        "publish_ms": publish_ms,
                        "total_prepare_ms": ms(prepared - began),
                        "close_ms": ms(lease_closed - closing),
                        "request_retire_ms": ms(retired - lease_closed),
                        "read_pages": assignment.read_slots.len(),
                        "private_pages": assignment.private_slots.len(),
                        "hit_tokens": hit_tokens}));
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
            cohorts.push(json!({"round": round, "warmup": is_warmup, "wall_ms": cohort.elapsed().as_secs_f64() * 1000.0, "health": health}));
            eprintln!("round {round} completed: C{concurrency}, layers={layers}, pages={pages}, hits={hit}, wall_ms={:.2}", cohort.elapsed().as_secs_f64() * 1000.0);
        }
    });
    let stats = calc_stats(&rows, &["hash_ms", "resource_prepare_ms", "publish_ms", "total_prepare_ms", "close_ms", "request_retire_ms"]);
    let sdk_diag = omni_flow_data_flow_v2::sdk::history_diagnostics::snapshot();
    let daemon_diag = if omni_flow_data_flow_v2::sdk::history_diagnostics::enabled() {
        match block_on(client.call_async(json!({"method":"observe","query":{"action":"dump"}}))) {
            Ok(v) => v,
            Err(e) => json!({"error": e.to_string()})}
    } else {
        Value::Null
    };
    let report = json!({
        "mode": "local",
        "layers": layers,
        "concurrency": concurrency,
        "pages": pages,
        "hit_pages": hit,
        "page_bytes": page_bytes,
        "stats_ms": stats,
        "cohorts": cohorts,
        "rows": rows,
        "sdk_stage_diagnostics": sdk_diag,
        "daemon_diagnostics": daemon_diag});
    fs::write(&output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("{}", report["stats_ms"]);
    client.close();
    assert_eq!(rpc(&config.socket, json!({"method":"shutdown"})).unwrap()["status"], "ok");
    drop(daemon);
    drop(redis);
}

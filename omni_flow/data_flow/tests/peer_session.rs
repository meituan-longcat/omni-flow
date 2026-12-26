use omni_flow_data_flow_v2::{
    core::layout::{Codec, DType, LayoutSpec, TensorSchema},
    global_param::{
        peer_session::{
            domain_key_from_pools, PeerParticipant, PeerSessionMeta, PeerSyncMode,
        },
        request_refs::RankComponent,
    },
    sdk::{NativePool, RpcClient, RpcLimits},
    service::{
        config::{PoolConfig, PoolStorage, ResourceConfig, ServiceConfig, TransportConfig},
        models::{
            layout_id, ModelComponent, ModelCoverage, ModelDeclaration, ModelManifest,
            ModelRegistrationDeclaration, ModelReplicaMembership, ModelResourceGroup,
            NativeKvComponent, NativeKvConfig, ResourceGroupKind,
        },
        protocol::PoolAttach,
        registry::RegistrationLimits,
        remote::RemoteConfig,
    },
    transfer_engine::Protocol,
};
use omni_native_runtime::task::block_on;
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

struct ProcessGuard(Child);
impl Drop for ProcessGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn make_layout(page_size: u64, slices: Vec<String>) -> LayoutSpec {
    LayoutSpec {
        version: 2,
        sub_axes: vec![vec!["kv".into()]],
        slice_axes: if slices.is_empty() { vec![] } else { vec![slices] },
        tensor: TensorSchema {
            page_size,
            mid_shape: vec![],
            post_shape: vec![1],
            dtype: DType::U8,
            dummy_prefix_rows: 0,
            sliding_window: None,
        },
        codec: Codec::L1Block {},
    }
}

fn base_local_config(dir: &Path, endpoint: &str, page_bytes: usize) -> ServiceConfig {
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).unwrap();
    let spec = make_layout((page_bytes / 2) as u64, vec!["h0".into(), "h1".into()]);
    let component_layouts = BTreeMap::from([("kv".into(), spec.clone())]);
    let family = format!("peer-tp-test-{page_bytes}");
    let layout = layout_id(&family, &component_layouts).unwrap();
    let declaration = ModelDeclaration {
        rank: 0,
        tp_size: 1,
        parameter: "seed".into(),
        revision: "v1".into(),
        schema: "s1".into(),
        family,
        layout: layout.clone(),
        component_layouts: component_layouts.clone(),
        canonical_component_layouts: component_layouts.clone(),
    };
    serde_json::from_value(json!({
        "metadata_mode": "local",
        "transport": TransportConfig::Local,
        "socket": dir.join("service.sock"),
        "endpoint": endpoint,
        "namespace": "peer-session-test",
        "sessions": {
            "max_sessions": 32,
            "max_streams": 64,
            "max_pages_per_session": 1024,
            "max_retained_pages": 4096,
            "max_publication_pages": 1024,
            "max_retained_bytes": 65536
        },
        "redis_url_env": "DATA_FLOW_V2_PEER_TEST_REDIS_UNUSED",
        "redis_timeout_ms": 100,
        "matching": {
            "sync_interval_ms": 50,
            "host_refresh_interval_ms": 500,
            "max_cached_pages": 4096,
            "max_pending_announcements": 1024
        },
        "heartbeat_ms": 50,
        "provider_ttl_ms": 4000,
        "workers": 4,
        "max_connections": 16,
        "control_workers": 2,
        "max_control_connections": 8,
        "max_owner_connections": 16,
        "max_frame_bytes": 1048576,
        "io_timeout_ms": 1000,
        "max_host_bytes": 16777216,
        "global_reference_limit": 65536,
        "tmp": {
            "capacity_bytes": 65536,
            "max_owners": 64,
            "max_outputs_per_owner": 16,
            "max_output_bytes": 4096,
            "max_cache_entries": 0
        },
        "weights": {
            "capacity_bytes": 65536,
            "max_weights": 16,
            "max_weight_bytes": 4096
        },
        "transfers": {
            "workers": 2,
            "capacity": 16,
            "reserved_demand": 2,
            "max_records": 64,
            "max_active_bytes": 1048576,
            "aging_ms": 100
        },
        "registration": RegistrationLimits {
            max_resources: 16,
            max_pools: 32,
            max_slots: 8192,
            max_device_bytes: 0,
            max_file_bytes: 16777216
        },
        "resources": [ResourceConfig {
            name: "cache".into(),
            parameter: "seed".into(),
            revision: "v1".into(),
            schema: "s1".into(),
            layout,
            components: vec!["kv".into()],
            component_layouts,
            layout_coverage: Some(ModelCoverage { declarations: vec![declaration] }),
        }],
        "pools": [PoolConfig {
            name: "staging".into(),
            slots: 64,
            page_bytes,
            storage: PoolStorage::Host,
            reserved_prefix_slots: 0,
        }]
    }))
    .expect("valid service config")
}

fn spawn_daemon(cfg: &ServiceConfig, dir: &Path, extra_envs: &[(&str, &str)]) -> ProcessGuard {
    let cfg_path = dir.join("daemon.json");
    fs::write(&cfg_path, serde_json::to_vec(cfg).unwrap()).unwrap();
    let bin = env!("CARGO_BIN_EXE_omni-data-flow-v2");
    let mut cmd = Command::new(bin);
    cmd.arg(&cfg_path)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (key, value) in extra_envs {
        cmd.env(key, value);
    }
    let mut child = cmd.spawn().expect("spawn daemon");
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if let Some(status) = child.try_wait().unwrap() {
            let mut stderr = String::new();
            if let Some(mut err) = child.stderr.take() {
                use std::io::Read;
                let _ = err.read_to_string(&mut stderr);
            }
            panic!("daemon exited prematurely with {status}: {stderr}");
        }
        if let Ok(client) = RpcClient::connect(&cfg.socket, RpcLimits::default()) {
            if let Ok(health) = client.call(json!({"method": "health"})) {
                if health["ready"].as_bool() == Some(true) {
                    return ProcessGuard(child);
                }
            }
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!("daemon startup timed out");
}

fn register_model_replica(
    client: &RpcClient,
    cfg: &ServiceConfig,
    resource_name: &str,
    pool_prefix: &str,
    slots: usize,
    page_bytes: usize,
    tp_size: u32,
    replica_participants: Vec<u32>,
) -> NativeKvConfig {
    let owner = client.owner().unwrap();
    let total_heads = 2usize;
    let heads_per_rank = total_heads / tp_size as usize;
    let canonical_slices: Vec<String> = (0..total_heads).map(|idx| format!("h{idx}")).collect();
    let canonical_spec = make_layout((page_bytes / total_heads) as u64, canonical_slices);
    let canonical_layouts = BTreeMap::from([("kv".into(), canonical_spec)]);
    let family = format!("peer-tp-test-{}", page_bytes);

    let mut declarations = Vec::new();
    for rank in 0..tp_size {
        let slices: Vec<String> = ((rank as usize * heads_per_rank)
            ..((rank as usize + 1) * heads_per_rank))
            .map(|idx| format!("h{idx}"))
            .collect();
        let spec = make_layout((page_bytes / total_heads) as u64, slices);
        let comp_layouts = BTreeMap::from([("kv".into(), spec)]);
        let layout = layout_id(&family, &comp_layouts).unwrap();
        declarations.push(ModelDeclaration {
            rank,
            tp_size,
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s1".into(),
            family: family.clone(),
            layout,
            component_layouts: comp_layouts,
            canonical_component_layouts: canonical_layouts.clone(),
        });
    }
    let coverage = ModelCoverage {
        declarations: declarations.clone(),
    };
    let slot_group = format!("{pool_prefix}_grp");
    let mut pool_entries = Vec::new();
    let mut pool_names = Vec::new();
    let mut resource_entries = Vec::new();
    let rank_page_bytes = page_bytes / tp_size as usize;
    for rank in 0..tp_size {
        let pool_name = format!("{pool_prefix}_r{rank}");
        let res_name = format!("kv_{}", declarations[rank as usize].layout);
        pool_names.push(pool_name.clone());
        pool_entries.push(json!({
            "config": {
                "name": pool_name,
                "slots": slots,
                "page_bytes": rank_page_bytes,
                "storage": {"medium": "host"}
            },
            "domain": "global",
            "aligned_group": slot_group
        }));
        resource_entries.push(ResourceConfig {
            name: res_name,
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s1".into(),
            layout: declarations[rank as usize].layout.clone(),
            components: vec!["kv".into()],
            component_layouts: declarations[rank as usize].component_layouts.clone(),
            layout_coverage: Some(coverage.clone()),
        });
    }
    let _ = resource_name;
    let req_id = client.next_request_id().unwrap();
    client
        .call(json!({
            "method": "register",
            "request": {
                "owner": owner,
                "request": req_id,
                "pools": pool_entries,
                "resources": resource_entries
            }
        }))
        .unwrap();
    client
        .call(json!({
            "method": "register_aligned_group",
            "request": {
                "owner": owner,
                "request": req_id,
                "name": slot_group,
                "pools": pool_names
            }
        }))
        .unwrap();

    let replica = ModelReplicaMembership {
        participants: replica_participants,
    };
    let mut domain_regs = Vec::new();
    for rank in 0..tp_size {
        let pool_name = format!("{pool_prefix}_r{rank}");
        let comp = ModelComponent {
            component: "kv".into(),
            pool: pool_name,
            device: None,
            layout: declarations[rank as usize].component_layouts["kv"].clone(),
            slots,
            slot_group: Some(slot_group.clone()),
            resource_group: ModelResourceGroup {
                group_id: "tokens".into(),
                kind: ResourceGroupKind::TokenPages,
                same_slots: true,
            },
            page_stripe: None,
        };
        domain_regs.push(ModelRegistrationDeclaration {
            slot_domain: None,
            parallel_strategy: None,
            coverage: declarations[rank as usize].clone(),
            mm_socket: cfg.socket.to_string_lossy().into_owned(),
            mm_endpoint: cfg.endpoint.clone(),
            mm_epoch: owner.epoch,
            data_parallel_rank: None,
            replica: Some(replica.clone()),
            pipeline: None,
            components: vec![comp],
            cold_tiers: vec![],
        });
    }
    let mut kv_components = Vec::new();
    for rank in 0..tp_size {
        let pool_name = format!("{pool_prefix}_r{rank}");
        let res_name = resource_entries[rank as usize].name.clone();
        let manifest = ModelManifest {
            slot_domain: None,
            parallel_strategy: None,
            data_parallel_rank: None,
            pipeline: None,
            replica: Some(replica.clone()),
            resource: resource_entries[rank as usize].clone(),
            components: domain_regs[rank as usize].components.clone(),
            rank,
            cold_tiers: vec![],
        };
        client
            .call(json!({
                "method": "register_model",
                "owner": owner,
                "request": req_id,
                "manifest": manifest,
                "domain": domain_regs
            }))
            .unwrap();
        client
            .call(json!({
                "method": "activate_model",
                "owner": owner,
                "request": req_id,
                "pools": [pool_name.clone()]
            }))
            .unwrap();
        kv_components.push(NativeKvComponent {
            component: "kv".into(),
            pool: pool_name,
            rank: RankComponent { rank, component: 0 },
            resource: Some(res_name),
            page_stripe: None,
        });
    }
    NativeKvConfig {
        content_lookahead: 0,
        resource: resource_entries[0].name.clone(),
        component: "kv".into(),
        pool: None,
        rank: None,
        components: kv_components,
        independent_groups: false,
        resource_groups: vec![],
    }
}

fn pool_available(client: &RpcClient, pool: &str) -> usize {
    let load = client
        .call(json!({"method": "pool_load", "pools": [pool]}))
        .unwrap();
    load["pools"][pool]["load"]["available"].as_u64().unwrap() as usize
}

fn with_mapped_pool<R>(
    client: &RpcClient,
    socket: &Path,
    pool: &str,
    action: impl FnOnce(usize, usize) -> R,
) -> R {
    let owner = client.owner().unwrap();
    let req = client.next_request_id().unwrap();
    let op = client.next_operation_id(req).unwrap();
    client
        .call(json!({
            "method": "transfer",
            "request": {
                "operation": "submit_pool_mappings",
                "owner": owner,
                "request": req,
                "mappings": [[op, pool]]
            }
        }))
        .unwrap();
    let mut mapped = unsafe {
        NativePool::attach(
            socket,
            &PoolAttach {
                owner,
                request: req,
                operation: op,
                pool: pool.into(),
            },
            0,
            Duration::from_secs(5),
        )
        .unwrap()
    };
    let (addr, bytes, _, _) = unsafe { mapped.host_mapping().unwrap() };
    let outcome = action(addr, bytes);
    unsafe { mapped.close().unwrap() };
    let _ = client.call(json!({
        "method": "transfer",
        "request": {
            "operation": "release_request",
            "owner": owner,
            "request": req
        }
    }));
    outcome
}

fn write_pool_slot(client: &RpcClient, socket: &Path, pool: &str, slot: u32, payload: &[u8]) {
    with_mapped_pool(client, socket, pool, |addr, bytes| {
        let byte_offset = slot as usize * payload.len();
        assert!(byte_offset + payload.len() <= bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(
                payload.as_ptr(),
                (addr + byte_offset) as *mut u8,
                payload.len(),
            );
        }
    });
}

fn read_pool_slot(client: &RpcClient, socket: &Path, pool: &str, slot: u32, len: usize) -> Vec<u8> {
    with_mapped_pool(client, socket, pool, |addr, bytes| {
        let byte_offset = slot as usize * len;
        assert!(byte_offset + len <= bytes);
        let mut out = vec![0u8; len];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (addr + byte_offset) as *const u8,
                out.as_mut_ptr(),
                len,
            );
        }
        out
    })
}

fn reserve_ephemeral_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

#[test]
fn same_mm_peer_session_create_grow_sync_truncate_and_release() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "same-mm-node", 16);
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);
    let prefill_client = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();
    let decode_client = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();

    let prefill_kv = register_model_replica(
        &prefill_client,
        &cfg,
        "prefill_res",
        "prefill_pool",
        16,
        16,
        1,
        vec![0],
    );
    let decode_kv = register_model_replica(
        &decode_client,
        &cfg,
        "decode_res",
        "decode_pool",
        16,
        16,
        1,
        vec![1],
    );
    assert_eq!(pool_available(&prefill_client, "prefill_pool_r0"), 16);
    assert_eq!(pool_available(&decode_client, "decode_pool_r0"), 16);

    block_on(async {
        let req_p = prefill_client.next_request_id().unwrap();
        let req_d = decode_client.next_request_id().unwrap();
        let decode_domain = domain_key_from_pools(&["decode_pool_r0".into()]);
        let peer_decode = PeerParticipant {
            role: "decode".into(),
            endpoint: cfg.endpoint.clone(),
            domain_key: decode_domain.clone(),
            peer_epoch: 0,
            parameter: Some("kv".into()),
            revision: Some("v1".into()),
        };
        prefill_client
            .register_peer_subscribers_async(
                req_p,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                vec![peer_decode],
            )
            .await
            .unwrap();

        let view_p = prefill_client
            .ensure_peer_session_async(
                req_p,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                8,
                16,
                Some(30_000),
                prefill_kv.clone(),
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(view_p.capacity_pages, 2);
        assert_eq!(view_p.slots.len(), 2);
        assert_eq!(pool_available(&prefill_client, "prefill_pool_r0"), 14);
        assert_eq!(pool_available(&decode_client, "decode_pool_r0"), 14);

        let page0 = vec![0x11u8; 16];
        let page1 = vec![0x22u8; 16];
        write_pool_slot(&prefill_client, &cfg.socket, "prefill_pool_r0", view_p.slots[0], &page0);
        write_pool_slot(&prefill_client, &cfg.socket, "prefill_pool_r0", view_p.slots[1], &page1);

        let sync_p = prefill_client
            .sync_peer_range_async(
                req_p,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                view_p.domain_key.clone(),
                0,
                12,
                0,
                PeerSyncMode::Async,
                PeerSessionMeta {
                    kv_len: 12,
                    delta_offset: 0,
                    token_delta: (1..=12).collect(),
                    hash_delta: (101..=112).collect(),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(sync_p.start_page, 0);
        assert_eq!(sync_p.end_page, 2);
        assert_eq!(sync_p.synced_peers, 1);

        let view_d = decode_client
            .acquire_peer_session_async(
                req_d,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                8,
                sync_p.epoch,
                16,
                Some(5_000),
                Some(30_000),
                decode_kv.clone(),
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(view_d.materialized_epoch, sync_p.epoch);
        assert_eq!(view_d.meta.kv_len, 12);
        assert_eq!(read_pool_slot(&decode_client, &cfg.socket, "decode_pool_r0", view_d.slots[0], 16), page0);
        assert_eq!(read_pool_slot(&decode_client, &cfg.socket, "decode_pool_r0", view_d.slots[1], 16), page1);

        let view_d_grown = decode_client
            .ensure_peer_session_async(
                req_d,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                8,
                24,
                Some(30_000),
                decode_kv.clone(),
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(view_d_grown.capacity_pages, 3);
        assert_eq!(pool_available(&prefill_client, "prefill_pool_r0"), 13);
        assert_eq!(pool_available(&decode_client, "decode_pool_r0"), 13);

        let page1_updated = vec![0x33u8; 16];
        let page2_new = vec![0x44u8; 16];
        write_pool_slot(&decode_client, &cfg.socket, "decode_pool_r0", view_d_grown.slots[1], &page1_updated);
        write_pool_slot(&decode_client, &cfg.socket, "decode_pool_r0", view_d_grown.slots[2], &page2_new);

        let sync_d = decode_client
            .sync_peer_range_async(
                req_d,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                view_d_grown.domain_key.clone(),
                12,
                8,
                0,
                PeerSyncMode::Wait,
                PeerSessionMeta {
                    kv_len: 20,
                    delta_offset: 12,
                    token_delta: (13..=20).collect(),
                    hash_delta: (113..=120).collect(),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(sync_d.start_page, 1);
        assert_eq!(sync_d.end_page, 3);

        let view_p_after = prefill_client
            .acquire_peer_session_async(
                req_p,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                8,
                sync_d.epoch,
                20,
                Some(5_000),
                Some(30_000),
                prefill_kv.clone(),
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(view_p_after.capacity_pages, 3);
        assert_eq!(view_p_after.meta.kv_len, 20);
        assert_eq!(read_pool_slot(&prefill_client, &cfg.socket, "prefill_pool_r0", view_p_after.slots[0], 16), page0);
        assert_eq!(read_pool_slot(&prefill_client, &cfg.socket, "prefill_pool_r0", view_p_after.slots[1], 16), page1_updated);
        assert_eq!(read_pool_slot(&prefill_client, &cfg.socket, "prefill_pool_r0", view_p_after.slots[2], 16), page2_new);

        let page1_trunc = vec![0x55u8; 16];
        write_pool_slot(&prefill_client, &cfg.socket, "prefill_pool_r0", view_p_after.slots[1], &page1_trunc);
        let sync_trunc = prefill_client
            .sync_peer_range_async(
                req_p,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                view_p_after.domain_key.clone(),
                10,
                4,
                0,
                PeerSyncMode::Wait,
                PeerSessionMeta {
                    kv_len: 14,
                    delta_offset: 10,
                    token_delta: vec![90, 91, 92, 93],
                    hash_delta: vec![190, 191, 192, 193],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let view_d_trunc = decode_client
            .acquire_peer_session_async(
                req_d,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                8,
                sync_trunc.epoch,
                14,
                Some(5_000),
                Some(30_000),
                decode_kv.clone(),
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(view_d_trunc.meta.kv_len, 14);
        assert_eq!(read_pool_slot(&decode_client, &cfg.socket, "decode_pool_r0", view_d_trunc.slots[1], 16), page1_trunc);

        let released = prefill_client
            .release_peer_session_async(
                req_p,
                "sess-1".into(),
                "kv".into(),
                "v1".into(),
                view_p_after.domain_key.clone(),
                true,
                "test_cancel".into(),
            )
            .await
            .unwrap();
        assert_eq!(released, 1);
        assert_eq!(pool_available(&prefill_client, "prefill_pool_r0"), 16);
        assert_eq!(pool_available(&decode_client, "decode_pool_r0"), 16);
    });
}

#[test]
fn same_mm_owner_disconnect_and_ttl_proactively_release_peer() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "same-mm-fault", 16);
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);
    let admin_client = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();

    let prefill_kv = register_model_replica(
        &admin_client,
        &cfg,
        "prefill_res",
        "prefill_pool",
        16,
        16,
        1,
        vec![0],
    );
    let _decode_kv = register_model_replica(
        &admin_client,
        &cfg,
        "decode_res",
        "decode_pool",
        16,
        16,
        1,
        vec![1],
    );

    let ephemeral_prefill = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();
    block_on(async {
        let req = ephemeral_prefill.next_request_id().unwrap();
        let decode_domain = domain_key_from_pools(&["decode_pool_r0".into()]);
        let peer_decode = PeerParticipant {
            role: "decode".into(),
            endpoint: cfg.endpoint.clone(),
            domain_key: decode_domain,
            peer_epoch: 0,
            parameter: Some("kv".into()),
            revision: Some("v1".into()),
        };
        ephemeral_prefill
            .ensure_peer_session_async(
                req,
                "sess-crash".into(),
                "kv".into(),
                "v1".into(),
                8,
                16,
                Some(30_000),
                prefill_kv.clone(),
                vec![peer_decode],
            )
            .await
            .unwrap();
    });
    assert_eq!(pool_available(&admin_client, "prefill_pool_r0"), 14);
    assert_eq!(pool_available(&admin_client, "decode_pool_r0"), 14);

    drop(ephemeral_prefill);

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if pool_available(&admin_client, "prefill_pool_r0") == 16
            && pool_available(&admin_client, "decode_pool_r0") == 16
        {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(pool_available(&admin_client, "prefill_pool_r0"), 16);
    assert_eq!(pool_available(&admin_client, "decode_pool_r0"), 16);

    block_on(async {
        let req = admin_client.next_request_id().unwrap();
        let decode_domain = domain_key_from_pools(&["decode_pool_r0".into()]);
        let peer_decode = PeerParticipant {
            role: "decode".into(),
            endpoint: cfg.endpoint.clone(),
            domain_key: decode_domain,
            peer_epoch: 0,
            parameter: Some("kv".into()),
            revision: Some("v1".into()),
        };
        admin_client
            .ensure_peer_session_async(
                req,
                "sess-ttl".into(),
                "kv".into(),
                "v1".into(),
                8,
                8,
                Some(200),
                prefill_kv.clone(),
                vec![peer_decode],
            )
            .await
            .unwrap();
    });
    assert_eq!(pool_available(&admin_client, "prefill_pool_r0"), 15);
    assert_eq!(pool_available(&admin_client, "decode_pool_r0"), 15);

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if pool_available(&admin_client, "prefill_pool_r0") == 16
            && pool_available(&admin_client, "decode_pool_r0") == 16
        {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    assert_eq!(pool_available(&admin_client, "prefill_pool_r0"), 16);
    assert_eq!(pool_available(&admin_client, "decode_pool_r0"), 16);
}

#[test]
fn same_mm_heterogeneous_tp_peer_session_reshards_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "same-mm-tp", 16);
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);
    let client = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();

    let prefill_tp2 = register_model_replica(
        &client,
        &cfg,
        "prefill_tp2",
        "p_tp2",
        16,
        16,
        2,
        vec![0, 1],
    );
    let decode_tp1 = register_model_replica(
        &client,
        &cfg,
        "decode_tp1",
        "d_tp1",
        16,
        16,
        1,
        vec![2],
    );

    block_on(async {
        let req = client.next_request_id().unwrap();
        let decode_domain = domain_key_from_pools(&["d_tp1_r0".into()]);
        let peer = PeerParticipant {
            role: "decode".into(),
            endpoint: cfg.endpoint.clone(),
            domain_key: decode_domain,
            peer_epoch: 0,
            parameter: Some("kv".into()),
            revision: Some("v1".into()),
        };
        let view_p = client
            .ensure_peer_session_async(
                req,
                "sess-tp".into(),
                "kv".into(),
                "v1".into(),
                8,
                8,
                Some(30_000),
                prefill_tp2.clone(),
                vec![peer],
            )
            .await
            .unwrap();
        let r0_slot = view_p.pool_slots["p_tp2_r0"][0];
        let r1_slot = view_p.pool_slots["p_tp2_r1"][0];
        write_pool_slot(&client, &cfg.socket, "p_tp2_r0", r0_slot, &[1, 2, 3, 4, 5, 6, 7, 8]);
        write_pool_slot(&client, &cfg.socket, "p_tp2_r1", r1_slot, &[9, 10, 11, 12, 13, 14, 15, 16]);

        let sync = client
            .sync_peer_range_async(
                req,
                "sess-tp".into(),
                "kv".into(),
                "v1".into(),
                view_p.domain_key.clone(),
                0,
                8,
                0,
                PeerSyncMode::Wait,
                PeerSessionMeta {
                    kv_len: 8,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let view_d = client
            .acquire_peer_session_async(
                req,
                "sess-tp".into(),
                "kv".into(),
                "v1".into(),
                8,
                sync.epoch,
                8,
                Some(5_000),
                Some(30_000),
                decode_tp1.clone(),
                vec![],
            )
            .await
            .unwrap();
        let merged = read_pool_slot(&client, &cfg.socket, "d_tp1_r0", view_d.slots[0], 16);
        assert_eq!(merged, vec![1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 8, 16]);

        let _ = client
            .release_peer_session_async(
                req,
                "sess-tp".into(),
                "kv".into(),
                "v1".into(),
                view_p.domain_key.clone(),
                false,
                "done".into(),
            )
            .await
            .unwrap();
        assert_eq!(pool_available(&client, "p_tp2_r0"), 16);
        assert_eq!(pool_available(&client, "p_tp2_r1"), 16);
        assert_eq!(pool_available(&client, "d_tp1_r0"), 16);
    });
}

#[test]
fn cross_mm_peer_crash_proactively_closes_surviving_side_and_frees_slots() {
    let sdk_path = "/opt/omni-flow/cu129-sglang0522/transfer-sdk/install/lib/libtransfer_engine.so".to_string();
    if !Path::new(&sdk_path).exists() {
        return;
    }
    let token_env = "OMNI_FLOW_PEER_TEST_SECRET";
    let secret = "peer-session-test-secret-00000000000000000000";
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let addr_a = reserve_ephemeral_addr();
    let addr_b = reserve_ephemeral_addr();

    let mut cfg_a = base_local_config(dir_a.path(), &addr_a, 16);
    let mut cfg_b = base_local_config(dir_b.path(), &addr_b, 16);
    cfg_a.transport = TransportConfig::Mooncake {
        library: sdk_path.clone().into(),
        host: "127.0.0.1".into(),
        port: 0,
        protocol: Protocol::Tcp,
        timeout_ms: 5000,
    };
    cfg_b.transport = TransportConfig::Mooncake {
        library: sdk_path.into(),
        host: "127.0.0.1".into(),
        port: 0,
        protocol: Protocol::Tcp,
        timeout_ms: 5000,
    };
    cfg_a.remote = Some(RemoteConfig {
        bind: addr_a.parse().unwrap(),
        namespace: cfg_a.namespace.clone(),
        token_env: token_env.into(),
        allowed_peers: vec!["127.0.0.1".parse().unwrap()],
        max_connections: 16,
        handshake_ms: 1000,
        staging_pool: Some("staging".into()),
        preload_max_metadata_bytes: 0,
        preload_collection_timeout_ms: 300_000,
    });
    cfg_b.remote = Some(RemoteConfig {
        bind: addr_b.parse().unwrap(),
        namespace: cfg_b.namespace.clone(),
        token_env: token_env.into(),
        allowed_peers: vec!["127.0.0.1".parse().unwrap()],
        max_connections: 16,
        handshake_ms: 1000,
        staging_pool: Some("staging".into()),
        preload_max_metadata_bytes: 0,
        preload_collection_timeout_ms: 300_000,
    });

    let _daemon_a = spawn_daemon(&cfg_a, dir_a.path(), &[(token_env, secret)]);
    let daemon_b = spawn_daemon(&cfg_b, dir_b.path(), &[(token_env, secret)]);

    let client_a = RpcClient::connect(&cfg_a.socket, RpcLimits::default()).unwrap();
    let client_b = RpcClient::connect(&cfg_b.socket, RpcLimits::default()).unwrap();

    let kv_a = register_model_replica(&client_a, &cfg_a, "res_a", "pool_a", 16, 16, 1, vec![0]);
    let _kv_b = register_model_replica(&client_b, &cfg_b, "res_b", "pool_b", 16, 16, 1, vec![0]);

    block_on(async {
        let req_a = client_a.next_request_id().unwrap();
        let peer_b = PeerParticipant {
            role: "decode".into(),
            endpoint: addr_b.clone(),
            domain_key: String::new(),
            peer_epoch: 0,
            parameter: Some("kv".into()),
            revision: Some("v1".into()),
        };
        let view_a = client_a
            .ensure_peer_session_async(
                req_a,
                "sess-remote-crash".into(),
                "kv".into(),
                "v1".into(),
                8,
                16,
                Some(60_000),
                kv_a.clone(),
                vec![peer_b],
            )
            .await
            .unwrap();
        assert_eq!(view_a.capacity_pages, 2);
    });
    assert_eq!(pool_available(&client_a, "pool_a_r0"), 14);
    assert_eq!(pool_available(&client_b, "pool_b_r0"), 14);

    drop(client_b);
    drop(daemon_b);

    let deadline = Instant::now() + Duration::from_secs(6);
    while Instant::now() < deadline {
        if pool_available(&client_a, "pool_a_r0") == 16 {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(
        pool_available(&client_a, "pool_a_r0"),
        16,
        "surviving peer must proactively close session and free slots when remote MM dies"
    );
}

#[test]
fn cross_mm_transfer_engine_tcp_peer_session_sync_and_cancel() {
    let sdk_path = "/opt/omni-flow/cu129-sglang0522/transfer-sdk/install/lib/libtransfer_engine.so".to_string();
    if !Path::new(&sdk_path).exists() {
        return;
    }
    let token_env = "OMNI_FLOW_PEER_TE_SECRET";
    let secret = "peer-session-te-secret-00000000000000000000";
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let addr_a = reserve_ephemeral_addr();
    let addr_b = reserve_ephemeral_addr();

    let mut cfg_a = base_local_config(dir_a.path(), &addr_a, 64);
    let mut cfg_b = base_local_config(dir_b.path(), &addr_b, 64);
    cfg_a.transport = TransportConfig::Mooncake {
        library: sdk_path.clone().into(),
        host: "127.0.0.1".into(),
        port: 0,
        protocol: Protocol::Tcp,
        timeout_ms: 5000,
    };
    cfg_b.transport = TransportConfig::Mooncake {
        library: sdk_path.into(),
        host: "127.0.0.1".into(),
        port: 0,
        protocol: Protocol::Tcp,
        timeout_ms: 5000,
    };
    cfg_a.remote = Some(RemoteConfig {
        bind: addr_a.parse().unwrap(),
        namespace: cfg_a.namespace.clone(),
        token_env: token_env.into(),
        allowed_peers: vec!["127.0.0.1".parse().unwrap()],
        max_connections: 16,
        handshake_ms: 5000,
        staging_pool: Some("staging".into()),
        preload_max_metadata_bytes: 0,
        preload_collection_timeout_ms: 300_000,
    });
    cfg_b.remote = Some(RemoteConfig {
        bind: addr_b.parse().unwrap(),
        namespace: cfg_b.namespace.clone(),
        token_env: token_env.into(),
        allowed_peers: vec!["127.0.0.1".parse().unwrap()],
        max_connections: 16,
        handshake_ms: 5000,
        staging_pool: Some("staging".into()),
        preload_max_metadata_bytes: 0,
        preload_collection_timeout_ms: 300_000,
    });

    let _daemon_a = spawn_daemon(&cfg_a, dir_a.path(), &[(token_env, secret)]);
    let _daemon_b = spawn_daemon(&cfg_b, dir_b.path(), &[(token_env, secret)]);
    let client_a = RpcClient::connect(&cfg_a.socket, RpcLimits::default()).unwrap();
    let client_b = RpcClient::connect(&cfg_b.socket, RpcLimits::default()).unwrap();

    let kv_a = register_model_replica(&client_a, &cfg_a, "res_a", "pool_a", 16, 64, 1, vec![0]);
    let kv_b = register_model_replica(&client_b, &cfg_b, "res_b", "pool_b", 16, 64, 1, vec![0]);

    block_on(async {
        let req_a = client_a.next_request_id().unwrap();
        let req_b = client_b.next_request_id().unwrap();
        let peer_b = PeerParticipant {
            role: "decode".into(),
            endpoint: addr_b.clone(),
            domain_key: String::new(),
            peer_epoch: 0,
            parameter: Some("kv".into()),
            revision: Some("v1".into()),
        };
        let view_a = client_a
            .ensure_peer_session_async(
                req_a,
                "sess-te-1".into(),
                "kv".into(),
                "v1".into(),
                32,
                64,
                Some(30_000),
                kv_a.clone(),
                vec![peer_b],
            )
            .await
            .unwrap();
        assert_eq!(view_a.capacity_pages, 2);
        assert_eq!(pool_available(&client_a, "pool_a_r0"), 14);
        assert_eq!(pool_available(&client_b, "pool_b_r0"), 14);

        let payload_0: Vec<u8> = (0u8..64u8).collect();
        let payload_1: Vec<u8> = (64u8..128u8).collect();
        write_pool_slot(&client_a, &cfg_a.socket, "pool_a_r0", view_a.slots[0], &payload_0);
        write_pool_slot(&client_a, &cfg_a.socket, "pool_a_r0", view_a.slots[1], &payload_1);

        let sync = client_a
            .sync_peer_range_async(
                req_a,
                "sess-te-1".into(),
                "kv".into(),
                "v1".into(),
                view_a.domain_key.clone(),
                0,
                40,
                0,
                PeerSyncMode::Async,
                PeerSessionMeta {
                    kv_len: 40,
                    delta_offset: 0,
                    token_delta: (1..=40).collect(),
                    hash_delta: (101..=140).collect(),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(sync.start_page, 0);
        assert_eq!(sync.end_page, 2);

        let view_b = client_b
            .acquire_peer_session_async(
                req_b,
                "sess-te-1".into(),
                "kv".into(),
                "v1".into(),
                32,
                sync.epoch,
                64,
                Some(10_000),
                Some(30_000),
                kv_b.clone(),
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(view_b.meta.kv_len, 40);
        assert_eq!(read_pool_slot(&client_b, &cfg_b.socket, "pool_b_r0", view_b.slots[0], 64), payload_0);
        assert_eq!(read_pool_slot(&client_b, &cfg_b.socket, "pool_b_r0", view_b.slots[1], 64), payload_1);

        let payload_1_back: Vec<u8> = (128u8..192u8).collect();
        write_pool_slot(&client_b, &cfg_b.socket, "pool_b_r0", view_b.slots[1], &payload_1_back);
        let sync_back = client_b
            .sync_peer_range_async(
                req_b,
                "sess-te-1".into(),
                "kv".into(),
                "v1".into(),
                view_b.domain_key.clone(),
                40,
                12,
                0,
                PeerSyncMode::Wait,
                PeerSessionMeta {
                    kv_len: 52,
                    delta_offset: 40,
                    token_delta: (41..=52).collect(),
                    hash_delta: (141..=152).collect(),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(sync_back.start_page, 1);
        assert_eq!(sync_back.end_page, 2);

        let view_a_after = client_a
            .acquire_peer_session_async(
                req_a,
                "sess-te-1".into(),
                "kv".into(),
                "v1".into(),
                32,
                sync_back.epoch,
                52,
                Some(10_000),
                Some(30_000),
                kv_a.clone(),
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(view_a_after.meta.kv_len, 52);
        assert_eq!(read_pool_slot(&client_a, &cfg_a.socket, "pool_a_r0", view_a_after.slots[1], 64), payload_1_back);

        client_b
            .release_peer_session_async(
                req_b,
                "sess-te-1".into(),
                "kv".into(),
                "v1".into(),
                view_b.domain_key.clone(),
                true,
                "remote_cancel".into(),
            )
            .await
            .unwrap();
        assert_eq!(pool_available(&client_b, "pool_b_r0"), 16);
        assert_eq!(pool_available(&client_a, "pool_a_r0"), 16);
    });
}

#[test]
fn peer_session_borrowed_allocation_bridges_kv_lease_and_request_writer() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "mm-bridge", 64);
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);
    let client_p = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    let client_d = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());

    let kv_p = register_model_replica(&client_p, &cfg, "prefill_res", "prefill_pool", 16, 64, 1, vec![0]);
    let _kv_d = register_model_replica(&client_d, &cfg, "decode_res", "decode_pool", 16, 64, 1, vec![1]);

    block_on(async {
        let req_p = client_p.begin_named_request_async("p-bridge", Some("sess-bridge")).await.unwrap();
        let _req_d = client_d.begin_named_request_async("d-bridge", Some("sess-bridge")).await.unwrap();
        let ep = cfg.endpoint.clone();
        client_p
            .register_peer_subscribers_async(
                req_p,
                "sess-bridge".into(),
                "kv".into(),
                "v1".into(),
                vec![PeerParticipant {
                    role: "decode".into(),
                    endpoint: ep,
                    domain_key: String::new(),
                    peer_epoch: 0,
                    parameter: Some("kv".into()),
                    revision: Some("v1".into()),
                }],
            )
            .await
            .unwrap();

        let presence = client_p
            .has_peer_session_peers_async(req_p, "sess-bridge".into(), String::new(), String::new(), kv_p.clone())
            .await
            .unwrap();
        assert!(presence.has_peers);
        assert_eq!(presence.parameter, "kv");
        assert_eq!(presence.revision, "v1");

        let alloc_op = client_p.next_operation_id(req_p).unwrap();
        let view_p = client_p
            .ensure_peer_session_with_allocation_async(
                req_p,
                "sess-bridge".into(),
                String::new(),
                String::new(),
                32,
                64,
                Some(30_000),
                kv_p.clone(),
                vec![],
                Some(alloc_op),
                Some(0),
            )
            .await
            .unwrap();
        assert_eq!(view_p.allocation_operation, Some(alloc_op));
        let receipt = view_p.allocation_receipt.clone().expect("borrowed receipt");

        let lease = omni_flow_data_flow_v2::sdk::kv_sequence::KvLease::adopt_prepared(
            client_p.clone(),
            req_p,
            alloc_op,
            kv_p.clone(),
            receipt,
            view_p.capacity_tokens,
        )
        .unwrap();
        let assignment = lease.allocation_assignment().unwrap();
        assert!(assignment.read_slots.is_empty());
        assert_eq!(assignment.private_slots, view_p.slots);

        let guard = omni_flow_data_flow_v2::sdk::forward_owner::ProducerGuard::new(
            client_p.clone(),
            omni_flow_data_flow_v2::sdk::forward_owner::Lease::Kv(lease.clone()),
            view_p.slots.clone(),
            "prefill_pool_r0".into(),
        );
        guard.prepare().await.unwrap();
        let ticket = guard.producer().unwrap().ticket_json().unwrap();
        assert!(guard.defer_private_retirement(&ticket).unwrap());
        let (authority, _, _) = guard.handoff().await.unwrap();
        assert!(!authority.is_empty());

        let grow_op = client_p.next_operation_id(req_p).unwrap();
        let grown = client_p
            .ensure_peer_session_with_allocation_async(
                req_p,
                "sess-bridge".into(),
                String::new(),
                String::new(),
                32,
                128,
                Some(30_000),
                kv_p.clone(),
                vec![],
                Some(grow_op),
                Some(2),
            )
            .await
            .unwrap();
        assert_eq!(grown.capacity_pages, 4);
        let delta_lease = omni_flow_data_flow_v2::sdk::kv_sequence::KvLease::adopt_prepared(
            client_p.clone(),
            req_p,
            grow_op,
            kv_p.clone(),
            grown.allocation_receipt.clone().unwrap(),
            64,
        )
        .unwrap();
        assert_eq!(delta_lease.allocation_assignment().unwrap().private_slots, grown.slots[2..4]);

        guard.close(true).await.unwrap();
        lease.close_async().await.unwrap();
        delta_lease.close_async().await.unwrap();
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 12);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 12);

        client_p
            .release_peer_session_async(
                req_p,
                "sess-bridge".into(),
                "kv".into(),
                "v1".into(),
                grown.domain_key.clone(),
                false,
                "done".into(),
            )
            .await
            .unwrap();
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 16);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 16);
    });
}

#[test]
fn acquire_with_nonzero_min_epoch_fails_fast_when_session_missing_and_known_epoch_elides_deltas() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "mm-fast", 16);
    let endpoint = cfg.endpoint.clone();
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);
    let client_p = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    let client_d = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    let kv_p = register_model_replica(&client_p, &cfg, "prefill_res", "prefill_pool", 16, 16, 1, vec![0]);
    let kv_d = register_model_replica(&client_d, &cfg, "decode_res", "decode_pool", 16, 16, 1, vec![1]);

    block_on(async {
        let req_p = client_p.begin_named_request_async("req-p", Some("sess-fast")).await.unwrap();
        let req_d = client_d.begin_named_request_async("req-d", Some("sess-fast")).await.unwrap();

        // Without registered subscribers, two replicas on the same MM must not activate peer_mode.
        let presence = client_p
            .has_peer_session_peers_async(req_p, "sess-fast".into(), "kv".into(), "v1".into(), kv_p.clone())
            .await
            .unwrap();
        assert!(!presence.has_peers);
        assert!(!presence.active_session);

        // Acquiring a missing session with min_epoch > 0 must fail fast with Stale (not hang for timeout).
        let started = Instant::now();
        let err = client_d
            .acquire_peer_session_async(
                req_d,
                "sess-fast".into(),
                "kv".into(),
                "v1".into(),
                8,
                1,
                16,
                Some(5_000),
                Some(30_000),
                kv_d.clone(),
                vec![],
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, omni_flow_data_flow_v2::DataFlowError::Stale(_)),
            "unexpected error: {err:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(2), "acquire hung instead of failing fast");

        // Establish session, sync epoch, and verify known_epoch omits redundant token_delta/hash_delta.
        let peer_ref = PeerParticipant {
            role: "decode".into(),
            endpoint: endpoint.clone(),
            domain_key: String::new(),
            peer_epoch: 0,
            parameter: Some("kv".into()),
            revision: Some("v1".into()),
        };
        client_p
            .register_peer_subscribers_async(req_p, "sess-fast".into(), "kv".into(), "v1".into(), vec![peer_ref])
            .await
            .unwrap();
        let view_p = client_p
            .ensure_peer_session_async(req_p, "sess-fast".into(), "kv".into(), "v1".into(), 8, 16, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap();
        let receipt = client_p
            .sync_peer_range_async(
                req_p,
                "sess-fast".into(),
                "kv".into(),
                "v1".into(),
                view_p.domain_key.clone(),
                0,
                8,
                0,
                PeerSyncMode::Wait,
                PeerSessionMeta {
                    kv_len: 8,
                    delta_offset: 0,
                    token_delta: (1..=8).collect(),
                    hash_delta: (101..=108).collect(),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let full_view = client_d
            .acquire_peer_session_with_known_epoch_async(
                req_d, "sess-fast".into(), "kv".into(), "v1".into(), 8, receipt.epoch, None, 8,
                Some(5_000), Some(30_000), kv_d.clone(), vec![], None, None,
            )
            .await
            .unwrap();
        assert_eq!(full_view.meta.token_delta.len(), 8);
        assert_eq!(full_view.meta.hash_delta.len(), 8);
        let elided_view = client_d
            .acquire_peer_session_with_known_epoch_async(
                req_d, "sess-fast".into(), "kv".into(), "v1".into(), 8, receipt.epoch, Some(receipt.epoch), 8,
                Some(5_000), Some(30_000), kv_d.clone(), vec![], None, None,
            )
            .await
            .unwrap();
        assert_eq!(elided_view.epoch, receipt.epoch);
        assert_eq!(elided_view.meta.kv_len, 8);
        assert!(elided_view.meta.token_delta.is_empty());
        assert!(elided_view.meta.hash_delta.is_empty());

        client_p
            .release_peer_session_async(req_p, "sess-fast".into(), "kv".into(), "v1".into(), view_p.domain_key.clone(), false, "done".into())
            .await
            .unwrap();
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 16);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 16);
    });
}

#[test]
fn peer_session_allocation_backpressure_waits_returns_busy_and_exposes_admission_pressure() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "mm-bp", 16);
    let endpoint = cfg.endpoint.clone();
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);
    let client_p = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    let client_d = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    let probe = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    // Prefill pool has 4 pages, decode pool has 4 pages.
    let kv_p = register_model_replica(&client_p, &cfg, "prefill_res", "prefill_pool", 4, 16, 1, vec![0]);
    let _kv_d = register_model_replica(&client_d, &cfg, "decode_res", "decode_pool", 4, 16, 1, vec![1]);
    let _admission_binding = probe.bind_admission_pools([
        (true, "prefill_pool_r0".to_owned()),
        (true, "decode_pool_r0".to_owned()),
    ]);
    let peer_ref = PeerParticipant {
        role: "decode".into(),
        endpoint: endpoint.clone(),
        domain_key: String::new(),
        peer_epoch: 0,
        parameter: Some("kv".into()),
        revision: Some("v1".into()),
    };

    block_on(async {
        // 1. Occupy all 4 pages on both pools with session A.
        let req_a = client_p
            .begin_named_request_with_allocation_wait_async("req-a", Some("sess-a"), Some([200, 0]))
            .await
            .unwrap();
        client_p
            .register_peer_subscribers_async(req_a, "sess-a".into(), "kv".into(), "v1".into(), vec![peer_ref.clone()])
            .await
            .unwrap();
        let view_a = client_p
            .ensure_peer_session_async(req_a, "sess-a".into(), "kv".into(), "v1".into(), 8, 32, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap();
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 0);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 0);
        // No pressure yet while everything fits.
        probe.check_admission_pressure(false, true, 5_000_000_000).await.unwrap();

        // 2. Session B with 0ms initial wait immediately fails with Busy and raises AdmissionPressure.
        let req_b = client_p
            .begin_named_request_with_allocation_wait_async("req-b", Some("sess-b"), Some([0, 0]))
            .await
            .unwrap();
        client_p
            .register_peer_subscribers_async(req_b, "sess-b".into(), "kv".into(), "v1".into(), vec![peer_ref.clone()])
            .await
            .unwrap();
        let err_b = client_p
            .ensure_peer_session_async(req_b, "sess-b".into(), "kv".into(), "v1".into(), 8, 16, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap_err();
        assert!(
            matches!(err_b, omni_flow_data_flow_v2::DataFlowError::Busy(_)),
            "expected Busy on 0ms initial wait, got: {err_b:?}"
        );
        // Control Flow's admission pressure probe must observe Busy on the pressured pool.
        let pressure_err = probe.check_admission_pressure(false, true, 5_000_000_000).await.unwrap_err();
        assert!(
            matches!(pressure_err, omni_flow_data_flow_v2::DataFlowError::Busy(_)),
            "expected Busy from admission pressure probe, got: {pressure_err:?}"
        );
        // Recovery window expiry clears advisory pressure.
        thread::sleep(Duration::from_millis(30));
        probe.check_admission_pressure(false, true, 10_000_000).await.unwrap();

        // 3. Session C with bounded initial wait parks and succeeds immediately once Session A releases.
        let req_c = client_p
            .begin_named_request_with_allocation_wait_async("req-c", Some("sess-c"), Some([3_000, 0]))
            .await
            .unwrap();
        client_p
            .register_peer_subscribers_async(req_c, "sess-c".into(), "kv".into(), "v1".into(), vec![peer_ref.clone()])
            .await
            .unwrap();
        let releaser_client = client_p.clone();
        let domain_a = view_a.domain_key.clone();
        let releaser = thread::spawn(move || {
            thread::sleep(Duration::from_millis(120));
            block_on(async {
                releaser_client
                    .release_peer_session_async(req_a, "sess-a".into(), "kv".into(), "v1".into(), domain_a, false, "free_for_c".into())
                    .await
                    .unwrap();
            });
        });
        let started = Instant::now();
        let view_c = client_p
            .ensure_peer_session_async(req_c, "sess-c".into(), "kv".into(), "v1".into(), 8, 16, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap();
        releaser.join().unwrap();
        assert_eq!(view_c.capacity_pages, 2);
        assert!(started.elapsed() < Duration::from_secs(2), "waiter did not wake promptly on free");
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 2);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 2);

        // 4. Growth beyond pool capacity fails with Exhausted (hard footprint ceiling) and preserves Session C.
        let err_exhausted = client_p
            .ensure_peer_session_async(req_c, "sess-c".into(), "kv".into(), "v1".into(), 8, 48, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap_err();
        assert!(
            matches!(err_exhausted, omni_flow_data_flow_v2::DataFlowError::Exhausted(_)),
            "expected Exhausted for >pool footprint, got: {err_exhausted:?}"
        );
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 2);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 2);

        client_p
            .release_peer_session_async(req_c, "sess-c".into(), "kv".into(), "v1".into(), view_c.domain_key.clone(), false, "done".into())
            .await
            .unwrap();
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 4);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 4);
    });
}

#[test]
fn peer_session_remote_capacity_exhaustion_returns_busy_rolls_back_growth_and_signals_pressure() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "mm-peer-bp", 16);
    let endpoint = cfg.endpoint.clone();
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);
    let client_p = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    let client_d = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    let probe = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    // Asymmetric capacities: prefill has 8 pages, decode peer only has 2 pages.
    let kv_p = register_model_replica(&client_p, &cfg, "prefill_res", "prefill_pool", 8, 16, 1, vec![0]);
    let _kv_d = register_model_replica(&client_d, &cfg, "decode_res", "decode_pool", 2, 16, 1, vec![1]);
    let _admission_binding = probe.bind_admission_pools([(true, "prefill_pool_r0".to_owned())]);
    let peer_ref = PeerParticipant {
        role: "decode".into(),
        endpoint: endpoint.clone(),
        domain_key: String::new(),
        peer_epoch: 0,
        parameter: Some("kv".into()),
        revision: Some("v1".into()),
    };

    block_on(async {
        // Session 1 occupies 1 page on both prefill (7 free) and decode (1 free).
        let req_1 = client_p
            .begin_named_request_with_allocation_wait_async("req-1", Some("sess-1"), Some([100, 0]))
            .await
            .unwrap();
        client_p
            .register_peer_subscribers_async(req_1, "sess-1".into(), "kv".into(), "v1".into(), vec![peer_ref.clone()])
            .await
            .unwrap();
        let view_1 = client_p
            .ensure_peer_session_async(req_1, "sess-1".into(), "kv".into(), "v1".into(), 8, 8, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap();
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 7);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 1);

        // Session 2 requests 2 pages: prefill succeeds locally, decode only has 1 free -> returns Busy,
        // rolls back Session 2's local prefill slots, records admission pressure on prefill pool,
        // and leaves Session 1 intact.
        let req_2 = client_p
            .begin_named_request_with_allocation_wait_async("req-2", Some("sess-2"), Some([80, 0]))
            .await
            .unwrap();
        client_p
            .register_peer_subscribers_async(req_2, "sess-2".into(), "kv".into(), "v1".into(), vec![peer_ref.clone()])
            .await
            .unwrap();
        let err_2 = client_p
            .ensure_peer_session_async(req_2, "sess-2".into(), "kv".into(), "v1".into(), 8, 16, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap_err();
        assert!(
            matches!(err_2, omni_flow_data_flow_v2::DataFlowError::Busy(_)),
            "expected Busy when peer has insufficient free capacity, got: {err_2:?}"
        );
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 7, "local prefill slots for failed new session must be rolled back");
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 1, "existing Session 1 on decode must remain intact");
        let pressure_err = probe.check_admission_pressure(false, true, 5_000_000_000).await.unwrap_err();
        assert!(matches!(pressure_err, omni_flow_data_flow_v2::DataFlowError::Busy(_)));

        // Fill decode's last remaining page with Session 3 (1 page).
        let req_3 = client_p
            .begin_named_request_with_allocation_wait_async("req-3", Some("sess-3"), Some([100, 0]))
            .await
            .unwrap();
        client_p
            .register_peer_subscribers_async(req_3, "sess-3".into(), "kv".into(), "v1".into(), vec![peer_ref.clone()])
            .await
            .unwrap();
        let view_3 = client_p
            .ensure_peer_session_async(req_3, "sess-3".into(), "kv".into(), "v1".into(), 8, 8, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap();
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 6);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 0);

        // Now grow Session 1 from 1 -> 2 pages: prefill can allocate locally, decode is full (0ms growth wait).
        // Must return Busy, roll back ONLY Session 1's local delta page, and keep Session 1 alive at 1 page!
        let err_grow = client_p
            .ensure_peer_session_async(req_1, "sess-1".into(), "kv".into(), "v1".into(), 8, 16, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap_err();
        assert!(
            matches!(err_grow, omni_flow_data_flow_v2::DataFlowError::Busy(_)),
            "expected Busy on peer growth shortage, got: {err_grow:?}"
        );
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 6, "only growth delta must be rolled back");
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 0);
        // Session 1 must still be active and acquirable at its original 1-page capacity.
        let still_alive = client_p
            .acquire_peer_session_async(req_1, "sess-1".into(), "kv".into(), "v1".into(), 8, 0, 8, Some(1_000), Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap();
        assert_eq!(still_alive.capacity_pages, 1);

        client_p
            .release_peer_session_async(req_1, "sess-1".into(), "kv".into(), "v1".into(), view_1.domain_key.clone(), false, "done".into())
            .await
            .unwrap();
        client_p
            .release_peer_session_async(req_3, "sess-3".into(), "kv".into(), "v1".into(), view_3.domain_key.clone(), false, "done".into())
            .await
            .unwrap();
        assert_eq!(pool_available(&client_p, "prefill_pool_r0"), 8);
        assert_eq!(pool_available(&client_d, "decode_pool_r0"), 2);
    });
}

#[test]
fn peer_session_allocation_reclaims_idle_cache_and_interrupts_wait_on_cancel() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "mm-reclaim-bp", 16);
    let endpoint = cfg.endpoint.clone();
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);
    let client = std::sync::Arc::new(RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap());
    let kv_p = register_model_replica(&client, &cfg, "prefill_res", "prefill_pool", 4, 16, 1, vec![0]);
    let _kv_d = register_model_replica(&client, &cfg, "decode_res", "decode_pool", 4, 16, 1, vec![1]);
    let peer_ref = PeerParticipant {
        role: "decode".into(),
        endpoint: endpoint.clone(),
        domain_key: String::new(),
        peer_epoch: 0,
        parameter: Some("kv".into()),
        revision: Some("v1".into()),
    };

    // Fill all 4 slots of prefill_pool_r0 (an aligned-group pool) with unreferenced
    // published cache pages via the canonical allocation + publish path.
    let owner = client.owner().unwrap();
    let seed_req = client.next_request_id().unwrap();
    let cache_resource = kv_p.resource.clone();
    client
        .call(json!({
            "method": "transfer",
            "request": {
                "operation": "submit_allocation_groups",
                "owner": owner,
                "request": seed_req,
                "items": [{
                    "operation": 1,
                    "aligned": true,
                    "branches": [{
                        "branch": 0,
                        "resource": cache_resource,
                        "component": "kv",
                        "source": "prefill_pool_r0",
                        "target": "prefill_pool_r0",
                        "read_page_ids": [],
                        "cow_page_ids": [],
                        "scratch_pages": 4,
                    }]
                }]
            }
        }))
        .unwrap();
    let alloc_deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let poll = client
            .call(json!({
                "method": "transfer",
                "request": {"operation": "poll_request", "owner": owner, "request": seed_req}
            }))
            .unwrap();
        let state = poll["operations"][0]["status"]["state"].as_str();
        if matches!(state, Some("prepared" | "prepared_group")) {
            break;
        }
        assert!(Instant::now() < alloc_deadline, "allocation did not prepare: {poll}");
        thread::sleep(Duration::from_millis(5));
    }
    client
        .call(json!({
            "method": "transfer",
            "request": {
                "operation": "submit_native_producer",
                "owner": owner,
                "request": seed_req,
                "producer_operation": 2,
                "allocation_operation": 1,
                "ranks": [{
                    "participant": {"rank": 0, "component": 0},
                    "branch": 0,
                    "indices": [0, 1, 2, 3],
                }],
                "pages": [],
            }
        }))
        .unwrap();
    let mut grant = unsafe {
        omni_flow_data_flow_v2::sdk::host::attach(
            &cfg.socket,
            &omni_flow_data_flow_v2::service::protocol::HostAttach {
                host: true,
                owner,
                request: seed_req,
                operation: 2,
                participant: RankComponent { rank: 0, component: 0 },
            },
            Duration::from_secs(2),
        )
    }
    .unwrap();
    unsafe {
        for view in grant.views().unwrap() {
            std::ptr::write_bytes(view.address as *mut u8, 7, view.bytes);
        }
        grant.close().unwrap();
    }
    client
        .call(json!({
            "method": "transfer",
            "request": {
                "operation": "seal_native_producer",
                "owner": owner,
                "request": seed_req,
                "producer_operation": 2,
                "pages": [
                    {"resource": cache_resource, "component": "kv", "page_id": 1},
                    {"resource": cache_resource, "component": "kv", "page_id": 2},
                    {"resource": cache_resource, "component": "kv", "page_id": 3},
                    {"resource": cache_resource, "component": "kv", "page_id": 4},
                ],
            }
        }))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let poll = client
            .call(json!({
                "method": "transfer",
                "request": {"operation": "poll_request", "owner": owner, "request": seed_req}
            }))
            .unwrap();
        let ops = poll["operations"].as_array().unwrap();
        let op2 = ops.iter().find(|op| op["operation"] == 2);
        if op2.is_some_and(|op| op["status"]["state"] == "native_produced") {
            break;
        }
        assert!(Instant::now() < deadline, "producer did not complete: {poll}");
        thread::sleep(Duration::from_millis(5));
    }
    client
        .call(json!({
            "method": "transfer",
            "request": {"operation": "release_request", "owner": owner, "request": seed_req}
        }))
        .unwrap();
    assert_eq!(pool_available(&client, "prefill_pool_r0"), 0);

    block_on(async {
        // PeerSession ensure must trigger canonical cache reclaim and succeed without failing Busy.
        let req_1 = client
            .begin_named_request_with_allocation_wait_async("req-reclaim", Some("sess-reclaim"), Some([0, 0]))
            .await
            .unwrap();
        client
            .register_peer_subscribers_async(req_1, "sess-reclaim".into(), "kv".into(), "v1".into(), vec![peer_ref.clone()])
            .await
            .unwrap();
        let view_1 = client
            .ensure_peer_session_async(req_1, "sess-reclaim".into(), "kv".into(), "v1".into(), 8, 32, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap();
        assert_eq!(view_1.capacity_pages, 4);
        assert_eq!(pool_available(&client, "prefill_pool_r0"), 0);
        assert_eq!(pool_available(&client, "decode_pool_r0"), 0);

        // Interrupting capacity waits wakes a parked PeerSession waiter immediately with Cancelled.
        let req_2 = client
            .begin_named_request_with_allocation_wait_async("req-wait", Some("sess-wait"), Some([10_000, 0]))
            .await
            .unwrap();
        client
            .register_peer_subscribers_async(req_2, "sess-wait".into(), "kv".into(), "v1".into(), vec![peer_ref])
            .await
            .unwrap();
        let interrupter_client = client.clone();
        let interrupter = thread::spawn(move || {
            thread::sleep(Duration::from_millis(120));
            block_on(async {
                interrupter_client
                    .interrupt_named_request_capacity_waits_async("req-wait", Some("sess-wait"), None)
                    .await
                    .unwrap();
            });
        });
        let started = Instant::now();
        let err_wait = client
            .ensure_peer_session_async(req_2, "sess-wait".into(), "kv".into(), "v1".into(), 8, 8, Some(30_000), kv_p.clone(), vec![])
            .await
            .unwrap_err();
        interrupter.join().unwrap();
        assert!(
            matches!(err_wait, omni_flow_data_flow_v2::DataFlowError::Cancelled),
            "expected Cancelled when capacity wait is interrupted, got: {err_wait:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(2), "interrupt did not wake parked waiter");

        client
            .release_peer_session_async(req_1, "sess-reclaim".into(), "kv".into(), "v1".into(), view_1.domain_key.clone(), false, "done".into())
            .await
            .unwrap();
        assert_eq!(pool_available(&client, "prefill_pool_r0"), 4);
        assert_eq!(pool_available(&client, "decode_pool_r0"), 4);
    });
}

fn register_model_replica_with_req_id(
    client: &RpcClient,
    cfg: &ServiceConfig,
    resource_name: &str,
    pool_prefix: &str,
    slots: usize,
    page_bytes: usize,
    tp_size: u32,
    replica_participants: Vec<u32>,
) -> (NativeKvConfig, u64) {
    let owner = client.owner().unwrap();
    let total_heads = 2usize;
    let heads_per_rank = total_heads / tp_size as usize;
    let canonical_slices: Vec<String> = (0..total_heads).map(|idx| format!("h{idx}")).collect();
    let canonical_spec = make_layout((page_bytes / total_heads) as u64, canonical_slices);
    let canonical_layouts = BTreeMap::from([("kv".into(), canonical_spec)]);
    let family = format!("peer-tp-test-{}", page_bytes);

    let mut declarations = Vec::new();
    for rank in 0..tp_size {
        let slices: Vec<String> = ((rank as usize * heads_per_rank)
            ..((rank as usize + 1) * heads_per_rank))
            .map(|idx| format!("h{idx}"))
            .collect();
        let spec = make_layout((page_bytes / total_heads) as u64, slices);
        let comp_layouts = BTreeMap::from([("kv".into(), spec)]);
        let layout = layout_id(&family, &comp_layouts).unwrap();
        declarations.push(ModelDeclaration {
            rank,
            tp_size,
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s1".into(),
            family: family.clone(),
            layout,
            component_layouts: comp_layouts,
            canonical_component_layouts: canonical_layouts.clone(),
        });
    }
    let coverage = ModelCoverage {
        declarations: declarations.clone(),
    };
    let slot_group = format!("{pool_prefix}_grp");
    let mut pool_entries = Vec::new();
    let mut pool_names = Vec::new();
    let mut resource_entries = Vec::new();
    let rank_page_bytes = page_bytes / tp_size as usize;
    for rank in 0..tp_size {
        let pool_name = format!("{pool_prefix}_r{rank}");
        let res_name = format!("kv_{}", declarations[rank as usize].layout);
        pool_names.push(pool_name.clone());
        pool_entries.push(json!({
            "config": {
                "name": pool_name,
                "slots": slots,
                "page_bytes": rank_page_bytes,
                "storage": {"medium": "host"}
            },
            "domain": "global",
            "aligned_group": slot_group
        }));
        resource_entries.push(ResourceConfig {
            name: res_name,
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s1".into(),
            layout: declarations[rank as usize].layout.clone(),
            components: vec!["kv".into()],
            component_layouts: declarations[rank as usize].component_layouts.clone(),
            layout_coverage: Some(coverage.clone()),
        });
    }
    let _ = resource_name;
    let req_id = client.next_request_id().unwrap();
    client
        .call(json!({
            "method": "register",
            "request": {
                "owner": owner,
                "request": req_id,
                "pools": pool_entries,
                "resources": resource_entries
            }
        }))
        .unwrap();
    client
        .call(json!({
            "method": "register_aligned_group",
            "request": {
                "owner": owner,
                "request": req_id,
                "name": slot_group,
                "pools": pool_names
            }
        }))
        .unwrap();

    let replica = ModelReplicaMembership {
        participants: replica_participants,
    };
    let mut domain_regs = Vec::new();
    for rank in 0..tp_size {
        let pool_name = format!("{pool_prefix}_r{rank}");
        let comp = ModelComponent {
            component: "kv".into(),
            pool: pool_name,
            device: None,
            layout: declarations[rank as usize].component_layouts["kv"].clone(),
            slots,
            slot_group: Some(slot_group.clone()),
            resource_group: ModelResourceGroup {
                group_id: "tokens".into(),
                kind: ResourceGroupKind::TokenPages,
                same_slots: true,
            },
            page_stripe: None,
        };
        domain_regs.push(ModelRegistrationDeclaration {
            slot_domain: None,
            parallel_strategy: None,
            coverage: declarations[rank as usize].clone(),
            mm_socket: cfg.socket.to_string_lossy().into_owned(),
            mm_endpoint: cfg.endpoint.clone(),
            mm_epoch: owner.epoch,
            data_parallel_rank: None,
            replica: Some(replica.clone()),
            pipeline: None,
            components: vec![comp],
            cold_tiers: vec![],
        });
    }
    let mut kv_components = Vec::new();
    for rank in 0..tp_size {
        let pool_name = format!("{pool_prefix}_r{rank}");
        let res_name = resource_entries[rank as usize].name.clone();
        let manifest = ModelManifest {
            slot_domain: None,
            parallel_strategy: None,
            data_parallel_rank: None,
            pipeline: None,
            replica: Some(replica.clone()),
            resource: resource_entries[rank as usize].clone(),
            components: domain_regs[rank as usize].components.clone(),
            rank,
            cold_tiers: vec![],
        };
        client
            .call(json!({
                "method": "register_model",
                "owner": owner,
                "request": req_id,
                "manifest": manifest,
                "domain": domain_regs
            }))
            .unwrap();
        client
            .call(json!({
                "method": "activate_model",
                "owner": owner,
                "request": req_id,
                "pools": [pool_name.clone()]
            }))
            .unwrap();
        kv_components.push(NativeKvComponent {
            component: "kv".into(),
            pool: pool_name,
            rank: RankComponent { rank, component: 0 },
            resource: Some(res_name),
            page_stripe: None,
        });
    }
    (
        NativeKvConfig {
            content_lookahead: 0,
            resource: resource_entries[0].name.clone(),
            component: "kv".into(),
            pool: None,
            rank: None,
            components: kv_components,
            independent_groups: false,
            resource_groups: vec![],
        },
        req_id,
    )
}

#[test]
fn role_conversion_retire_registration_tears_down_active_peer_sessions_and_reclaims_pool() {
    let dir = tempfile::tempdir().unwrap();
    let endpoint = "127.0.0.1:49991";
    let cfg = base_local_config(dir.path(), endpoint, 64);
    let mut daemon = spawn_daemon(&cfg, dir.path(), &[]);
    let prefill_client = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();
    let decode_client = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();
    let prefill_owner = prefill_client.owner().unwrap();

    let (kv_p, prefill_reg_req) = register_model_replica_with_req_id(
        &prefill_client,
        &cfg,
        "prefill_res",
        "role_prefill",
        8,
        64,
        1,
        vec![0],
    );
    let (kv_d, _decode_reg_req) = register_model_replica_with_req_id(
        &decode_client,
        &cfg,
        "decode_res",
        "role_decode",
        8,
        64,
        1,
        vec![1],
    );

    // Publish two canonical pages into role_prefill_r0 (activates handoff protection window).
    let seed_req = prefill_client.next_request_id().unwrap();
    prefill_client
        .call(json!({
            "method": "transfer",
            "request": {
                "operation": "submit_allocation_groups",
                "owner": prefill_owner,
                "request": seed_req,
                "items": [{
                    "operation": 1,
                    "aligned": true,
                    "branches": [{
                        "branch": 0,
                        "resource": kv_p.resource,
                        "component": "kv",
                        "source": "role_prefill_r0",
                        "target": "role_prefill_r0",
                        "read_page_ids": [],
                        "cow_page_ids": [],
                        "scratch_pages": 2,
                    }]
                }]
            }
        }))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let poll = prefill_client
            .call(json!({
                "method": "transfer",
                "request": {"operation": "poll_request", "owner": prefill_owner, "request": seed_req}
            }))
            .unwrap();
        let state = poll["operations"][0]["status"]["state"].as_str();
        if matches!(state, Some("prepared" | "prepared_group")) {
            break;
        }
        assert!(Instant::now() < deadline, "allocation did not prepare: {poll}");
        thread::sleep(Duration::from_millis(5));
    }
    prefill_client
        .call(json!({
            "method": "transfer",
            "request": {
                "operation": "submit_native_producer",
                "owner": prefill_owner,
                "request": seed_req,
                "producer_operation": 2,
                "allocation_operation": 1,
                "ranks": [{
                    "participant": {"rank": 0, "component": 0},
                    "branch": 0,
                    "indices": [0, 1],
                }],
                "pages": [],
            }
        }))
        .unwrap();
    let mut grant = unsafe {
        omni_flow_data_flow_v2::sdk::host::attach(
            &cfg.socket,
            &omni_flow_data_flow_v2::service::protocol::HostAttach {
                host: true,
                owner: prefill_owner,
                request: seed_req,
                operation: 2,
                participant: RankComponent { rank: 0, component: 0 },
            },
            Duration::from_secs(2),
        )
    }
    .unwrap();
    unsafe {
        for view in grant.views().unwrap() {
            std::ptr::write_bytes(view.address as *mut u8, 0x33, view.bytes);
        }
        grant.close().unwrap();
    }
    prefill_client
        .call(json!({
            "method": "transfer",
            "request": {
                "operation": "seal_native_producer",
                "owner": prefill_owner,
                "request": seed_req,
                "producer_operation": 2,
                "pages": [
                    {"resource": kv_p.resource, "component": "kv", "page_id": 10},
                    {"resource": kv_p.resource, "component": "kv", "page_id": 11},
                ],
            }
        }))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let poll = prefill_client
            .call(json!({
                "method": "transfer",
                "request": {"operation": "poll_request", "owner": prefill_owner, "request": seed_req}
            }))
            .unwrap();
        let ops = poll["operations"].as_array().unwrap();
        if ops.iter().any(|op| op["operation"] == 2 && op["status"]["state"] == "native_produced") {
            break;
        }
        assert!(Instant::now() < deadline, "producer did not complete: {poll}");
        thread::sleep(Duration::from_millis(5));
    }
    prefill_client
        .call(json!({
            "method": "transfer",
            "request": {"operation": "release_request", "owner": prefill_owner, "request": seed_req}
        }))
        .unwrap();

    // Hold an active PeerSession pinning 2 slots on both role_prefill_r0 and role_decode_r0.
    let decode_domain = domain_key_from_pools(&["role_decode_r0".to_string()]);
    let peer_ref = PeerParticipant {
        role: "decode".into(),
        endpoint: endpoint.into(),
        domain_key: decode_domain,
        peer_epoch: 0,
        parameter: Some("kv".into()),
        revision: Some("v1".into()),
    };
    block_on(async {
        let req_ps = prefill_client.next_request_id().unwrap();
        let view = prefill_client
            .ensure_peer_session_async(
                req_ps,
                "sess-role-conv".into(),
                "kv".into(),
                "v1".into(),
                32,
                64,
                Some(60_000),
                kv_p.clone(),
                vec![peer_ref.clone()],
            )
            .await
            .unwrap();
        assert_eq!(view.capacity_pages, 2);
    });
    assert_eq!(pool_available(&prefill_client, "role_prefill_r0"), 4);
    assert_eq!(pool_available(&decode_client, "role_decode_r0"), 6);

    // Trigger role conversion retirement while PeerSession + published handoff pages are live.
    let started = Instant::now();
    let retired = prefill_client
        .call(json!({
            "method": "retire_registration",
            "owner": prefill_owner,
            "request": prefill_reg_req
        }))
        .unwrap();
    assert_eq!(retired["retired"], true);
    assert_eq!(retired["released_pools"], 1);
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "retire_registration must tear down active PeerSessions and handoff protections immediately"
    );
    assert_eq!(
        pool_available(&decode_client, "role_decode_r0"),
        8,
        "counterpart decode PeerSession slots must be freed by role conversion retirement"
    );
    let health = decode_client.call(json!({"method": "health"})).unwrap();
    assert_eq!(health["peer_active_sessions"], 0);

    // Immediately re-register the retired pool name under a new role geometry and confirm healthy reuse.
    let (kv_reborn, _reborn_req) = register_model_replica_with_req_id(
        &prefill_client,
        &cfg,
        "reborn_res",
        "role_prefill",
        4,
        64,
        1,
        vec![0],
    );
    assert_eq!(pool_available(&prefill_client, "role_prefill_r0"), 4);
    block_on(async {
        let req_new = prefill_client.next_request_id().unwrap();
        let view = prefill_client
            .ensure_peer_session_async(
                req_new,
                "sess-role-reborn".into(),
                "kv".into(),
                "v1".into(),
                32,
                32,
                Some(30_000),
                kv_reborn.clone(),
                vec![peer_ref],
            )
            .await
            .unwrap();
        assert_eq!(view.capacity_pages, 1);
        prefill_client
            .release_peer_session_async(
                req_new,
                "sess-role-reborn".into(),
                "kv".into(),
                "v1".into(),
                view.domain_key,
                false,
                "done".into(),
            )
            .await
            .unwrap();
    });
    let _ = kv_d;
    prefill_client.call(json!({"method": "shutdown"})).unwrap();
    let wait_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = daemon.0.try_wait().unwrap() {
            assert!(status.success(), "daemon shutdown failed: {status}");
            break;
        }
        assert!(Instant::now() < wait_deadline, "daemon failed to exit cleanly after role conversion");
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn cross_mm_peer_session_read_abrupt_drop_avoids_self_deadlock_and_shuts_down_cleanly() {
    let sdk_path = std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY").unwrap_or_else(|_| {
        "/opt/omni-flow/cu129-sglang0522/transfer-sdk/install/lib/libtransfer_engine.so".to_string()
    });
    if !Path::new(&sdk_path).exists() {
        return;
    }
    let token_env = "OMNI_FLOW_PEER_UNKNOWN_TEST_SECRET";
    let secret = "peer-session-unknown-secret-00000000000000";
    std::env::set_var(token_env, secret);
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let addr_a = reserve_ephemeral_addr();
    let addr_b = reserve_ephemeral_addr();

    let mut cfg_a = base_local_config(dir_a.path(), &addr_a, 64);
    let mut cfg_b = base_local_config(dir_b.path(), &addr_b, 64);
    cfg_a.transport = TransportConfig::Mooncake {
        library: sdk_path.clone().into(),
        host: "127.0.0.1".into(),
        port: 0,
        protocol: Protocol::Tcp,
        timeout_ms: 5000,
    };
    cfg_b.transport = TransportConfig::Mooncake {
        library: sdk_path.into(),
        host: "127.0.0.1".into(),
        port: 0,
        protocol: Protocol::Tcp,
        timeout_ms: 5000,
    };
    let remote_a = RemoteConfig {
        bind: addr_a.parse().unwrap(),
        namespace: cfg_a.namespace.clone(),
        token_env: token_env.into(),
        allowed_peers: vec!["127.0.0.1".parse().unwrap()],
        max_connections: 16,
        handshake_ms: 5000,
        staging_pool: Some("staging".into()),
        preload_max_metadata_bytes: 0,
        preload_collection_timeout_ms: 300_000,
    };
    cfg_a.remote = Some(remote_a.clone());
    cfg_b.remote = Some(RemoteConfig {
        bind: addr_b.parse().unwrap(),
        namespace: cfg_b.namespace.clone(),
        token_env: token_env.into(),
        allowed_peers: vec!["127.0.0.1".parse().unwrap()],
        max_connections: 16,
        handshake_ms: 5000,
        staging_pool: Some("staging".into()),
        preload_max_metadata_bytes: 0,
        preload_collection_timeout_ms: 300_000,
    });

    let daemon_a = spawn_daemon(&cfg_a, dir_a.path(), &[(token_env, secret)]);
    let mut daemon_b = spawn_daemon(&cfg_b, dir_b.path(), &[(token_env, secret)]);
    let client_a = RpcClient::connect(&cfg_a.socket, RpcLimits::default()).unwrap();
    let client_b = RpcClient::connect(&cfg_b.socket, RpcLimits::default()).unwrap();

    let kv_a = register_model_replica(&client_a, &cfg_a, "res_a", "pool_a", 16, 64, 1, vec![0]);
    let _kv_b = register_model_replica(&client_b, &cfg_b, "res_b", "pool_b", 16, 64, 1, vec![0]);

    let health_a = client_a.call(json!({"method": "health"})).unwrap();
    let epoch_a: u64 = health_a["epoch"].as_str().unwrap().parse().unwrap();

    block_on(async {
        let req_a = client_a.next_request_id().unwrap();
        let peer_b = PeerParticipant {
            role: "decode".into(),
            endpoint: addr_b.clone(),
            domain_key: String::new(),
            peer_epoch: 0,
            parameter: Some("kv".into()),
            revision: Some("v1".into()),
        };
        let view_a = client_a
            .ensure_peer_session_async(
                req_a,
                "sess-unknown-drop".into(),
                "kv".into(),
                "v1".into(),
                32,
                64,
                Some(60_000),
                kv_a.clone(),
                vec![peer_b],
            )
            .await
            .unwrap();
        assert_eq!(view_a.capacity_pages, 2);
        assert_eq!(pool_available(&client_a, "pool_a_r0"), 14);
        assert_eq!(pool_available(&client_b, "pool_b_r0"), 14);

        // Open a real remote PeerSessionRead export against daemon_a and abruptly drop
        // the TCP channel without sending the completion ACK byte ('D'), triggering
        // ProducerOutcome::Unknown inside serve_peer_session_read.
        let remote_client = omni_flow_data_flow_v2::service::remote::PeerSessionRemoteClient::new(&remote_a).unwrap();
        let (descriptor, channel) = remote_client
            .connect_read(
                &addr_a,
                epoch_a,
                false,
                Some(Protocol::Tcp),
                omni_flow_data_flow_v2::service::remote::PeerSessionReadSelector {
                    session_id: "sess-unknown-drop".into(),
                    parameter: "kv".into(),
                    revision: "v1".into(),
                    domain_key: view_a.domain_key.clone(),
                    epoch: 0,
                    items: vec![omni_flow_data_flow_v2::service::remote::PeerSessionReadItem {
                        component: "kv".into(),
                        rank: 0,
                        page_idx: 0,
                        page_count: 1,
                        expected_bytes: 64,
                    }],
                },
            )
            .await
            .unwrap();
        assert_eq!(descriptor.spans.len(), 1);
        drop(channel);
    });

    // Without self-deadlock, daemon_a must immediately tear down sess-unknown-drop,
    // quarantine the unconfirmed exported slot (15 of 16 free on pool_a_r0), and
    // notify daemon_b to release all 16 slots on pool_b_r0.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let ha = client_a.call(json!({"method": "health"})).unwrap();
        let hb = client_b.call(json!({"method": "health"})).unwrap();
        let avail_a = pool_available(&client_a, "pool_a_r0");
        let avail_b = pool_available(&client_b, "pool_b_r0");
        if ha["peer_active_sessions"] == 0 && hb["peer_active_sessions"] == 0 && avail_b == 16 && avail_a == 15 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "Unknown read drop deadlocked or leaked peer slots: ha={ha} hb={hb} avail_a={avail_a} avail_b={avail_b}"
        );
        thread::sleep(Duration::from_millis(20));
    }

    // daemon_a must NOT hang on shutdown; because one exported slot is genuinely
    // quarantined after Unknown completion, graceful shutdown must return Busy
    // immediately rather than blocking on outgoing IO drain or unmapping live MR.
    let shutdown_a = client_a.call(json!({"method": "shutdown"})).unwrap_err();
    assert!(
        matches!(&shutdown_a, omni_flow_data_flow_v2::DataFlowError::Busy(msg) if msg.contains("quarantined")),
        "expected fast Busy refusal for quarantined allocation on daemon_a, got: {shutdown_a:?}"
    );
    // daemon_b has zero quarantined slots and must shut down cleanly.
    client_b.call(json!({"method": "shutdown"})).unwrap();
    let shutdown_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = daemon_b.0.try_wait().unwrap() {
            assert!(status.success(), "daemon_b shutdown failed: {status}");
            break;
        }
        assert!(Instant::now() < shutdown_deadline, "daemon_b hung on shutdown after peer Unknown read");
        thread::sleep(Duration::from_millis(10));
    }
    let _ = daemon_a;
}

#[test]
fn peer_session_incarnation_guards_stale_release_and_recreation() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "peer-incarnation-node", 64);
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);

    let client_a = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();
    let client_b = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();
    let kv_a = register_model_replica(&client_a, &cfg, "kv_a", "pool_a", 16, 64, 1, vec![0]);
    let kv_b = register_model_replica(&client_b, &cfg, "kv_b", "pool_b", 16, 64, 1, vec![1]);
    let peer_b = PeerParticipant {
        role: "decode".into(),
        endpoint: cfg.endpoint.clone(),
        domain_key: domain_key_from_pools(&["pool_b_r0".into()]),
        peer_epoch: 0,
        parameter: Some("kv".into()),
        revision: Some("v1".into()),
    };

    block_on(async {
        let req_a = client_a.next_request_id().unwrap();
        let req_b = client_b.next_request_id().unwrap();
        let view_a1 = client_a
            .ensure_peer_session_async(
                req_a,
                "sess-inc".into(),
                "kv".into(),
                "v1".into(),
                32,
                64,
                Some(60_000),
                kv_a.clone(),
                vec![peer_b.clone()],
            )
            .await
            .unwrap();
        let view_b1 = client_b
            .acquire_peer_session_async(
                req_b,
                "sess-inc".into(),
                "kv".into(),
                "v1".into(),
                32,
                0,
                0,
                Some(5000),
                Some(60_000),
                kv_b.clone(),
                vec![],
            )
            .await
            .unwrap();
        assert!(view_b1.incarnation > 0);

        // Evict incarnation 1 on A (fans out to B), then recreate incarnation 2 on A+B.
        let released = client_a
            .release_peer_session_incarnation_async(
                req_a,
                "sess-inc".into(),
                "kv".into(),
                "v1".into(),
                view_a1.domain_key.clone(),
                false,
                "evict".into(),
                Some(view_a1.incarnation),
            )
            .await
            .unwrap();
        assert_eq!(released, 1);

        let view_a2 = client_a
            .ensure_peer_session_async(
                req_a,
                "sess-inc".into(),
                "kv".into(),
                "v1".into(),
                32,
                64,
                Some(60_000),
                kv_a.clone(),
                vec![peer_b.clone()],
            )
            .await
            .unwrap();
        assert_ne!(view_a2.incarnation, view_a1.incarnation);

        let sync_meta = PeerSessionMeta {
            kv_len: 32,
            delta_offset: 0,
            token_delta: vec![101, 102],
            hash_delta: vec![201, 202],
            ..PeerSessionMeta::default()
        };
        let receipt = client_a
            .sync_peer_range_async(
                req_a,
                "sess-inc".into(),
                "kv".into(),
                "v1".into(),
                view_a2.domain_key.clone(),
                0,
                32,
                0,
                PeerSyncMode::Wait,
                sync_meta,
            )
            .await
            .unwrap();

        // A stale idle sweep on B carrying dead incarnation 1 must NOT tear down live incarnation 2.
        let stale_rel = client_b
            .release_peer_session_incarnation_async(
                req_b,
                "sess-inc".into(),
                "kv".into(),
                "v1".into(),
                view_b1.domain_key.clone(),
                false,
                "stale_sweep".into(),
                Some(view_b1.incarnation),
            )
            .await
            .unwrap();
        assert_eq!(stale_rel, 0);

        // Acquiring on B with stale known_epoch=999 and stale known_incarnation=inc1 must
        // detect incarnation 2 and preserve full token_delta/hash_delta rather than stripping them.
        let view_b2 = client_b
            .acquire_peer_session_with_known_state_async(
                req_b,
                "sess-inc".into(),
                "kv".into(),
                "v1".into(),
                32,
                receipt.epoch,
                Some(999),
                Some(view_b1.incarnation),
                0,
                Some(5000),
                Some(60_000),
                kv_b.clone(),
                vec![],
                None,
                None,
            )
            .await
            .unwrap();
        assert_ne!(view_b2.incarnation, view_b1.incarnation);
        assert_eq!(view_b2.meta.token_delta, vec![101, 102]);
        assert_eq!(view_b2.meta.hash_delta, vec![201, 202]);

        // After releasing incarnation 2, acquiring with known_incarnation=Some(...) and min_epoch=0
        // must return Stale instead of silently creating a brand-new record behind a stale owner.
        let rel2 = client_a
            .release_peer_session_incarnation_async(
                req_a,
                "sess-inc".into(),
                "kv".into(),
                "v1".into(),
                view_a2.domain_key.clone(),
                false,
                "done".into(),
                Some(view_a2.incarnation),
            )
            .await
            .unwrap();
        assert_eq!(rel2, 1);
        let err = client_b
            .acquire_peer_session_with_known_state_async(
                req_b,
                "sess-inc".into(),
                "kv".into(),
                "v1".into(),
                32,
                0,
                Some(receipt.epoch),
                Some(view_b2.incarnation),
                0,
                Some(5000),
                Some(60_000),
                kv_b.clone(),
                vec![],
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, omni_flow_data_flow_v2::DataFlowError::Stale(_)),
            "expected Stale for evicted known_incarnation, got {err:?}"
        );
    });
}

#[test]
fn peer_session_async_then_zero_page_wait_preserves_epoch_order() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = base_local_config(dir.path(), "peer-order-node", 64);
    let _daemon = spawn_daemon(&cfg, dir.path(), &[]);

    let client_a = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();
    let client_b = RpcClient::connect(&cfg.socket, RpcLimits::default()).unwrap();
    let kv_a = register_model_replica(&client_a, &cfg, "kv_a", "pool_a", 16, 64, 1, vec![0]);
    let kv_b = register_model_replica(&client_b, &cfg, "kv_b", "pool_b", 16, 64, 1, vec![1]);
    let peer_b = PeerParticipant {
        role: "decode".into(),
        endpoint: cfg.endpoint.clone(),
        domain_key: domain_key_from_pools(&["pool_b_r0".into()]),
        peer_epoch: 0,
        parameter: Some("kv".into()),
        revision: Some("v1".into()),
    };

    block_on(async {
        let req_a = client_a.next_request_id().unwrap();
        let req_b = client_b.next_request_id().unwrap();
        let view_a = client_a
            .ensure_peer_session_async(
                req_a,
                "sess-order".into(),
                "kv".into(),
                "v1".into(),
                32,
                64,
                Some(60_000),
                kv_a.clone(),
                vec![peer_b.clone()],
            )
            .await
            .unwrap();

        let payload_p0 = vec![0xAAu8; 64];
        write_pool_slot(&client_a, &cfg.socket, "pool_a_r0", view_a.slots[0], &payload_p0);

        // Epoch 1: Async copy of page 0.
        let r1 = client_a
            .sync_peer_range_async(
                req_a,
                "sess-order".into(),
                "kv".into(),
                "v1".into(),
                view_a.domain_key.clone(),
                0,
                32,
                0,
                PeerSyncMode::Async,
                PeerSessionMeta {
                    kv_len: 32,
                    delta_offset: 0,
                    token_delta: vec![1, 2],
                    hash_delta: vec![11, 12],
                    ..PeerSessionMeta::default()
                },
            )
            .await
            .unwrap();
        // Epoch 2: Immediately follow with zero-page Wait commit (token_len=0).
        // Zero-page epoch 2 must NOT overtake Async epoch 1 and skip transferring page 0.
        let r2 = client_a
            .sync_peer_range_async(
                req_a,
                "sess-order".into(),
                "kv".into(),
                "v1".into(),
                view_a.domain_key.clone(),
                32,
                0,
                0,
                PeerSyncMode::Wait,
                PeerSessionMeta {
                    kv_len: 32,
                    ..PeerSessionMeta::default()
                },
            )
            .await
            .unwrap();
        assert!(r2.epoch > r1.epoch);

        let view_b = client_b
            .acquire_peer_session_async(
                req_b,
                "sess-order".into(),
                "kv".into(),
                "v1".into(),
                32,
                r2.epoch,
                0,
                Some(5000),
                Some(60_000),
                kv_b.clone(),
                vec![],
            )
            .await
            .unwrap();
        let got_p0 = read_pool_slot(&client_b, &cfg.socket, "pool_b_r0", view_b.slots[0], 64);
        assert_eq!(got_p0, payload_p0, "zero-page Wait overtook Async epoch and skipped dirty page 0");
    });
}

#[test]
fn cross_mm_replicated_tp2_dedup_fanout_and_compact_slot_views() {
    let sdk_path = std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY")
        .ok()
        .filter(|path| Path::new(path).exists())
        .or_else(|| {
            let fallback = "/opt/omni-flow/cu129-sglang0522/transfer-sdk/install/lib/libtransfer_engine.so";
            Path::new(fallback).exists().then(|| fallback.to_owned())
        });
    let Some(sdk_path) = sdk_path else {
        return;
    };
    let token_env = "OMNI_FLOW_PEER_DEDUP_SECRET";
    let secret = "peer-session-dedup-secret-00000000000000000";
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let addr_a = reserve_ephemeral_addr();
    let addr_b = reserve_ephemeral_addr();

    let mut cfg_a = base_local_config(dir_a.path(), &addr_a, 64);
    let mut cfg_b = base_local_config(dir_b.path(), &addr_b, 64);
    cfg_a.transport = TransportConfig::Mooncake {
        library: sdk_path.clone().into(),
        host: "127.0.0.1".into(),
        port: 0,
        protocol: Protocol::Tcp,
        timeout_ms: 5000,
    };
    cfg_b.transport = TransportConfig::Mooncake {
        library: sdk_path.into(),
        host: "127.0.0.1".into(),
        port: 0,
        protocol: Protocol::Tcp,
        timeout_ms: 5000,
    };
    for (cfg, addr) in [(&mut cfg_a, &addr_a), (&mut cfg_b, &addr_b)] {
        cfg.remote = Some(RemoteConfig {
            bind: addr.parse().unwrap(),
            namespace: cfg.namespace.clone(),
            token_env: token_env.into(),
            allowed_peers: vec!["127.0.0.1".parse().unwrap()],
            max_connections: 16,
            handshake_ms: 5000,
            staging_pool: Some("staging".into()),
            preload_max_metadata_bytes: 0,
            preload_collection_timeout_ms: 300_000,
        });
    }

    let _daemon_a = spawn_daemon(&cfg_a, dir_a.path(), &[(token_env, secret)]);
    let _daemon_b = spawn_daemon(&cfg_b, dir_b.path(), &[(token_env, secret)]);
    let client_a = RpcClient::connect(&cfg_a.socket, RpcLimits::default()).unwrap();
    let client_b = RpcClient::connect(&cfg_b.socket, RpcLimits::default()).unwrap();

    // Replicated layout across TP=2 (both ranks hold identical canonical layout, like MLA KV).
    let register_replicated = |client: &RpcClient, cfg: &ServiceConfig, pool_prefix: &str| -> NativeKvConfig {
        let owner = client.owner().unwrap();
        let spec = make_layout(64, vec!["mla_kv".into()]);
        let canonical_layouts = BTreeMap::from([("kv".into(), spec.clone())]);
        let family = "peer-mla-replicated-64".to_owned();
        let layout = layout_id(&family, &canonical_layouts).unwrap();
        let mut declarations = Vec::new();
        for rank in 0..2u32 {
            declarations.push(ModelDeclaration {
                rank,
                tp_size: 2,
                parameter: "kv".into(),
                revision: "v1".into(),
                schema: "s1".into(),
                family: family.clone(),
                layout: layout.clone(),
                component_layouts: canonical_layouts.clone(),
                canonical_component_layouts: canonical_layouts.clone(),
            });
        }
        let coverage = ModelCoverage { declarations: declarations.clone() };
        let slot_group = format!("{pool_prefix}_grp");
        let mut pool_entries = Vec::new();
        let mut pool_names = Vec::new();
        let shared_res = ResourceConfig {
            name: format!("kv_{pool_prefix}"),
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s1".into(),
            layout: layout.clone(),
            components: vec!["kv".into()],
            component_layouts: canonical_layouts.clone(),
            layout_coverage: Some(coverage.clone()),
        };
        let resource_entries = vec![shared_res.clone()];
        for rank in 0..2u32 {
            let pool_name = format!("{pool_prefix}_r{rank}");
            pool_names.push(pool_name.clone());
            pool_entries.push(json!({
                "config": {"name": pool_name, "slots": 16, "page_bytes": 64, "storage": {"medium": "host"}},
                "domain": "global",
                "aligned_group": slot_group
            }));
        }
        let req_id = client.next_request_id().unwrap();
        client.call(json!({"method":"register","request":{"owner":owner,"request":req_id,"pools":pool_entries,"resources":resource_entries}})).unwrap();
        client.call(json!({"method":"register_aligned_group","request":{"owner":owner,"request":req_id,"name":slot_group,"pools":pool_names}})).unwrap();
        let replica = ModelReplicaMembership { participants: vec![0, 1] };
        let mut domain_regs = Vec::new();
        for rank in 0..2u32 {
            let pool_name = format!("{pool_prefix}_r{rank}");
            domain_regs.push(ModelRegistrationDeclaration {
                slot_domain: None,
                parallel_strategy: None,
                coverage: declarations[rank as usize].clone(),
                mm_socket: cfg.socket.to_string_lossy().into_owned(),
                mm_endpoint: cfg.endpoint.clone(),
                mm_epoch: owner.epoch,
                data_parallel_rank: None,
                replica: Some(replica.clone()),
                pipeline: None,
                components: vec![ModelComponent {
                    component: "kv".into(),
                    pool: pool_name,
                    device: None,
                    layout: spec.clone(),
                    slots: 16,
                    slot_group: Some(slot_group.clone()),
                    resource_group: ModelResourceGroup { group_id: "tokens".into(), kind: ResourceGroupKind::TokenPages, same_slots: true },
                    page_stripe: None,
                }],
                cold_tiers: vec![],
            });
        }
        let mut kv_components = Vec::new();
        for rank in 0..2u32 {
            let pool_name = format!("{pool_prefix}_r{rank}");
            let res_name = shared_res.name.clone();
            let manifest = ModelManifest {
                slot_domain: None,
                parallel_strategy: None,
                data_parallel_rank: None,
                pipeline: None,
                replica: Some(replica.clone()),
                resource: shared_res.clone(),
                components: domain_regs[rank as usize].components.clone(),
                rank,
                cold_tiers: vec![],
            };
            client.call(json!({"method":"register_model","owner":owner,"request":req_id,"manifest":manifest,"domain":domain_regs})).unwrap();
            client.call(json!({"method":"activate_model","owner":owner,"request":req_id,"pools":[pool_name.clone()]})).unwrap();
            kv_components.push(NativeKvComponent {
                resource: Some(res_name),
                component: "kv".into(),
                pool: pool_name,
                rank: RankComponent { rank, component: 0 },
                page_stripe: None,
            });
        }
        NativeKvConfig {
            content_lookahead: 0,
            resource: resource_entries[0].name.clone(),
            component: "kv".into(),
            pool: None,
            rank: None,
            components: kv_components,
            independent_groups: false,
            resource_groups: vec![],
        }
    };
    let kv_a = register_replicated(&client_a, &cfg_a, "pool_a");
    let kv_b = register_replicated(&client_b, &cfg_b, "pool_b");
    let peer_b = PeerParticipant {
        role: "decode".into(),
        endpoint: cfg_b.endpoint.clone(),
        domain_key: domain_key_from_pools(&["pool_b_r0".into(), "pool_b_r1".into()]),
        peer_epoch: 0,
        parameter: Some("kv".into()),
        revision: Some("v1".into()),
    };

    block_on(async {
        let req_a = client_a.next_request_id().unwrap();
        let req_b = client_b.next_request_id().unwrap();
        let op_a = client_a.next_operation_id(req_a).unwrap();
        let view_a = client_a
            .ensure_peer_session_compact_with_allocation_and_wait_async(
                req_a,
                "sess-mla-dedup".into(),
                "kv".into(),
                "v1".into(),
                32,
                64,
                Some(60_000),
                kv_a.clone(),
                vec![peer_b.clone()],
                Some(op_a),
                Some(0),
                None,
            )
            .await
            .unwrap();
        assert!(view_a.rank_slots.is_empty());
        assert!(view_a.pool_slots.is_empty());
        assert!(view_a.components.is_empty());
        assert_eq!(view_a.slots.len(), 2);
        assert!(view_a.allocation_receipt.is_some());

        let full_a = client_a
            .ensure_peer_session_async(
                req_a,
                "sess-mla-dedup".into(),
                "kv".into(),
                "v1".into(),
                32,
                64,
                Some(60_000),
                kv_a.clone(),
                vec![peer_b.clone()],
            )
            .await
            .unwrap();
        let payload_0: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(3).wrapping_add(5)).collect();
        let payload_1: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(7).wrapping_add(11)).collect();
        for pool_name in ["pool_a_r0", "pool_a_r1"] {
            write_pool_slot(&client_a, &cfg_a.socket, pool_name, full_a.pool_slots[pool_name][0], &payload_0);
            write_pool_slot(&client_a, &cfg_a.socket, pool_name, full_a.pool_slots[pool_name][1], &payload_1);
        }

        let sync_reply = client_a
            .sync_peer_range_async(
                req_a,
                "sess-mla-dedup".into(),
                "kv".into(),
                "v1".into(),
                view_a.domain_key.clone(),
                0,
                64,
                0,
                PeerSyncMode::Wait,
                PeerSessionMeta {
                    kv_len: 64,
                    delta_offset: 0,
                    token_delta: vec![10, 20],
                    hash_delta: vec![100, 200],
                    ..PeerSessionMeta::default()
                },
            )
            .await
            .unwrap();

        let op_b = client_b.next_operation_id(req_b).unwrap();
        let compact_b = client_b
            .acquire_peer_session_compact_with_known_state_and_wait_async(
                req_b,
                "sess-mla-dedup".into(),
                "kv".into(),
                "v1".into(),
                32,
                sync_reply.epoch,
                None,
                None,
                0,
                Some(5000),
                Some(60_000),
                kv_b.clone(),
                vec![],
                Some(op_b),
                Some(0),
                None,
            )
            .await
            .unwrap();
        assert!(compact_b.rank_slots.is_empty());
        assert!(compact_b.pool_slots.is_empty());
        assert!(compact_b.components.is_empty());
        assert_eq!(compact_b.allocation_operation, Some(op_b));
        assert!(compact_b.allocation_receipt.is_some());

        let full_b = client_b
            .acquire_peer_session_async(
                req_b,
                "sess-mla-dedup".into(),
                "kv".into(),
                "v1".into(),
                32,
                sync_reply.epoch,
                0,
                Some(5000),
                Some(60_000),
                kv_b.clone(),
                vec![],
            )
            .await
            .unwrap();
        for pool_name in ["pool_b_r0", "pool_b_r1"] {
            assert_eq!(
                read_pool_slot(&client_b, &cfg_b.socket, pool_name, full_b.pool_slots[pool_name][0], 64),
                payload_0,
                "replicated rank {pool_name} page 0 mismatch after dedup fanout"
            );
            assert_eq!(
                read_pool_slot(&client_b, &cfg_b.socket, pool_name, full_b.pool_slots[pool_name][1], 64),
                payload_1,
                "replicated rank {pool_name} page 1 mismatch after dedup fanout"
            );
        }
    });
}

#[test]
fn cross_mm_dcp_cyclic_token_shards_never_cross_dedup_across_peers() {
    let sdk_path = std::env::var("OMNI_FLOW_V2_TRANSFER_LIBRARY")
        .ok()
        .filter(|path| Path::new(path).exists())
        .or_else(|| {
            let fallback = "/opt/omni-flow/cu129-sglang0522/transfer-sdk/install/lib/libtransfer_engine.so";
            Path::new(fallback).exists().then(|| fallback.to_owned())
        });
    let Some(sdk_path) = sdk_path else {
        return;
    };
    let token_env = "OMNI_FLOW_PEER_DCP_SECRET";
    let secret = "peer-session-dcp-secret-000000000000000000";
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let addr_a = reserve_ephemeral_addr();
    let addr_b = reserve_ephemeral_addr();

    let mut cfg_a = base_local_config(dir_a.path(), &addr_a, 64);
    let mut cfg_b = base_local_config(dir_b.path(), &addr_b, 64);
    for (cfg, addr) in [(&mut cfg_a, &addr_a), (&mut cfg_b, &addr_b)] {
        cfg.transport = TransportConfig::Mooncake {
            library: sdk_path.clone().into(),
            host: "127.0.0.1".into(),
            port: 0,
            protocol: Protocol::Tcp,
            timeout_ms: 5000,
        };
        cfg.remote = Some(RemoteConfig {
            bind: addr.parse().unwrap(),
            namespace: cfg.namespace.clone(),
            token_env: token_env.into(),
            allowed_peers: vec!["127.0.0.1".parse().unwrap()],
            max_connections: 16,
            handshake_ms: 5000,
            staging_pool: Some("staging".into()),
            preload_max_metadata_bytes: 0,
            preload_collection_timeout_ms: 300_000,
        });
    }

    let _daemon_a = spawn_daemon(&cfg_a, dir_a.path(), &[(token_env, secret)]);
    let _daemon_b = spawn_daemon(&cfg_b, dir_b.path(), &[(token_env, secret)]);
    let client_a = RpcClient::connect(&cfg_a.socket, RpcLimits::default()).unwrap();
    let client_b = RpcClient::connect(&cfg_b.socket, RpcLimits::default()).unwrap();

    let register_dcp = |client: &RpcClient, cfg: &ServiceConfig, pool_prefix: &str| -> NativeKvConfig {
        let owner = client.owner().unwrap();
        let spec = make_layout(64, vec!["h0".into()]);
        let canonical_layouts = BTreeMap::from([("kv".into(), spec.clone())]);
        let family = "peer-dcp-cyclic-64".to_owned();
        let layout = layout_id(&family, &canonical_layouts).unwrap();
        let declarations: Vec<ModelDeclaration> = (0..2u32)
            .map(|rank| ModelDeclaration {
                rank,
                tp_size: 2,
                parameter: "kv".into(),
                revision: "v1".into(),
                schema: "s1".into(),
                family: family.clone(),
                layout: layout.clone(),
                component_layouts: canonical_layouts.clone(),
                canonical_component_layouts: canonical_layouts.clone(),
            })
            .collect();
        let coverage = ModelCoverage { declarations: declarations.clone() };
        let slot_group = format!("{pool_prefix}_grp");
        let shared_res = ResourceConfig {
            name: format!("kv_{pool_prefix}"),
            parameter: "kv".into(),
            revision: "v1".into(),
            schema: "s1".into(),
            layout: layout.clone(),
            components: vec!["kv".into()],
            component_layouts: canonical_layouts.clone(),
            layout_coverage: Some(coverage),
        };
        let mut pool_entries = Vec::new();
        let mut pool_names = Vec::new();
        for rank in 0..2u32 {
            let pool_name = format!("{pool_prefix}_r{rank}");
            pool_names.push(pool_name.clone());
            pool_entries.push(json!({
                "config": {"name": pool_name, "slots": 16, "page_bytes": 64, "storage": {"medium": "host"}},
                "domain": "global",
                "aligned_group": slot_group
            }));
        }
        let req_id = client.next_request_id().unwrap();
        client.call(json!({"method":"register","request":{"owner":owner,"request":req_id,"pools":pool_entries,"resources":[shared_res.clone()]}})).unwrap();
        client.call(json!({"method":"register_aligned_group","request":{"owner":owner,"request":req_id,"name":slot_group,"pools":pool_names}})).unwrap();
        let replica = ModelReplicaMembership { participants: vec![0, 1] };
        let strategy_for = |rank: u32| omni_flow_data_flow_v2::service::models::ModelParallelStrategy {
            tp_size: 2,
            tp_rank: rank,
            attn_tp_size: 1,
            attn_tp_rank: 0,
            attn_cp_size: 2,
            attn_cp_rank: rank,
            attn_dcp_size: 2,
            attn_dcp_rank: rank,
            pp_size: 1,
            pp_rank: 0,
            dp_size: 1,
            dp_rank: 0,
            component_domains: BTreeMap::from([(
                "full_attention".into(),
                omni_flow_data_flow_v2::service::models::ComponentParallelDomain {
                    pp_stage: 0,
                    pp_size: 1,
                    head_tp_rank: 0,
                    head_tp_size: 1,
                    token_shard: omni_flow_data_flow_v2::service::models::ComponentTokenShard::Cyclic {
                        stride: 2,
                        first: rank,
                        interleave_size: 1,
                    },
                    publish_owner: true,
                },
            )]),
        };
        let mut domain_regs = Vec::new();
        for rank in 0..2u32 {
            let pool_name = format!("{pool_prefix}_r{rank}");
            domain_regs.push(ModelRegistrationDeclaration {
                slot_domain: None,
                parallel_strategy: Some(strategy_for(rank)),
                coverage: declarations[rank as usize].clone(),
                mm_socket: cfg.socket.to_string_lossy().into_owned(),
                mm_endpoint: cfg.endpoint.clone(),
                mm_epoch: owner.epoch,
                data_parallel_rank: None,
                replica: Some(replica.clone()),
                pipeline: None,
                components: vec![ModelComponent {
                    component: "kv".into(),
                    pool: pool_name,
                    device: None,
                    layout: spec.clone(),
                    slots: 16,
                    slot_group: Some(slot_group.clone()),
                    resource_group: ModelResourceGroup { group_id: "tokens".into(), kind: ResourceGroupKind::TokenPages, same_slots: true },
                    page_stripe: None,
                }],
                cold_tiers: vec![],
            });
        }
        let mut kv_components = Vec::new();
        for rank in 0..2u32 {
            let pool_name = format!("{pool_prefix}_r{rank}");
            let manifest = ModelManifest {
                slot_domain: None,
                parallel_strategy: Some(strategy_for(rank)),
                data_parallel_rank: None,
                pipeline: None,
                replica: Some(replica.clone()),
                resource: shared_res.clone(),
                components: domain_regs[rank as usize].components.clone(),
                rank,
                cold_tiers: vec![],
            };
            client.call(json!({"method":"register_model","owner":owner,"request":req_id,"manifest":manifest,"domain":domain_regs})).unwrap();
            client.call(json!({"method":"activate_model","owner":owner,"request":req_id,"pools":[pool_name.clone()]})).unwrap();
            kv_components.push(NativeKvComponent {
                resource: Some(shared_res.name.clone()),
                component: "kv".into(),
                pool: pool_name,
                rank: RankComponent { rank, component: 0 },
                page_stripe: None,
            });
        }
        NativeKvConfig {
            content_lookahead: 0,
            resource: shared_res.name,
            component: "kv".into(),
            pool: None,
            rank: None,
            components: kv_components,
            independent_groups: false,
            resource_groups: vec![],
        }
    };
    let kv_a = register_dcp(&client_a, &cfg_a, "dcp_a");
    let kv_b = register_dcp(&client_b, &cfg_b, "dcp_b");
    let peer_b = PeerParticipant {
        role: "decode".into(),
        endpoint: cfg_b.endpoint.clone(),
        domain_key: domain_key_from_pools(&["dcp_b_r0".into(), "dcp_b_r1".into()]),
        peer_epoch: 0,
        parameter: Some("kv".into()),
        revision: Some("v1".into()),
    };

    block_on(async {
        let req_a = client_a.next_request_id().unwrap();
        let req_b = client_b.next_request_id().unwrap();
        let full_a = client_a
            .ensure_peer_session_async(
                req_a,
                "sess-dcp-isolated".into(),
                "kv".into(),
                "v1".into(),
                32,
                64,
                Some(60_000),
                kv_a.clone(),
                vec![peer_b.clone()],
            )
            .await
            .unwrap();
        let rank0_p0: Vec<u8> = (0u8..64).map(|i| i.wrapping_add(10)).collect();
        let rank0_p1: Vec<u8> = (0u8..64).map(|i| i.wrapping_add(20)).collect();
        let rank1_p0: Vec<u8> = (0u8..64).map(|i| i.wrapping_add(110)).collect();
        let rank1_p1: Vec<u8> = (0u8..64).map(|i| i.wrapping_add(120)).collect();
        write_pool_slot(&client_a, &cfg_a.socket, "dcp_a_r0", full_a.pool_slots["dcp_a_r0"][0], &rank0_p0);
        write_pool_slot(&client_a, &cfg_a.socket, "dcp_a_r0", full_a.pool_slots["dcp_a_r0"][1], &rank0_p1);
        write_pool_slot(&client_a, &cfg_a.socket, "dcp_a_r1", full_a.pool_slots["dcp_a_r1"][0], &rank1_p0);
        write_pool_slot(&client_a, &cfg_a.socket, "dcp_a_r1", full_a.pool_slots["dcp_a_r1"][1], &rank1_p1);

        let sync_reply = client_a
            .sync_peer_range_async(
                req_a,
                "sess-dcp-isolated".into(),
                "kv".into(),
                "v1".into(),
                full_a.domain_key.clone(),
                0,
                64,
                0,
                PeerSyncMode::Wait,
                PeerSessionMeta { kv_len: 64, ..PeerSessionMeta::default() },
            )
            .await
            .unwrap();

        let full_b = client_b
            .acquire_peer_session_async(
                req_b,
                "sess-dcp-isolated".into(),
                "kv".into(),
                "v1".into(),
                32,
                sync_reply.epoch,
                0,
                Some(5000),
                Some(60_000),
                kv_b.clone(),
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(read_pool_slot(&client_b, &cfg_b.socket, "dcp_b_r0", full_b.pool_slots["dcp_b_r0"][0], 64), rank0_p0);
        assert_eq!(read_pool_slot(&client_b, &cfg_b.socket, "dcp_b_r0", full_b.pool_slots["dcp_b_r0"][1], 64), rank0_p1);
        assert_eq!(read_pool_slot(&client_b, &cfg_b.socket, "dcp_b_r1", full_b.pool_slots["dcp_b_r1"][0], 64), rank1_p0);
        assert_eq!(read_pool_slot(&client_b, &cfg_b.socket, "dcp_b_r1", full_b.pool_slots["dcp_b_r1"][1], 64), rank1_p1);
    });
}

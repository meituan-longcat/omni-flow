use omni_native_runtime::task::block_on;
use super::*;
#[test]
fn explicit_shared_registration_retirement_withdraws_redis_and_reclaims_budget_without_reviving_old_descriptor() {
    let redis=RedisServer::start();let dir=tempfile::tempdir().unwrap();let mut cfg=config(dir.path(),true);
    cfg.registration=Some(omni_flow_data_flow_v2::service::registry::RegistrationLimits {max_resources:2,max_pools:3,max_slots:132,max_device_bytes:0,max_file_bytes:512});
    let mut daemon=spawn(&cfg,dir.path(),&redis);ready(&mut daemon,&cfg.socket);
    let first=OwnerHandle::connect(&cfg.socket,Duration::from_secs(2)).unwrap();let second=OwnerHandle::connect(&cfg.socket,Duration::from_secs(2)).unwrap();
    let resource=json!({"name":"model","parameter":"model-kv","revision":"r","schema":"s","layout":"tp1","components":["kv"]});
    let register=|owner,slots,bytes|request(&cfg.socket,json!({"method":"register","request":{"owner":owner,"request":1,"resources":[resource],"pools":[{"config":{"name":"model-host","slots":slots,"page_bytes":bytes,"storage":{"medium":"host"}},"domain":"global"}]}})).unwrap();
    assert_eq!(register(first.token(),2,8)["status"],"ok");assert_eq!(register(second.token(),2,8)["status"],"ok");
    let init=|bytes:Vec<u8>|request(&cfg.socket,json!({"method":"initialize","resource":"model","component":"kv","page_id":1,"pool":"model-host","bytes":bytes})).unwrap();
    assert_eq!(init(vec![7;8])["status"],"ok");
    let page=PageIdentity {parameter:"model-kv".into(),revision:"r".into(),schema:"s".into(),component:"kv".into(),page_id:1};
    let metadata=RedisMetadata::new(&redis.url,&cfg.namespace,1,Duration::from_secs(1)).unwrap();
    let query=||block_on(metadata.query_ready_batch_authoritative(std::slice::from_ref(&page))).unwrap().remove(0);
    let wait_ready=|| {
        let deadline=Instant::now()+Duration::from_secs(4);
        loop {
            let mut rows=query();
            if !rows.is_empty() {return rows.remove(0);}
            assert!(Instant::now()<deadline,"directory sync did not flush initialized replica to Redis");
            thread::sleep(Duration::from_millis(5));
        }
    };
    let old=wait_ready();
    let retire=|owner|request(&cfg.socket,json!({"method":"retire_registration","owner":owner,"request":1})).unwrap();
    let pressure=|| {
        let reply=request(&cfg.socket,json!({"method":"admission_pressure","recovery_ns":60_000_000_000u64,"pools":["model-host"]})).unwrap();
        assert_eq!(reply["status"],"ok","retirement is not a capacity error: {reply}");
        assert_eq!(reply["data"]["blocked"],json!([]));
    };
    pressure();
    assert_eq!(retire(first.token())["data"]["released_pools"],0);
    assert_eq!(query(),vec![old.clone()]);
    // Active local readers on the physical pool must prevent retirement.
    // A rejected retire retains the physical provider; only confirmed release
    // of the reader permits retry.
    assert_eq!(request(&cfg.socket,json!({"method":"transfer","request":{"operation":"submit_prefix_match",
        "owner":second.token(),"request":2,"operation_id":1,
        "components":[{"resource":"model","component":"kv","pool":"model-host"}],"page_ids":[1]}})).unwrap()["status"],"ok");
    let deadline=Instant::now()+Duration::from_secs(4);
    loop {
        let poll=request(&cfg.socket,json!({"method":"transfer","request":{"operation":"poll_request","owner":second.token(),"request":2}})).unwrap();
        if poll["data"]["operations"][0]["status"]["state"]=="prefix_matched" {break;}
        assert!(Instant::now()<deadline,"{poll}");thread::sleep(Duration::from_millis(2));
    }
    let blocked=retire(second.token());assert_ne!(blocked["status"],"ok","{blocked}");
    assert_eq!(query(),vec![old.clone()]);
    pressure(); // retiring, with a real reader still holding the provider
    assert_eq!(request(&cfg.socket,json!({"method":"transfer","request":{"operation":"release_request","owner":second.token(),"request":2}})).unwrap()["data"]["released"],true);
    let result=retire(second.token());assert_eq!(result["status"],"ok","{result}");assert_eq!(result["data"]["released_pools"],1);
    assert!(query().is_empty());assert_eq!(retire(second.token())["data"]["retired"],true);
    pressure(); // a pool-name snapshot can outlive its physical registration
    // The exact same name can now use a different geometry within reclaimed
    // physical/registration budgets, but never the retired wire generation.
    let third=OwnerHandle::connect(&cfg.socket,Duration::from_secs(2)).unwrap();assert_eq!(register(third.token(),4,16)["status"],"ok");
    assert_eq!(init(vec![9;16])["status"],"ok");let new=wait_ready();
    assert!(new.generation.parse::<u64>().unwrap()>old.generation.parse::<u64>().unwrap());
    assert_ne!(new.generation,old.generation);
    assert_eq!(retire(second.token())["data"]["released_pools"],0,"old retire receipt must not remove the new incarnation");
    assert_eq!(query(),vec![new]);
    assert_eq!(retire(third.token())["status"],"ok");
    request(&cfg.socket,json!({"method":"shutdown"})).unwrap();assert!(exit_status(&mut daemon).success());
}

#[test]
fn reconcile_model_registrations_reuses_strict_match_retires_incompatible_orphan_and_withdraws_redis() {
    use omni_flow_data_flow_v2::{
        core::layout::{Codec, DType, LayoutSpec, TensorSchema},
        service::{config::{PoolConfig, PoolStorage, ResourceConfig}, models::*, registry::{PoolDomain, PoolOwnership, RegisteredPool}},
    };
    use std::collections::BTreeMap;

    let redis = RedisServer::start();
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(dir.path(), true);
    let base_pools = cfg.pools.len();
    let base_slots: usize = cfg.pools.iter().map(|p| p.slots).sum();
    cfg.registration = Some(omni_flow_data_flow_v2::service::registry::RegistrationLimits {
        max_resources: 4, max_pools: base_pools + 1, max_slots: base_slots + 8, max_device_bytes: 0, max_file_bytes: 512,
    });
    let mut daemon = spawn(&cfg, dir.path(), &redis);
    ready(&mut daemon, &cfg.socket);

    let owner1 = OwnerHandle::connect(&cfg.socket, Duration::from_secs(2)).unwrap();
    let epoch = owner1.token().epoch;
    let layout = LayoutSpec {
        version: 2,
        sub_axes: vec![vec!["kv".into()]],
        slice_axes: vec![vec!["0".into()]],
        tensor: TensorSchema {
            page_size: 4, mid_shape: vec![1], post_shape: vec![2],
            dtype: DType::U8, dummy_prefix_rows: 4, sliding_window: None,
        },
        codec: Codec::L1Block {},
    };
    let page_bytes = layout.compile(layout_limits()).unwrap().bytes() as usize;
    let mut comp_layouts = BTreeMap::new();
    comp_layouts.insert("[\"kv\"]".into(), layout.clone());
    let layout_name = layout_id("m:native-global", &comp_layouts).unwrap();
    let coverage = ModelCoverage {
        declarations: vec![ModelDeclaration {
            rank: 0, tp_size: 1, parameter: "m:kv".into(), revision: "r1".into(),
            schema: "native-paged-v2".into(), family: "m:native-global".into(),
            layout: layout_name.clone(), component_layouts: comp_layouts.clone(),
            canonical_component_layouts: comp_layouts.clone(),
        }],
    };
    let resource = ResourceConfig {
        name: "m:kv".into(), parameter: "m:kv".into(), revision: "r1".into(),
        schema: "native-paged-v2".into(), layout: layout_name,
        components: vec!["[\"kv\"]".into()], component_layouts: comp_layouts,
        layout_coverage: Some(coverage.clone()),
    };
    let reg_pool = RegisteredPool {
        ownership: PoolOwnership::Local, load_scope: None, domain: PoolDomain::Global,
        aligned_group: Some("g-kv".into()),
        config: PoolConfig {
            name: "p-kv".into(), slots: 4, page_bytes, reserved_prefix_slots: 1,
            storage: PoolStorage::Host,
        },
    };
    let reg_reply = request(&cfg.socket, json!({
        "method": "register",
        "request": {
            "owner": owner1.token(), "request": 1,
            "resources": [resource], "pools": [reg_pool],
            "capacity_groups": ["cap-kv"],
        }
    })).unwrap();
    assert_eq!(reg_reply["status"], "ok", "{reg_reply}");
    let bind_reply = request(&cfg.socket, json!({
        "method": "register_aligned_group",
        "request": {"owner": owner1.token(), "request": 1, "name": "g-kv", "pools": ["p-kv"]}
    })).unwrap();
    assert_eq!(bind_reply["status"], "ok", "{bind_reply}");

    let slot_domain = ModelSlotDomain(vec![ModelSlotMember {
        rank: 0, mm_endpoint: cfg.endpoint.clone(), mm_epoch: epoch, device: None,
    }]);
    let strategy_a = ModelParallelStrategy {
        tp_size: 1, tp_rank: 0, attn_tp_size: 1, attn_tp_rank: 0,
        attn_cp_size: 1, attn_cp_rank: 0, attn_dcp_size: 1, attn_dcp_rank: 0,
        pp_size: 1, pp_rank: 0, dp_size: 1, dp_rank: 0,
        component_domains: BTreeMap::from([
            ("full_attention".into(), ComponentParallelDomain {
                pp_stage: 0, pp_size: 1, head_tp_rank: 0, head_tp_size: 1,
                token_shard: ComponentTokenShard::Full, publish_owner: true,
            }),
            ("linear_state".into(), ComponentParallelDomain {
                pp_stage: 0, pp_size: 1, head_tp_rank: 0, head_tp_size: 1,
                token_shard: ComponentTokenShard::Full, publish_owner: true,
            }),
        ]),
    };
    let component = ModelComponent {
        component: "[\"kv\"]".into(), pool: "p-kv".into(), device: None,
        layout: layout.clone(), slots: 4, slot_group: Some("g-kv".into()),
        resource_group: ModelResourceGroup { group_id: "full".into(), kind: ResourceGroupKind::TokenPages, same_slots: true },
        page_stripe: None,
    };
    let manifest = ModelManifest {
        slot_domain: Some(slot_domain.clone()), parallel_strategy: Some(strategy_a.clone()),
        data_parallel_rank: None, pipeline: None, replica: None,
        resource: resource.clone(), components: vec![component.clone()], rank: 0, cold_tiers: vec![],
    };
    let decl = ModelRegistrationDeclaration {
        coverage: coverage.declarations[0].clone(), slot_domain: Some(slot_domain.clone()),
        parallel_strategy: Some(strategy_a.clone()), mm_socket: cfg.socket.to_string_lossy().into(),
        mm_endpoint: cfg.endpoint.clone(), mm_epoch: epoch, data_parallel_rank: None,
        pipeline: None, replica: None, components: vec![component], cold_tiers: vec![],
    };
    let rm = request(&cfg.socket, json!({
        "method": "register_model", "owner": owner1.token(), "request": 1,
        "manifest": manifest, "domain": [decl],
    })).unwrap();
    assert_eq!(rm["status"], "ok", "{rm}");
    let act = request(&cfg.socket, json!({
        "method": "activate_model", "owner": owner1.token(), "request": 1, "pools": ["p-kv"],
    })).unwrap();
    assert_eq!(act["status"], "ok", "{act}");

    let mut strategy_b = strategy_a.clone();
    strategy_b.component_domains.get_mut("linear_state").unwrap().head_tp_size = 2;
    let spec_a = ModelReconcileSpec {
        parameter: "m:kv".into(), revision: "r1".into(), devices: vec![], include_host: true,
        slot_domain: Some(slot_domain.clone()), data_parallel_rank: None, pipeline: None, replica: None,
        parallel_strategy: Some(strategy_a), tp_size: 1, page_size: 4, rank: 0, retire_other_parameters: false,
        max_token_slots: Some(3), expected_token_slots: Some(3), has_state_slots: Some(false), expected_state_slots: None,
    };
    let spec_b = ModelReconcileSpec {
        parameter: "m:kv".into(), revision: "r1".into(), devices: vec![], include_host: true,
        slot_domain: Some(slot_domain), data_parallel_rank: None, pipeline: None, replica: None,
        parallel_strategy: Some(strategy_b), tp_size: 1, page_size: 4, rank: 0, retire_other_parameters: false,
        max_token_slots: None, expected_token_slots: None, has_state_slots: None, expected_state_slots: None,
    };

    // 1. Live owner + different strategy -> preserved (co-located PD).
    let r_live = request(&cfg.socket, json!({"method": "reconcile_model_registrations", "spec": spec_b})).unwrap();
    assert_eq!(r_live["status"], "ok", "{r_live}");
    assert_eq!(r_live["data"]["retired_pools"], 0);
    assert_eq!(r_live["data"]["active_incompatible_pools"], json!(["p-kv"]));

    // 2. Old role exits / crashes (owner disconnect): exact same strategy keeps KV pool!
    drop(owner1);
    let wait_eof = Instant::now() + Duration::from_secs(3);
    loop {
        let r_same = request(&cfg.socket, json!({"method": "reconcile_model_registrations", "spec": spec_a})).unwrap();
        assert_eq!(r_same["status"], "ok", "{r_same}");
        assert_eq!(r_same["data"]["retired_pools"], 0);
        assert_eq!(r_same["data"]["kept_compatible"], 1);
        // Probe with incompatible spec only once owner EOF is processed by daemon.
        if Instant::now() >= wait_eof { break; }
        let r_diff = request(&cfg.socket, json!({"method": "reconcile_model_registrations", "spec": spec_b})).unwrap();
        if r_diff["status"] == "ok" && r_diff["data"]["retired_pools"] == 1 {
            // Verify incompatible orphaned pool was retired and tight pool/slot budget reclaimed!
            let desc = request(&cfg.socket, json!({"method": "describe_model_registrations", "parameter": "m:kv", "revision": "r1"})).unwrap();
            assert_eq!(desc["data"]["models"], json!([]));
            let owner3 = OwnerHandle::connect(&cfg.socket, Duration::from_secs(2)).unwrap();
            let mut reg_pool_new = reg_pool.clone();
            reg_pool_new.config.slots = 8;
            reg_pool_new.config.page_bytes = page_bytes * 2;
            let reg3 = request(&cfg.socket, json!({
                "method": "register",
                "request": {
                    "owner": owner3.token(), "request": 1,
                    "resources": [], "pools": [reg_pool_new],
                    "capacity_groups": ["cap-kv"],
                }
            })).unwrap();
            assert_eq!(reg3["status"], "ok", "reclaimed budget must accept new incompatible geometry: {reg3}");
            request(&cfg.socket, json!({"method": "shutdown"})).unwrap();
            assert!(exit_status(&mut daemon).success());
            return;
        }
        thread::sleep(Duration::from_millis(10));
    }
    panic!("timed out waiting for incompatible orphaned model pool retirement after owner EOF");
}

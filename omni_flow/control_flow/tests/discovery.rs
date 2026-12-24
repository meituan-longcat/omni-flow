use indexmap::IndexMap;
use num_bigint::BigInt;
use omni_flow_control::discovery::balance::{
    BroadcastLoadBalanceStrategy, RoundRobinLoadBalanceStrategy,
};
use omni_flow_control::discovery::codec::{
    decode_element, encode_element, ListElement, ListValueType,
};
use omni_flow_control::discovery::registry::RouteRequests;
use omni_flow_control::discovery::utils::{resolve_route_key, role_replicas_hash};
use omni_flow_control::discovery::{LoadBalanceSpec, RegistryConfig, RoleMeta, ServiceRegistry};
use omni_flow_control::protocol::ids::RequestKey;
use serde_json::json;
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::str::FromStr;
use std::sync::{Arc, Barrier, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

struct RedisServer {
    process: Child,
    url: String,
    directory: std::path::PathBuf,
}
impl RedisServer {
    fn start() -> Self {
        // Serialize only port handoff/startup, not Redis operations. Releasing
        // a reservation before a parallel fixture binds allowed both fixtures
        // to choose the same port (and the same directory).
        static START: Mutex<()> = Mutex::new(());
        static DIRECTORY: AtomicU64 = AtomicU64::new(0);
        let _starting = START.lock().unwrap();
        let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = reservation.local_addr().unwrap().port();
        let binary = std::env::var("OMNI_FLOW_REDIS_SERVER").unwrap_or_else(|_| {
            if std::path::Path::new("/opt/omni-flow/redis/usr/bin/redis-server").exists() {
                "/opt/omni-flow/redis/usr/bin/redis-server".into()
            } else {
                "redis-server".into()
            }
        });
        let directory = std::env::temp_dir().join(format!(
            "omni-native-discovery-{}-{}-{port}",
            std::process::id(), DIRECTORY.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        drop(reservation);
        let mut process = Command::new(binary)
            .args([
                "--bind",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--save",
                "",
                "--appendonly",
                "no",
                "--dir",
                directory.to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        let url = format!("redis://127.0.0.1:{port}/");
        loop {
            let ready = TcpStream::connect(("127.0.0.1", port)).is_ok()
                && redis::Client::open(url.as_str())
                    .unwrap()
                    .get_connection()
                    .ok()
                    .is_some_and(|mut c| {
                        redis::cmd("PING")
                            .query::<String>(&mut c)
                            .is_ok_and(|reply| reply == "PONG")
                    });
            if ready {
                break;
            }
            assert!(
                process.try_wait().unwrap().is_none(),
                "Redis exited before becoming ready"
            );
            assert!(
                Instant::now() < until,
                "Redis did not start: {:?}",
                process.try_wait().unwrap()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        Self {
            process,
            url,
            directory,
        }
    }
    fn registry(&self, role: &str, port: i64, dp: i64) -> ServiceRegistry {
        ServiceRegistry::new(RegistryConfig::new(role, "127.0.0.1", port, dp, &self.url)).unwrap()
    }
    fn connection(&self) -> redis::Connection {
        redis::Client::open(self.url.as_str())
            .unwrap()
            .get_connection()
            .unwrap()
    }
}
impl Drop for RedisServer {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}
fn meta(ip: &str, port: i64, dp: i64, ipc: &str) -> RoleMeta {
    RoleMeta {
        deployment:None,load_policy:None,
        service_version: None,
        name: "worker".into(),
        ip: ip.into(),
        port,
        dp_size: dp,
        instance_id: format!("{ip}:{port}"),
        node_world_size: 1,
        node_rank: 0,
        status: "healthy".into(),
        ipc_path: Some(ipc.into()),
        heartbeat_ts: Some(1.0),
        boot_id: "boot".into(),
        load: None, memory_manager:None,
    }
}
fn requests(spec: LoadBalanceSpec) -> RouteRequests {
    [("worker".into(), [("run".into(), (spec, 1))].into())].into()
}

#[test]
fn round_robin_resize_cursor_and_broadcast_match_python_order() {
    let mut roles: IndexMap<_, _> = [
        ("b".into(), meta("b", 2, 2, "b0")),
        ("a".into(), meta("a", 1, 2, "a0")),
        ("off".into(), meta("c", 3, 0, "c0")),
    ]
    .into();
    let rr = RoundRobinLoadBalanceStrategy::new(&roles).unwrap();
    assert_eq!(
        rr.balance(3)
            .unwrap()
            .unwrap()
            .iter()
            .map(|slot| (&slot.0, slot.2))
            .collect::<Vec<_>>(),
        [
            (&"a".to_string(), 0),
            (&"a".to_string(), 1),
            (&"b".to_string(), 0)
        ]
    );
    roles["b"].dp_size = 1;
    roles["b"].ipc_path = Some("b1".into());
    rr.update_role(&roles).unwrap();
    assert_eq!(
        rr.balance(1).unwrap().unwrap()[0],
        ("a".into(), 1, 0, Some("a0".into()))
    );
    assert_eq!(rr.balance(0).unwrap(), Some(vec![]));
    let broadcast = BroadcastLoadBalanceStrategy::default();
    broadcast.update_role(&roles).unwrap();
    assert_eq!(
        broadcast.balance().unwrap(),
        vec![
            ("a".into(), 1, -1, Some("a0".into())),
            ("b".into(), 2, -1, Some("b1".into()))
        ]
    );
    roles.clear();
    rr.update_role(&roles).unwrap();
    assert!(rr.balance(1).unwrap().is_none());
}

#[test]
fn compact_codec_matches_python_wire_golden_including_legacy_string_behavior() {
    let cases = [
        (0, "i00"),
        (1, "i0s"),
        (-1, "i0R"),
        (127, "i{s9"),
        (-128, "i{{a"),
        (2147483647, "i{{R2~4*"),
        (-2147483648, "i|NsC04*"),
    ];
    // The exact byte encodings are checked against independent Python goldens
    // below; ordinary roundtrip is also validated over all boundary widths.
    for value in [
        0i64,
        1,
        -1,
        127,
        -128,
        2147483647,
        -2147483648,
        i64::MAX,
        i64::MIN,
    ] {
        let original = ListElement::from(value);
        assert_eq!(
            decode_element(&encode_element(&original).unwrap(), ListValueType::Integer).unwrap(),
            original
        );
    }
    for (value, expected) in cases {
        assert_eq!(encode_element(&ListElement::from(value)).unwrap(), expected);
    }
    let floats = [0.0, -0.0, 1.0, -1.5, f64::INFINITY, f64::NEG_INFINITY];
    for value in floats {
        let decoded = decode_element(
            &encode_element(&ListElement::Float(value)).unwrap(),
            ListValueType::Float,
        )
        .unwrap();
        let ListElement::Float(decoded) = decoded else {
            panic!()
        };
        assert_eq!(decoded.to_bits(), value.to_bits());
    }
    assert_eq!(
        encode_element(&ListElement::Float(1.0)).unwrap(),
        "fKkxtm00000"
    );
    assert_eq!(
        decode_element("string", ListValueType::String).unwrap(),
        ListElement::String("tring".into())
    );
    assert_eq!(
        decode_element(
            &encode_element(&ListElement::Bool(true)).unwrap(),
            ListValueType::String
        )
        .unwrap(),
        ListElement::String("True".into())
    );
    assert_eq!(
        decode_element("-4", ListValueType::Integer).unwrap(),
        ListElement::from(-4)
    );
    let large = ListElement::Integer(BigInt::from_str("1208925819614629174706176").unwrap());
    assert_eq!(encode_element(&large).unwrap(), "ifPjdAfPjF2fPjDy");
}

#[test]
fn heartbeat_incarnation_mm_mapping_and_ttl_views_are_native() {
    let server = RedisServer::start();
    let mut config =
        RegistryConfig::new("memory_manager_group", "127.0.0.1", 10001, 2, &server.url);
    config.boot_id = "first".into();
    config.ipc_path = Some("/tmp/mm1".into());
    config.register_all_index = true;
    config.memory_manager_port = Some(12000);
    config.memory_manager_ipc_path = Some("/tmp/mm-map".into());
    let registry = ServiceRegistry::new(config.clone()).unwrap();
    registry.heartbeat().unwrap();
    let role = registry
        .get_role_meta("memory_manager_group", None)
        .unwrap()
        .unwrap();
    assert_eq!(role.boot_id, "first");
    assert_eq!(role.ipc_path.as_deref(), Some("/tmp/mm1"));
    assert_eq!(
        registry
            .batch_get_mm_info(&[("127.0.0.1".into(), 10001)])
            .unwrap()[&("127.0.0.1".into(), 10001)],
        (Some(12000), Some("/tmp/mm-map".into()))
    );
    config.boot_id = "second".into();
    config.ipc_path = Some("/tmp/mm2".into());
    let restart = ServiceRegistry::new(config).unwrap();
    restart.heartbeat().unwrap();
    assert_eq!(
        registry
            .get_role_meta("memory_manager_group", None)
            .unwrap()
            .unwrap()
            .boot_id,
        "second"
    );
    assert_eq!(
        registry.get_all_active_memory_manager_addresses().unwrap(),
        vec![("127.0.0.1".into(), 10001)]
    );
    assert_eq!(
        registry.get_all_memory_manager_addresses("memory_manager_group"),
        vec![("127.0.0.1".into(), 10001)]
    );
    let mut redis = server.connection();
    redis::cmd("HSET")
        .arg("omni:role:memory_manager_group:127.0.0.1:10001")
        .arg("heartbeat_ts")
        .arg("0")
        .query::<()>(&mut redis)
        .unwrap();
    assert_eq!(
        registry.get_all_ttl_alive_roles().unwrap()["memory_manager_group"].len(),
        1
    );
    assert!(registry
        .get_roles_by_name("memory_manager_group")
        .unwrap()
        .is_empty());
    assert!(registry.remove_all_memory_manager_address("127.0.0.1", 10001, "memory_manager_group"));
    assert!(!registry.remove_all_memory_manager_address(
        "127.0.0.1",
        10001,
        "memory_manager_group"
    ));
}

#[test]
fn mm_mapping_suppresses_redis_io_failure_but_preserves_stored_port_conversion_errors() {
    let server = RedisServer::start();
    let registry = server.registry("source", 10000, 1);
    let address = ("127.0.0.1".to_owned(), 10001);
    let mut redis = server.connection();
    redis::cmd("HSET")
        .arg("omni:mm_map:127.0.0.1:10001")
        .arg("mm_port")
        .arg(" 12000 ")
        .query::<()>(&mut redis)
        .unwrap();
    assert_eq!(
        registry.batch_get_mm_info(&[address.clone()]).unwrap()[&address],
        (Some(12000), None)
    );
    redis::cmd("HSET")
        .arg("omni:mm_map:127.0.0.1:10001")
        .arg("mm_port")
        .arg("corrupt")
        .query::<()>(&mut redis)
        .unwrap();
    assert!(registry
        .batch_get_mm_info(&[address.clone()])
        .unwrap_err()
        .to_string()
        .contains("invalid mm_port"));
    redis::cmd("DEL")
        .arg("omni:mm_map:127.0.0.1:10001")
        .query::<()>(&mut redis)
        .unwrap();
    redis::cmd("SET")
        .arg("omni:mm_map:127.0.0.1:10001")
        .arg("wrong Redis type")
        .query::<()>(&mut redis)
        .unwrap();
    assert_eq!(
        registry.batch_get_mm_info(&[address.clone()]).unwrap()[&address],
        (None, None)
    );
}

#[test]
fn gp_subscriber_discovery_targets_every_selected_mm_and_deduplicates() {
    let server = RedisServer::start();
    let source = server.registry("source", 10000, 1);
    for (role, service_port, mm_port, ipc) in [
        ("source", 10000, 11000, "source"),
        ("decode", 10001, 12000, "shared"),
        ("decode", 10002, 12000, "shared"),
        ("decode", 10003, 12001, "second"),
        ("talker", 10004, 13000, "talker"),
    ] {
        let mut config = RegistryConfig::new(role, "127.0.0.1", service_port, 1, &server.url);
        config.memory_manager_port = Some(mm_port);
        config.memory_manager_ipc_path = Some(ipc.into());
        ServiceRegistry::new(config).unwrap().heartbeat().unwrap();
    }
    let nodes = [
        "source.graph_call.run",
        "decode.interface.forward",
        "talker.interface.forward",
        "missing.interface.forward",
    ]
    .map(str::to_owned)
    .into();
    let filter = ["decode".to_owned()].into();
    let selected = source
        .global_parameter_subscribers("source", &nodes, Some(&filter))
        .unwrap();
    assert_eq!(selected.len(), 2);
    assert!(selected
        .iter()
        .all(|subscriber| subscriber["role"] == "decode"));
    assert!(selected
        .iter()
        .any(|subscriber| subscriber["port"] == 12000 && subscriber["ipc_path"] == "shared"));
    assert!(selected
        .iter()
        .any(|subscriber| subscriber["port"] == 12001 && subscriber["ipc_path"] == "second"));
    assert_eq!(
        source
            .global_parameter_subscribers("source", &nodes, None)
            .unwrap()
            .len(),
        3
    );
    let stats: String = redis::cmd("INFO").arg("commandstats")
        .query(&mut server.connection()).unwrap();
    assert!(!stats.contains("cmdstat_scan:"), "declared subscribers must not scan unrelated data");
}

#[test]
fn selected_inventory_preserves_missing_health_and_replica_discovery() {
    let server = RedisServer::start();
    // Discovery must be bounded by the declared roles, even on a cold
    // registry sharing Redis with unrelated application data. This private
    // server has no background inventory refresher; do not change shared Redis.
    let mut seed = redis::pipe();
    for index in 0..2048 {
        seed.cmd("SET")
            .arg(format!("unrelated-application-key:{index}"))
            .arg("payload")
            .ignore();
    }
    seed.query::<()>(&mut server.connection()).unwrap();
    let registry = server.registry("source", 16000, 1);
    redis::cmd("ACL").arg("SETUSER").arg("default").arg("-scan")
        .query::<()>(&mut server.connection()).unwrap();
    let denied = redis::cmd("SCAN").arg(0)
        .query::<redis::Value>(&mut server.connection()).unwrap_err();
    assert!(denied.to_string().contains("NOPERM"), "SCAN denial must be effective");
    // The deliberate denied probe is not part of the measured API calls.
    redis::cmd("CONFIG").arg("RESETSTAT")
        .query::<()>(&mut server.connection()).unwrap();
    let select = || omni_native_runtime::task::block_on(
        registry.get_selected_roles_async(["worker", "missing", "worker"])).unwrap();
    assert!(select().is_empty());
    let first = server.registry("worker", 16001, 1);
    first.heartbeat().unwrap();
    server.registry("unrelated", 16003, 1).heartbeat().unwrap();
    assert_eq!(select()["worker"].len(), 1);
    let second = server.registry("worker", 16002, 2);
    second.heartbeat().unwrap();
    assert_eq!(select()["worker"].len(), 2);
    redis::cmd("HSET").arg("omni:role:worker:127.0.0.1:16001")
        .arg("heartbeat_ts").arg("0").query::<()>(&mut server.connection()).unwrap();
    let inventory = select();
    assert_eq!(inventory.len(), 1);
    assert_eq!(inventory["worker"].len(), 1);
    assert_eq!(inventory["worker"].values().next().unwrap().port, 16002);
    first.heartbeat().unwrap();
    assert_eq!(select()["worker"].len(), 2);
    let stats: String = redis::cmd("INFO").arg("commandstats")
        .query(&mut server.connection()).unwrap();
    assert!(!stats.contains("cmdstat_scan:"));
}

#[test]
fn cancellation_fence_registration_and_endpoint_snapshot_are_atomic() {
    let server = RedisServer::start();
    let registry = server.registry("worker", 10001, 1);
    registry
        .register_cancel_graph_call("session", "gc1", 30)
        .unwrap();
    registry
        .register_cancel_graph_call("session", "gc2", 30)
        .unwrap();
    assert_eq!(
        registry.get_cancel_graph_calls("session", None).unwrap(),
        ["gc1", "gc2"]
    );
    assert!(!registry
        .register_cancel_interface("session", "gc1", "run", "/_cancel_", 30)
        .unwrap());
    registry
        .mark_cancelled_graph_call("session", "gc1", 30)
        .unwrap();
    assert!(registry
        .register_cancel_interface("session", "gc1", "late", "/_cancel_", 30)
        .unwrap());
    let endpoints = registry
        .get_cancel_interfaces("session", Some("gc1"))
        .unwrap();
    assert_eq!(endpoints.len(), 2);
    assert!(endpoints
        .iter()
        .all(|value| value["session_id"] == "session"));
    registry.remove_cancel_graph_call("session", "gc1").unwrap();
    assert!(registry.is_cancelled_graph_call("session", "gc1").unwrap());
    assert_eq!(
        registry.get_cancel_graph_calls("session", None).unwrap(),
        ["gc2"]
    );
    registry
        .register_cancel_graph_call("session", "gc1", 30)
        .unwrap();
    assert!(!registry.is_cancelled_graph_call("session", "gc1").unwrap());
    let mut redis = server.connection();
    redis::cmd("SADD")
        .arg("omni:cancel_session:session")
        .arg("stale")
        .query::<()>(&mut redis)
        .unwrap();
    assert!(!registry
        .get_cancel_graph_calls("session", None)
        .unwrap()
        .contains(&"stale".into()));
}

#[test]
fn redis_scalar_and_list_operations_keep_errors_ranges_and_order() {
    let server = RedisServer::start();
    let registry = server.registry("worker", 10001, 1);
    assert!(registry.set_kv("kv:a", "a", 30));
    assert!(!registry.set_kv("kv:bad", "bad", 0));
    assert!(registry.get_kv("kv:bad").is_none());
    assert_eq!(
        registry.batch_get_kv(&["kv:a".into(), "kv:missing".into()]),
        [
            ("kv:a".into(), Some("a".into())),
            ("kv:missing".into(), None)
        ]
        .into()
    );
    assert_eq!(registry.get_kv_by_prefix("kv:", 200).len(), 1);
    assert!(registry.list_set("list", &[1i64.into(), 2i64.into(), 3i64.into()], 30));
    assert_eq!(registry.list_len("list"), Some(3));
    assert_eq!(
        registry.list_get("list", -2, -1, ListValueType::Integer),
        Some(vec![2i64.into(), 3i64.into()])
    );
    assert_eq!(
        registry.list_get("missing", 0, -1, ListValueType::Integer),
        Some(vec![])
    );
    assert!(registry.list_append("list", &4i64.into(), 30));
    assert_eq!(registry.list_len("list"), Some(4));
    assert!(registry.list_set("list", &[], 30));
    assert_eq!(registry.list_len("list"), Some(0));
    assert!(registry.list_set("badlist", &[ListElement::String("bad".into())], 30));
    let decoded = registry.batch_list_get(
        &["badlist".into(), "missing".into()],
        0,
        -1,
        ListValueType::Integer,
    );
    assert!(decoded.values().all(Option::is_none));
    assert!(registry.delete_kv("kv:a"));
    assert!(registry.delete_kv("kv:a"));
    assert!(registry.batch_delete_kv(&["missing".into()])["missing"]);
}

#[test]
fn keyed_affinity_is_consistent_under_32_concurrent_allocations_and_role_level_sharing() {
    let server = RedisServer::start();
    let worker1 = server.registry("worker", 10001, 2);
    let worker2 = server.registry("worker", 10002, 2);
    worker1.heartbeat().unwrap();
    worker2.heartbeat().unwrap();
    let registry = Arc::new(server.registry("driver", 11000, 1));
    let barrier = Arc::new(Barrier::new(32));
    let mut threads = Vec::new();
    for _ in 0..32 {
        let registry = registry.clone();
        let barrier = barrier.clone();
        threads.push(std::thread::spawn(move || {
            barrier.wait();
            registry
                .get_route_path(
                    "shared",
                    &requests(LoadBalanceSpec::session()),
                    true,
                    None,
                    None,
                )
                .unwrap()["worker"]["run"][0]
                .clone()
        }));
    }
    let routes: Vec<_> = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect();
    assert!(routes.iter().all(|route| route == &routes[0]));
    let mut redis = server.connection();
    let count: i64 = redis::cmd("GET")
        .arg(format!(
            "omni:lb:sess_cnt:worker::{}:{}:{}",
            routes[0].0, routes[0].1, routes[0].2
        ))
        .query(&mut redis)
        .unwrap();
    assert_eq!(count, 1, "same session must be counted once");
    let multi: RouteRequests = [(
        "worker".into(),
        [
            ("left".into(), (LoadBalanceSpec::session(), 1)),
            ("right".into(), (LoadBalanceSpec::session(), 1)),
        ]
        .into(),
    )]
    .into();
    let result = registry
        .get_route_path("new", &multi, true, None, None)
        .unwrap();
    assert_eq!(result["worker"]["left"], result["worker"]["right"]);
    for session in ["shared", "invalid-count-cold"] {
        for count in [-1, 0, 2] {
            assert!(registry
                .get_route_path(
                    session,
                    &[(
                        "worker".into(),
                        [("run".into(), (LoadBalanceSpec::session(), count))].into()
                    )].into(),
                    true,
                    None,
                    None,
                )
                .is_err(), "keyed count={count} must fail for hot and cold bindings");
        }
    }
    let request = RequestKey::new("real-session", "graph-call").unwrap();
    assert!(registry
        .get_route_path(
            "wrong",
            &requests(LoadBalanceSpec::session()),
            true,
            None,
            Some(&request)
        )
        .is_err());
    assert!(!registry
        .get_route_candidates(
            "",
            &requests(LoadBalanceSpec::session()),
            true,
            None,
            Some(&request),
            true
        )
        .unwrap()["worker"]["run"]
        .is_empty());
}

#[test]
fn background_workers_restart_and_cache_miss_falls_back_to_redis() {
    let server = RedisServer::start();
    let mut config = RegistryConfig::new("driver", "127.0.0.1", 11000, 1, &server.url);
    config.query_interval = 0.02;
    let registry = ServiceRegistry::new(config).unwrap();
    registry.start().unwrap();
    registry.start().unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while registry.current_role_meta().unwrap().heartbeat_ts.is_none() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    registry.stop().unwrap();
    registry.start().unwrap();
    let worker = server.registry("worker", 10001, 1);
    worker.heartbeat().unwrap();
    assert_eq!(registry.get_roles_by_name("worker").unwrap().len(), 1);
    assert_eq!(registry.get_roles_by_name("worker").unwrap().len(), 1);
    registry.stop().unwrap();
    assert!(registry.last_background_error().is_none());
}

#[test]
fn route_keys_and_replica_versions_preserve_request_and_boot_identity() {
    let metadata = json!({"session_id":"session","gc_id":"gc","meta":{"user":42,"flag":true}});
    assert_eq!(
        resolve_route_key("req.meta.user", Some(&metadata), "fallback"),
        "42"
    );
    assert_eq!(
        resolve_route_key("req.meta.flag", Some(&metadata), "fallback"),
        "True"
    );
    assert_eq!(
        resolve_route_key("req.missing", Some(&metadata), "fallback"),
        "fallback"
    );
    assert_eq!(
        resolve_route_key("req", Some(&metadata), "fallback"),
        "fallback"
    );
    let mut roles: IndexMap<_, _> = [("instance".into(), meta("a", 1, 1, "path1"))].into();
    let initial = role_replicas_hash(&roles);
    roles["instance"].boot_id = "newboot".into();
    assert_ne!(initial, role_replicas_hash(&roles));
}

#[cfg(unix)]
#[test]
fn native_service_route_verifies_each_incarnation_once_and_retries_failed_boots() {
    use omni_flow_control::discovery::resolver::make_resolver;
    use omni_flow_control::protocol::ids::PROTOCOL_VERSION;
    use omni_flow_control::transport::{
        rpc::{self, Encoding, RpcServer},
        Endpoint,
    };
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex,
    };
    let redis = RedisServer::start();
    let calls = Arc::new(AtomicUsize::new(0));
    let boot = Arc::new(Mutex::new("boot-a".to_string()));
    let capable = Arc::new(AtomicBool::new(true));
    let seen = calls.clone();
    let advertised = boot.clone();
    let supported = capable.clone();
    let mut server = RpcServer::start(
        "tcp://127.0.0.1:*", Encoding::Json, 4, 64,
        Arc::new(move |path, _| {
            assert_eq!(path, "/_role_status_");
            seen.fetch_add(1, Ordering::Relaxed);
            let status = json!({
                "capabilities": if supported.load(Ordering::Relaxed) { vec![PROTOCOL_VERSION] } else { vec![] },
                "boot_id": *advertised.lock().unwrap(),
                "instance_id": "canonical-worker",
            });
            Ok(status)
        }),
    ).unwrap();
    let port: i64 = server
        .endpoint()
        .rsplit(':')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let mut cfg = RegistryConfig::new("worker", "127.0.0.1", port, 2, &redis.url);
    cfg.boot_id = "boot-a".into();
    ServiceRegistry::new(cfg.clone())
        .unwrap()
        .heartbeat()
        .unwrap();
    let local = Endpoint {
        role: "entry".into(),
        instance_id: "entry".into(),
        boot_id: "entry-boot".into(),
        ip: "127.0.0.1".into(),
        port: 9.into(),
        ipc_path: String::new(),
        dp_idx: None,
    };
    let resolver = make_resolver(
        redis.registry("entry", 9, 1),
        local,
        IndexMap::new(),
        Duration::from_secs(2),
    );
    let barrier = Arc::new(Barrier::new(32));
    let workers: Vec<_> = (0..32)
        .map(|i| {
            let resolver = resolver.clone();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                let endpoint = omni_native_runtime::task::block_on(resolver(
                    RequestKey::new("session", format!("gc{i}")).unwrap(),
                    "worker.interface.run".into(),
                ))
                .unwrap();
                rpc::close_thread_clients();
                endpoint
            })
        })
        .collect();
    let endpoints: Vec<_> = workers.into_iter().map(|t| t.join().unwrap()).collect();
    assert!(endpoints
        .iter()
        .all(|e| e.boot_id == "boot-a" && e.instance_id == "canonical-worker"));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        endpoints
            .iter()
            .filter(|e| e.dp_idx == Some(0.into()))
            .count(),
        16
    );
    cfg.boot_id = "boot-b".into();
    *boot.lock().unwrap() = "boot-b".into();
    ServiceRegistry::new(cfg.clone())
        .unwrap()
        .heartbeat()
        .unwrap();
    let request = RequestKey::new("session", "restart").unwrap();
    assert_eq!(
        omni_native_runtime::task::block_on(resolver(request.clone(), "worker.interface.run".into())).unwrap().boot_id,
        "boot-b"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    cfg.boot_id = "boot-c".into();
    ServiceRegistry::new(cfg.clone())
        .unwrap()
        .heartbeat()
        .unwrap();
    assert!(omni_native_runtime::task::block_on(resolver(request.clone(), "worker.interface.run".into()))
        .unwrap_err()
        .to_string()
        .contains("registered boot"));
    *boot.lock().unwrap() = "boot-c".into();
    assert_eq!(
        omni_native_runtime::task::block_on(resolver(request.clone(), "worker.interface.run".into())).unwrap().boot_id,
        "boot-c"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 4);
    cfg.boot_id = "boot-d".into();
    ServiceRegistry::new(cfg).unwrap().heartbeat().unwrap();
    *boot.lock().unwrap() = "boot-d".into();
    capable.store(false, Ordering::Relaxed);
    assert!(omni_native_runtime::task::block_on(resolver(request.clone(), "worker.interface.run".into()))
        .unwrap_err()
        .to_string()
        .contains("does not support"));
    capable.store(true, Ordering::Relaxed);
    assert_eq!(
        omni_native_runtime::task::block_on(resolver(request.clone(), "worker.interface.run".into())).unwrap().boot_id,
        "boot-d"
    );
    rpc::close_thread_clients();
    server.stop();
}

fn async_cancel_registry_preserves_transaction_results(count:usize) {
    let server = RedisServer::start();
    let registry = server.registry("async-cancel", 8123, 1);
    // Warm synchronous connections first: async operations share the same
    // physical quota and can replace idle connections of the other kind.
    for index in 0..count {
        registry.register_cancel_graph_call("async-cancel", &format!("old-{index}"), 30).unwrap();
    }
    let completions = (0..count).map(|index| {
        let registry = registry.clone();
        omni_native_runtime::io::submit(async move {
            let gc = format!("new-{index}");
            registry.register_cancel_graph_call_async("async-cancel", &gc, 30).await?;
            // A dependent downstream read must see the acknowledged registration.
            assert_eq!(registry.get_cancel_graph_calls_async("async-cancel", Some(&gc)).await?, vec![gc]);
            registry.remove_cancel_graph_call_async("async-cancel", &format!("old-{index}")).await
        }).unwrap()
    }).collect::<Vec<_>>();
    for completion in completions {completion.blocking_wait().unwrap().unwrap();}
    let mut calls = registry.get_cancel_graph_calls("async-cancel", None).unwrap();
    calls.sort();
    let mut expected = (0..count).map(|index|format!("new-{index}")).collect::<Vec<_>>();
    expected.sort();
    assert_eq!(calls, expected);
    assert_eq!(registry.redis_pool_capacity(), 64);
}

#[test]
fn native_async_cancel_registry_c32_preserves_transaction_results() {
    async_cancel_registry_preserves_transaction_results(32);
}
#[test]
fn native_async_cancel_registry_c128_preserves_transaction_results() {
    async_cancel_registry_preserves_transaction_results(128);
}

#[test]
fn async_inventory_c32_matches_synchronous_discovery_and_cache() {
    let server = RedisServer::start();
    let first = server.registry("async-inventory", 8124, 1);
    let second = server.registry("async-inventory-other", 8125, 2);
    first.heartbeat().unwrap(); second.heartbeat().unwrap();
    let expected = serde_json::to_value(first.get_all_roles().unwrap()).unwrap();
    let completions = (0..32).map(|_| {
        let registry = first.clone();
        omni_native_runtime::io::submit(async move {
            registry.get_all_roles_async().await
        }).unwrap()
    }).collect::<Vec<_>>();
    for completion in completions {
        let value = completion.blocking_wait().unwrap().unwrap();
        assert_eq!(serde_json::to_value(value).unwrap(), expected);
    }
}

#[test]
fn native_route_consumes_configured_snapshot_without_redis_round_trip() {
    use omni_flow_control::discovery::resolver::make_resolver;
    use omni_flow_control::protocol::ids::PROTOCOL_VERSION;
    use omni_flow_control::transport::{rpc::{self, Encoding, RpcServer}, Endpoint};
    let mut redis = RedisServer::start();
    let mut server = RpcServer::start("tcp://127.0.0.1:*", Encoding::Json, 2, 16,
        Arc::new(|path, _| {
            assert_eq!(path, "/_role_status_");
            Ok(json!({"capabilities":[PROTOCOL_VERSION],"boot_id":"boot-a","instance_id":"worker"}))
        })).unwrap();
    let port = server.endpoint().rsplit(':').next().unwrap().parse().unwrap();
    let mut peer = RegistryConfig::new("worker", "127.0.0.1", port, 1, &redis.url);
    peer.boot_id = "stale-boot".into();
    ServiceRegistry::new(peer.clone()).unwrap().heartbeat().unwrap();
    let mut config = RegistryConfig::new("entry", "127.0.0.1", 9, 1, &redis.url);
    config.query_interval = 0.1;
    let registry = ServiceRegistry::new(config).unwrap();
    registry.refresh_role_cache().unwrap();
    let local = Endpoint {role:"entry".into(),instance_id:"entry".into(),boot_id:"entry-boot".into(),
        ip:"127.0.0.1".into(),port:9.into(),ipc_path:String::new(),dp_idx:None};
    let resolver = make_resolver(registry.clone(), local, IndexMap::new(), Duration::from_secs(2));
    peer.boot_id = "boot-a".into();
    ServiceRegistry::new(peer).unwrap().heartbeat().unwrap();
    assert_eq!(omni_native_runtime::task::block_on(resolver(RequestKey::new("session","stale-cache").unwrap(),
        "worker.interface.run".into())).unwrap().boot_id,"boot-a");
    registry.refresh_role_cache().unwrap();
    // Drop only this test's Redis. A valid local snapshot must suffice even
    // for a new request; the peer status/boot check must still succeed.
    redis.process.kill().unwrap();redis.process.wait().unwrap();
    for index in 0..3 {
        assert_eq!(omni_native_runtime::task::block_on(resolver(RequestKey::new("session",format!("cached-{index}")).unwrap(),
            "worker.interface.run".into())).unwrap().boot_id,"boot-a");
    }
    assert!(registry.load_role_from_redis("worker",true).is_err());
    rpc::close_thread_clients();server.stop();
}

#[test]
fn inventory_refresh_batches_preserve_roles_replicas_and_health_filtering() {
    let server = RedisServer::start();
    let registry = server.registry("observer", 9, 1);
    let mut connection = server.connection();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    let mut seed = redis::pipe();
    // Cross both the role-index and replica pipeline boundaries, including
    // one role whose replicas alone exceed the command bound.
    for role in 0..130 {
        for replica in 0..if role == 0 { 129 } else { 2 } {
            let name = format!("role-{role}");
            let key = format!("omni:role:{name}:{replica}");
            seed.cmd("HSET").arg(&key)
                .arg("name").arg(&name).arg("ip").arg("127.0.0.1")
                .arg("port").arg(10000 + replica)
                .arg("instance_id").arg(format!("instance-{replica}"))
                .arg("boot_id").arg(format!("boot-{role}-{replica}"))
                .arg("heartbeat_ts").arg(if role == 129 { 0.0 } else { now })
                .arg("status").arg("healthy").ignore();
            seed.cmd("SADD").arg(format!("omni:role_index:{name}")).arg(key).ignore();
        }
    }
    seed.cmd("SADD").arg("omni:role_index:missing").arg("missing-hash").ignore();
    seed.query::<()>(&mut connection).unwrap();
    let ttl = registry.get_all_ttl_alive_roles().unwrap();
    assert_eq!(ttl.len(), 130);
    assert_eq!(ttl["role-0"].len(), 129);
    assert_eq!(ttl["role-129"].len(), 2);
    for (name, replicas) in &ttl {
        for (instance, meta) in replicas {
            assert_eq!(&meta.name, name);
            assert_eq!(&meta.instance_id, instance);
            assert_eq!(meta.boot_id, format!("boot-{}-{}",
                name.strip_prefix("role-").unwrap(), instance.strip_prefix("instance-").unwrap()));
        }
    }
    let healthy = registry.get_all_roles().unwrap();
    assert_eq!(healthy.len(), 129);
    assert!(!healthy.contains_key("role-129"));
    assert!(!healthy.contains_key("missing"));
    assert_eq!(healthy["role-0"].len(), 129);
    for name in ["role-129", "missing"] {
        assert_eq!(redis::cmd("SCARD").arg(format!("omni:role_index:{name}"))
            .query::<usize>(&mut connection).unwrap(), 0);
    }
}

#[test]
fn inventory_refresh_failure_preserves_previous_complete_cache() {
    let server = RedisServer::start();
    let peer = server.registry("worker", 10001, 1);
    peer.heartbeat().unwrap();
    let mut config = RegistryConfig::new("observer", "127.0.0.1", 9, 1, &server.url);
    config.query_interval = 0.1;
    let registry = ServiceRegistry::new(config).unwrap();
    registry.refresh_role_cache().unwrap();
    let key = "omni:role:worker:127.0.0.1:10001";
    let mut connection = server.connection();
    redis::cmd("HSET").arg(key).arg("port").arg("invalid")
        .query::<()>(&mut connection).unwrap();
    assert!(registry.refresh_role_cache().is_err());
    assert_eq!(registry.get_all_roles().unwrap()["worker"].values().next().unwrap().port, 10001);
    redis::cmd("SET").arg(key).arg("wrong-type").query::<()>(&mut connection).unwrap();
    assert!(registry.refresh_role_cache().is_err());
    assert_eq!(registry.get_all_roles().unwrap()["worker"].len(), 1);
    redis::cmd("DEL").arg(key).query::<()>(&mut connection).unwrap();
    registry.refresh_role_cache().unwrap();
    assert!(registry.get_all_roles().unwrap().is_empty());
}

#[test]
fn input_affinity_is_typed_shared_across_sessions_and_strict_for_multiple_dp() {
    let server = RedisServer::start();
    let worker = server.registry("worker", 10001, 2);
    worker.heartbeat().unwrap();
    let source = server.registry("source", 10000, 1);
    let spec: LoadBalanceSpec = serde_json::from_value(json!({
        "type":"Keyed", "input_key_name":"hash_id", "keep_sequential_order":false,
    })).unwrap();
    let query = requests(spec);
    let integer = json!({"inputs":{"hash_id":123}});
    let string = json!({"inputs":{"hash_id":"123"}});
    let first = source.get_route_path("one", &query, true, Some(&integer), None).unwrap();
    let repeated = source.get_route_path("two", &query, true, Some(&integer), None).unwrap();
    assert_eq!(first, repeated);
    let different_type = source.get_route_path("three", &query, true, Some(&string), None).unwrap();
    assert_ne!(first["worker"]["run"], different_type["worker"]["run"]);
    assert!(source.get_route_path("one", &query, true, None, None).is_err());
    assert!(source.get_route_path("one", &query, true, Some(&json!({"inputs":{"hash_id":true}})), None).is_err());
}

#[test]
fn single_dp_bypasses_missing_input_and_redis_affinity_state() {
    let server = RedisServer::start();
    let worker = server.registry("worker", 10001, 1);
    worker.heartbeat().unwrap();
    let source = server.registry("source", 10000, 1);
    let spec: LoadBalanceSpec = serde_json::from_value(json!({
        "type":"Keyed", "input_key_name":"hash_id", "keep_sequential_order":false,
    })).unwrap();
    let paths = source.get_route_path("one", &requests(spec), true, None, None).unwrap();
    assert_eq!(paths["worker"]["run"][0].2, 0);
    let keys: Vec<String> = redis::cmd("KEYS").arg("omni:lb:*").query(&mut server.connection()).unwrap();
    assert!(keys.is_empty(), "single-DP routing created affinity state: {keys:?}");
}

#[test]
fn structured_load_compensates_dispatches_and_preserves_existing_affinity() {
    use omni_flow_control::discovery::load::{LoadReport,DpLoad};
    let redis=RedisServer::start();
    let worker=redis.registry("worker",21001,2);worker.heartbeat().unwrap();
    let report=|sequence, a:usize,b:usize| LoadReport {sequence,sampled_at:std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64(),running_requests:0,max_running_requests:100,queued_requests:0,waiting_downstream:0,metrics:Default::default(),interface_metrics:Default::default(),interface_digests:Default::default(),
        dp:[("0".into(),DpLoad {running_requests:a,resources:serde_json::Value::Null}),
            ("1".into(),DpLoad {running_requests:b,resources:serde_json::Value::Null})].into()};
    let publish=|report:LoadReport| {redis::cmd("HSET").arg("omni:role:worker:127.0.0.1:21001").arg("load")
        .arg(serde_json::to_string(&report).unwrap()).query::<()>(&mut redis.connection()).unwrap();};
    publish(report(1,0,2));
    let mut config=RegistryConfig::new("upstream","127.0.0.1",21002,1,&redis.url);
    let upstream=ServiceRegistry::new(config).unwrap();
    let keyed=LoadBalanceSpec::Keyed {route_key:"req.session_id".into(),input_key_name:Some("hash_id".into()),keep_sequential_order:false,session_ttl_seconds:None};
    let select=|key:&str,spec:LoadBalanceSpec| upstream.get_route_path("s",&requests(spec),false,
        Some(&json!({"inputs":{"hash_id":key}})),None).unwrap()["worker"]["run"][0].2;
    assert_eq!(select("a",keyed.clone()),0);
    assert_eq!(select("b",keyed.clone()),0);
    assert_eq!(select("c",keyed.clone()),0);
    assert_eq!(select("next",keyed.clone()),1,"same sample must retain local dispatch compensation");
    publish(report(2,0,90));
    let ordered=LoadBalanceSpec::Keyed {route_key:"req.session_id".into(),input_key_name:Some("hash_id".into()),keep_sequential_order:true,session_ttl_seconds:None};
    assert_eq!(select("ordered",ordered.clone()),0);
    assert_eq!(select("session",LoadBalanceSpec::session()),0);
    publish(report(3,99,0));
    assert_eq!(select("a",keyed.clone()),0,"existing binding stays with its physical owner");
    assert_eq!(select("session",LoadBalanceSpec::session()),0,"stateful session must not migrate implicitly");
    assert_eq!(select("ordered",ordered),0,"ordered direct discovery bindings must not migrate implicitly");
    assert_eq!(select("d",keyed),1);
}

#[test]
fn native_reporter_publishes_per_dp_load_and_restarts_with_registry() {
    use omni_flow_control::discovery::load::{LoadReport,DpLoad};
    use std::sync::atomic::{AtomicU64,Ordering};
    let redis=RedisServer::start();
    let mut config=RegistryConfig::new("worker","127.0.0.1",22001,2,&redis.url);
    config.heartbeat_interval=10.0; // load must publish before the next heartbeat
    let registry=ServiceRegistry::new(config).unwrap();
    let sequence=Arc::new(AtomicU64::new(0));
    registry.set_load_provider(Arc::new(move || {
        let sequence=sequence.fetch_add(1,Ordering::Relaxed)+1;
        Box::pin(async move {Ok(LoadReport {sequence,sampled_at:std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64(),running_requests:7,max_running_requests:10,queued_requests:0,waiting_downstream:0,metrics:Default::default(),interface_metrics:Default::default(),interface_digests:Default::default(),
            dp:[("0".into(),DpLoad {running_requests:0,resources:json!({})}),
                ("1".into(),DpLoad {running_requests:7,resources:json!({})})].into()})})
    }));
    for _ in 0..2 {
        registry.start().unwrap();
        let until=Instant::now()+Duration::from_secs(3);
        loop {
            let snapshot=redis.registry("observer",22002,1).get_roles_by_name("worker").unwrap();
            if snapshot.values().any(|meta|meta.load.as_ref().is_some_and(|load|load.dp["1"].running_requests==7)) {break;}
            assert!(Instant::now()<until,"load reporter did not publish");
            std::thread::sleep(Duration::from_millis(10));
        }
        registry.stop().unwrap();
    }
}

#[test]
fn same_role_interfaces_share_field_and_session_affinity_without_caller_opt_in() {
    let redis=RedisServer::start();
    redis.registry("worker",23001,2).heartbeat().unwrap();
    let mut config=RegistryConfig::new("upstream","127.0.0.1",23002,1,&redis.url);
    let upstream=ServiceRegistry::new(config).unwrap();
    let keyed=LoadBalanceSpec::Keyed {route_key:"req.session_id".into(),input_key_name:Some("hash_id".into()),keep_sequential_order:false,session_ttl_seconds:None};
    let select=|interface:&str,spec:LoadBalanceSpec| {
        let requests=IndexMap::from([("worker".into(),IndexMap::from([(interface.into(),(spec,1))]))]);
        upstream.get_route_path("session",&requests,false,Some(&json!({"inputs":{"hash_id":"same","other_key":"same"}})),None).unwrap()["worker"][interface][0].clone()
    };
    let first=select("encode",keyed.clone());
    assert_eq!(select("consume",keyed),first,"field identity must be role-scoped");
    let ordered=LoadBalanceSpec::Keyed {route_key:"req.session_id".into(),input_key_name:Some("hash_id".into()),keep_sequential_order:true,session_ttl_seconds:None};
    assert_eq!(select("ordered_consume",ordered),first,"consumption order must not split the binding");
    let different=LoadBalanceSpec::Keyed {route_key:"req.session_id".into(),input_key_name:Some("other_key".into()),keep_sequential_order:false,session_ttl_seconds:None};
    assert_ne!(select("other",different),first,"different field names must not share bindings");
    let session=select("prefill",LoadBalanceSpec::session());
    assert_eq!(select("decode",LoadBalanceSpec::session()),session,"session must be role-scoped");
    // No affinity map is used by the default load-based selection.
    let a=select("round_a",LoadBalanceSpec::RoundRobin);
    let b=select("round_a",LoadBalanceSpec::RoundRobin);
    assert_ne!(a,b,"round routing must rotate within the eligible load band");
}

#[test]
fn upstream_transport_supplies_complete_global_parameter_inventory() {
    use omni_flow_control::{
        execution::ExecutionTransport,
        graph::{compile_graph,Dependency,Node,StructuredGraph},
        protocol::{DataEvent,Event},
        transport::{Endpoint,network::NativeTransport,registry::HandlerRegistry,engine_adapter::EngineTransport},
    };
    let redis=RedisServer::start();
    for (role,port,dp) in [("worker",24001,2),("worker",24002,1),("other",24003,1)] {
        let mut config=RegistryConfig::new(role,"127.0.0.1",port,dp,&redis.url);
        config.boot_id=format!("boot-{port}");config.memory_manager_port=Some(port+1000);
        ServiceRegistry::new(config).unwrap().heartbeat().unwrap();
        let dp_load:serde_json::Map<String,serde_json::Value>=(0..dp).map(|rank|
            (rank.to_string(),json!({"running_requests":1,"resources":{"large_inventory":vec![0u32;16384]}}))).collect();
        let report=json!({"sequence":1,"sampled_at":1.0,"running_requests":1,"max_running_requests":8,"dp":dp_load});
        redis::cmd("HSET").arg(format!("omni:role:{role}:127.0.0.1:{port}"))
            .arg("load").arg(report.to_string()).query::<()>(&mut redis.connection()).unwrap();
    }
    let mut graph=StructuredGraph::default();
    graph.roles=vec!["upstream".into(),"worker".into(),"other".into()];
    graph.add_graph_call(Node::graph_call("upstream","run",vec![vec![Dependency::external("x")]]));
    let mut consumer=Node::interface("worker","consume",vec![vec![Dependency::new("upstream.graph_call.run","x","x")]]);
    consumer.global_parameters=vec![json!({"name":"history","params":{"subscribers":["worker","other"]}})];
    graph.add_interface(consumer);
    let plan=compile_graph(&graph).unwrap();
    for query_interval in [-1.0,1.0] {
    let mut config=RegistryConfig::new("upstream","127.0.0.1",24000,1,&redis.url);
    config.query_interval=query_interval;
    let discovery=ServiceRegistry::new(config).unwrap();
    if query_interval>0.0 {discovery.refresh_role_cache().unwrap();}
    redis::cmd("CONFIG").arg("RESETSTAT").query::<()>(&mut redis.connection()).unwrap();
    let endpoint=Endpoint {role:"upstream".into(),instance_id:"u".into(),boot_id:"boot-u".into(),ip:"127.0.0.1".into(),port:24000.into(),ipc_path:String::new(),dp_idx:Some(0.into())};
    let resolved=endpoint.clone();
    let network=NativeTransport::new(endpoint,Arc::new(HandlerRegistry::new(Duration::from_secs(10)).unwrap()),
        Arc::new(move |_,_|Ok(resolved.clone())),Duration::from_secs(1)).unwrap()
        .with_discovery(discovery.clone());
    let adapter=EngineTransport::new(Arc::new(network),"g".into(),&plan,"upstream");
    let event=Event::DataEvent(DataEvent {request:RequestKey::new("s","g").unwrap(),event_id:"e".into(),delivery_id:"d".into(),
        activation_id:"a".into(),source_node:"upstream.graph_call.run".into(),target_node:"worker.interface.consume".into(),
        route_id:"r".into(),group_id:"input_0".into(),slot_id:"s".into(),path:vec![],payload: (json!({"x":1}).as_object().unwrap().clone()).into(),
        order_lane_id:String::new(),predecessor_delivery_id:None,order_event_id:None,broadcast_ordinal:0u32.into(),lease_id:None,
        user_meta:Default::default(),framework_meta:Default::default(),inline_settlements:Vec::new(),inline_lease_seals:Vec::new(),
        inline_lease_memberships:Vec::new(),inline_order_memberships:Vec::new(),inline_work_batch:None});
    let Event::DataEvent(enriched)=omni_native_runtime::task::block_on(adapter.start_route_metadata(event,"worker.interface.consume".into())).unwrap() else {panic!("DATA changed family")};
    let subscribers=enriched.framework_meta["global_parameter_subscribers"]["history"].as_array().unwrap();
    assert_eq!(subscribers.len(),3,"all physical replicas, not a preselected route");
    assert!(subscribers.iter().all(|s|s["preload_placement"]=="highest"));
    assert_eq!(subscribers.iter().map(|s|s["dp_size"].as_u64().unwrap()).sum::<u64>(),4);
    assert!(subscribers.iter().all(|s|s["boot_id"].as_str().unwrap().starts_with("boot-")));
    assert!(subscribers.iter().all(|s|s["memory_manager"]["port"].as_i64().is_some()));
    let stats: String = redis::cmd("INFO").arg("commandstats")
        .query(&mut redis.connection()).unwrap();
    assert!(!stats.contains("cmdstat_scan:"), "route metadata must resolve only declared roles");
    assert!(subscribers.iter().all(|s|s.get("load").is_none()),"resource destinations must not copy scheduling reports");
    let inventory=discovery.get_all_roles().unwrap();
    assert!(inventory["worker"].values().all(|meta|meta.load.is_some()),"projection must preserve discovery reports");
    }
}

#[test]
fn close_load_assignments_rotate_across_upstreams_and_keep_existing_bindings() {
    use omni_flow_control::discovery::load::{LoadReport,DpLoad};
    let redis=RedisServer::start();
    redis.registry("worker",25001,2).heartbeat().unwrap();
    let report=LoadReport {sequence:1,sampled_at:std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64(),running_requests:0,max_running_requests:100,queued_requests:0,waiting_downstream:0,metrics:Default::default(),interface_metrics:Default::default(),interface_digests:Default::default(),
        dp:[("0".into(),DpLoad {running_requests:0,resources:json!({})}),
            ("1".into(),DpLoad {running_requests:0,resources:json!({})})].into()};
    redis::cmd("HSET").arg("omni:role:worker:127.0.0.1:25001").arg("load").arg(serde_json::to_string(&report).unwrap()).query::<()>(&mut redis.connection()).unwrap();
    let upstreams=(0..16).map(|i| {
        let mut config=RegistryConfig::new("source","127.0.0.1",25100+i,1,&redis.url);
        Arc::new(ServiceRegistry::new(config).unwrap())
    }).collect::<Vec<_>>();
    let barrier=Arc::new(Barrier::new(upstreams.len()));
    let threads=upstreams.into_iter().enumerate().map(|(i,source)| {
        let barrier=barrier.clone();std::thread::spawn(move || {
            barrier.wait();let query=requests(LoadBalanceSpec::session());let mut counts=[0;2];
            for j in 0..8 {
                let key=format!("{i}-{j}");
                let route=source.get_route_path(&key,&query,false,None,None).unwrap();
                let dp=route["worker"]["run"][0].2 as usize;counts[dp]+=1;
                assert_eq!(source.get_route_path(&key,&query,false,None,None).unwrap(),route);
            }
            counts
        })
    }).collect::<Vec<_>>();
    let mut counts=[0;2];for t in threads {let c=t.join().unwrap();counts[0]+=c[0];counts[1]+=c[1];}
    assert_eq!(counts,[64,64],"near-equal reports must not herd new bindings to the same endpoint");
}

#[test]
fn structured_requests_avoid_overloaded_dp_without_scalar_margin() {
    use omni_flow_control::discovery::load::{LoadReport,DpLoad};
    for spec in [LoadBalanceSpec::RoundRobin,LoadBalanceSpec::session()] {
        let redis=RedisServer::start();redis.registry("worker",26001,3).heartbeat().unwrap();
        let report=LoadReport {sequence:1,sampled_at:std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64(),running_requests:0,max_running_requests:100,queued_requests:0,waiting_downstream:0,metrics:Default::default(),interface_metrics:Default::default(),interface_digests:Default::default(),
            dp:[("0".into(),DpLoad {running_requests:0,resources:json!({})}),
                ("1".into(),DpLoad {running_requests:0,resources:json!({})}),
                ("2".into(),DpLoad {running_requests:100,resources:json!({})})].into()};
        redis::cmd("HSET").arg("omni:role:worker:127.0.0.1:26001").arg("load").arg(serde_json::to_string(&report).unwrap()).query::<()>(&mut redis.connection()).unwrap();
        let mut config=RegistryConfig::new("source","127.0.0.1",26002,1,&redis.url);
        let source=ServiceRegistry::new(config).unwrap();
        let query=requests(spec);let mut destinations=Vec::new();
        for i in 0..12 {destinations.push(source.get_route_path(&i.to_string(),&query,false,None,None).unwrap()["worker"]["run"][0].2);}
        assert_eq!(destinations.iter().filter(|&&dp|dp==0).count(),6);
        assert_eq!(destinations.iter().filter(|&&dp|dp==1).count(),6);
    }
}

#[test]
fn round_robin_batch_accounts_for_each_assignment_before_selecting_next() {
    use omni_flow_control::discovery::load::{LoadReport,DpLoad};
    let redis=RedisServer::start();redis.registry("worker",27001,2).heartbeat().unwrap();
    let report=LoadReport {sequence:1,sampled_at:std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64(),running_requests:0,max_running_requests:100,queued_requests:0,waiting_downstream:0,metrics:Default::default(),interface_metrics:Default::default(),interface_digests:Default::default(),
        dp:[("0".into(),DpLoad {running_requests:0,resources:json!({})}),
            ("1".into(),DpLoad {running_requests:0,resources:json!({})})].into()};
    redis::cmd("HSET").arg("omni:role:worker:127.0.0.1:27001").arg("load").arg(serde_json::to_string(&report).unwrap()).query::<()>(&mut redis.connection()).unwrap();
    let source=redis.registry("source",27002,1);
    let query=IndexMap::from([("worker".into(),IndexMap::from([("run".into(),(LoadBalanceSpec::RoundRobin,4))]))]);
    let result=source.get_route_path("s",&query,false,None,None).unwrap();
    assert_eq!(result["worker"]["run"].iter().map(|slot|slot.2).collect::<Vec<_>>(),vec![0,1,0,1]);
}

#[test]
fn rust_service_policy_is_advertised_and_runs_at_upstream_with_all_dp_snapshots() {
    use omni_flow_control::{extensions::{Implementation,linked_registry},discovery::policy::LoadBalanceMeta};
    fn choose_last(meta:&LoadBalanceMeta)->omni_flow_control::discovery::Result<omni_flow_control::discovery::policy::LoadBalanceDecision> {
        assert_eq!(meta.candidates.len(),3);
        assert_eq!(meta.candidates[2].target.dp_idx,2);
        Ok(omni_flow_control::discovery::policy::LoadBalanceDecision {target:meta.candidates[2].target.clone()})
    }
    fn invalid(meta: &LoadBalanceMeta)->omni_flow_control::discovery::Result<omni_flow_control::discovery::policy::LoadBalanceDecision> {let mut target=meta.candidates[0].target.clone();target.dp_idx=999;Ok(omni_flow_control::discovery::policy::LoadBalanceDecision {target})}
    linked_registry().register("test.load.last",Arc::new(|_|Ok(Implementation::LoadBalance(choose_last)))).unwrap();
    linked_registry().register("test.load.invalid",Arc::new(|_|Ok(Implementation::LoadBalance(invalid)))).unwrap();
    let redis=RedisServer::start();let worker=redis.registry("worker",28001,3);
    worker.set_load_policy(Some("test.load.last".into())).unwrap();worker.heartbeat().unwrap();
    let source=redis.registry("source",28002,1);
    let route=source.get_route_path("s",&requests(LoadBalanceSpec::RoundRobin),false,None,None).unwrap();
    assert_eq!(route["worker"]["run"][0].2,2);
    assert_eq!(source.get_roles_by_name("worker").unwrap().values().next().unwrap().load_policy.as_deref(),Some("test.load.last"));
    worker.set_load_policy(Some("test.load.invalid".into())).unwrap();worker.heartbeat().unwrap();
    assert!(source.get_route_path("s",&requests(LoadBalanceSpec::RoundRobin),false,None,None).is_err());
    assert!(worker.set_load_policy(Some("not.linked".into())).is_err());
}

#[test]
fn session_binding_skips_policy_until_destination_incarnation_changes() {
    use omni_flow_control::{extensions::{Implementation,linked_registry},discovery::policy::{LoadBalanceMeta,LoadBalanceDecision}};
    static CALLS:std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(0);
    fn choose(meta:&LoadBalanceMeta)->omni_flow_control::discovery::Result<LoadBalanceDecision> {
        let index=CALLS.fetch_add(1,std::sync::atomic::Ordering::SeqCst)%meta.candidates.len();
        Ok(LoadBalanceDecision {target:meta.candidates[index].target.clone()})
    }
    linked_registry().register("test.load.session",Arc::new(|_|Ok(Implementation::LoadBalance(choose)))).unwrap();
    let redis=RedisServer::start();
    let worker=redis.registry("worker",28101,2);
    worker.set_load_policy(Some("test.load.session".into())).unwrap();worker.heartbeat().unwrap();
    let source=redis.registry("source",28102,1);
    let query=requests(LoadBalanceSpec::session());
    let first=source.get_route_path("sticky",&query,false,None,None).unwrap();
    let second=source.get_route_path("sticky",&query,false,None,None).unwrap();
    assert_eq!(first,second);
    assert_eq!(CALLS.load(std::sync::atomic::Ordering::SeqCst),1);
    let mut replacement_config=RegistryConfig::new("worker","127.0.0.1",28101,2,&redis.url);
    replacement_config.boot_id="replacement-boot".into();
    let replacement=ServiceRegistry::new(replacement_config).unwrap();
    replacement.set_load_policy(Some("test.load.session".into())).unwrap();replacement.heartbeat().unwrap();
    let third=source.get_route_path("sticky",&query,false,None,None).unwrap();
    assert_ne!(first["worker"]["run"][0].2,third["worker"]["run"][0].2);
    assert_eq!(CALLS.load(std::sync::atomic::Ordering::SeqCst),2);
}

#[test]
fn deployment_gate_requires_every_declared_member_and_recovers_without_sticky_offline() {
    use omni_flow_control::discovery::deployment::{Declaration,Member,Registration};
    let server=RedisServer::start();
    let declaration=Declaration {generation:"a".repeat(32),members:vec![
        Member {id:"worker/0/0".into(),ip:"127.0.0.1".into()},
        Member {id:"worker/0/1".into(),ip:"127.0.0.1".into()},
    ]};
    let make=|member:&str,port,boot:&str| {
        let mut config=RegistryConfig::new("worker","127.0.0.1",port,1,&server.url);
        config.boot_id=boot.into();config.deployment=Some(Registration {declaration:declaration.clone(),member:member.into()});
        ServiceRegistry::new(config).unwrap()
    };
    let first=make("worker/0/0",29101,"first");let second=make("worker/0/1",29102,"second");
    let mut source_config=RegistryConfig::new("source","127.0.0.1",29103,1,&server.url);
    source_config.query_interval=10.0;
    let source=ServiceRegistry::new(source_config).unwrap();
    let query=requests(LoadBalanceSpec::session());
    let route=||source.get_route_path("same-session",&query,false,None,None).unwrap();
    first.heartbeat().unwrap();source.refresh_role_cache().unwrap();
    assert!(route().is_empty(),"a healthy partial discovery result cannot authorize dispatch");
    assert_eq!(source.load_role_from_redis("worker",true).unwrap().len(),1,
        "bootstrap may observe ready lower-order roles before the whole deployment is ready");
    second.set_status("initializing").unwrap();second.heartbeat().unwrap();source.refresh_role_cache().unwrap();
    assert!(route().is_empty());
    second.set_status("healthy").unwrap();second.heartbeat().unwrap();source.refresh_role_cache().unwrap();
    assert!(!route().is_empty(),"same membership recovers without replacing the MM");
    second.set_status("dead").unwrap();second.heartbeat().unwrap();source.refresh_role_cache().unwrap();
    assert!(route().is_empty(),"cached session affinity still requires the complete ready roster");
    second.set_status("healthy").unwrap();second.heartbeat().unwrap();source.refresh_role_cache().unwrap();
    assert!(!route().is_empty());
    let replacement=make("worker/0/1",29102,"different-boot");
    assert!(replacement.heartbeat().is_err(),"partial replacement needs a new whole-group generation");
    let mut conn=redis::Client::open(server.url.as_str()).unwrap().get_connection().unwrap();
    redis::cmd("DEL").arg("omni:role:worker:127.0.0.1:29102").query::<()>(&mut conn).unwrap();
    source.refresh_role_cache().unwrap();
    assert!(route().is_empty(),"a removed peer record cannot be replaced by a root's old vote");
    second.heartbeat().unwrap();source.refresh_role_cache().unwrap();assert!(!route().is_empty());
}

#[test]
fn every_balance_policy_and_single_candidate_path_share_dispatch_filter() {
    use omni_flow_control::{extensions::{Implementation,linked_registry},discovery::policy::{LoadBalanceMeta,LoadBalanceDecision}};
    fn custom(meta:&LoadBalanceMeta)->omni_flow_control::discovery::Result<LoadBalanceDecision> {
        assert!(meta.instances.iter().all(|row|row.status=="healthy"));
        assert_eq!(meta.candidates.len(),1);
        Ok(LoadBalanceDecision {target:meta.candidates[0].target.clone()})
    }
    linked_registry().register("test.filter.universal",Arc::new(|_|Ok(Implementation::LoadBalance(custom)))).unwrap();
    let server=RedisServer::start();let worker=server.registry("worker",29201,1);
    let source=server.registry("source",29202,1);
    let strategies=vec![LoadBalanceSpec::RoundRobin,LoadBalanceSpec::Broadcast,LoadBalanceSpec::session(),
        LoadBalanceSpec::Keyed {route_key:"req.session_id".into(),input_key_name:None,keep_sequential_order:false,session_ttl_seconds:None}];
    for policy in [None,Some("test.filter.universal".to_owned())] {
        worker.set_load_policy(policy).unwrap();
        for strategy in &strategies {
            let query=requests(strategy.clone());
            worker.set_status("healthy").unwrap();worker.heartbeat().unwrap();
            assert!(!source.get_route_path("stable",&query,false,None,None).unwrap().is_empty());
            for status in ["initializing","dead"] {
                worker.set_status(status).unwrap();worker.heartbeat().unwrap();
                assert!(source.get_route_path("stable",&query,false,None,None).unwrap().is_empty(),"{strategy:?} bypassed dispatch filtering for {status}");
            }
            worker.set_status("healthy").unwrap();worker.heartbeat().unwrap();
            assert!(!source.get_route_path("stable",&query,false,None,None).unwrap().is_empty());
        }
    }
}

#[test]
fn deployment_ready_samples_time_after_queued_heartbeat_and_rejects_invalid_stamps() {
    use omni_flow_control::discovery::deployment::{Declaration,Member,Registration,READY,key};
    let server=RedisServer::start();let generation="c".repeat(32);
    let mut config=RegistryConfig::new("worker","127.0.0.1",29301,1,&server.url);
    config.boot_id="boot".into();config.deployment=Some(Registration {
        declaration:Declaration {generation:generation.clone(),members:vec![Member {id:"member".into(),ip:"127.0.0.1".into()}]},member:"member".into()});
    let worker=ServiceRegistry::new(config).unwrap();worker.heartbeat().unwrap();
    let mut conn=redis::Client::open(server.url.as_str()).unwrap().get_connection().unwrap();
    let clock:(u64,u64)=redis::cmd("TIME").query(&mut conn).unwrap();
    let stamp=clock.0 as f64+clock.1 as f64/1e6;
    // A request may have entered its Redis queue before this heartbeat.
    let request_sample=stamp-1.0;assert!(stamp>request_sample);
    let role="omni:role:worker:127.0.0.1:29301";
    for (value,expected) in [(stamp,1),(stamp+2.0,1),(stamp-60.0,0),(stamp+60.0,0)] {
        redis::cmd("HSET").arg(role).arg("heartbeat_ts").arg(value).query::<()>(&mut conn).unwrap();
        let ready:i64=redis::cmd("EVAL").arg(READY).arg(1).arg(key(&generation)).arg(10.0).query(&mut conn).unwrap();
        assert_eq!(ready,expected);
    }
    redis::cmd("HSET").arg(role).arg("heartbeat_ts").arg(stamp+2.0).query::<()>(&mut conn).unwrap();
    let snapshot:String=redis::cmd("EVAL").arg(READY).arg(1).arg(key(&generation))
        .arg(10.0).arg("snapshot").query(&mut conn).unwrap();
    let snapshot:serde_json::Value=serde_json::from_str(&snapshot).unwrap();
    assert!(snapshot["remaining"].as_f64().unwrap() <= 10.0,
        "a future heartbeat must not extend the cached readiness lease");
    for invalid in ["NaN", "inf", "-inf", "invalid"] {
        redis::cmd("HSET").arg(role).arg("heartbeat_ts").arg(invalid).query::<()>(&mut conn).unwrap();
        let ready:i64=redis::cmd("EVAL").arg(READY).arg(1).arg(key(&generation))
            .arg(10.0).query(&mut conn).unwrap();
        assert_eq!(ready,0,"invalid heartbeat {invalid}");
    }
    worker.heartbeat().unwrap();
    let ready:i64=redis::cmd("EVAL").arg(READY).arg(1).arg(key(&generation)).arg(10.0).query(&mut conn).unwrap();assert_eq!(ready,1);
}

#[test]
fn role_cancel_batch_preserves_marks_routes_and_reduces_queries() {
    let server=RedisServer::start();
    let registry=server.registry("worker",19001,1);
    let rows=(0..64).map(|i|(RequestKey::new(format!("batch-{}",i%2),format!("gc-{i}")).unwrap(),None)).collect::<Vec<_>>();
    for (i,(r,_)) in rows.iter().enumerate() {if i%3==0 {registry.mark_cancelled_graph_call(r.session_id(),r.gc_id(),300).unwrap();}}
    let mut connection=server.connection();
    redis::cmd("CONFIG").arg("RESETSTAT").query::<()>(&mut connection).unwrap();
    let started=Instant::now();
    let expected=rows.iter().map(|(r,_)|registry.is_cancelled_graph_call(r.session_id(),r.gc_id()).unwrap()).collect::<Vec<_>>();
    let scalar=started.elapsed();
    let stats:String=redis::cmd("INFO").arg("commandstats").query(&mut connection).unwrap();
    assert!(stats.contains("cmdstat_get:calls=64,"),"{stats}");
    redis::cmd("CONFIG").arg("RESETSTAT").query::<()>(&mut connection).unwrap();
    let started=Instant::now();
    let actual=omni_native_runtime::task::block_on(registry.cancel_checks_async(&rows)).unwrap();
    let batch=started.elapsed();
    assert_eq!(actual,expected);
    let stats:String=redis::cmd("INFO").arg("commandstats").query(&mut connection).unwrap();
    assert!(stats.contains("cmdstat_mget:calls=1,"),"{stats}");
    assert!(!stats.contains("cmdstat_get:"),"{stats}");
    eprintln!("cancel query local: scalar64={scalar:?}, batch64={batch:?}; GET 64 -> MGET 1");
    let mut registered=rows.clone();
    for (_,interface) in &mut registered {*interface=Some("run".into());}
    redis::cmd("CONFIG").arg("RESETSTAT").query::<()>(&mut connection).unwrap();
    assert_eq!(omni_native_runtime::task::block_on(registry.cancel_checks_async(&registered)).unwrap(),expected);
    let stats:String=redis::cmd("INFO").arg("commandstats").query(&mut connection).unwrap();
    assert!(stats.contains("cmdstat_mget:calls=1,"),"{stats}");
    assert!(!stats.contains("cmdstat_get:"),"route registration must not hide scalar GETs: {stats}");
    for (request,_) in &registered {
        let routes=registry.get_cancel_interfaces_async(request.session_id(),Some(request.gc_id()));
        assert!(!omni_native_runtime::task::block_on(routes).unwrap().is_empty());
    }
    assert!(omni_native_runtime::task::block_on(registry.cancel_checks_async(&[])).unwrap().is_empty());
    registry.stop();
}

#[test]
fn readiness_cache_avoids_request_redis_and_expires_without_background_progress() {
    use omni_flow_control::discovery::deployment::{Declaration,Member,Registration};
    let server=RedisServer::start();let generation="c".repeat(32);
    let mut worker_config=RegistryConfig::new("worker","127.0.0.1",29801,1,&server.url);
    worker_config.boot_id="boot".into();worker_config.deployment=Some(Registration {
        declaration:Declaration {generation:generation.clone(),members:vec![Member {id:"worker/0/0".into(),ip:"127.0.0.1".into()}]},member:"worker/0/0".into()});
    let worker=ServiceRegistry::new(worker_config).unwrap();worker.heartbeat().unwrap();
    let mut config=RegistryConfig::new("source","127.0.0.1",29802,1,&server.url);
    config.query_interval=0.1;let source=ServiceRegistry::new(config).unwrap();source.refresh_role_cache().unwrap();
    let query=requests(LoadBalanceSpec::session());
    redis::cmd("CONFIG").arg("RESETSTAT").query::<()>(&mut server.connection()).unwrap();
    for _ in 0..128 {assert!(!source.get_route_path("same",&query,false,None,None).unwrap().is_empty());}
    let stats:String=redis::cmd("INFO").arg("commandstats").query(&mut server.connection()).unwrap();
    assert!(!stats.contains("cmdstat_eval:"),"hot readiness still queried Redis: {stats}");
    assert!(!stats.contains("cmdstat_hgetall:"),"hot routing still queried inventory: {stats}");
    worker.set_status("dead").unwrap();worker.heartbeat().unwrap();
    // No refresh worker is running. Expiry must force authoritative validation.
    std::thread::sleep(Duration::from_millis(70));
    assert!(source.get_route_path("same",&query,false,None,None).unwrap().is_empty());
    worker.set_status("healthy").unwrap();worker.heartbeat().unwrap();source.refresh_role_cache().unwrap();
    assert!(!source.get_route_path("same",&query,false,None,None).unwrap().is_empty());
    // A role with a new boot cannot inherit a cached proof for the old boot.
    redis::cmd("HSET").arg("omni:role:worker:127.0.0.1:29801").arg("boot_id").arg("new-boot").query::<()>(&mut server.connection()).unwrap();
    source.refresh_role_cache().unwrap();
    assert!(source.get_route_path("same",&query,false,None,None).unwrap().is_empty());
}

#[test]
fn queued_graph_registration_cancel_and_removal_preserve_visibility_order() {
    use std::{future::Future,task::{Context,Waker}};
    let server=RedisServer::start();let registry=server.registry("worker",29803,1);
    let mut register=Box::pin(registry.register_cancel_graph_call_async("ordered","gc",30));
    assert!(register.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
    let ids=vec!["gc".to_string()];let mut cancel=Box::pin(registry.mark_cancelled_graph_calls_async("ordered",&ids,30));
    assert!(cancel.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
    omni_native_runtime::task::block_on(register).unwrap();omni_native_runtime::task::block_on(cancel).unwrap();
    assert!(registry.is_cancelled_graph_call("ordered","gc").unwrap(),"late registration erased cancellation");
    assert_eq!(registry.get_cancel_graph_calls("ordered",Some("gc")).unwrap(),ids);
    omni_native_runtime::task::block_on(registry.remove_cancel_graph_call_async("ordered","gc")).unwrap();
    assert!(registry.get_cancel_graph_calls("ordered",Some("gc")).unwrap().is_empty());
}

#[test]
fn accepted_graph_registration_survives_observer_drop_before_cancel_and_remove() {
    use std::{future::Future, task::{Context, Waker}};
    let server = RedisServer::start();
    let registry = server.registry("worker", 29804, 1);
    // Hold Redis execution after accepting the registration so dropping its
    // observer exercises an outstanding mutation, rather than a completed one.
    redis::cmd("CLIENT").arg("PAUSE").arg(250)
        .query::<()>(&mut server.connection()).unwrap();
    let mut register = Box::pin(registry.register_cancel_graph_call_async("dropped", "gc", 30));
    assert!(register.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
    drop(register);
    let ids = vec!["gc".to_owned()];
    omni_native_runtime::task::block_on(registry.mark_cancelled_graph_calls_async("dropped", &ids, 30)).unwrap();
    assert_eq!(registry.get_cancel_graph_calls("dropped", None).unwrap(), ids);
    assert!(registry.is_cancelled_graph_call("dropped", "gc").unwrap());
    omni_native_runtime::task::block_on(registry.remove_cancel_graph_call_async("dropped", "gc")).unwrap();
    assert!(registry.get_cancel_graph_calls("dropped", None).unwrap().is_empty());
    assert!(registry.is_cancelled_graph_call("dropped", "gc").unwrap(), "removal must retain cancellation tombstones");
    // Reusing the graph-call identity deliberately begins a new lifecycle.
    omni_native_runtime::task::block_on(registry.register_cancel_graph_call_async("dropped", "gc", 30)).unwrap();
    assert!(!registry.is_cancelled_graph_call("dropped", "gc").unwrap());
}

#[test]
fn overlapping_graph_registration_and_cancel_c128_preserve_each_lifecycle() {
    use std::{future::Future, task::{Context, Waker}};
    let server = RedisServer::start();
    let registry = server.registry("worker", 29805, 1);
    let graph_ids = (0..128).map(|i| vec![format!("gc-{i:03}")]).collect::<Vec<_>>();
    let mut registrations = Vec::new();
    let mut cancellations = Vec::new();
    // Poll both submissions for every lifecycle before awaiting any result.
    // A connection-per-command implementation must still preserve this
    // business ordering without relying on a generic Redis batching timer.
    for ids in &graph_ids {
        let mut register = Box::pin(registry.register_cancel_graph_call_async("overlap", &ids[0], 30));
        if let std::task::Poll::Ready(result) = register.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            result.unwrap();
        } else {
            registrations.push(register);
        }
        let mut cancel = Box::pin(registry.mark_cancelled_graph_calls_async("overlap", ids, 30));
        if let std::task::Poll::Ready(result) = cancel.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            result.unwrap();
        } else {
            cancellations.push(cancel);
        }
    }
    for cancel in cancellations { omni_native_runtime::task::block_on(cancel).unwrap(); }
    for register in registrations { omni_native_runtime::task::block_on(register).unwrap(); }
    assert_eq!(registry.get_cancel_graph_calls("overlap", None).unwrap(), graph_ids.iter().map(|ids| ids[0].clone()).collect::<Vec<_>>());
    for ids in &graph_ids {
        assert!(registry.is_cancelled_graph_call("overlap", &ids[0]).unwrap(), "registration erased cancellation for {}", ids[0]);
    }
}

#[test]
fn independent_session_routes_c128_preserve_affinity_and_exact_counts() {
    let server = RedisServer::start();
    let first = server.registry("worker", 29806, 2);
    let second = server.registry("worker", 29807, 2);
    first.heartbeat().unwrap();
    second.heartbeat().unwrap();
    let registry = Arc::new(server.registry("driver", 29808, 1));
    let barrier = Arc::new(Barrier::new(128));
    let threads = (0..128).map(|index| {
        let registry = registry.clone();
        let barrier = barrier.clone();
        std::thread::spawn(move || {
            barrier.wait();
            let session = format!("independent-{index}");
            let query = requests(LoadBalanceSpec::session());
            let selected = registry.get_route_path(&session, &query, true, None, None).unwrap()["worker"]["run"][0].clone();
            let repeated = registry.get_route_path(&session, &query, true, None, None).unwrap()["worker"]["run"][0].clone();
            assert_eq!(selected, repeated, "session affinity changed");
            assert_eq!(selected.0, "127.0.0.1");
            assert!([29806, 29807].contains(&selected.1));
            assert!((0..2).contains(&selected.2));
            selected
        })
    }).collect::<Vec<_>>();
    let mut observed = std::collections::BTreeMap::new();
    for thread in threads {
        let selected = thread.join().unwrap();
        *observed.entry((selected.0, selected.1, selected.2)).or_insert(0i64) += 1;
    }
    let mut connection = server.connection();
    for port in [29806, 29807] {
        for dp in 0..2 {
            let count: Option<i64> = redis::cmd("GET")
                .arg(format!("omni:lb:sess_cnt:worker::127.0.0.1:{port}:{dp}"))
                .query(&mut connection).unwrap();
            assert_eq!(count.unwrap_or(0), observed.get(&("127.0.0.1".to_owned(), port, dp)).copied().unwrap_or(0));
        }
    }
}

#[test]
fn requests_kv_session_routes_c128_reserve_each_dp_and_preserve_exact_counts() {
    use omni_flow_control::discovery::load::{DpLoad, LoadReport};
    let server = RedisServer::start();
    let worker = server.registry("worker", 29809, 4);
    worker.set_load_policy(Some("load_balance.requests_kv.v1".into())).unwrap();
    worker.heartbeat().unwrap();
    let registry = Arc::new(server.registry("driver", 29810, 1));
    // Include the submitting thread so report freshness starts after all C128
    // callers have reached the same boundary. Every DP has identical real KV
    // capacity; pending dispatches must break ties before Redis assignment ends.
    let barrier = Arc::new(Barrier::new(129));
    let threads = (0..128).map(|index| {
        let registry = registry.clone();
        let barrier = barrier.clone();
        std::thread::spawn(move || {
            barrier.wait();
            let session = format!("requests-kv-{index}");
            let selected = registry.get_route_path(&session, &requests(LoadBalanceSpec::session()), true, None, None)
                .unwrap()["worker"]["run"][0].clone();
            (session, selected)
        })
    }).collect::<Vec<_>>();
    let report = LoadReport {
        sequence: 1,
        sampled_at: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64(),
        running_requests: 0,
        max_running_requests: 1024,
        queued_requests: 0,
        waiting_downstream: 0,
        metrics: Default::default(),
        interface_metrics: Default::default(),
        interface_digests: Default::default(),
        dp: (0..4).map(|dp| (dp.to_string(), DpLoad {
            running_requests: 0,
            resources: json!({"kv_pool":{"kinds":["kv"],"load":{"capacity":1024,"available":1024}}}),
        })).collect(),
    };
    redis::cmd("HSET").arg("omni:role:worker:127.0.0.1:29809").arg("load")
        .arg(serde_json::to_string(&report).unwrap()).query::<()>(&mut server.connection()).unwrap();
    barrier.wait();
    let selected = threads.into_iter().map(|thread| thread.join().unwrap()).collect::<Vec<_>>();
    let mut observed = [0i64; 4];
    for (_, slot) in &selected {
        assert_eq!((slot.0.as_str(), slot.1), ("127.0.0.1", 29809));
        assert!((0..4).contains(&slot.2));
        observed[slot.2 as usize] += 1;
    }
    assert_eq!(observed, [32; 4], "in-flight requests must reserve their preferred DP before releasing the role policy lock");
    // Repeated affinity lookups happen after all initial assignments, so they
    // cannot hide a herd by contributing extra local dispatch compensation.
    for (session, slot) in selected {
        assert_eq!(registry.get_route_path(&session, &requests(LoadBalanceSpec::session()), true, None, None)
            .unwrap()["worker"]["run"][0], slot);
    }
    let mut connection = server.connection();
    for dp in 0..4 {
        let count: i64 = redis::cmd("GET")
            .arg(format!("omni:lb:sess_cnt:worker::127.0.0.1:29809:{dp}"))
            .query(&mut connection).unwrap();
        assert_eq!(count, observed[dp as usize], "Redis affinity counts must reflect actual winners exactly once");
    }
    let bindings: Vec<String> = redis::cmd("KEYS").arg("omni:lb:sess:worker::*")
        .query(&mut connection).unwrap();
    assert_eq!(bindings.len(), 128);
}

#[test]
fn same_physical_affinity_across_specs_c128_calls_custom_policy_once() {
    use omni_flow_control::{extensions::{Implementation, linked_registry}, discovery::policy::{LoadBalanceDecision, LoadBalanceMeta}};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    fn choose(meta: &LoadBalanceMeta) -> omni_flow_control::discovery::Result<LoadBalanceDecision> {
        let index = CALLS.fetch_add(1, Ordering::SeqCst) % meta.candidates.len();
        Ok(LoadBalanceDecision {target: meta.candidates[index].target.clone()})
    }
    linked_registry().register("test.load.same_physical_affinity_c128", Arc::new(|_| Ok(Implementation::LoadBalance(choose)))).unwrap();
    let server = RedisServer::start();
    let worker = server.registry("worker", 29811, 4);
    worker.set_load_policy(Some("test.load.same_physical_affinity_c128".into())).unwrap();
    worker.heartbeat().unwrap();
    let registry = Arc::new(server.registry("driver", 29812, 1));
    let barrier = Arc::new(Barrier::new(128));
    let threads = (0..128).map(|index| {
        let registry = registry.clone();
        let barrier = barrier.clone();
        std::thread::spawn(move || {
            // These distinct strategy states all map to worker's empty route
            // namespace and exactly the same physical Redis affinity key.
            let spec = match index % 4 {
                0 => LoadBalanceSpec::session(),
                1 => LoadBalanceSpec::Session {route_key: "req.session_id".into(), keep_sequential_order: false, session_ttl_seconds: None},
                2 => LoadBalanceSpec::keyed("req.session_id", true),
                _ => LoadBalanceSpec::keyed("req.session_id", false),
            };
            barrier.wait();
            registry.get_route_path("one-physical-affinity", &requests(spec), true, None, None)
                .unwrap()["worker"]["run"][0].clone()
        })
    }).collect::<Vec<_>>();
    let selected = threads.into_iter().map(|thread| thread.join().unwrap()).collect::<Vec<_>>();
    assert!(selected.iter().all(|slot| slot == &selected[0]), "all specs must reuse the same Lua winner");
    assert_eq!(CALLS.load(Ordering::SeqCst), 1, "same-key exclusion must span specs and sequential-order settings");
    let mut connection = server.connection();
    let mut total = 0;
    for dp in 0..4 {
        let count: Option<i64> = redis::cmd("GET")
            .arg(format!("omni:lb:sess_cnt:worker::127.0.0.1:29811:{dp}"))
            .query(&mut connection).unwrap();
        total += count.unwrap_or(0);
        assert_eq!(count.unwrap_or(0), i64::from(selected[0].2 == dp));
    }
    assert_eq!(total, 1);
    let bindings: Vec<String> = redis::cmd("KEYS").arg("omni:lb:sess:worker::*")
        .query(&mut connection).unwrap();
    assert_eq!(bindings.len(), 1);
}

#[test]
fn independent_sessions_keep_registration_cancel_and_session_queries_ordered() {
    use std::{future::Future,task::{Context,Waker,Poll}};
    let server=RedisServer::start();let registry=server.registry("worker",29810,1);
    let sessions=(0..128).map(|i|format!("parallel-{i}")).collect::<Vec<_>>();
    let ids=vec!["gc".to_string()];
    let mut pending=Vec::new();
    for session in &sessions {
        // Dropped observers must not let the next same-session cancel pass
        // registration, even while 127 other sessions execute independently.
        let mut register=Box::pin(registry.register_cancel_graph_call_async(session,"gc",30));
        if let Poll::Ready(result)=register.as_mut().poll(&mut Context::from_waker(Waker::noop())) {result.unwrap();}
        drop(register);
        let mut cancel=Box::pin(registry.mark_cancelled_graph_calls_async(session,&ids,30));
        if let Poll::Ready(result)=cancel.as_mut().poll(&mut Context::from_waker(Waker::noop())) {result.unwrap();}
        else {pending.push(cancel);}
    }
    for cancel in pending {omni_native_runtime::task::block_on(cancel).unwrap();}
    for session in &sessions {
        assert_eq!(registry.get_cancel_graph_calls(session,None).unwrap(),ids);
        assert!(registry.is_cancelled_graph_call(session,"gc").unwrap());
        omni_native_runtime::task::block_on(registry.remove_cancel_graph_call_async(session,"gc")).unwrap();
        assert!(registry.get_cancel_graph_calls(session,None).unwrap().is_empty());
        assert!(registry.is_cancelled_graph_call(session,"gc").unwrap());
    }
}

#[test]
fn cluster_scheduler_enforces_cpu_capacity_detach_member_and_stale_node_cleanup() {
    use omni_flow_control::discovery::cluster_scheduler::{
        plan_gang_allocation, ClusterScheduler, GangRequest, NodeDescriptor,
    };
    let server = RedisServer::start();
    let scheduler = ClusterScheduler::connect(&server.url, "test-ns").unwrap();
    let lease = omni_native_runtime::task::block_on(
        scheduler.try_acquire_or_renew_leader("leader-a", 10_000),
    )
    .unwrap()
    .expect("acquired leader");

    let node = NodeDescriptor {
        node_id: "node-0".into(),
        host_ip: "10.0.0.1".into(),
        cpu_microcores: 8_000_000,
        accelerator_kind: "GPU".into(),
        accelerator_ids: vec![0, 1],
        labels: Default::default(),
        heartbeat_ts: 1,
    };
    omni_native_runtime::task::block_on(scheduler.heartbeat_node(&node, 60)).unwrap();
    // Insert a stale node id into the set with no live key; live_nodes should prune it.
    let mut conn = redis::Client::open(server.url.as_str())
        .unwrap()
        .get_connection()
        .unwrap();
    let _: i64 = redis::cmd("SADD")
        .arg("omni:cluster:test-ns:nodes")
        .arg("ghost-node")
        .query(&mut conn)
        .unwrap();
    let nodes = omni_native_runtime::task::block_on(scheduler.live_nodes()).unwrap();
    assert_eq!(nodes.len(), 1);
    assert_eq!(nodes[0].node_id, "node-0");
    let members: Vec<String> = redis::cmd("SMEMBERS")
        .arg("omni:cluster:test-ns:nodes")
        .query(&mut conn)
        .unwrap();
    assert_eq!(members, vec!["node-0"]);

    // First allocation uses GPU 0 and 6_000_000 microcores.
    let alloc1 = plan_gang_allocation(
        &GangRequest {
            allocation_id: "alloc-1".into(),
            group_name: "prefill".into(),
            nodes_needed: 1,
            accelerators_per_node: 1,
            cpu_microcores_per_node: 6_000_000,
            accelerator_kind: "GPU".into(),
            service_version: None,
            preferred_nodes: vec![],
            placement_strategy: None,
        },
        &nodes,
        &Default::default(),
        &Default::default(),
        lease.epoch,
    )
    .unwrap();
    omni_native_runtime::task::block_on(scheduler.commit_gang_allocation("leader-a", &alloc1))
        .unwrap();

    // Second allocation requests GPU 1 (free!) but 4_000_000 microcores (6M + 4M > 8M) -> must be rejected atomically.
    let mut occ_devs = std::collections::BTreeMap::new();
    occ_devs.insert("node-0".to_string(), [0u32].into_iter().collect());
    let alloc2 = plan_gang_allocation(
        &GangRequest {
            allocation_id: "alloc-2".into(),
            group_name: "decode".into(),
            nodes_needed: 1,
            accelerators_per_node: 1,
            cpu_microcores_per_node: 4_000_000,
            accelerator_kind: "GPU".into(),
            service_version: None,
            preferred_nodes: vec![],
            placement_strategy: None,
        },
        &nodes,
        &occ_devs,
        &Default::default(),
        lease.epoch,
    )
    .unwrap();
    let err = omni_native_runtime::task::block_on(
        scheduler.commit_gang_allocation("leader-a", &alloc2),
    )
    .unwrap_err();
    assert!(err.to_string().contains("cpu_exhausted:node-0"), "{err}");

    // Attach two co-located members; non-forced release must fail until both detach.
    omni_native_runtime::task::block_on(
        scheduler.attach_member("leader-a", lease.epoch, "alloc-1", "layer0"),
    )
    .unwrap();
    omni_native_runtime::task::block_on(
        scheduler.attach_member("leader-a", lease.epoch, "alloc-1", "layer1"),
    )
    .unwrap();
    let err = omni_native_runtime::task::block_on(
        scheduler.release_gang_allocation_checked("leader-a", lease.epoch, "alloc-1", false),
    )
    .unwrap_err();
    assert!(err.to_string().contains("members_attached:2"), "{err}");

    // Detach layer0 -> 1 remains; detach layer1 with release_if_empty=false -> 0 remains and still decodes cleanly!
    let rem = omni_native_runtime::task::block_on(
        scheduler.detach_member("leader-a", lease.epoch, "alloc-1", "layer0", false),
    )
    .unwrap();
    assert_eq!(rem, 1);
    let rem = omni_native_runtime::task::block_on(
        scheduler.detach_member("leader-a", lease.epoch, "alloc-1", "layer1", false),
    )
    .unwrap();
    assert_eq!(rem, 0);
    let allocs = omni_native_runtime::task::block_on(scheduler.list_allocations()).unwrap();
    assert!(allocs["alloc-1"].attached_members.is_empty());

    // Non-forced release now succeeds.
    omni_native_runtime::task::block_on(
        scheduler.release_gang_allocation_checked("leader-a", lease.epoch, "alloc-1", false),
    )
    .unwrap();
    assert!(omni_native_runtime::task::block_on(scheduler.list_allocations())
        .unwrap()
        .is_empty());
}

#[test]
fn resource_operations_keep_reserved_clears_active_sets_restart_pending_and_reconcile_clears_it() {
    use omni_flow_control::discovery::resource_operations::{
        ManagedInstance, PlacementTemplate, ResourceOperations, ResourceScope,
    };
    use omni_flow_control::discovery::resource_plan::{
        DrainPolicy, InstanceVersion, ReleaseCandidate, ResourcePlan, ResourceVector, StartDemand,
    };
    let redis = RedisServer::start();
    let scope = ResourceScope {
        deployment_id: "dep-ops".into(),
        resource_group: "rg-ops".into(),
    };
    let ops = ResourceOperations::connect(&redis.url, scope.clone()).unwrap();
    let dev = r#"["node-0","accelerator","GPU",0]"#.to_owned();
    let member = ManagedInstance {
        scope: scope.clone(),
        identity: InstanceVersion {
            instance_id: "prefill-0".into(),
            boot_id: "b0".into(),
        },
        role: "prefill".into(),
        resources: ResourceVector {
            quantities: [(dev.clone(), 1)].into(),
        },
        exclusive_resources: [dev.clone()].into(),
        execution: None,
    };
    let mut extra_templates = std::collections::BTreeMap::new();
    extra_templates.insert(
        "decode".into(),
        PlacementTemplate::SingleNode {
            cpu_microcores: 0,
            accelerator_kind: Some("GPU".into()),
            accelerator_count: 1,
        },
    );
    let inv = omni_native_runtime::task::block_on(
        ops.register_members_with_templates(vec![member.clone()], extra_templates),
    )
    .unwrap();
    assert!(inv.templates.contains_key("decode"));

    let plan = ResourcePlan {
        inventory_version: inv.version,
        drain_policy: DrainPolicy::default(),
        remove: vec![ReleaseCandidate {
            instance: member.identity.clone(),
            resources: member.resources.clone(),
        }],
        add: vec![StartDemand {
            role: "decode".into(),
            resources: member.resources.clone(),
        }],
    };
    let op = omni_native_runtime::task::block_on(ops.submit("op-keep-reserved", plan)).unwrap();
    let op_id = op.operation_id;
    // Record failure with keep_reserved=true: must clear `active` so executor doesn't retry forever,
    // and mark `restart_pending`.
    omni_native_runtime::task::block_on(
        ops.record_failure_with_options(&op_id, "phase3_failed", true),
    )
    .unwrap();
    let summary = omni_native_runtime::task::block_on(ops.status_summary()).unwrap();
    assert!(summary["active"].is_null(), "active must be cleared on keep_reserved failure: {summary}");
    assert_eq!(summary["restart_pending"].as_str(), Some(op_id.as_str()));
    assert_eq!(summary["last_failure"]["operation_id"].as_str(), Some(op_id.as_str()));
    assert!(omni_native_runtime::task::block_on(ops.active()).unwrap().is_none());

    // New plan submission must be rejected while devices remain reserved / restart_pending.
    let plan_while_reserved = ResourcePlan {
        inventory_version: inv.version,
        drain_policy: DrainPolicy::default(),
        remove: vec![ReleaseCandidate {
            instance: member.identity.clone(),
            resources: member.resources.clone(),
        }],
        add: vec![StartDemand {
            role: "decode".into(),
            resources: member.resources.clone(),
        }],
    };
    assert!(
        omni_native_runtime::task::block_on(ops.submit("op-blocked", plan_while_reserved)).is_err(),
        "must reject overlapping conversion while keep_reserved is active"
    );

    // Reconcile inventory clears restart_pending and preserves extra templates.
    let inv2 = omni_native_runtime::task::block_on(
        ops.reconcile_inventory(vec![member], std::collections::BTreeMap::new()),
    )
    .unwrap();
    assert!(inv2.version > inv.version);
    assert!(inv2.templates.contains_key("decode"));
    let summary2 = omni_native_runtime::task::block_on(ops.status_summary()).unwrap();
    assert!(summary2["restart_pending"].is_null());
}

#[test]
fn resource_operations_pre_teardown_failure_allows_abort_draining_and_republish_healthy() {
    use omni_flow_control::discovery::resource_operations::{
        ManagedInstance, PlacementTemplate, ResourceOperations, ResourceScope,
    };
    use omni_flow_control::discovery::resource_plan::{
        DrainPolicy, InstanceVersion, ReleaseCandidate, ResourcePlan, ResourceVector, StartDemand,
    };
    use omni_flow_control::roles::service::RoleAdmission;
    let redis = RedisServer::start();
    let mut cfg = RegistryConfig::new("prefill", "127.0.0.1", 28101, 1, &redis.url);
    cfg.boot_id = "boot-drain-1".into();
    let reg = ServiceRegistry::new(cfg).unwrap();
    reg.set_status("healthy").unwrap();
    reg.heartbeat().unwrap();
    let meta = reg.current_role_meta().unwrap();

    let scope = ResourceScope {
        deployment_id: "dep-abort".into(),
        resource_group: "rg-abort".into(),
    };
    let ops = ResourceOperations::connect(&redis.url, scope.clone()).unwrap();
    let dev = r#"["node-0","accelerator","GPU",0]"#.to_owned();
    let member = ManagedInstance {
        scope: scope.clone(),
        identity: InstanceVersion {
            instance_id: meta.instance_id.clone(),
            boot_id: meta.boot_id.clone(),
        },
        role: "prefill".into(),
        resources: ResourceVector {
            quantities: [(dev.clone(), 1)].into(),
        },
        exclusive_resources: [dev].into(),
        execution: None,
    };
    let mut extra_templates = std::collections::BTreeMap::new();
    extra_templates.insert(
        "decode".into(),
        PlacementTemplate::SingleNode {
            cpu_microcores: 0,
            accelerator_kind: Some("GPU".into()),
            accelerator_count: 1,
        },
    );
    let inv = omni_native_runtime::task::block_on(
        ops.register_members_with_templates(vec![member.clone()], extra_templates),
    )
    .unwrap();
    let plan = ResourcePlan {
        inventory_version: inv.version,
        drain_policy: DrainPolicy::default(),
        remove: vec![ReleaseCandidate {
            instance: member.identity.clone(),
            resources: member.resources.clone(),
        }],
        add: vec![StartDemand {
            role: "decode".into(),
            resources: member.resources.clone(),
        }],
    };
    let op = omni_native_runtime::task::block_on(ops.submit("op-abort-drain", plan.clone())).unwrap();
    let admission = RoleAdmission::new(4, 4, true);
    admission.open().unwrap();
    let cmd = omni_native_runtime::task::block_on(ops.receive_drain(&member, &reg, &admission)).unwrap();
    assert!(cmd.is_some());
    assert_eq!(admission.status(), "draining");

    // Pre-teardown failure (keep_reserved=false): safe to abort draining and restore healthy.
    omni_native_runtime::task::block_on(
        ops.record_failure_with_options(&op.operation_id, "drain_timeout", false),
    )
    .unwrap();
    assert!(
        omni_native_runtime::task::block_on(ops.is_pre_teardown_failure(&op.operation_id, &member))
            .unwrap()
    );
    assert!(admission.abort_draining().unwrap());
    assert_eq!(admission.status(), "healthy");
    omni_native_runtime::task::block_on(reg.publish_healthy_async(&member.identity)).unwrap();
    assert_eq!(reg.current_role_meta().unwrap().status, "healthy");

    // Post-teardown failure (keep_reserved=true): must NOT permit aborting drain.
    let op2 = omni_native_runtime::task::block_on(ops.submit("op-keep-res", plan)).unwrap();
    omni_native_runtime::task::block_on(
        ops.set_operation_phase(&op2.operation_id, &json!({"phase": "draining_wait"})),
    )
    .unwrap();
    let ctrl = omni_native_runtime::task::block_on(ops.set_operation_control(
        &op2.operation_id,
        "force_teardown",
        Some("urgent"),
    ))
    .unwrap();
    assert_eq!(ctrl["action"], "force_teardown");
    omni_native_runtime::task::block_on(
        ops.set_operation_phase(&op2.operation_id, &json!({"phase": "launching"})),
    )
    .unwrap();
    let late_abort = omni_native_runtime::task::block_on(ops.set_operation_control(
        &op2.operation_id,
        "abort",
        Some("too late"),
    ));
    assert!(late_abort.is_err(), "abort must be rejected after teardown/launch started");
    omni_native_runtime::task::block_on(
        ops.record_failure_with_options(&op2.operation_id, "teardown_failed", true),
    )
    .unwrap();
    assert!(
        !omni_native_runtime::task::block_on(ops.is_pre_teardown_failure(&op2.operation_id, &member))
            .unwrap()
    );
    assert!(
        omni_native_runtime::task::block_on(ops.operation_phase(&op2.operation_id))
            .unwrap()
            .is_none(),
        "phase key must be cleaned up on failure"
    );
    assert!(
        omni_native_runtime::task::block_on(ops.operation_control(&op2.operation_id))
            .unwrap()
            .is_none(),
        "control key must be cleaned up on failure"
    );
}

#[test]
fn topology_rev_skips_idle_full_scans_while_propagating_mutations_immediately() {
    use omni_flow_control::discovery::deployment::{Declaration, Member, Registration};
    use omni_flow_control::discovery::load::{DpLoad, LoadReport};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    let server = RedisServer::start();
    let generation = "e".repeat(32);
    let mut workers = Vec::new();
    let mut members = Vec::new();
    let load_seq = Arc::new(AtomicU64::new(0));
    let load_running = Arc::new(AtomicUsize::new(0));
    for idx in 0..4i64 {
        members.push(Member {
            id: format!("worker/0/{idx}"),
            ip: "127.0.0.1".into(),
        });
    }
    let decl = Declaration {
        generation: generation.clone(),
        members,
    };
    for idx in 0..4i64 {
        let mut cfg = RegistryConfig::new("worker", "127.0.0.1", 29900 + idx, 1, &server.url);
        cfg.query_interval = 0.05;
        cfg.boot_id = format!("boot-{idx}");
        cfg.deployment = Some(Registration {
            declaration: decl.clone(),
            member: format!("worker/0/{idx}"),
        });
        let reg = ServiceRegistry::new(cfg).unwrap();
        if idx == 0 {
            let seq = load_seq.clone();
            let running = load_running.clone();
            reg.set_load_provider(Arc::new(move || {
                let s = seq.fetch_add(1, Ordering::Relaxed) + 1;
                let r = running.load(Ordering::Relaxed);
                Box::pin(async move {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_secs_f64();
                    Ok(LoadReport {
                        sequence: s,
                        sampled_at: now,
                        running_requests: r,
                        max_running_requests: 16,
                        queued_requests: 0,
                        waiting_downstream: 0,
                        metrics: Default::default(),
                        interface_metrics: Default::default(),
                        interface_digests: Default::default(),
                        dp: [("0".into(), DpLoad { running_requests: r, resources: json!({}) })]
                            .into(),
                    })
                })
            }));
        }
        reg.start().unwrap();
        workers.push(reg);
    }
    let mut obs_cfg = RegistryConfig::new("observer", "127.0.0.1", 29950, 1, &server.url);
    obs_cfg.query_interval = 0.05;
    obs_cfg.boot_id = "obs-boot".into();
    let observer = ServiceRegistry::new(obs_cfg).unwrap();
    observer.start().unwrap();

    let query = requests(LoadBalanceSpec::session());
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while observer.get_all_roles().unwrap().get("worker").map_or(0, |m| m.len()) < 4 {
        assert!(std::time::Instant::now() < deadline, "workers did not warm cache");
        std::thread::sleep(Duration::from_millis(20));
    }
    // Wait for initial load report publication & steady-state topology_rev to settle.
    while observer
        .get_all_roles()
        .unwrap()
        .get("worker")
        .and_then(|m| m.get("127.0.0.1:29900"))
        .and_then(|meta| meta.load.as_ref())
        .is_none()
    {
        assert!(std::time::Instant::now() < deadline, "worker-0 load did not warm cache");
        std::thread::sleep(Duration::from_millis(20));
    }
    std::thread::sleep(Duration::from_millis(150));
    let mut conn = server.connection();
    let rev_before: u64 = redis::cmd("GET")
        .arg("omni:discovery:topology_rev")
        .query(&mut conn)
        .unwrap();
    redis::cmd("CONFIG").arg("RESETSTAT").query::<()>(&mut conn).unwrap();

    // Measure 600ms of steady-state idle operation across 5 registries (40 Hz wake).
    // worker-0's load provider ticks every 100ms with fresh sequence/sampled_at and
    // triggers a 400ms keepalive HSET, yet idle keepalives must NOT bump topology_rev.
    std::thread::sleep(Duration::from_millis(600));
    let rev_after_idle: u64 = redis::cmd("GET")
        .arg("omni:discovery:topology_rev")
        .query(&mut conn)
        .unwrap();
    assert_eq!(
        rev_after_idle, rev_before,
        "idle keepalive heartbeats and unchanged load ticks must not churn omni:discovery:topology_rev"
    );
    let stats: String = redis::cmd("INFO").arg("commandstats").query(&mut conn).unwrap();
    let hgetall_calls: u64 = stats
        .lines()
        .find(|line| line.starts_with("cmdstat_hgetall:"))
        .and_then(|line| line.split("calls=").nth(1))
        .and_then(|rest| rest.split(',').next())
        .and_then(|num| num.parse().ok())
        .unwrap_or(0);
    assert!(
        hgetall_calls < 90,
        "expected topology_rev gating to suppress 40Hz HGETALL storm, got hgetall_calls={hgetall_calls}\n{stats}"
    );
    assert!(
        !observer.get_route_path("steady", &query, false, None, None).unwrap().is_empty(),
        "cached deployment readiness must remain fresh across topology_rev fast-path ticks"
    );

    // Now mutate worker-0's real load -> topology_rev MUST bump immediately and
    // observer MUST see running_requests == 5 within 300ms.
    load_running.store(5, Ordering::Relaxed);
    let load_deadline = std::time::Instant::now() + Duration::from_millis(350);
    loop {
        let seen = observer
            .get_all_roles()
            .unwrap()
            .get("worker")
            .and_then(|m| m.get("127.0.0.1:29900"))
            .and_then(|meta| meta.load.as_ref())
            .map(|l| l.running_requests);
        if seen == Some(5) {
            break;
        }
        assert!(
            std::time::Instant::now() < load_deadline,
            "real load mutation was not observed promptly via topology_rev (seen={seen:?})"
        );
        std::thread::sleep(Duration::from_millis(15));
    }
    let rev_after_load: u64 = redis::cmd("GET")
        .arg("omni:discovery:topology_rev")
        .query(&mut conn)
        .unwrap();
    assert!(rev_after_load > rev_after_idle, "real load mutation must bump topology_rev");

    // Now mutate a worker's status -> topology_rev MUST bump immediately and observer MUST
    // notice within <150ms (far faster than the 1.0s periodic fallback).
    workers[0].set_status("dead").unwrap();
    workers[0].heartbeat().unwrap();
    let rev_after_mutation: u64 = redis::cmd("GET")
        .arg("omni:discovery:topology_rev")
        .query(&mut conn)
        .unwrap();
    assert!(rev_after_mutation > rev_after_load);
    let mutation_deadline = std::time::Instant::now() + Duration::from_millis(250);
    while !observer.get_route_path("steady", &query, false, None, None).unwrap().is_empty() {
        assert!(
            std::time::Instant::now() < mutation_deadline,
            "status mutation was not observed promptly via topology_rev"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    observer.stop().unwrap();
    for worker in workers {
        worker.stop().unwrap();
    }
}

#[test]
fn multi_version_control_plane_isolation_readiness_and_purge() {
    use omni_flow_control::discovery::{
        KeySpace, VersionRegistrationSpec, VersionRegistry, VersionState,
    };
    use std::collections::BTreeMap;

    let redis = RedisServer::start();
    let vreg = VersionRegistry::new(&redis.url, "cluster-mv").unwrap();

    let spec_v1 = VersionRegistrationSpec {
        explicit_version: None,
        cache_fingerprint: "cfp-shared-model".into(),
        model_paths: BTreeMap::from([("llm".into(), "/models/qwen4-v1".into())]),
        min_role_instances: BTreeMap::from([
            ("llm_prefill".into(), 1),
            ("llm".into(), 1),
        ]),
        resource_scope: None,
        metadata: None,
    };
    let v1 = vreg.register_version(&spec_v1).unwrap();
    assert_eq!(v1.version, 1);
    assert_eq!(v1.state, VersionState::Starting);

    let spec_v2 = VersionRegistrationSpec {
        explicit_version: None,
        cache_fingerprint: "cfp-shared-model".into(),
        model_paths: BTreeMap::from([("llm".into(), "/models/qwen4-v1".into())]),
        min_role_instances: BTreeMap::from([
            ("llm_prefill".into(), 2),
            ("llm".into(), 1),
        ]),
        resource_scope: None,
        metadata: None,
    };
    let v2 = vreg.register_version(&spec_v2).unwrap();
    assert_eq!(v2.version, 2);
    assert_eq!(vreg.latest_registered().unwrap().unwrap().version, 2);
    assert!(vreg.latest_ready().unwrap().is_none());

    let mk_reg = |ver: u64, role: &str, ip: &str, port: i64, boot: &str| {
        let mut cfg = RegistryConfig::new(role, ip, port, 1, &redis.url);
        cfg.service_version = Some(ver);
        cfg.cluster_id = Some("cluster-mv".into());
        cfg.boot_id = boot.into();
        cfg.heartbeat_interval = 0.05;
        cfg.query_interval = -1.0;
        ServiceRegistry::new(cfg).unwrap()
    };

    let v1_entry = mk_reg(1, "entry", "10.0.1.1", 18001, "v1-entry");
    let v1_p = mk_reg(1, "llm_prefill", "10.0.1.2", 18002, "v1-p0");
    let v1_d = mk_reg(1, "llm", "10.0.1.3", 18003, "v1-d0");
    v1_entry.heartbeat().unwrap();
    v1_p.heartbeat().unwrap();
    v1_d.heartbeat().unwrap();

    let r1 = v1_entry.evaluate_version_readiness().unwrap().unwrap();
    assert_eq!(r1.state, VersionState::Ready);
    assert!(r1.promoted);
    assert!(r1.ready_for_traffic);
    assert_eq!(vreg.latest_ready().unwrap().unwrap().version, 1);

    let v2_entry = mk_reg(2, "entry", "10.0.2.1", 18001, "v2-entry");
    let v2_p0 = mk_reg(2, "llm_prefill", "10.0.2.2", 18002, "v2-p0");
    let v2_d0 = mk_reg(2, "llm", "10.0.2.3", 18003, "v2-d0");
    v2_entry.heartbeat().unwrap();
    v2_p0.heartbeat().unwrap();
    v2_d0.heartbeat().unwrap();

    let r2_partial = v2_entry.evaluate_version_readiness().unwrap().unwrap();
    assert_eq!(r2_partial.state, VersionState::Starting);
    assert!(!r2_partial.meets_min_instances);
    assert!(!r2_partial.ready_for_traffic);
    assert_eq!(r2_partial.missing_roles, vec!["llm_prefill".to_string()]);
    assert_eq!(vreg.latest_ready().unwrap().unwrap().version, 1);

    let v2_p1 = mk_reg(2, "llm_prefill", "10.0.2.4", 18004, "v2-p1");
    v2_p1.heartbeat().unwrap();
    let r2_ready = v2_entry.evaluate_version_readiness().unwrap().unwrap();
    assert_eq!(r2_ready.state, VersionState::Ready);
    assert!(r2_ready.promoted);
    assert!(r2_ready.ready_for_traffic);
    assert_eq!(vreg.latest_ready().unwrap().unwrap().version, 2);

    let req_p: RouteRequests = [(
        "llm_prefill".into(),
        [(
            "generate".into(),
            (
                LoadBalanceSpec::Session {
                    route_key: "session_id".into(),
                    keep_sequential_order: false,
                    session_ttl_seconds: Some(60),
                },
                1,
            ),
        )]
        .into(),
    )]
    .into();
    let req_d: RouteRequests =
        [("llm".into(), [("generate".into(), (LoadBalanceSpec::RoundRobin, 1))].into())].into();

    let v1_p_route = v1_entry.get_route_path("same-sess", &req_p, true, None, None).unwrap();
    let v2_p_route = v2_entry.get_route_path("same-sess", &req_p, true, None, None).unwrap();
    assert_eq!(v1_p_route["llm_prefill"]["generate"][0].0, "10.0.1.2");
    assert!(
        v2_p_route["llm_prefill"]["generate"][0].0 == "10.0.2.2"
            || v2_p_route["llm_prefill"]["generate"][0].0 == "10.0.2.4",
        "v2 entry routed outside v2: {:?}",
        v2_p_route
    );
    let v1_d_route = v1_entry.get_route_path("same-sess", &req_d, true, None, None).unwrap();
    let v2_d_route = v2_entry.get_route_path("same-sess", &req_d, true, None, None).unwrap();
    assert_eq!(v1_d_route["llm"]["generate"][0].0, "10.0.1.3");
    assert_eq!(v2_d_route["llm"]["generate"][0].0, "10.0.2.3");

    v1_entry.register_cancel_graph_call("same-sess", "gc-1", 60).unwrap();
    v2_entry.register_cancel_graph_call("same-sess", "gc-1", 60).unwrap();
    v1_entry.mark_cancelled_graph_call("same-sess", "gc-1", 60).unwrap();
    assert!(v1_entry.is_cancelled_graph_call("same-sess", "gc-1").unwrap());
    assert!(!v2_entry.is_cancelled_graph_call("same-sess", "gc-1").unwrap());

    v2_p1.set_status("draining").unwrap();
    v2_p1.heartbeat().unwrap();
    let r2_latched = v2_entry.evaluate_version_readiness().unwrap().unwrap();
    assert_eq!(r2_latched.state, VersionState::Ready);
    assert!(!r2_latched.meets_min_instances);
    assert!(r2_latched.ready_for_traffic);

    vreg.transition_version(2, VersionState::Draining).unwrap();
    assert_eq!(vreg.latest_ready().unwrap().unwrap().version, 1);
    let r2_draining = v2_entry.evaluate_version_readiness().unwrap().unwrap();
    assert!(!r2_draining.ready_for_traffic);

    let spec_v3 = VersionRegistrationSpec {
        explicit_version: None,
        cache_fingerprint: "cfp-new-weights".into(),
        model_paths: BTreeMap::from([("llm".into(), "/models/qwen4-v2".into())]),
        min_role_instances: BTreeMap::from([("llm".into(), 1)]),
        resource_scope: None,
        metadata: None,
    };
    let v3 = vreg.register_version(&spec_v3).unwrap();
    assert_eq!(v3.version, 3);

    let client = redis::Client::open(redis.url.as_str()).unwrap();
    let mut conn = client.get_connection().unwrap();
    let shared_patterns =
        omni_flow_control::discovery::version::cache_namespace_scan_patterns("cfp-shared-model");
    let shared_df_key = shared_patterns[0].replace('*', "page:1");
    let new_patterns =
        omni_flow_control::discovery::version::cache_namespace_scan_patterns("cfp-new-weights");
    let new_df_key = new_patterns[0].replace('*', "page:1");
    let _: () = redis::cmd("SET").arg(&shared_df_key).arg("ok").query(&mut conn).unwrap();
    let _: () = redis::cmd("SET").arg(&new_df_key).arg("ok").query(&mut conn).unwrap();
    // Also seed a V2 dynamic session key and a V3 session-publication companion `state:` key.
    let v2_dyn_patterns =
        omni_flow_control::discovery::version::cache_session_scope_scan_patterns(
            "cfp-shared-model",
            "2",
        );
    let v2_dyn_key = v2_dyn_patterns
        .iter()
        .find(|p| p.contains(":v:2:"))
        .unwrap()
        .replace('*', "mm");
    let v3_state_key = format!("state:{new_df_key}");
    let v3_index_key = format!("index:{new_df_key}");
    let unrelated_key = format!(
        "unrelated:{}:keep",
        omni_flow_control::discovery::version::cache_namespace_key_fragment(
            "cfp-new-weights"
        )
    );
    let _: () = redis::cmd("SET").arg(&v2_dyn_key).arg("v2-dyn").query(&mut conn).unwrap();
    let _: () = redis::cmd("SET").arg(&v3_state_key).arg("v3-state").query(&mut conn).unwrap();
    let _: () = redis::cmd("SET").arg(&v3_index_key).arg("v3-index").query(&mut conn).unwrap();
    let _: () = redis::cmd("SET").arg(&unrelated_key).arg("keep").query(&mut conn).unwrap();

    vreg.transition_version(2, VersionState::Retired).unwrap();
    let purge_v2 = vreg.purge_retired_version(2, true).unwrap();
    assert!(purge_v2.deleted_control_keys > 0);
    assert!(purge_v2.deleted_session_keys >= 1);
    assert!(!purge_v2.cache_fingerprint_orphaned);
    assert_eq!(purge_v2.referencing_versions, vec![1]);
    assert_eq!(purge_v2.deleted_cache_keys, 0);
    let still_there: Option<String> = redis::cmd("GET").arg(&shared_df_key).query(&mut conn).unwrap();
    assert_eq!(still_there.as_deref(), Some("ok"));
    let v2_dyn_gone: Option<String> = redis::cmd("GET").arg(&v2_dyn_key).query(&mut conn).unwrap();
    assert!(v2_dyn_gone.is_none());
    let v2_role_exists: usize = redis::cmd("EXISTS")
        .arg(KeySpace::for_version(Some(2)).unwrap().role_index("llm"))
        .query(&mut conn)
        .unwrap();
    assert_eq!(v2_role_exists, 0);

    vreg.transition_version(3, VersionState::Retired).unwrap();
    let purge_v3 = vreg.purge_retired_version(3, true).unwrap();
    assert!(purge_v3.cache_fingerprint_orphaned);
    assert!(purge_v3.deleted_cache_keys >= 3);
    let gone: Option<String> = redis::cmd("GET").arg(&new_df_key).query(&mut conn).unwrap();
    assert!(gone.is_none());
    let state_gone: Option<String> = redis::cmd("GET").arg(&v3_state_key).query(&mut conn).unwrap();
    assert!(state_gone.is_none());
    let index_gone: Option<String> = redis::cmd("GET").arg(&v3_index_key).query(&mut conn).unwrap();
    assert!(index_gone.is_none());
    let kept: Option<String> = redis::cmd("GET").arg(&unrelated_key).query(&mut conn).unwrap();
    assert_eq!(kept.as_deref(), Some("keep"));

    // Explicit version declared from resource.yaml advances seq and rejects duplicates.
    let v10 = vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: Some(10),
            cache_fingerprint: "q4-v10".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::new(),
            resource_scope: None,
            metadata: None,
        })
        .unwrap();
    assert_eq!(v10.version, 10);
    assert!(vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: Some(10),
            cache_fingerprint: "q4-v10-dup".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::new(),
            resource_scope: None,
            metadata: None,
        })
        .is_err());
    let v11 = vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: None,
            cache_fingerprint: "q4-v11".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::new(),
            resource_scope: None,
            metadata: None,
        })
        .unwrap();
    assert_eq!(v11.version, 11);
}

#[test]
fn multi_version_cluster_allocation_and_scale_in_isolation() {
    use omni_flow_control::discovery::cluster_scheduler::{
        plan_cluster_allocations, plan_cluster_scale_in, AllocationLoadState, AllocationMode,
        BundleAllocation, ClusterAllocationPolicy, GangAllocation, NodeDescriptor,
        ResourceGroupSpec, ScaleInRequest,
    };
    use std::collections::{BTreeMap, BTreeSet};

    let mk_node = |id: &str, ip: &str| NodeDescriptor {
        node_id: id.into(),
        host_ip: ip.into(),
        cpu_microcores: 16_000_000,
        accelerator_kind: "GPU".into(),
        accelerator_ids: vec![0, 1],
        labels: BTreeMap::new(),
        heartbeat_ts: 100,
    };
    let nodes = vec![
        mk_node("n0", "10.0.0.1"),
        mk_node("n1", "10.0.0.2"),
        mk_node("n2", "10.0.0.3"),
        mk_node("n3", "10.0.0.4"),
    ];

    let mut existing = BTreeMap::new();
    existing.insert(
        "v1-prefill-0".into(),
        GangAllocation {
            allocation_id: "v1-prefill-0".into(),
            group_name: "prefill_group".into(),
            epoch: 1,
            service_version: Some(1),
            bundles: vec![BundleAllocation {
                bundle_index: 0,
                node_id: "n0".into(),
                host_ip: "10.0.0.1".into(),
                cpu_microcores: 8_000_000,
                accelerator_kind: "GPU".into(),
                accelerator_ids: vec![0, 1],
            }],
            attached_members: BTreeSet::new(),
        },
    );
    existing.insert(
        "v1-decode-0".into(),
        GangAllocation {
            allocation_id: "v1-decode-0".into(),
            group_name: "decode_group".into(),
            epoch: 1,
            service_version: Some(1),
            bundles: vec![BundleAllocation {
                bundle_index: 0,
                node_id: "n1".into(),
                host_ip: "10.0.0.2".into(),
                cpu_microcores: 8_000_000,
                accelerator_kind: "GPU".into(),
                accelerator_ids: vec![0, 1],
            }],
            attached_members: BTreeSet::new(),
        },
    );

    let policy_v2 = ClusterAllocationPolicy {
        mode: AllocationMode::RatioAuto,
        node_evict_grace_seconds: 30,
        reconcile_cooldown_seconds: 5,
        service_version: Some(2),
        groups: vec![
            ResourceGroupSpec {
                group_name: "prefill_group".into(),
                nodes_needed: 1,
                accelerators_per_node: 2,
                cpu_microcores_per_node: 8_000_000,
                accelerator_kind: "GPU".into(),
                min_group_count: 1,
                max_group_count: None,
                target_ratio: 1.0,
                label_selector: BTreeMap::new(),
                placement_strategy: Some("STRICT_PACK".into()),
                priority: 10,
            },
            ResourceGroupSpec {
                group_name: "decode_group".into(),
                nodes_needed: 1,
                accelerators_per_node: 2,
                cpu_microcores_per_node: 8_000_000,
                accelerator_kind: "GPU".into(),
                min_group_count: 1,
                max_group_count: None,
                target_ratio: 1.0,
                label_selector: BTreeMap::new(),
                placement_strategy: Some("STRICT_PACK".into()),
                priority: 10,
            },
        ],
    };

    let plan_v2 = plan_cluster_allocations(&policy_v2, &nodes, &existing, 2).unwrap();
    assert_eq!(plan_v2.planned.len(), 2);
    for alloc in &plan_v2.planned {
        assert_eq!(alloc.service_version, Some(2));
        for bundle in &alloc.bundles {
            assert!(
                bundle.node_id == "n2" || bundle.node_id == "n3",
                "V2 must never double-allocate V1 nodes: {}",
                bundle.node_id
            );
        }
        existing.insert(alloc.allocation_id.clone(), alloc.clone());
    }

    let scale_in = plan_cluster_scale_in(
        &policy_v2,
        &nodes,
        &existing,
        &BTreeMap::<String, AllocationLoadState>::new(),
        &BTreeMap::new(),
        &ScaleInRequest {
            evict_allocation_count: 4,
            active_version: Some(2),
            draining_versions: [1u64].into_iter().collect(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(scale_in.selected_allocations.len(), 2);
    assert!(scale_in
        .selected_allocations
        .iter()
        .all(|a| a.service_version == Some(1)));
    assert!(scale_in.floor_violations.is_empty());
    assert!(scale_in.node_deletion_costs["n0"] < scale_in.node_deletion_costs["n2"]);
    assert!(scale_in.node_deletion_costs["n1"] < scale_in.node_deletion_costs["n3"]);
}

#[test]
fn multi_version_resource_planner_targets_highest_ready_version() {
    use omni_flow_control::discovery::resource_operations::{ManagedInstance, ResourceScope};
    use omni_flow_control::discovery::resource_plan::{InstanceVersion, ResourceVector};
    use omni_flow_control::discovery::{
        VersionRegistrationSpec, VersionRegistry, VersionState,
    };
    use std::collections::{BTreeMap, BTreeSet};

    let redis = RedisServer::start();
    let vreg = VersionRegistry::new(&redis.url, "cluster-rp").unwrap();
    let scope_v1 = ResourceScope {
        deployment_id: "cluster-rp".into(),
        resource_group: "epd_v1".into(),
    };
    let scope_v2 = ResourceScope {
        deployment_id: "cluster-rp".into(),
        resource_group: "epd_v2".into(),
    };
    let v1 = vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: None,
            cache_fingerprint: "cfp-a".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::new(),
            resource_scope: Some(scope_v1.clone()),
            metadata: None,
        })
        .unwrap();
    let v2 = vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: None,
            cache_fingerprint: "cfp-b".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::new(),
            resource_scope: Some(scope_v2.clone()),
            metadata: None,
        })
        .unwrap();
    vreg.transition_version(v1.version, VersionState::Ready).unwrap();

    let mut cfg = RegistryConfig::new("entry", "127.0.0.1", 19001, 1, &redis.url);
    cfg.service_version = Some(v1.version);
    cfg.cluster_id = Some("cluster-rp".into());
    let reg = ServiceRegistry::new(cfg).unwrap();

    let mk_member = |scope: &ResourceScope, inst: &str, boot: &str, dev: &str| ManagedInstance {
        scope: scope.clone(),
        identity: InstanceVersion {
            instance_id: inst.into(),
            boot_id: boot.into(),
        },
        role: "llm_prefill".into(),
        resources: ResourceVector {
            quantities: BTreeMap::from([(dev.into(), 1u64)]),
        },
        execution: None,
        exclusive_resources: BTreeSet::from([dev.into()]),
    };

    omni_native_runtime::task::block_on(async {
        let ops1 = reg
            .resource_operations_for_version(Some(v1.version), scope_v1.clone())
            .unwrap();
        ops1.register_members(vec![mk_member(
            &scope_v1,
            "10.0.1.1:10001",
            "b1",
            r#"["n0","accelerator","GPU",0]"#,
        )])
        .await
        .unwrap();

        let ops2 = reg
            .resource_operations_for_version(Some(v2.version), scope_v2.clone())
            .unwrap();
        ops2.register_members(vec![mk_member(
            &scope_v2,
            "10.0.2.1:10001",
            "b2",
            r#"["n1","accelerator","GPU",0]"#,
        )])
        .await
        .unwrap();

        // While V2 is Starting, auto-resolution MUST target V1 (highest Ready).
        let resolved_before = omni_flow_control::discovery::resource_planner::resolve_operations_public(
            &reg, None, None,
        )
        .await
        .unwrap();
        assert_eq!(resolved_before.inventory().await.unwrap().unwrap().scope, scope_v1);

        // Once V2 becomes Ready, auto-resolution MUST target V2 (highest Ready).
        vreg.transition_version_async(v2.version, VersionState::Ready)
            .await
            .unwrap();
        let resolved_after = omni_flow_control::discovery::resource_planner::resolve_operations_public(
            &reg, None, None,
        )
        .await
        .unwrap();
        assert_eq!(resolved_after.inventory().await.unwrap().unwrap().scope, scope_v2);

        // Draining V1 cannot be converted even when explicitly requested.
        vreg.transition_version_async(v1.version, VersionState::Draining)
            .await
            .unwrap();
        let err = omni_flow_control::discovery::resource_planner::resolve_operations_public(
            &reg,
            None,
            Some(v1.version),
        )
        .await
        .err()
        .unwrap();
        assert!(err.contains("draining"), "unexpected error: {err}");
    });
}

#[test]
fn multi_version_reap_stale_versions_protects_live_and_retires_dead_superseded() {
    use omni_flow_control::discovery::{
        KeySpace, VersionRegistrationSpec, VersionRegistry, VersionState,
    };
    use std::collections::BTreeMap;

    let redis = RedisServer::start();
    let vreg = VersionRegistry::new(&redis.url, "cluster-reap").unwrap();
    let v1 = vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: None,
            cache_fingerprint: "cfp-dead-v1".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::from([("llm".into(), 1)]),
            resource_scope: None,
            metadata: None,
        })
        .unwrap();
    let v2 = vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: None,
            cache_fingerprint: "cfp-live-v2".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::from([("llm".into(), 1)]),
            resource_scope: None,
            metadata: None,
        })
        .unwrap();
    let v3 = vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: None,
            cache_fingerprint: "cfp-booting-v3".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::from([("llm".into(), 1)]),
            resource_scope: None,
            metadata: None,
        })
        .unwrap();
    vreg.transition_version(v1.version, VersionState::Ready).unwrap();
    vreg.transition_version(v2.version, VersionState::Ready).unwrap();
    assert_eq!(v3.version, 3);
    // v3 stays Starting (> latest_ready=2) and must NEVER be reaped even with 0 roles.

    // Seed control & orphaned static Data Flow keys for v1.
    let client = redis::Client::open(redis.url.as_str()).unwrap();
    let mut conn = client.get_connection().unwrap();
    let v1_patterns =
        omni_flow_control::discovery::version::cache_namespace_scan_patterns("cfp-dead-v1");
    let v1_df_key = v1_patterns[0].replace('*', "page:stale");
    let _: () = redis::cmd("SET").arg(&v1_df_key).arg("old").query(&mut conn).unwrap();
    let v1_ctrl_key = KeySpace::for_version(Some(1)).unwrap().role_index("llm");
    let _: () = redis::cmd("SADD").arg(&v1_ctrl_key).arg("omni:v1:role:llm:10.0.0.1:9000").query(&mut conn).unwrap();

    // 1. If v1 still has an active GangAllocation, reap MUST keep it alive.
    let reaped_alloc = vreg.reap_stale_versions(0, 10.0, &[1], true).unwrap();
    assert!(reaped_alloc.is_empty());
    assert_eq!(vreg.get_version(1).unwrap().unwrap().state, VersionState::Ready);
    assert!(vreg.get_version(1).unwrap().unwrap().empty_since_ts.is_none());

    // 2. With 0 allocations and 0 live roles, a 600s threshold stamps empty_since_ts without retiring yet.
    let reaped_wait = vreg.reap_stale_versions(600, 10.0, &[], true).unwrap();
    assert!(reaped_wait.is_empty());
    let rec1 = vreg.get_version(1).unwrap().unwrap();
    assert_eq!(rec1.state, VersionState::Ready);
    assert!(rec1.empty_since_ts.is_some());

    // 3. If a live v1 role heartbeats before timeout, empty_since_ts resets!
    let mut cfg1 = RegistryConfig::new("llm", "10.0.0.1", 19101, 1, &redis.url);
    cfg1.service_version = Some(1);
    cfg1.cluster_id = Some("cluster-reap".into());
    let reg1 = ServiceRegistry::new(cfg1).unwrap();
    reg1.heartbeat().unwrap();
    let reaped_revived = vreg.reap_stale_versions(0, 10.0, &[], true).unwrap();
    assert!(reaped_revived.is_empty());
    assert!(vreg.get_version(1).unwrap().unwrap().empty_since_ts.is_none());

    // 4. Stop v1 role (simulating crash/ungraceful exit without retire) -> stale threshold triggers auto-retire & purge!
    reg1.stop().unwrap();
    let reaped = vreg.reap_stale_versions(0, 10.0, &[], true).unwrap();
    assert_eq!(reaped.len(), 1);
    assert_eq!(reaped[0].version, 1);
    assert!(reaped[0].cache_fingerprint_orphaned);
    assert!(reaped[0].deleted_cache_keys >= 1);
    assert_eq!(vreg.get_version(1).unwrap().unwrap().state, VersionState::Retired);
    assert!(vreg.get_version(1).unwrap().unwrap().purged_ts.is_some());
    let gone: Option<String> = redis::cmd("GET").arg(&v1_df_key).query(&mut conn).unwrap();
    assert!(gone.is_none());
    // v2 (latest_ready) and v3 (newer starting) MUST remain untouched.
    assert_eq!(vreg.get_version(2).unwrap().unwrap().state, VersionState::Ready);
    assert_eq!(vreg.get_version(3).unwrap().unwrap().state, VersionState::Starting);
}

#[test]
fn multi_version_superseded_old_version_auto_drains_below_min_instances() {
    use omni_flow_control::discovery::{
        VersionRegistrationSpec, VersionRegistry, VersionState,
    };
    use std::collections::BTreeMap;

    let redis = RedisServer::start();
    let vreg = VersionRegistry::new(&redis.url, "cluster-autodrain").unwrap();
    let v1 = vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: None,
            cache_fingerprint: "cfp-ad-v1".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::from([("llm_prefill".into(), 2), ("llm".into(), 1)]),
            resource_scope: None,
            metadata: None,
        })
        .unwrap();
    let v2 = vreg
        .register_version(&VersionRegistrationSpec {
            explicit_version: None,
            cache_fingerprint: "cfp-ad-v1".into(),
            model_paths: BTreeMap::new(),
            min_role_instances: BTreeMap::from([("llm_prefill".into(), 1), ("llm".into(), 1)]),
            resource_scope: None,
            metadata: None,
        })
        .unwrap();

    let mk = |ver: u64, role: &str, ip: &str, port: i64, boot: &str| {
        let mut cfg = RegistryConfig::new(role, ip, port, 1, &redis.url);
        cfg.service_version = Some(ver);
        cfg.cluster_id = Some("cluster-autodrain".into());
        cfg.boot_id = boot.into();
        let reg = ServiceRegistry::new(cfg).unwrap();
        reg.heartbeat().unwrap();
        reg
    };

    let v1_entry = mk(v1.version, "entry", "10.0.1.1", 19201, "v1-e");
    let _v1_p0 = mk(v1.version, "llm_prefill", "10.0.1.2", 19202, "v1-p0");
    let v1_p1 = mk(v1.version, "llm_prefill", "10.0.1.3", 19203, "v1-p1");
    let _v1_d0 = mk(v1.version, "llm", "10.0.1.4", 19204, "v1-d0");

    // Promote V1 to Ready.
    let r1_init = v1_entry.evaluate_version_readiness().unwrap().unwrap();
    assert_eq!(r1_init.state, VersionState::Ready);
    assert!(r1_init.ready_for_traffic);
    assert!(!r1_init.auto_drained);

    // While V2 is still Starting (NOT Ready yet), V1 dipping from 2/2 to 1/2 prefill stays Ready (no blackout).
    v1_p1.set_status("draining").unwrap();
    v1_p1.heartbeat().unwrap();
    let r1_no_successor = v1_entry.evaluate_version_readiness().unwrap().unwrap();
    assert_eq!(r1_no_successor.state, VersionState::Ready);
    assert!(!r1_no_successor.meets_min_instances);
    assert!(r1_no_successor.ready_for_traffic);
    assert!(!r1_no_successor.auto_drained);

    // Once V2 reaches Ready (latest_ready = 2), V1 is below min_role_instances -> auto-drains & offlines!
    let v2_entry = mk(v2.version, "entry", "10.0.2.1", 19201, "v2-e");
    let _v2_p0 = mk(v2.version, "llm_prefill", "10.0.2.2", 19202, "v2-p0");
    let _v2_d0 = mk(v2.version, "llm", "10.0.2.3", 19203, "v2-d0");
    let r2_ready = v2_entry.evaluate_version_readiness().unwrap().unwrap();
    assert_eq!(r2_ready.state, VersionState::Ready);
    assert!(r2_ready.ready_for_traffic);

    let r1_drained = v1_entry.evaluate_version_readiness().unwrap().unwrap();
    assert_eq!(r1_drained.state, VersionState::Draining);
    assert!(r1_drained.auto_drained);
    assert!(!r1_drained.ready_for_traffic);
    assert_eq!(vreg.get_version(1).unwrap().unwrap().state, VersionState::Draining);

    // Even if V1's second prefill comes back healthy later, V1 remains Draining (no flapping back online).
    v1_p1.set_status("healthy").unwrap();
    v1_p1.heartbeat().unwrap();
    let r1_still_off = v1_entry.evaluate_version_readiness().unwrap().unwrap();
    assert_eq!(r1_still_off.state, VersionState::Draining);
    assert!(!r1_still_off.ready_for_traffic);
}

#[test]
fn liveness_watchdog_unroutes_hung_role_in_redis_and_recovers_on_touch() {
    let redis = RedisServer::start();
    let mut worker_cfg = RegistryConfig::new("prefill_wd", "10.0.9.1", 19501, 1, &redis.url);
    worker_cfg.heartbeat_interval = 0.02;
    worker_cfg.query_interval = -1.0;
    let worker = ServiceRegistry::new(worker_cfg).unwrap();
    worker.enable_liveness_watchdog(0.12).unwrap();
    worker.start().unwrap();

    let mut reader_cfg = RegistryConfig::new("entry_wd", "10.0.9.2", 19502, 1, &redis.url);
    reader_cfg.query_interval = -1.0;
    let reader = ServiceRegistry::new(reader_cfg).unwrap();
    let reqs: RouteRequests = [(
        "prefill_wd".into(),
        [("run".into(), (LoadBalanceSpec::RoundRobin, 1))].into(),
    )]
    .into();
    let routable = || -> bool {
        reader
            .select_route_decision("sess-wd", &reqs, false, None, None, true, false)
            .unwrap()
            .candidates
            .get("prefill_wd")
            .and_then(|ifaces| ifaces.get("run"))
            .is_some_and(|targets| !targets.is_empty())
    };

    // Initially healthy and routable.
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        worker.touch_liveness();
        if routable() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(routable());

    // Stop touching liveness (simulating Python GIL / event-loop hang):
    // Rust HB thread must automatically publish status="unhealthy" and unroute it.
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if !routable() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        !routable(),
        "hung role must be automatically unrouted when liveness watchdog expires"
    );
    let all = reader.load_role_from_redis("prefill_wd", false).unwrap();
    assert_eq!(all.values().next().unwrap().status, "unhealthy");

    // Resume touching liveness: Rust HB thread automatically restores status="healthy".
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        worker.touch_liveness();
        if routable() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(routable());
    worker.stop().unwrap();
}
